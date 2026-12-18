"""Estimate shot value by player and zone, open or contested.
Weight expected points by how often the player shoots from that zone."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from passread.loaders import canon, data_dir, player_names
from passread.court import HOOP

# The five shot zones: restricted area, paint, mid-range, corner 3, above-the-break 3
ZONES = ["restricted_area", "paint_non_ra", "mid_range", "corner_3", "above_break_3"]
POINTS = np.array([2, 2, 2, 3, 3])  # points for a make in each zone
THREE = np.array([False, False, False, True, True])  # is it a 3-point zone
HALF_L, R3 = 91.86 / 2, 22.15
CORNER_X = -HOOP + np.sqrt(R3 ** 2 - (49.21 / 2 - 2.95) ** 2)   # where the arc meets the corner line
MAX_RANGE = 30.0                                                # ft from the hoop; past this theta = 0
CORNER_Y = 49.21 / 2 - 2.95  # distance from the corner 3-point line to the court's long axis
K_MULT = 100.0                                                  # prior shots for the zone contest multipliers
ARC_SOFT = 0.75                                                 # ft, how soft the 3-point line is


def aggregates_file():
    """Find the season shooting table."""
    files = sorted((data_dir() / "aggregates").glob("*shots*.csv"))
    return files[0] if files else None


def available() -> bool:
    return aggregates_file() is not None


def zone_of(xy: np.ndarray) -> np.ndarray:
    """Return zone indices 0–4 with the basket on the left."""
    x, y = xy[..., 0], xy[..., 1]
    h = np.hypot(x + HOOP, y)
    ay = np.abs(y)
    corner = (x <= CORNER_X) & (ay >= 49.21 / 2 - 2.95)
    three = corner | ((x > CORNER_X) & (h >= R3))
    paint = (x <= -HALF_L + 19.03) & (ay <= 8.04)
    z = np.where(three, np.where(corner, 3, 4), np.where(h <= 4.1, 0, np.where(paint, 1, 2)))
    return np.where((h > MAX_RANGE) | (x > 0), -1, z)


@lru_cache(maxsize=None)
def tables() -> dict:
    a = pd.read_csv(aggregates_file())
    a = a[a.team_name != "total"]
    a["pid"] = a.player_id.map(canon)
    att = a.groupby("pid")[[f"zone_{z}_attempts" for z in ZONES]].sum().to_numpy(float)
    mad = a.groupby("pid")[[f"zone_{z}_mades" for z in ZONES]].sum().to_numpy(float)
    pids = a.groupby("pid").size().index.to_numpy()
    poss = a.groupby("pid").possessions_played.sum().to_numpy(float)
    rate = att / np.maximum(poss, 1)[:, None] * 100
    regular = poss >= 300
    # Cap willingness at the 75th percentile among regular players.
    ref = np.array([np.quantile(rate[regular & (rate[:, z] > 0), z], 0.75) for z in range(5)])
    u = np.clip(rate / ref, 0, 1)
    u[poss < 100] = np.nan                      # too few possessions: use the league player instead
    league = mad.sum(0) / att.sum(0)
    # Estimate the prior from players with at least 20 attempts.
    k = np.zeros(5)
    for z in range(5):
        m = att[:, z] >= 20
        r = mad[m, z] / att[m, z]
        mu, var = league[z], r.var() - (league[z] * (1 - league[z]) / att[m, z]).mean()
        k[z] = np.clip(mu * (1 - mu) / max(var, 1e-4) - 1, 5, 500)
    p = (mad + k * league) / (att + k)
    tot = lambda c: a[c].sum()
    mult = {}
    for t, cols in (("two", "two"), ("three", "three")):
        overall = (tot(f"contested_{cols}_mades") + tot(f"uncontested_{cols}_mades")) / \
                  (tot(f"contested_{cols}_attempts") + tot(f"uncontested_{cols}_attempts"))
        mult[t] = (tot(f"uncontested_{cols}_mades") / tot(f"uncontested_{cols}_attempts") / overall,
                   tot(f"contested_{cols}_mades") / tot(f"contested_{cols}_attempts") / overall)
    zmult = zone_multipliers(mult)
    return dict(pids=pids, p=p, league=league, k=k, mult=mult, att=att, u=u, ref=ref, zmult=zmult)


def zone_multipliers(mult: dict) -> np.ndarray:
    """Estimate open and contested shooting factors for each zone."""
    from passread.loaders import events, game_ids
    s = pd.concat([events(g)["shots"] for g in game_ids()])
    ch = pd.concat([events(g)["chances"] for g in game_ids()]).set_index("id")
    s = s[s.location.notna() & ~s.fouled.astype(bool)]
    s = s[~s.chanceId.map(ch.transition).fillna(False).astype(bool)]
    z = zone_of(np.stack(s.location.values))
    # Count light contests as open.
    s = s.assign(zone=z, open=s.contestLevel.isin(["open", "light"]))
    out = np.zeros((5, 2))
    for zi in range(5):
        d = s[s.zone == zi]
        prior = mult["two" if zi <= 1 else "three"]          # finishes vs jump shots (mid-range is a jumper)
        overall = d.outcome.mean()
        for c, flag in enumerate((True, False)):
            g = d[d.open == flag]
            n = len(g)
            raw = (g.outcome.mean() / overall) if n and overall > 0 else prior[c]
            # Shrink sparse zones toward the season average.
            out[zi, c] = (n * raw + K_MULT * prior[c]) / (n + K_MULT)
    return out


@lru_cache(maxsize=None)
def player_rates() -> dict[int, np.ndarray]:
    """Weight shooting accuracy by shot frequency in each zone."""
    t = tables()
    # Use median willingness for small samples.
    league_u = np.nanmedian(t["u"], axis=0)
    out = {}
    for i, pid in enumerate(t["pids"]):
        u = np.where(np.isnan(t["u"][i]), league_u, t["u"][i])
        out[int(pid)] = t["p"][i] * u
    return out


def values(pids: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return open and contested shot values for each attacker."""
    if not available():
        nan = np.full(xy.shape[:-1], np.nan)
        return nan, nan.copy()
    t = tables()
    rates = player_rates()
    # Use league averages for unknown players.
    fallback = t["league"] * np.nanmedian(t["u"], axis=0)
    P = np.array([rates.get(int(canon(p)), fallback) for p in pids])               # (n attackers, 5 zones)
    zm = t["zmult"]
    th_o_all = POINTS * np.clip(P * zm[:, 0], 0, 1)
    th_c_all = POINTS * np.clip(P * zm[:, 1], 0, 1)
    x, y = xy[..., 0], xy[..., 1]
    h = np.hypot(x + HOOP, y)
    corner_side = x <= CORNER_X
    beyond = np.where(corner_side, np.abs(y) - CORNER_Y, h - R3)                     # signed ft past the line
    # Blend twos and threes near the arc to allow for tracking error.
    p3 = 1 / (1 + np.exp(-beyond / ARC_SOFT))
    z3 = np.where(corner_side, 3, 4)
    paint = (x <= -HALF_L + 19.03) & (np.abs(y) <= 8.04)
    z2 = np.where(h <= 4.1, 0, np.where(paint, 1, 2))
    att = np.broadcast_to(np.arange(len(pids)), z2.shape)
    pick = lambda T, z: T[att, z]
    th_o = p3 * pick(th_o_all, z3) + (1 - p3) * pick(th_o_all, z2)
    th_c = p3 * pick(th_c_all, z3) + (1 - p3) * pick(th_c_all, z2)
    out = (h > MAX_RANGE) | (x > 0)
    return np.where(out, 0.0, th_o), np.where(out, 0.0, th_c)


if __name__ == "__main__":
    t = tables()
    print("league FG% by zone:", dict(zip(ZONES, t["league"].round(3))))
    print("shrinkage strength (prior attempts) by zone:", dict(zip(ZONES, t["k"].round(0))))
    print("willingness reference (attempts per 100 poss, 75th pct):", dict(zip(ZONES, t["ref"].round(2))))
    print("season multipliers (open, contested):", {k: tuple(round(x, 3) for x in v) for k, v in t["mult"].items()})
    print("zone multipliers (open, contested), shrunk:")
    print(pd.DataFrame(t["zmult"], index=ZONES, columns=["open", "contested"]).round(3).to_string())
    names = player_names()
    rates = player_rates()
    spots = {"rim": (-HOOP + 2, 0), "paint": (-HOOP + 9, 4), "mid": (-HOOP + 15, 8),
             "corner 3": (-HOOP + 2, 23), "top 3": (-HOOP + 25, 0)}
    xy = np.array(list(spots.values()), float)
    want = ["Walter Tavares", "Patty Mills", "Kyle Kuric", "Giorgi Shermadini", "Kevin Punter"]
    rows = []
    for name in want:
        pid = next((p for p, n in names.items() if n == name and p in rates), None)
        if pid is None:
            continue
        o, c = values(np.array([pid] * 5), xy[None])
        rows.append(pd.Series((o - c)[0], index=list(spots), name=name))
        print(f"{name:20s} open " + "  ".join(f"{s}:{v:.2f}" for s, v in zip(spots, o[0])))
    print("\nvalue of leaving him open (delta, points):")
    print(pd.DataFrame(rows).round(2).to_string())
