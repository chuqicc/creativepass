"""Compare how early the model and the defense spot a pass.
Telegraph time tracks the model’s first choice. Read time tracks
how long help defenders close fastest on the actual lane."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from passread.dataset import FPS, PATH_S, load
from passread.loaders import cache_dir
from passread.loaders import events, game_ids, team_names
from passread.model import predict_new, predictions
from passread.outcomes import AFTER, OPEN_FT

# Look back 0.2 to 1.6 seconds in five-frame steps.
LEADS = [5, 10, 15, 20, 25, 30, 35, 40]
STEP = 5 / FPS
HOLD = 4.0                                      # Max distance from passer to ball (ft).
CLOSE = 3.0                                     # Minimum closing speed (ft/s).
NEAR = 15.0                                     # Max distance to the lane (ft).


def closing(d: pd.DataFrame) -> np.ndarray:
    """Fastest help defender closing speed in ft/s, excluding the receiver’s marker."""
    P, DP, DV = (np.stack(d[c].to_numpy()) for c in ("geo_pts", "geo_dp", "geo_dv"))
    marker = np.linalg.norm(DP - P[:, -1:, :], axis=2).argmin(1)          # Exclude the receiver’s own defender.
    P = P[:, PATH_S <= 0.8]                                                # Ignore the catch point.
    gap = P[:, None, :, :] - DP[:, :, None, :]
    dist = np.linalg.norm(gap, axis=3)
    j = dist.argmin(2)
    n, m = np.indices(j.shape)
    dmin = dist[n, m, j]
    speed = (DV * gap[n, m, j]).sum(2) / np.maximum(dmin, 1e-6)
    speed[(dmin > NEAR) | (m == marker[:, None])] = -np.inf
    return speed.max(1)


def _lost_probs(k: int) -> pd.Series:
    """Score the likely targets of lost passes."""
    comp, lost = load(k), load(k, complete=False)
    return pd.concat([predict_new(comp[comp.gameId != g], lost[lost.gameId == g], lost[lost.gameId != g])
                      for g in lost.gameId.unique()])


def looks(rebuild: bool = False) -> pd.DataFrame:
    """Track the model’s pick and defender movement at each lead time."""
    path = cache_dir() / f"race_looks_{CLOSE:g}.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    rows = []
    for k in LEADS:
        for complete in (True, False):
            d = load(k, complete=complete).sort_values(["passId", "cand"]).reset_index(drop=True)
            if complete:
                p = predictions(k).set_index(["passId", "cand"]).p_logit
            else:
                p = _lost_probs(k)
            d["p"] = pd.MultiIndex.from_frame(d[["passId", "cand"]]).map(p)
            d["close"] = closing(d)
            g = d.groupby("passId")
            d["first"] = d.p >= g.p.transform("max")
            d["read"] = (d.close >= g.close.transform("max")) & (d.close > CLOSE)
            d["any_jump"] = g.close.transform("max") > CLOSE
            r = d[d.chosen].assign(lead=k / FPS, holding=lambda x: x.holder_d <= HOLD, complete=complete)
            rows.append(r[["passId", "gameId", "offTeamId", "passer", "cand", "lead", "holding", "p", "first",
                           "close", "read", "any_jump", "complete"]])
    lk = pd.concat(rows, ignore_index=True)
    path.write_bytes(pickle.dumps(lk))
    return lk


def _streak(flags: pd.Series) -> float:
    """Count consecutive seconds backward from the last observation."""
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n * STEP


def race_table(lk: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare read and telegraph times for each pass."""
    lk = looks() if lk is None else lk
    lk = lk.sort_values(["passId", "lead"])
    rows = []
    grid = [k / FPS for k in LEADS]
    for pid, g in lk.groupby("passId", sort=False):
        meta = g.iloc[0]
        # A missing frame ends the streak.
        g = g.set_index("lead").reindex(grid)
        ok = g.holding.astype("boolean").fillna(False).astype(bool).cummin()
        g = g[ok]
        rows.append(dict(passId=pid, gameId=meta.gameId, complete=bool(meta.complete), window=len(g) * STEP,
                         telegraph=_streak(g["first"].astype(bool)), read=_streak(g["read"].astype(bool))))
    t = pd.DataFrame(rows).set_index("passId")
    t["race"] = np.select([t.read == 0, t.read >= t.telegraph], ["not read", "defence first"], "read late")
    return t.join(_outcomes(t))


def _outcomes(t: pd.DataFrame) -> pd.DataFrame:
    """Flag lost passes, quick shots and open shots."""
    out = []
    for g in game_ids():
        ev = events(g)
        ps = ev["passes"].set_index("id")
        sh = ev["shots"]
        for pid in t.index[t.gameId == g]:
            pa = ps.loc[pid]
            if not t.at[pid, "complete"]:
                out.append(dict(passId=pid, lost=True, shot=False, open_shot=False))
                continue
            s = sh[(sh.chanceId == pa.chanceId) & sh.startFrame.between(pa.endFrame, pa.endFrame + AFTER)]
            first = s.sort_values("startFrame").iloc[0] if len(s) else None
            out.append(dict(passId=pid, lost=False, shot=first is not None,
                            open_shot=first is not None and float(first.closestDefDist or 0) >= OPEN_FT))
    return pd.DataFrame(out).set_index("passId")


def by_race(t: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Summarise outcomes by who read the pass first."""
    cols = ["lost", "shot", "open_shot"]
    order = ["defence first", "read late", "not read"]
    base = t.groupby("race").agg(passes=("lost", "size"), telegraph=("telegraph", "mean"), read=("read", "mean"),
                                 **{c: (c, "mean") for c in cols}).reindex(order)
    rng = np.random.default_rng(0)
    games = t.gameId.unique()
    boot = []
    for _ in range(n_boot):
        b = pd.concat([t[t.gameId == x] for x in rng.choice(games, len(games))])
        boot.append(b.groupby("race")[cols].mean().reindex(order))
    arr = np.stack([x.to_numpy() for x in boot])
    lo, hi = np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0)
    for i, c in enumerate(cols):
        base[f"{c} 95%"] = [f"{a:.3f}-{b:.3f}" for a, b in zip(lo[:, i], hi[:, i])]
    return base


def placebo(lk: pd.DataFrame) -> tuple[float, int]:
    """How often did help defenders pick the right lane just before release?"""
    x = lk[lk.complete & (lk.lead == LEADS[0] / FPS) & lk.any_jump]
    return float(x.read.mean()), len(x)


def curve(lk: pd.DataFrame) -> pd.DataFrame:
    """Compare the model and defense at each lead time."""
    x = lk[lk.complete & lk.holding]
    jump = x[x.any_jump].groupby("lead").read.mean()
    return pd.DataFrame({"chance on real receiver": x.groupby("lead").p.mean(),
                         "real receiver is first choice": x.groupby("lead")["first"].mean(),
                         "help jumps the right lane": jump, "passes": x.groupby("lead").size()})


def controlled_steal(t: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    """Estimate raw and adjusted steal odds with game-level bootstrap intervals."""
    d = pd.concat([load(LEADS[0]), load(LEADS[0], complete=False)])
    f = d[d.chosen].drop_duplicates("passId").set_index("passId")[["d_pass", "d_hoop", "near_def"]]
    x = t.join(f).dropna(subset=["d_pass"]).assign(first=lambda z: (z.race == "defence first").astype(float))
    rng = np.random.default_rng(0)
    games = x.gameId.unique()

    def odds(tt, cols):
        X = tt[["first"] + cols].astype(float)
        sd = X.std().replace(0, 1)
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X / sd, tt.lost.astype(int))
        return np.exp(m.coef_[0][0] / sd["first"])
    rows = {}
    for name, cols in (("raw", []), ("with controls", ["d_pass", "d_hoop", "near_def", "telegraph"])):
        b = [odds(pd.concat([x[x.gameId == g] for g in rng.choice(games, len(games))]), cols) for _ in range(n_boot)]
        rows[name] = dict(odds_ratio=odds(x, cols), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
    return pd.DataFrame(rows).T


def team_table(t: pd.DataFrame) -> pd.DataFrame:
    """Compare how often each defense read the pass first."""
    off = {}
    for g in game_ids():
        for r in events(g)["passes"].itertuples():
            off[r.id] = int(r.defTeamId)
    d = t.assign(defence=t.index.map(off).map(team_names()))
    return d.groupby("defence").agg(passes=("race", "size"), read_first=("race", lambda s: (s == "defence first").mean()),
                                    lost=("lost", "sum")).sort_values("read_first")


if __name__ == "__main__":
    lk = looks()
    t = race_table(lk)
    print(f"{len(t)} passes ({(~t.complete).sum()} stolen or lost); look-back window median {t.window.median():.1f} s")
    print("telegraph time (s):", t.telegraph.describe().round(2).to_dict())
    print("defensive read time (s):", t.read.describe().round(2).to_dict())
    share, n = placebo(lk)
    print(f"0.2 s before the pass, a help defender is jumping a lane in {n} passes; it is the right lane in "
          f"{share:.1%} (25% if he guessed)")
    print("\nthe race, seconds before the pass:")
    print(curve(lk).round(3).to_string())
    print("\nwho won the race, and what followed:")
    print(by_race(t).round(3).to_string())
    print("\nsteal odds when the defence got there first:")
    print(controlled_steal(t).round(2).to_string())
    print("\nby defending team:")
    print(team_table(t).round(3).to_string())
