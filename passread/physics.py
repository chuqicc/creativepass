"""Compare ball and defender arrival times along the lane (Spearman et al., 2017).
Defenders keep their velocity during the reaction delay, then run at top speed."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from passread.dataset import PATH_S, load
from passread.loaders import cache_dir, events, game_ids

REACH = 3.0                                   # how far (ft) a defender can reach to touch the ball
LANE = PATH_S < 0.95                          # points that count as "in the lane" (not the catch)
TAUS = np.arange(0.0, 0.85, 0.05)


def constants() -> dict:
    """Estimate flight time and top speed once per dataset."""
    path = cache_dir() / "physics.json"
    if path.exists():
        return json.loads(path.read_text())
    ps = pd.concat([events(g)["passes"] for g in game_ids()])
    ps = ps[ps.complete.astype(bool) & ~ps.inbounds.astype(bool) & (ps.endFrame > ps.startFrame)].dropna(
        subset=["distance", "endFrame"])
    b, a = np.polyfit(ps.distance, (ps.endFrame - ps.startFrame) / 25, 1)        # flight time = a + distance * b
    dv = np.concatenate([np.stack(v) for v in load().drop_duplicates("passId").geo_dv])
    c = dict(pass_a=float(a), v_pass=float(1 / b), v_max=float(np.quantile(np.linalg.norm(dv, axis=1), 0.99)))
    path.write_text(json.dumps(c, indent=2))
    return c


def _geometry(d: pd.DataFrame):
    return (np.stack(d.geo_pts.to_numpy()), np.stack(d.geo_dp.to_numpy()), np.stack(d.geo_dv.to_numpy()),
            d.d_pass.to_numpy(float), d.lead_s.to_numpy(float))


def margins(d: pd.DataFrame, tau: float, c: dict | None = None) -> np.ndarray:
    """Ball time minus defender time at ten points per lane."""
    c = c or constants()                     # Use saved constants for pretrained models.
    P, DP, DV, dpass, lead = _geometry(d)
    t_ball = lead[:, None] + c["pass_a"] + PATH_S[None, :] * dpass[:, None] / c["v_pass"]
    start = DP + DV * tau
    dist = np.linalg.norm(P[:, None, :, :] - start[:, :, None, :], axis=3)  # (n, 5 defenders, 10 points)
    t_def = tau + np.maximum(dist - REACH, 0) / c["v_max"]
    return t_ball - t_def.min(1)


def cushion(d: pd.DataFrame, tau: float, c: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return two margins in seconds. Positive lane means a defender gets there first.
    Positive arrival means the ball reaches the receiver first."""
    m = margins(d, tau, c)
    return m[:, LANE].max(1), -m[:, -1]


def add(d: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Add interception risk and the time margin at the receiver."""
    lane, arr = cushion(d, params["tau"], params.get("const"))
    # The earlier a defender can reach the lane, the higher the interception risk.
    p_int = 1 / (1 + np.exp(-(params["b0"] + lane / params["sig"])))
    return d.assign(p_int=p_int, arrival=arr)


def fit(complete: pd.DataFrame, lost: pd.DataFrame, profile: bool = False) -> dict:
    """Fit interception risk using completed and lost passes."""
    a = pd.concat([complete[complete.chosen].assign(lost=0), lost[lost.chosen].assign(lost=1)], ignore_index=True)
    y = a.lost.to_numpy()
    rows = []
    for tau in TAUS:
        x = cushion(a, tau)[0][:, None]
        lr = LogisticRegression(C=1e6).fit(x, y)
        q = np.clip(lr.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
        rows.append(dict(tau=float(tau), b0=float(lr.intercept_[0]), sig=float(1 / max(lr.coef_[0][0], 1e-6)),
                         loglik=float((y * np.log(q) + (1 - y) * np.log(1 - q)).sum())))
    t = pd.DataFrame(rows)
    best = t.loc[t.loglik.idxmax()].to_dict()
    return (best, t) if profile else best


def lost_check(complete: pd.DataFrame, lost: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Check how well interception risk separates lost and completed passes."""
    scored = []
    for g in sorted(complete.gameId.unique()):
        par = fit(complete[complete.gameId != g], lost[lost.gameId != g])
        for df, y in ((complete, 0), (lost, 1)):
            x = add(df[(df.gameId == g) & df.chosen], par)
            scored.append(x[["gameId", "p_int", "arrival"]].assign(lost=y))
    s = pd.concat(scored, ignore_index=True)
    rng = np.random.default_rng(0)
    games = s.gameId.unique()
    boot = []
    for _ in range(n_boot):
        b = pd.concat([s[s.gameId == x] for x in rng.choice(games, len(games))])
        if b.lost.nunique() == 2:
            boot.append(roc_auc_score(b.lost, b.p_int))
    return dict(auc=roc_auc_score(s.lost, s.p_int), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                auc_arrival=roc_auc_score(s.lost, -s.arrival), n_lost=int(s.lost.sum()), n_complete=int((1 - s.lost).sum()))


if __name__ == "__main__":
    c = constants()
    print(f"pass flight = {c['pass_a']:.2f} s + distance / {c['v_pass']:.1f} ft/s; top running speed "
          f"{c['v_max']:.1f} ft/s; reach {REACH} ft")
    comp, lost = load(), load(complete=False)
    par, prof = fit(comp, lost, profile=True)
    print(f"fitted on all games: reaction tau = {par['tau']:.2f} s, time uncertainty sig = {par['sig']:.2f} s "
          f"(Spearman's soccer value: 0.45 s)")
    print("log-likelihood by reaction time:")
    print(prof.round(3).to_string(index=False))
    chk = lost_check(comp, lost)
    print(f"stolen/lost vs completed passes, leave-one-game-out: AUC p_int {chk['auc']:.3f} "
          f"(95% {chk['lo']:.3f}-{chk['hi']:.3f}), arrival {chk['auc_arrival']:.3f}; "
          f"{chk['n_lost']} lost vs {chk['n_complete']} completed")
