"""Compare expected and unexpected passes in similar situations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from passread.dataset import load
from passread.kin import FPS
from passread.loaders import canon, events, game_ids, player_names, team_names
from passread.model import predict_new, predictions
from passread.outcomes import AFTER, OPEN_FT, THRESH, assist_labels, pass_table  # noqa: F401  (re-exported)

MIN_PASSES = 25        # passers with fewer passes get no rating
PRIOR = 25             # Prior weight in passes.


def reliability(out: pd.DataFrame, col: str = "p_logit", bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Compare predicted and observed selection rates by probability bin."""
    q = pd.cut(out[col], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = out.groupby(q, observed=True).agg(n=("chosen", "size"), predicted=(col, "mean"), observed=("chosen", "mean"))
    t = t[t.n >= 20]
    return t, float(np.polyfit(t.predicted, t.observed, 1, w=np.sqrt(t.n))[0])


def assist_compare(t: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Compare assist rates and resample games for confidence intervals."""
    cols = ["assist_opp", "assist", "sec_assist"]
    out = pd.DataFrame({"expected": t[~t.unexpected][cols].mean(), "unexpected": t[t.unexpected][cols].mean(),
                        "n expected": t[~t.unexpected][cols].sum(), "n unexpected": t[t.unexpected][cols].sum()})
    rng = np.random.default_rng(0)
    games = t.gameId.unique()
    boot = []
    for _ in range(n_boot):
        tb = pd.concat([t[t.gameId == x] for x in rng.choice(games, len(games))])
        boot.append(tb[tb.unexpected][cols].mean() - tb[~tb.unexpected][cols].mean())
    lo, hi = np.percentile(np.array(boot, dtype=float), [2.5, 97.5], axis=0)
    out["gap"] = out.unexpected - out.expected
    out["gap 95% CI"] = [f"{a:+.3f} to {b:+.3f}" for a, b in zip(lo, hi)]
    return out


def compare(t: pd.DataFrame) -> pd.DataFrame:
    """Compare raw outcomes and differences within each passer."""
    cols = ["shot", "open_shot", "chance_pts"]
    raw = t.groupby("unexpected")[cols].mean().T.rename(columns={False: "expected", True: "unexpected"})
    g = t.groupby(["passer", "unexpected"])[cols].mean().unstack("unexpected")
    n = t[t.unexpected].groupby("passer").size()
    both = g.dropna().index.intersection(n.index)
    w = n.loc[both]
    raw["gap within passer"] = [((g.loc[both, (c, True)] - g.loc[both, (c, False)]) * w).sum() / w.sum() for c in cols]
    rng = np.random.default_rng(0)
    games = t.gameId.unique()
    boot = []
    for _ in range(1000):
        tb = pd.concat([t[t.gameId == x] for x in rng.choice(games, len(games))])
        boot.append(tb[tb.unexpected][cols].mean() - tb[~tb.unexpected][cols].mean())
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    raw["raw gap 95% CI"] = [f"{a:+.3f} to {b:+.3f}" for a, b in zip(lo, hi)]
    return raw


def with_context(t: pd.DataFrame) -> pd.DataFrame:
    """Add the receiver’s position, spacing and game context."""
    d = load()
    r = d[d.chosen].set_index("passId")[["d_hoop", "three", "d_pass", "near_def", "v_to_hoop", "screener",
                                          "pass_back", "passer_hoop", "passer_y", "cand_y", "shotClock", "frame"]]
    t = t.join(r)
    drives = {g: events(g)["drives"] for g in t.gameId.unique()}
    t["after_drive"] = [bool(((drives[g].chanceId == c) & drives[g].startFrame.between(f - 3 * FPS, f)).any())
                        for g, c, f in zip(t.gameId, t.chanceId, t.frame)]
    return t


CONTROLS = ["d_hoop", "three", "after_drive", "shotClock", "d_pass", "near_def"]


def controlled_effect(t: pd.DataFrame, n_boot: int = 500, outcome: str = "shot") -> pd.DataFrame:
    """Estimate raw and adjusted odds ratios. Resample whole games."""
    t = t.dropna(subset=["shotClock"])
    rng = np.random.default_rng(0)
    games = t.gameId.unique()

    def coef(tt, cols):
        X = tt[["unexpected"] + cols].astype(float)
        sd = X.std().replace(0, 1)
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X / sd, tt[outcome].astype(int))
        return m.coef_[0][0] / sd["unexpected"]
    rows = {}
    for name, cols in (("raw", []), ("with controls", CONTROLS)):
        b = [coef(pd.concat([t[t.gameId == g] for g in rng.choice(games, len(games))]), cols) for _ in range(n_boot)]
        est = coef(t, cols)
        rows[name] = dict(odds_ratio=np.exp(est), lo=np.exp(np.percentile(b, 2.5)), hi=np.exp(np.percentile(b, 97.5)))
    return pd.DataFrame(rows).T


TYPES = ["Pass back", "Feed inside", "Cutter", "Skip / cross-court", "Kick-out", "Swing / perimeter"]


def pass_type(t: pd.DataFrame) -> pd.Series:
    """Classify passes by location and movement."""
    cross = (t.passer_y * t.cand_y < 0) & ((t.cand_y - t.passer_y).abs() > 20)
    rules = [t.pass_back.astype(bool),
             t.d_hoop < 10,
             (t.v_to_hoop > 4) & (t.d_hoop < 22),
             cross,
             t.three.astype(bool) & (t.passer_hoop < 16),
             pd.Series(True, index=t.index)]
    return pd.Series(np.select([r.to_numpy().astype(bool) for r in rules], TYPES, default=""), index=t.index)


def type_table(t: pd.DataFrame) -> pd.DataFrame:
    """Summarise predictions and outcomes by pass type."""
    t = t.assign(kind=pass_type(t))
    g = t.groupby("kind").agg(passes=("unexpected", "size"), unexpected_share=("unexpected", "mean"),
                              mean_p=("p_true", "mean"), shot=("shot", "mean"))
    g["shot_if_unexpected"] = t[t.unexpected].groupby("kind").shot.mean()
    g["share_of_all_unexpected"] = t[t.unexpected].groupby("kind").size() / t.unexpected.sum()
    return g.reindex(TYPES)


def lost_passes() -> pd.DataFrame:
    """Score the estimated targets of lost passes."""
    lost, comp = load(complete=False), load()
    p = pd.concat([predict_new(comp[comp.gameId != g], lost[lost.gameId == g], lost[lost.gameId != g])
                   for g in lost.gameId.unique()])
    pl = lost[lost.chosen].set_index(["passId", "cand"]).index.map(p)
    ok = pass_table(predictions()).p_true
    return pd.DataFrame({"passes": [len(ok), len(pl)], "mean p": [ok.mean(), np.mean(pl)],
                         "p >= 0.5 (readable)": [(ok >= 0.5).mean(), np.mean(np.array(pl) >= 0.5)],
                         "p < 0.15 (unexpected)": [(ok < THRESH).mean(), np.mean(np.array(pl) < THRESH)]},
                        index=["completed", "cut off / lost"])


def _shrunk(g: pd.DataFrame, league: float) -> pd.Series:
    return (g.raw * g.passes + league * PRIOR) / (g.passes + PRIOR)


def passer_table(t: pd.DataFrame) -> pd.DataFrame:
    """Estimate passer tendencies with shrinkage toward the league mean."""
    g = t.groupby("passer").agg(passes=("p_true", "size"), raw=("p_true", "mean"),
                                unexpected=("unexpected", "sum"), team=("offTeamId", "first"))
    g = g[g.passes >= MIN_PASSES].copy()
    g["predictability"] = _shrunk(g, t.p_true.mean())
    q = g.predictability.rank(pct=True)
    g["tier"] = np.where(q <= 0.25, "Hard to read", np.where(q > 0.75, "Easy to read", "Middle"))
    g["name"] = g.index.map(player_names())
    g["team"] = g.team.map(team_names())
    return g.sort_values("predictability")


def team_table(t: pd.DataFrame) -> pd.DataFrame:
    """Summarise predictability by team."""
    g = t.groupby("offTeamId").agg(passes=("p_true", "size"), raw=("p_true", "mean"),
                                   unexpected_share=("unexpected", "mean"), open_shot=("open_shot", "mean"))
    g["predictability"] = _shrunk(g, t.p_true.mean())
    g.index = g.index.map(team_names())
    return g.sort_values("predictability")


if __name__ == "__main__":
    out = predictions()
    rt, slope = reliability(out)
    print(f"calibration (conditional logit, leave-one-game-out): slope {slope:.2f}")
    print(rt.round(3).to_string())
    t = pass_table(out)
    print(f"\n{len(t)} passes; unexpected (p < {THRESH}): {t.unexpected.sum()} = {t.unexpected.mean():.1%}")
    print("\nwhat happened in the 2 s after the catch:")
    print(compare(t).round(3).to_string())
    for th in (0.10, 0.20):
        tt = t.assign(unexpected=t.p_true < th)
        print(f"  threshold {th}: open-shot rate unexpected {tt[tt.unexpected].open_shot.mean():.3f} "
              f"vs expected {tt[~tt.unexpected].open_shot.mean():.3f} (n={tt.unexpected.sum()})")
    tc = with_context(t)
    print("\nquick shot after an unexpected pass, odds ratio (95% interval, resampling games):")
    print(controlled_effect(tc).round(2).to_string())
    print("\nassists after unexpected vs expected passes (95% interval, resampling games):")
    print(assist_compare(t).round(3).to_string())
    for y in ("assist_opp", "assist", "sec_assist"):
        print(f"\n{y} after an unexpected pass, odds ratio:")
        print(controlled_effect(tc, outcome=y).round(2).to_string())
    print("\npass types:")
    print(type_table(tc).round(3).to_string())
    print("\npasses that were cut off or lost (intended receiver from the ball's direction; exploratory):")
    print(lost_passes().round(3).to_string())
    pt = passer_table(t)
    print(f"\npassers with >= {MIN_PASSES} passes: {len(pt)}")
    print(pt[["name", "team", "passes", "unexpected", "predictability", "tier"]].round(3).to_string(index=False))
    print("\nteams:")
    print(team_table(t)[["passes", "predictability", "unexpected_share", "open_shot"]].round(3).to_string())
