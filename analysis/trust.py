"""Check pass outcomes and the reliability of player estimates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from passread import value
from analysis.controls import CONTROLS, with_context

MIN_ICC = 10               # passers with >= 10 passes enter the reliability estimate
TARGET_REL = 0.7           # "reliable" = split-half style reliability of 0.7



def pass_scores() -> pd.DataFrame:
    """Combine pass scores with game context."""
    return with_context(value.pass_scores())


def _boot_games(t: pd.DataFrame, fn, n: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(0)
    games = t.gameId.unique()
    return np.array([fn(pd.concat([t[t.gameId == g] for g in rng.choice(games, len(games))])) for _ in range(n)])


def value_check(t: pd.DataFrame) -> pd.DataFrame:
    """Compare shot rates across predicted gains."""
    cols = ["shot", "open_shot", "chance_pts"]
    q = pd.qcut(t.gain, 5, labels=["lowest", "2", "3", "4", "highest"])
    tab = t.groupby(q, observed=True)[cols].mean().T

    def top_gap(x):
        hi = x.gain >= t.gain.quantile(0.8)
        return (x.loc[hi, cols].mean() - x.loc[~hi, cols].mean()).to_numpy()
    lo, hi = np.percentile(_boot_games(t, top_gap), [2.5, 97.5], axis=0)
    tab["top − rest 95%"] = [f"{a:+.3f} to {b:+.3f}" for a, b in zip(lo, hi)]
    return tab


def creative_check(t: pd.DataFrame) -> pd.DataFrame:
    """Compare creative passes with the other two groups."""
    kind = np.where(t.creative, "creative (unexpected, better)",
                    np.where(t.unexpected, "unexpected, not better", "expected"))
    g = t.groupby(kind)[["shot", "open_shot", "chance_pts"]].mean()
    g.insert(0, "passes", t.groupby(kind).size())
    return g.loc[["creative (unexpected, better)", "unexpected, not better", "expected"]]


def controlled_creative(t: pd.DataFrame, n_boot: int = 500) -> pd.Series:
    """Estimate adjusted odds of a quick shot. Resample whole games."""
    t = t.dropna(subset=["shotClock"])

    def coef(x):
        X = x[["creative"] + CONTROLS].astype(float)
        sd = X.std().replace(0, 1)
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X / sd, x.shot.astype(int))
        return m.coef_[0][0] / sd["creative"]
    b = _boot_games(t, coef, n_boot)
    return pd.Series(dict(odds_ratio=np.exp(coef(t)), lo=np.exp(np.percentile(b, 2.5)),
                          hi=np.exp(np.percentile(b, 97.5))))


def _groups(t: pd.DataFrame, col: str, min_n: int) -> np.ndarray:
    """Group pass counts, means and variation by passer."""
    g = t.groupby("passer")[col]
    a = pd.DataFrame({"n": g.size(), "m": g.mean(), "ss": g.var(ddof=0) * g.size()})
    return a[a.n >= min_n].to_numpy(float)


def _icc(a: np.ndarray) -> float:
    n, m, ss = a[:, 0], a[:, 1], a[:, 2]
    k, N = len(n), n.sum()
    grand = (n * m).sum() / N
    msb = (n * (m - grand) ** 2).sum() / (k - 1)
    msw = ss.sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    between = max((msb - msw) / n0, 0.0)
    return between / (between + msw)


def icc(t: pd.DataFrame, col: str, min_n: int = MIN_ICC) -> float:
    """Estimate the share of variance between passers using a one-way ICC."""
    return _icc(_groups(t, col, min_n))


def passes_needed(rho: float, target: float = TARGET_REL) -> float:
    """Use Spearman-Brown to estimate the sample size for a target reliability."""
    return np.inf if rho <= 0 else target * (1 - rho) / ((1 - target) * rho)


METRICS = {"surprise": "How far he passes from the read (mean surprise)",
           "unexpected": "Unpredictable pass rate",
           "creative": "Creative pass rate",
           "gain": "Value over the expected pass"}


def _numbers(t: pd.DataFrame) -> pd.DataFrame:
    x = t.assign(creative=t.creative.astype(float), unexpected=t.unexpected.astype(float))[["passer", "gameId", "offTeamId"] + list(METRICS)]
    # Centre each metric within a team and game.
    within = x.copy()
    for c in METRICS:
        within[c] = x[c] - x.groupby(["gameId", "offTeamId"])[c].transform("mean")
    return x, within


def stability(t: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Compare player reliability before and after team adjustments."""
    x, within = _numbers(t)
    # Use the 90th percentile for lead ball handlers.
    lead = t.groupby(["passer", "gameId"]).size().groupby("passer").mean().quantile(0.9)
    rng = np.random.default_rng(0)
    rows = []
    for c, label in METRICS.items():
        for version, d in (("raw", x), ("same team, same game", within)):
            a = _groups(d, c, MIN_ICC)
            rho = _icc(a)
            b = np.array([_icc(a[rng.integers(0, len(a), len(a))]) for _ in range(n_boot)])
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append(dict(number=label, version=version, passers=len(a), per_pass=rho, lo=lo, hi=hi,
                             passes=passes_needed(rho), lead_games=passes_needed(rho) / lead))
    out = pd.DataFrame(rows)
    out.attrs["lead_passes_per_game"] = lead
    return out


def curve(t: pd.DataFrame, games: np.ndarray = np.arange(0, 41), n_boot: int = 2000) -> pd.DataFrame:
    """Estimate reliability over a season. Resample passers for 95% intervals."""
    _, within = _numbers(t)
    lead = t.groupby(["passer", "gameId"]).size().groupby("passer").mean().quantile(0.9)
    n = games * lead
    rng = np.random.default_rng(0)
    rows = []
    for c, label in METRICS.items():
        a = _groups(within, c, MIN_ICC)
        rhos = np.array([_icc(a)] + [_icc(a[rng.integers(0, len(a), len(a))]) for _ in range(n_boot)])
        rel = n[None, :] * rhos[:, None] / (1 + (n[None, :] - 1) * rhos[:, None])
        lo, hi = np.percentile(rel[1:], [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame(dict(number=label, games=games, reliability=rel[0], lo=lo, hi=hi)))
    return pd.concat(rows, ignore_index=True)


def matchups(t: pd.DataFrame) -> pd.DataFrame:
    """Summarise creative passes and other shot chances by team and game."""
    from passread.loaders import team_names
    teams = t.groupby("gameId").offTeamId.unique()
    opp = {(g, o): next(x for x in teams[g] if x != o) for g in teams.index for o in teams[g]}
    other = t[~t.creative]
    g = t.groupby(["gameId", "offTeamId"]).agg(passes=("creative", "size"), creative=("creative", "mean"),
                                                unexpected=("unexpected", "mean"))
    g["open_after_other_passes"] = other.groupby(["gameId", "offTeamId"]).open_shot.mean()
    g["pts_per_chance"] = t.drop_duplicates("chanceId").groupby(["gameId", "offTeamId"]).chance_pts.mean()
    names = team_names()
    g["offence"] = [names.get(o, o) for _, o in g.index]
    g["defence"] = [names.get(opp[i], opp[i]) for i in g.index]
    return g.reset_index(drop=True).sort_values("creative", ascending=False)


def matchup_links(m: pd.DataFrame) -> pd.Series:
    """Relate creative pass rates to open shots and points across team games."""
    from scipy.stats import pearsonr
    r1, p1 = pearsonr(m.creative, m.open_after_other_passes)
    r2, p2 = pearsonr(m.creative, m.pts_per_chance)
    return pd.Series(dict(r_open_other=r1, p_open_other=p1, r_points=r2, p_points=p2, team_games=len(m)))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    t = pass_scores()
    print(f"{len(t)} passes; creative (unexpected and dangerous): {t.creative.sum()} "
          f"of {t.unexpected.sum()} unexpected")
    print("\nvalue gap (V = chance of a shot within 2 s of the catch), outcomes by fifth:")
    print(value_check(t).round(3).to_string())
    print("\nwhat happened next:")
    print(creative_check(t).round(3).to_string())
    c = controlled_creative(t)
    print(f"\nshot within 2 s after a creative pass, controls {CONTROLS}: odds {c.odds_ratio:.2f}x "
          f"(95% {c.lo:.2f}-{c.hi:.2f}, resampling games)")
    s = stability(t)
    print(f"\nhow much of each number belongs to the passer (per-pass ICC, 95% from resampling passers); "
          f"passes and lead-handler games ({s.attrs['lead_passes_per_game']:.0f} passes a game) for reliability "
          f"{TARGET_REL}:")
    print(s.round(4).to_string(index=False))
    m = matchups(t)
    print("\nteam on the night:")
    print(m.round(3).to_string(index=False))
    print(matchup_links(m).round(3).to_string())
