"""Compare receiver models and feature sets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

import pickle

from passread import physics
from passread.model import fit_logit, scores, softmax_by_pass
from passread.dataset import LEAD, load
from passread.loaders import cache_dir

GEOMETRY = ["d_pass", "facing", "d_hoop", "three", "v_to_hoop", "v_to_ball", "speed"]
DEF_DISTANCES = ["near_def", "lane_def", "own_def"]
PHYSICS = ["p_int", "arrival"]
CONTEXT = ["open_value", "screener", "pass_back", "familiar"]
FEATS = GEOMETRY + PHYSICS


def add_familiarity(d: pd.DataFrame, test_game: int, hist: pd.DataFrame | None = None) -> pd.Series:
    """Estimate how often the passer picks this teammate."""
    d = d.reset_index(drop=True)
    ch = (d if hist is None else hist)[(d if hist is None else hist).chosen]
    other = ch[ch.gameId != test_game]
    pair_o = other.groupby(["passer", "cand"]).size()
    tot_o = other.groupby("passer").size()
    n_pair = np.array([pair_o.get(k, 0) for k in zip(d.passer, d.cand)], float)
    n_tot = d.passer.map(tot_o).fillna(0).to_numpy(float).copy()
    # earlier passes in the same game: count by frame, not including this one
    same = ch.sort_values("frame")
    for (g, ps_), grp in same.groupby(["gameId", "passer"]):
        frames = grp.frame.to_numpy()
        m = ((d.gameId == g) & (d.passer == ps_)).to_numpy()
        idx = np.where(m)[0]
        f = d.frame.to_numpy()[idx]
        n_tot[idx] += np.searchsorted(frames, f, side="left")
        for c, gc in grp.groupby("cand"):
            mc = idx[d.cand.to_numpy()[idx] == c]
            n_pair[mc] += np.searchsorted(np.sort(gc.frame.to_numpy()), d.frame.to_numpy()[mc], side="left")
    return pd.Series((n_pair + 1) / (n_tot + 4), index=d.index)


def predict_all(d: pd.DataFrame, lost: pd.DataFrame, feats: list[str] = FEATS, gbm: bool = True) -> pd.DataFrame:
    """Score each game using models trained on the others."""
    d = d.sort_values(["passId", "cand"]).reset_index(drop=True)
    out = d[["passId", "gameId", "offTeamId", "passer", "cand", "chosen"]].copy()
    for c in ("p_logit", "p_gbm", "p_nearest", "p_frequent"):
        out[c] = np.nan
    for g in sorted(d.gameId.unique()):
        tr, te = d.gameId != g, d.gameId == g
        par = physics.fit(d[tr], lost[lost.gameId != g])
        dd = physics.add(d.assign(familiar=add_familiarity(d, g)), par)
        mu, sd = dd.loc[tr, feats].astype(float).mean(), dd.loc[tr, feats].astype(float).std() + 1e-9
        Z = ((dd[feats].astype(float) - mu) / sd).to_numpy()
        y = dd.chosen.to_numpy().astype(int)
        b = fit_logit(Z[tr], y[tr])
        out.loc[te, "p_logit"] = softmax_by_pass(Z[te] @ b)
        if gbm:
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05, random_state=0)
            m.fit(dd.loc[tr, feats].astype(float), y[tr])
            raw = m.predict_proba(dd.loc[te, feats].astype(float))[:, 1].reshape(-1, 4)
            out.loc[te, "p_gbm"] = (raw / raw.sum(1, keepdims=True)).ravel()
        near = -dd.loc[te, "d_pass"].to_numpy().reshape(-1, 4)
        out.loc[te, "p_nearest"] = (near == near.max(1, keepdims=True)).astype(float).ravel()
        fam = dd.loc[te, "familiar"].to_numpy().reshape(-1, 4)
        out.loc[te, "p_frequent"] = (fam == fam.max(1, keepdims=True)).astype(float).ravel()
    for c in ("p_nearest", "p_frequent"):
        out[c] = out[c] / out.groupby("passId")[c].transform("sum")
    return out


def predictions(lead: int = LEAD, rebuild: bool = False) -> pd.DataFrame:
    """Cache model predictions by lead time."""
    path = cache_dir() / f"pred_full_k{lead}.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    out = predict_all(load(lead), load(lead, complete=False))
    path.write_bytes(pickle.dumps(out))
    return out


def ablation(lead: int = LEAD) -> pd.DataFrame:
    """Compare feature sets one group at a time."""
    d, lost = load(lead), load(lead, complete=False)
    sets = {"distance only": ["d_pass"], "offence only (no defenders)": GEOMETRY,
            "+ hand-made defender distances": GEOMETRY + DEF_DISTANCES, "+ physics instead (final)": FEATS,
            "+ physics + context and player": FEATS + CONTEXT}
    return pd.DataFrame({k: scores(predict_all(d, lost, v, gbm=False), "p_logit") for k, v in sets.items()}).T


def logit_coefs(d: pd.DataFrame, lost: pd.DataFrame) -> pd.Series:
    """Fit standardised coefficients on all games."""
    d = physics.add(d.sort_values(["passId", "cand"]).reset_index(drop=True), physics.fit(d, lost))
    d = d.assign(familiar=add_familiarity(d, test_game=-1))
    Z = ((d[FEATS].astype(float) - d[FEATS].astype(float).mean()) / (d[FEATS].astype(float).std() + 1e-9)).to_numpy()
    return pd.Series(fit_logit(Z, d.chosen.to_numpy().astype(int)), index=FEATS)


if __name__ == "__main__":
    d = load()
    out = predictions()
    t = pd.DataFrame({m: scores(out, c) for m, c in (("random", None), ("nearest teammate", "p_nearest"),
                      ("most frequent teammate", "p_frequent"), ("conditional logit", "p_logit"),
                      ("gradient boosting", "p_gbm")) if c} ).T
    t.loc["random"] = dict(top1=0.25, top2=0.5, logloss=np.log(4))
    print(f"{out.passId.nunique()} passes, leave-one-game-out\n")
    print(t.loc[["random", "nearest teammate", "most frequent teammate", "conditional logit", "gradient boosting"]]
          .round(3).to_string())
    print("\nconditional logit coefficients (standardised, all games):")
    print(logit_coefs(d, load(complete=False)).sort_values().round(2).to_string())
    print("\nfeature groups, conditional logit, leave-one-game-out:")
    print(ablation().round(3).to_string())
