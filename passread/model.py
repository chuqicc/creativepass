"""Estimate receiver probabilities with a conditional logit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import pickle

from passread import physics
from passread.dataset import LEAD, load
from passread.loaders import cache_dir

GEOMETRY = ["d_pass", "facing", "d_hoop", "three", "v_to_hoop", "v_to_ball", "speed"]
DEF_DISTANCES = ["near_def", "lane_def", "own_def"]
PHYSICS = ["p_int", "arrival"]
CONTEXT = ["open_value", "screener", "pass_back", "familiar"]
FEATS = GEOMETRY + PHYSICS


def softmax_by_pass(score: np.ndarray, n: int = 4) -> np.ndarray:
    # Group the four teammates so their probabilities add up to 1 for each pass.
    s = score.reshape(-1, n)
    s = np.exp(s - s.max(1, keepdims=True))
    return (s / s.sum(1, keepdims=True)).ravel()


def fit_logit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit one choice per group of four teammates."""
    Xg, yg = X.reshape(-1, 4, X.shape[1]), y.reshape(-1, 4).argmax(1)

    def nll(b):
        u = Xg @ b
        u = u - u.max(1, keepdims=True)
        return -(u[np.arange(len(yg)), yg] - np.log(np.exp(u).sum(1))).sum() + 0.5 * (b @ b)   # very weak L2
    return minimize(nll, np.zeros(X.shape[1]), method="BFGS").x


def predict_all(d: pd.DataFrame, lost: pd.DataFrame, feats: list = FEATS) -> pd.DataFrame:
    """Fit on the other games and score the held-out game."""
    d = d.sort_values(["passId", "cand"]).reset_index(drop=True)
    out = d[["passId", "gameId", "offTeamId", "passer", "cand", "chosen"]].copy()
    out["p_logit"] = np.nan
    out["p_nearest"] = np.nan
    for g in sorted(d.gameId.unique()):
        tr, te = d.gameId != g, d.gameId == g
        par = physics.fit(d[tr], lost[lost.gameId != g])
        dd = physics.add(d, par)
        mu, sd = dd.loc[tr, feats].astype(float).mean(), dd.loc[tr, feats].astype(float).std() + 1e-9
        Z = ((dd[feats].astype(float) - mu) / sd).to_numpy()
        y = dd.chosen.to_numpy().astype(int)
        b = fit_logit(Z[tr], y[tr])
        out.loc[te, "p_logit"] = softmax_by_pass(Z[te] @ b)
        # Negate distance so the closest teammate gets the highest score.
        near = -dd.loc[te, "d_pass"].to_numpy().reshape(-1, 4)
        out.loc[te, "p_nearest"] = (near == near.max(1, keepdims=True)).astype(float).ravel()
    out["p_nearest"] = out.p_nearest / out.groupby("passId").p_nearest.transform("sum")
    return out


def predictions(lead: int = LEAD, rebuild: bool = False) -> pd.DataFrame:
    """Cache predictions by lead time."""
    path = cache_dir() / f"pred_k{lead}.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    out = predict_all(load(lead), load(lead, complete=False))
    path.write_bytes(pickle.dumps(out))
    return out


def fit_full(train: pd.DataFrame, lost: pd.DataFrame, feats: list = FEATS) -> dict:
    """Fit the lane and receiver models on all games."""
    par = dict(physics.fit(train, lost), const=physics.constants())
    tr = physics.add(train.sort_values(["passId", "cand"]).reset_index(drop=True), par)
    X = tr[feats].astype(float)
    mu, sd = X.mean(), X.std() + 1e-9
    b = fit_logit(((X - mu) / sd).to_numpy(), tr.chosen.to_numpy().astype(int))
    return dict(physics=par, feats=list(feats), mu=mu.tolist(), sd=sd.tolist(), coef=b.tolist())


def apply(fitted: dict, new: pd.DataFrame) -> pd.Series:
    """Score four candidates per pass with a fitted model."""
    new = physics.add(new.sort_values(["passId", "cand"]).reset_index(drop=True), fitted["physics"])
    Z = ((new[fitted["feats"]].astype(float) - np.array(fitted["mu"])) / np.array(fitted["sd"])).to_numpy()
    return pd.Series(softmax_by_pass(Z @ np.array(fitted["coef"])), index=pd.MultiIndex.from_frame(new[["passId", "cand"]]))


def predict_new(train: pd.DataFrame, new: pd.DataFrame, lost: pd.DataFrame) -> pd.Series:
    """Fit on completed and lost passes, then score new options."""
    return apply(fit_full(train, lost), new)


def scores(out: pd.DataFrame, col: str) -> dict:
    P = out[col].to_numpy().reshape(-1, 4)
    P = P + np.random.default_rng(0).uniform(0, 1e-9, P.shape)   # break ties at random so a tie does not count as a hit
    y = out.chosen.to_numpy().reshape(-1, 4).argmax(1)
    rank = (P > P[np.arange(len(y)), y][:, None]).sum(1)
    p_true = np.clip(P[np.arange(len(y)), y], 1e-4, 1)
    return dict(top1=(rank == 0).mean(), top2=(rank <= 1).mean(), logloss=-np.log(p_true).mean())


if __name__ == "__main__":
    out = predictions(rebuild=True)
    print(f"{out.passId.nunique()} passes, leave-one-game-out")
    print(pd.DataFrame({m: scores(out, c) for m, c in (("nearest teammate", "p_nearest"), ("conditional logit", "p_logit"))}).T.round(3).to_string())
