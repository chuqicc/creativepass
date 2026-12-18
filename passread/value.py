"""Estimate the chance of a team shot within two seconds of the catch."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from passread.dataset import load
from passread.model import predictions
from passread.outcomes import THRESH, pass_table

VALUE_FEATS = ["d_pass", "d_hoop", "three", "near_def", "lane_def", "own_def", "v_to_hoop", "v_to_ball", "speed",
               "open_value", "open_gain", "screener", "pass_back"]
NEEDS_AGGREGATES = ["open_value", "open_gain"]


def value_feats(d: pd.DataFrame) -> list:
    """Skip shooting features when season stats are missing."""
    return [f for f in VALUE_FEATS if not (f in NEEDS_AGGREGATES and d[f].isna().all())]


def option_values(out: pd.DataFrame | None = None, lead: int = 5) -> pd.DataFrame:
    """Train on actual receivers in other games, then score all four options."""
    out = predictions(lead) if out is None else out
    t = pass_table(out)
    d = load(lead)
    feats = value_feats(d)
    o = out[["passId", "gameId", "cand", "chosen", "p_logit"]].merge(d[["passId", "cand"] + feats],
                                                                       on=["passId", "cand"])
    o = o.join(t.shot.rename("y"), on="passId")
    o["V"] = np.nan
    for g in o.gameId.unique():
        # We only know what happened after the passes that players actually made.
        tr = o[(o.gameId != g) & o.chosen]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(tr[feats], tr.y.astype(int))
        te = o.gameId == g
        o.loc[te, "V"] = m.predict_proba(o.loc[te, feats])[:, 1]
    return o.drop(columns="y")


def fit_value(o: pd.DataFrame, y: pd.Series, feats: list) -> dict:
    """Fit the shot model on all actual receivers."""
    tr = o[o.chosen]
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(tr[feats], y.loc[tr.passId].astype(int))
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    return dict(feats=list(feats), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(),
                intercept=float(lr.intercept_[0]))


def apply_value(fitted: dict, o: pd.DataFrame) -> np.ndarray:
    z = (o[fitted["feats"]].astype(float).to_numpy() - np.array(fitted["mean"])) / np.array(fitted["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(fitted["coef"]) + fitted["intercept"])))


def gains(o: pd.DataFrame) -> pd.DataFrame:
    """Subtract the weighted average shot chance from the chosen option."""
    # Weight each shot chance by how likely that teammate is to get the ball.
    expected = (o.p_logit * o.V).groupby(o.passId).sum()
    real = o[o.chosen].set_index("passId").V
    return pd.DataFrame({"V": real, "V_expected": expected.reindex(real.index), "gain": real - expected.reindex(real.index)})


def pass_scores(out: pd.DataFrame | None = None, o: pd.DataFrame | None = None, lead: int = 5) -> pd.DataFrame:
    """Combine predictions, outcomes and flags for each pass."""
    out = predictions(lead) if out is None else out
    o = option_values(out, lead) if o is None else o
    t = pass_table(out).join(gains(o))
    t["surprise"] = 1 - t.p_true
    t["unexpected"] = t.p_true < THRESH
    # A surprise counts only if it also improves the team's chance of a quick shot.
    t["creative"] = t.unexpected & (t.gain > 0)
    return t
