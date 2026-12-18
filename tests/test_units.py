"""Tests that run without game data."""
import numpy as np
import pandas as pd

from passread import physics
from passread.api import PassModel, _clock
from passread.find import find
from passread.model import fit_logit, softmax_by_pass


def test_softmax_sums_to_one_per_pass():
    p = softmax_by_pass(np.array([0.0, 1.0, 2.0, 3.0, 5.0, 5.0, 5.0, 5.0]))
    assert np.allclose(p.reshape(-1, 4).sum(1), 1)
    assert np.allclose(p[4:], 0.25)


def test_fit_logit_recovers_direction():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n * 4, 2))
    util = X @ np.array([2.0, -1.0])
    choice = (util.reshape(n, 4) + rng.gumbel(size=(n, 4))).argmax(1)
    y = np.zeros(n * 4, bool)
    y[np.arange(n) * 4 + choice] = True
    b = fit_logit(X, y)
    assert b[0] > 1 and b[1] < -0.5


def test_find_filters_and_sorts():
    t = pd.DataFrame({"p_true": [0.05, 0.10, 0.50, 0.12], "gain": [0.2, -0.1, 0.3, 0.4]},
                     index=["a", "b", "c", "d"])
    c = find(t)
    assert list(c.index) == ["d", "a"]
    assert list(find(t, p_max=0.6).index) == ["d", "c", "a"]


def test_model_json_round_trip(tmp_path):
    m = PassModel(dict(name="x", value=dict(feats=["d_pass"]), choice=dict(coef=[1.0, 2.0])))
    m2 = PassModel.load(m.save(tmp_path / "m.json"))
    assert m2.params == m.params and not m2.needs_aggregates()


def test_clock():
    assert _clock(409.6) == "6:49" and _clock(5) == "0:05" and _clock(float("nan")) == ""


def test_margins_close_defender_gets_there_first():
    """A nearby defender can reach the lane before the ball."""
    pts = np.stack([np.linspace([0, 0], [30, 0], 10)])
    far, near = np.array([[0.0, 60.0]] * 5), np.array([[15.0, 0.5]] + [[0.0, 60.0]] * 4)
    c = dict(pass_a=0.2, v_pass=40.0, v_max=25.0)
    rows = [dict(geo_pts=pts[0], geo_dp=dp, geo_dv=np.zeros((5, 2)), d_pass=30.0, lead_s=0.2) for dp in (far, near)]
    m = physics.margins(pd.DataFrame(rows), tau=0.2, c=c)
    assert m.shape == (2, 10)
    assert m[0].max() < 0 < m[1].max()
