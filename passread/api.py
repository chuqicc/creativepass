"""Train and score pass models on SkillCorner games."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pandas as pd

from passread import model as M
from passread import threat, value
from passread.dataset import LEAD, load
from passread.loaders import canon, events, game, game_ids, player_names, set_data_dir, team_names
from passread.outcomes import pass_table

MIN_GAMES = 3


class PassModel:
    """Store the fitted physics, receiver and shot models as JSON."""

    def __init__(self, params: dict):
        self.params = params

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.params, indent=1, default=float))
        return path

    @classmethod
    def load(cls, path) -> "PassModel":
        return cls(json.loads(Path(path).read_text()))

    def needs_aggregates(self) -> bool:
        return any(f in value.NEEDS_AGGREGATES for f in self.params["value"]["feats"])

    def __repr__(self):
        p = self.params
        return f"PassModel({p.get('name', 'custom')}, {p.get('games', '?')} games, {p.get('passes', '?')} passes)"


def _use(data_dir):
    if data_dir is not None:
        set_data_dir(data_dir)


def fit(data_dir=None, lead: int = LEAD, name: str = "custom") -> PassModel:
    """Fit on all games for use on new data."""
    _use(data_dir)
    d, lost = load(lead), load(lead, complete=False)
    choice = M.fit_full(d, lost)
    o = d.assign(p_logit=M.apply(choice, d).reindex(pd.MultiIndex.from_frame(d[["passId", "cand"]])).to_numpy())
    y = pass_table(o).shot
    vfit = value.fit_value(o, y, value.value_feats(d))
    return PassModel(dict(name=name, lead=lead, games=int(d.gameId.nunique()), passes=int(d.passId.nunique()),
                          choice=choice, value=vfit))


def load_pretrained(name: str = "acb-2025-26") -> PassModel:
    """Load the ACB model. It needs season shooting stats."""
    path = resources.files("passread") / "pretrained" / f"{name}.json"
    return PassModel(json.loads(path.read_text()))


def _clock(sec) -> str:
    if pd.isna(sec):
        return ""
    sec = max(float(sec), 0.0)
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def _context(t: pd.DataFrame) -> pd.DataFrame:
    """Add player names and game clocks for video review."""
    names, teams = player_names(), team_names()
    rows = []
    for g in t.gameId.unique():
        ps = events(g)["passes"].set_index("id")
        info = game(g)
        label = f'{info["date"][:10]} {info["homeTeam"]["teamName"]} vs {info["awayTeam"]["teamName"]}'
        jer = {}
        for side in ("homeTeam", "awayTeam"):
            for p in info[side]["players"]:
                jer[canon(p["playerId"])] = str(p["jersey"])
        for pid in t.index[t.gameId == g]:
            pa = ps.loc[pid]
            rows.append(dict(passId=pid, game=label, period=int(pa.period), game_clock=_clock(pa.startGameClock),
                             tracking_time_s=round(float(pa.startWallClock) / 1000, 1), start_frame=int(pa.startFrame)))
        t.loc[t.gameId == g, "passer_jersey"] = t.loc[t.gameId == g, "passer"].map(jer)
        t.loc[t.gameId == g, "receiver_jersey"] = t.loc[t.gameId == g, "receiver"].map(jer)
    out = t.join(pd.DataFrame(rows).set_index("passId"))
    out["passer_name"] = out.passer.map(names)
    out["receiver_name"] = out.receiver.map(names)
    out["team"] = out.offTeamId.map(teams)
    return out


def score(data_dir=None, model: PassModel | None = None, lead: int = LEAD, options: bool = False) -> pd.DataFrame:
    """Score each completed half-court pass.

    By default, hold out one game at a time (at least three games).
    Pass a fitted model to skip training. Set options=True to also
    return the four receiver choices per pass.

    p_true is the probability of the actual receiver. Gain compares
    that receiver's shot probability with the weighted average."""
    _use(data_dir)
    d = load(lead)
    if model is None:
        if len(game_ids()) < MIN_GAMES:
            raise ValueError(f"Leave-one-game-out needs at least {MIN_GAMES} games; pass model=passread.load_pretrained().")
        out = M.predictions(lead)
        o = value.option_values(out, lead)
    else:
        if model.needs_aggregates() and not threat.available():
            raise ValueError("This model uses the season shooting aggregates (<data>/aggregates/*shots*.csv), which this "
                             "folder lacks. Score with model=None instead (it refits on your games without them).")
        p = M.apply(model.params["choice"], d)
        out = d[["passId", "gameId", "offTeamId", "passer", "cand", "chosen"]].copy()
        out["p_logit"] = p.reindex(pd.MultiIndex.from_frame(d[["passId", "cand"]])).to_numpy()
        o = out.merge(d[["passId", "cand"] + model.params["value"]["feats"]], on=["passId", "cand"])
        o["V"] = value.apply_value(model.params["value"], o)
    t = _context(value.pass_scores(out, o, lead))
    cols = ["game", "period", "game_clock", "tracking_time_s", "start_frame", "team", "passer_name", "passer_jersey",
            "receiver_name", "receiver_jersey", "p_true", "V", "V_expected", "gain", "unexpected", "creative",
            "shot", "open_shot", "assist", "sec_assist", "chance_pts", "gameId", "chanceId", "offTeamId", "passer",
            "receiver"]
    t = t[[c for c in cols if c in t.columns]]
    return (t, o) if options else t
