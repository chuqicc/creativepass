"""Load SkillCorner games from PASSREAD_DATA or ./data.
Each matches/<id> folder holds events, rosters and tracking.
Player aliases and season shooting stats are optional."""
from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

_DIRS: dict = {}


def data_dir() -> Path:
    if "data" not in _DIRS:
        _DIRS["data"] = Path(os.environ.get("PASSREAD_DATA", "data")).resolve()
    return _DIRS["data"]


def cache_dir() -> Path:
    d = _DIRS.get("cache") or data_dir() / ".passread_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_data_dir(path, cache_dir=None) -> Path:
    """Switch data folders and clear in-memory caches."""
    _DIRS["data"] = Path(path).resolve()
    _DIRS.pop("cache", None)
    if cache_dir is not None:
        _DIRS["cache"] = Path(cache_dir).resolve()
    for name, mod in list(sys.modules.items()):
        if name.startswith("passread") or name.startswith("analysis"):
            for obj in list(vars(mod).values()):
                if hasattr(obj, "cache_clear"):
                    obj.cache_clear()
    return _DIRS["data"]


def game_ids() -> list:
    m = data_dir() / "matches"
    if not m.is_dir():
        raise FileNotFoundError(f"No games in {m}. Call passread.set_data_dir(<folder>) or run `passread download`.")
    return sorted(int(p.name) for p in m.iterdir() if p.is_dir() and p.name.isdigit())


@lru_cache(maxsize=None)
# Some players have multiple IDs across games.
def aliases() -> dict:
    path = data_dir() / "player_id_aliases.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df.player_id, df.canonical_player_id))


def canon(pid):
    if pid is None or (isinstance(pid, float) and np.isnan(pid)):
        return pid
    return aliases().get(int(pid), int(pid))


@lru_cache(maxsize=None)
def events(gid: int) -> dict[str, pd.DataFrame]:
    raw = json.loads((data_dir() / "matches" / str(gid) / f"{gid}_dynamic_events.json").read_text())
    return {k: pd.DataFrame(v) for k, v in raw.items()}


@lru_cache(maxsize=None)
def game(gid: int) -> dict:
    return json.loads((data_dir() / "matches" / str(gid) / f"{gid}_game_data.json").read_text())


@lru_cache(maxsize=None)
def players() -> pd.DataFrame:
    """One row per (game, player): name, jersey, team."""
    rows = []
    for gid in game_ids():
        g = game(gid)
        for side in ("homeTeam", "awayTeam"):
            t = g[side]
            for p in t["players"]:
                rows.append(dict(gameId=gid, playerId=canon(p["playerId"]),
                                 name=f'{p["firstName"]} {p["lastName"]}'.strip(),
                                 jersey=p["jersey"], teamId=t["teamId"], teamName=t["teamName"]))
    return pd.DataFrame(rows)


@lru_cache(maxsize=None)
def player_names() -> dict[int, str]:
    return players().drop_duplicates("playerId").set_index("playerId").name.to_dict()


@lru_cache(maxsize=None)
def team_names() -> dict[int, str]:
    return players().drop_duplicates("teamId").set_index("teamId").teamName.to_dict()


def game_label(gid: int) -> str:
    g = game(gid)
    return f'{g["date"][:10]} {g["homeTeam"]["teamName"]} vs {g["awayTeam"]["teamName"]}'


def tracking(gid: int) -> pd.DataFrame:
    """Return one row per player per frame. The ball has ID -1."""
    cache = cache_dir() / f"{gid}_tracking.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    fr, pid, team, x, y, z, det = [], [], [], [], [], [], []
    with gzip.open(data_dir() / "matches" / str(gid) / f"{gid}_tracking_data.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if not r["homePlayers"] and not r["ball"]:
                continue
            i = r["frameIdx"]
            for side in ("home", "away"):
                for p in r[f"{side}Players"]:
                    fr.append(i); pid.append(canon(p["playerId"])); team.append(side)
                    x.append(p["xyz"][0]); y.append(p["xyz"][1]); z.append(0.0); det.append(p["isDetected"])
            b = r["ball"]
            if b:
                fr.append(i); pid.append(-1); team.append("ball")
                x.append(b["xyz"][0]); y.append(b["xyz"][1]); z.append(b["xyz"][2]); det.append(int(b["isDetected"]))
    df = pd.DataFrame(dict(frame=np.array(fr, np.int32), playerId=np.array(pid, np.int64),
                           team=pd.Categorical(team), x=np.array(x, np.float32),
                           y=np.array(y, np.float32), z=np.array(z, np.float32),
                           det=np.array(det, np.int8)))
    cache.write_bytes(pickle.dumps(df))
    return df


def window(trk: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    lo, hi = trk.frame.searchsorted(start), trk.frame.searchsorted(end, side="right")
    return trk.iloc[lo:hi]


def left_hoop(gid: int, possession_id: str) -> bool:
    p = events(gid)["possessions"].set_index("id")
    return bool(p.at[possession_id, "leftHoop"])


def orient(df: pd.DataFrame, lefthoop: bool) -> pd.DataFrame:
    """Rotate the play so the offense attacks left."""
    if lefthoop:
        return df
    out = df.copy()
    out["x"] = -out["x"]
    out["y"] = -out["y"]
    return out


if __name__ == "__main__":
    # Check shot locations against the rotated tracking data.
    for gid in game_ids():
        ev = events(gid)
        trk = tracking(gid)
        errs = []
        for s in ev["shots"].sample(min(40, len(ev["shots"])), random_state=0).itertuples():
            w = window(trk, s.startFrame, s.startFrame)
            w = orient(w[w.playerId == canon(s.shooterId)], left_hoop(gid, s.possessionId))
            if len(w) and s.location is not None:
                errs.append(np.hypot(w.x.iloc[0] - s.location[0], w.y.iloc[0] - s.location[1]))
        print(f"{gid} {game_label(gid):55s} frames={trk.frame.nunique():6d} "
              f"shot-loc median err={np.median(errs):.1f}ft (n={len(errs)})")
