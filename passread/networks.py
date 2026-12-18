"""Look up tracking data and defensive matchups."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from passread.loaders import canon, events, tracking

MAX_GAP = 50              # frames (2 s) a matchup can be carried across a gap


@lru_cache(maxsize=None)
def arrays(gid: int) -> dict[str, np.ndarray]:
    t = tracking(gid)
    return dict(frame=t.frame.values, pid=t.playerId.values, team=t.team.astype(str).values,
                x=t.x.values.astype(float), y=t.y.values.astype(float), det=t.det.values.astype(bool))


@lru_cache(maxsize=None)
def possessions(gid: int) -> pd.DataFrame:
    return events(gid)["possessions"].set_index("id")


@lru_cache(maxsize=None)
def matchup_index(gid: int) -> dict[int, np.ndarray]:
    """Defender id -> array of (start, end, offender) rows."""
    m = events(gid)["matchups"]
    m = m.assign(d=m.defPlayerId.map(canon), o=m.offPlayerId.map(canon))
    return {d: g[["startFrame", "endFrame", "o"]].to_numpy(np.int64) for d, g in m.groupby("d")}


def assigned_index(gid: int, off_ids, def_ids, frames) -> np.ndarray:
    """Return the attacker each defender guards, or -1 if no matchup is close enough."""
    idx = matchup_index(gid)
    frames = np.asarray(frames)
    out = np.full((len(frames), len(def_ids)), -1)
    pos = {int(p): i for i, p in enumerate(off_ids)}
    for j, d in enumerate(def_ids):
        rows = idx.get(int(d))
        if rows is None:
            continue
        f = frames[:, None]
        # Distance to the interval in frames.
        gap = np.maximum(np.maximum(rows[None, :, 0] - f, f - rows[None, :, 1]), 0)
        k = gap.argmin(1)
        # Ignore matchups farther than MAX_GAP frames away.
        ok = gap[np.arange(len(f)), k] <= MAX_GAP
        out[ok, j] = [pos.get(int(o), -1) for o in rows[k[ok], 2]]
    return out
