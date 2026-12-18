"""Smooth player movement at 25 fps. Rotate each play so the offense attacks left."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from passread.loaders import events
from passread.actions import side
from passread.court import HOOP
from passread.networks import arrays, possessions

FPS = 25
SG_WIN, SG_POLY = 11, 2          # Centred window: five frames on either side.


@dataclass
class Play:
    gid: int
    frames: np.ndarray           # (T,)
    t: np.ndarray                # (T,) seconds from the anchor frame
    ids: np.ndarray              # (10,) 0-4 attackers, 5-9 defenders
    P: np.ndarray                # (T,10,2) ft
    V: np.ndarray                # (T,10,2) ft/s
    A: np.ndarray                # (T,10,2) ft/s^2
    det: np.ndarray              # (T,10) bool
    ball: np.ndarray             # (T,2)
    hoop: np.ndarray = field(default_factory=lambda: np.array([-HOOP, 0.0]))

    @property
    def off(self):
        return self.P[:, :5]

    @property
    def dfn(self):
        return self.P[:, 5:]

    @property
    def speed(self):
        return np.linalg.norm(self.V, axis=2)

    def at(self, sec: float) -> int:
        return int(np.argmin(np.abs(self.t - sec)))


def _fill(a: np.ndarray) -> np.ndarray:
    """Interpolate missing positions along the time axis."""
    out = a.copy()
    flat = out.reshape(len(out), -1)
    idx = np.arange(len(out))
    for k in range(flat.shape[1]):
        col = flat[:, k]
        ok = ~np.isnan(col)
        if ok.sum() >= 2 and (~ok).any():
            col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    return out


def play(gid: int, f0: int, f1: int, off_team_id: int, possession_id: str, anchor: int | None = None) -> Play | None:
    a = arrays(gid)
    lo, hi = np.searchsorted(a["frame"], f0), np.searchsorted(a["frame"], f1, side="right")
    d = pd.DataFrame(dict(frame=a["frame"][lo:hi], pid=a["pid"][lo:hi], team=a["team"][lo:hi],
                          x=a["x"][lo:hi], y=a["y"][lo:hi], det=a["det"][lo:hi]))
    if d.empty:
        return None
    off_side = side(gid, off_team_id)
    pl = d[d.team != "ball"]
    # Keep the ten most frequent players.
    off_ids = pl[pl.team == off_side].pid.value_counts().index[:5]
    def_ids = pl[pl.team != off_side].pid.value_counts().index[:5]
    if len(off_ids) < 5 or len(def_ids) < 5:
        return None
    # Sort each team by ID, with attackers first.
    ids = np.r_[np.sort(off_ids), np.sort(def_ids)]
    frames = np.arange(f0, f1 + 1)
    T = len(frames)
    P = np.full((T, 10, 2), np.nan)
    det = np.zeros((T, 10), bool)
    fi = frames.searchsorted(pl.frame.values)
    for k, p in enumerate(ids):
        m = (pl.pid.values == p)
        P[fi[m], k, 0], P[fi[m], k, 1] = pl.x.values[m], pl.y.values[m]
        det[fi[m], k] = pl.det.values[m]
    b = d[d.team == "ball"]
    B = np.full((T, 2), np.nan)
    B[frames.searchsorted(b.frame.values)] = b[["x", "y"]].to_numpy()
    if np.isnan(P).mean() > 0.2:
        return None
    P, B = _fill(P), _fill(B)
    if np.isnan(P).any():
        return None
    if not bool(possessions(gid).at[possession_id, "leftHoop"]):
        P, B = -P, -B
    # Use the same filter for positions and derivatives.
    win = min(SG_WIN, T - (1 - T % 2))
    Ps = savgol_filter(P, win, SG_POLY, axis=0)
    V = savgol_filter(P, win, SG_POLY, deriv=1, axis=0) * FPS
    Acc = savgol_filter(P, win, SG_POLY, deriv=2, axis=0) * FPS ** 2
    Bs = savgol_filter(B, win, SG_POLY, axis=0) if not np.isnan(B).any() else B
    anchor = f0 if anchor is None else anchor
    return Play(gid, frames, (frames - anchor) / FPS, ids, Ps, V, Acc, det, Bs)


def chance_play(gid: int, chance_id: str, pad_before: float = 0.0, pad_after: float = 1.0, anchor=None) -> Play | None:
    c = events(gid)["chances"].set_index("id").loc[chance_id]
    f0 = int(c.frontcourtFrame) if pd.notna(c.frontcourtFrame) else int(c.startFrame)
    return play(gid, f0 - int(pad_before * FPS), int(c.endFrame) + int(pad_after * FPS), int(c.offTeamId),
                c.possessionId, anchor)
