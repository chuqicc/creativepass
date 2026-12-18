"""Build four rows per pass, one per possible receiver."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from passread import threat
from passread.court import CORNER_Y, R3
from passread.kin import FPS, play
from passread.loaders import cache_dir, canon, events, game_ids
from passread.networks import assigned_index

LEAD = 5                 # 5 frames before release (0.2 s)
DET_MIN = 0.7            # share of the 10 players that must be on camera
LANE_T = (0.1, 0.9)      # part of the pass line where a defender counts as "in the lane"
RECENT = 2 * FPS         # "recent" screen or pass: within 2 s
PATH_S = np.linspace(0.1, 1.0, 10)   # 10 points along the pass line kept for the physics model


def _recent_screeners(ev: dict, chance_id: str, f: int) -> set[int]:
    """Find screens in the two seconds before frame f."""
    out = set()
    for key, col in (("picks", "screenerId"), ("off_ball_screens", "screenerId"), ("handoffs", "setterId")):
        d = ev[key]
        if d.empty:
            continue
        d = d[(d.chanceId == chance_id) & (d.frame <= f) & (d.frame >= f - RECENT)]
        out |= {canon(x) for x in d[col].dropna()}
    return out


def _features(p, k: int, si: int, opts: list[int]) -> dict[str, np.ndarray]:
    """Measure each option at frame k. The passer is player si."""
    off, dfn, V = p.off[k], p.dfn[k], p.V[k]
    ps, pv = off[si], V[si]
    o = off[opts]
    vec = o - ps
    d_pass = np.linalg.norm(vec, axis=1)
    u = vec / np.maximum(d_pass[:, None], 1e-6)
    # Downweight direction when the passer barely moves.
    sp = np.linalg.norm(pv)
    facing = (u @ (pv / max(sp, 1e-6))) * min(sp / 5.0, 1.0)
    h = np.linalg.norm(o - p.hoop, axis=1)
    three = (h >= R3) | (np.abs(o[:, 1]) >= CORNER_Y)
    near_def = np.linalg.norm(o[:, None, :] - dfn[None, :, :], axis=2).min(1)
    # Project defenders onto the lane. The passer is at 0 and the receiver at 1.
    s = ((dfn[None, :, :] - ps) * vec[:, None, :]).sum(2) / np.maximum(d_pass[:, None] ** 2, 1e-6)
    perp = np.linalg.norm(dfn[None, :, :] - (ps + s[..., None] * vec[:, None, :]), axis=2)
    lane_def = np.where((s > LANE_T[0]) & (s < LANE_T[1]), perp, 15.0).min(1).clip(max=15.0)
    vo = V[opts]
    to_hoop = (p.hoop - o) / np.maximum(h[:, None], 1e-6)
    return dict(d_pass=d_pass, facing=facing, d_hoop=h, three=three.astype(float), near_def=near_def,
                lane_def=lane_def, v_to_hoop=(vo * to_hoop).sum(1), v_to_ball=(vo * -u).sum(1),
                speed=np.linalg.norm(vo, axis=1))


def _intended(p, si: int, k: int, k_end: int, opts: list[int]) -> int | None:
    """Estimate the intended receiver from the ball’s direction."""
    d = p.ball[k_end] - p.off[k, si]
    if np.linalg.norm(d) < 3:
        return None
    v = p.off[k, opts] - p.off[k, si]
    cos = (v @ d) / (np.linalg.norm(v, axis=1) * np.linalg.norm(d) + 1e-9)
    return opts[int(cos.argmax())] if cos.max() > 0.7 else None


def option_rows(p, k: int, si: int, ev: dict, done: pd.DataFrame, chance_id: str, at_frame: int,
                meta: dict, chosen: int | None = None, lead_s: float = LEAD / FPS) -> list[dict]:
    """Build the four options for the ball handler at frame k.
    Use at_frame for event history and lead_s for time until release."""
    ids = [int(x) for x in p.ids[:5]]
    opts = [i for i in range(5) if i != si]
    F = _features(p, k, si, opts)
    th_o, th_c = threat.values(p.ids[:5], p.off[k][None])
    # Use the nearest defender if no matchup is available.
    asg = assigned_index(meta["gameId"], p.ids[:5], p.ids[5:], [p.frames[k]])[0]
    own = F["near_def"].copy()
    for n, i in enumerate(opts):
        js = np.where(asg == i)[0]
        if len(js):
            own[n] = np.linalg.norm(p.off[k, i] - p.dfn[k, js], axis=1).min()
    screeners = _recent_screeners(ev, chance_id, at_frame)
    prev = done[(done.chanceId == chance_id) & (done.endFrame <= at_frame) & (done.endFrame >= at_frame - RECENT)]
    last_from = canon(prev.passerId.iloc[-1]) if len(prev) else None
    ps = p.off[k, si]
    holder_d = float(np.linalg.norm(p.ball[k] - ps))
    return [dict(meta, passer=ids[si], cand=ids[i], chosen=ids[i] == chosen, frame=int(p.frames[k]), lead_s=lead_s,
                 holder_d=holder_d,
                 geo_pts=ps + PATH_S[:, None] * (p.off[k, i] - ps), geo_dp=p.dfn[k].copy(), geo_dv=p.V[k, 5:].copy(),
                 passer_hoop=float(np.linalg.norm(p.off[k, si] - p.hoop)),
                 passer_y=float(p.off[k, si, 1]), cand_y=float(p.off[k, i, 1]),
                 **{key: float(v[n]) for key, v in F.items()},
                 own_def=float(own[n]), open_value=float(th_o[0, i]), open_gain=float(th_o[0, i] - th_c[0, i]),
                 screener=ids[i] in screeners, pass_back=ids[i] == last_from)
            for n, i in enumerate(opts)]


def build(lead: int = LEAD, complete: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Build completed passes or infer the target of each lost pass."""
    rows = []
    for gid in game_ids():
        ev = events(gid)
        ch = ev["chances"].set_index("id")
        live = ev["passes"]
        live = live[~live.inbounds.astype(bool) & ~live.backcourt.astype(bool)].sort_values("startFrame")
        done = live[live.complete.astype(bool) & live.receiverId.notna()]
        ps = done if complete else live[~live.complete.astype(bool) & live.endFrame.notna()]
        for pa in ps.itertuples():
            if not ch.at[pa.chanceId, "usable"]:
                continue
            # At 25 frames per second, looking back 5 frames puts us 0.2 s before release.
            f0 = int(pa.startFrame) - lead
            f1 = f0 + 15 if complete else int(pa.endFrame) + 2
            p = play(gid, f0 - 15, f1, int(pa.offTeamId), pa.possessionId, anchor=f0)
            if p is None:
                continue
            k = p.at(0.0)
            ids = [int(x) for x in p.ids[:5]]
            s_ = canon(pa.passerId)
            if s_ not in ids or p.det[k].mean() < DET_MIN:
                continue
            si = ids.index(s_)
            opts = [i for i in range(5) if i != si]
            if complete:
                r = canon(pa.receiverId)
            else:
                i_int = _intended(p, si, k, int(pa.endFrame) - int(p.frames[0]), opts)
                r = ids[i_int] if i_int is not None else None
            if r is None or r == s_ or r not in ids:
                continue
            meta = dict(passId=pa.id, gameId=gid, chanceId=pa.chanceId, offTeamId=int(pa.offTeamId),
                        shotClock=pa.shotClock)
            rows += option_rows(p, k, si, ev, done, pa.chanceId, int(pa.startFrame), meta, chosen=r)
        if verbose:
            print(f"  {gid}: {len({r_['passId'] for r_ in rows})} passes so far", flush=True)
    return pd.DataFrame(rows)


def load(lead: int = LEAD, complete: bool = True, rebuild: bool = False) -> pd.DataFrame:
    path = cache_dir() / f"passes_k{lead}{'' if complete else '_lost'}.pkl"
    if path.exists() and not rebuild:
        return pickle.loads(path.read_bytes())
    d = build(lead, complete)
    path.write_bytes(pickle.dumps(d))
    return d


if __name__ == "__main__":
    d = load(rebuild="--rebuild" in sys.argv)
    n = d.passId.nunique()
    print(f"\npasses: {n}  rows: {len(d)}  games: {d.gameId.nunique()}")
    assert (d.groupby("passId").chosen.sum() == 1).all() and (d.groupby("passId").size() == 4).all()
    print("chosen vs other options (means):")
    cols = ["d_pass", "facing", "d_hoop", "near_def", "lane_def", "own_def", "v_to_hoop", "v_to_ball",
            "open_value", "screener", "pass_back"]
    print(d.groupby("chosen")[cols].mean().T.round(2).to_string())
