"""Match players to teams and list events in order."""
from __future__ import annotations

import pandas as pd

from passread.loaders import canon, events, game, players


def side(gid: int, team_id: int) -> str:
    """Return the tracking label, home or away."""
    return "home" if game(gid)["homeTeam"]["teamId"] == team_id else "away"


def labels(gid: int) -> dict[int, tuple[str, str]]:
    """pid -> (jersey, name)."""
    p = players()
    p = p[p.gameId == gid]
    return {r.playerId: (r.jersey, r.name) for r in p.itertuples()}


def jerseys(gid: int) -> dict[int, str]:
    return {pid: j for pid, (j, _) in labels(gid).items()}


def _valid(pid) -> bool:
    return pid is not None and pid == pid


def action_events(gid: int, chance_id: str) -> pd.DataFrame:
    """List actions in a chance, sorted by frame."""
    ev, j = events(gid), jerseys(gid)
    J = lambda pid: f"#{j.get(canon(pid), '?')}" if _valid(pid) else "?"
    rows = []

    def take(key, fcol, kind, fmt, pcol):
        d = ev[key]
        if d.empty:
            return
        for r in d[d.chanceId == chance_id].itertuples():
            loc = getattr(r, "location", None)
            pid = getattr(r, pcol)
            rows.append((int(getattr(r, fcol)), kind, fmt(r), canon(pid) if _valid(pid) else None,
                         loc if isinstance(loc, (list, tuple)) else None))

    take("picks", "frame", "Pick", lambda r: f"Pick: {J(r.screenerId)} for {J(r.ballhandlerId)} ({r.scrDefType})", "ballhandlerId")
    take("handoffs", "frame", "Handoff", lambda r: f"Handoff: {J(r.setterId)} to {J(r.receiverId)}", "receiverId")
    take("off_ball_screens", "frame", "Off-ball screen",
         lambda r: f"Off-ball screen: {J(r.screenerId)} for {J(r.cutterId)}", "cutterId")
    take("drives", "startFrame", "Drive", lambda r: f"Drive: {J(r.ballhandlerId)}", "ballhandlerId")
    take("isolations", "startFrame", "Iso", lambda r: f"Iso: {J(r.ballhandlerId)}", "ballhandlerId")
    take("posts", "startFrame", "Post-up", lambda r: f"Post-up: {J(r.ballhandlerId)}", "ballhandlerId")
    take("shots", "startFrame", "Shot",
         lambda r: f"{'3' if r.three else '2'}PT {'make' if r.outcome else 'miss'}: {J(r.shooterId)}", "shooterId")
    take("turnovers", "frame", "Turnover", lambda r: f"Turnover: {J(r.turnedOverId)}", "turnedOverId")
    take("free_throws", "frame", "FT", lambda r: f"FT {'make' if r.outcome else 'miss'}: {J(r.shooterId)}", "shooterId")
    return (pd.DataFrame(rows, columns=["frame", "kind", "action", "pid", "xy"])
            .sort_values("frame").reset_index(drop=True))


def actions(gid: int, chance_id: str) -> pd.DataFrame:
    return action_events(gid, chance_id)[["frame", "action"]]
