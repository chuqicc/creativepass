"""Link passes to shots and assists within the same chance."""
from __future__ import annotations

import pandas as pd

from passread.kin import FPS
from passread.loaders import canon, events, game_ids

THRESH = 0.15
AFTER = 2 * FPS
OPEN_FT = 6.0          # nearest defender at release >= 6 ft = open shot


def pass_table(out: pd.DataFrame, col: str = "p_logit") -> pd.DataFrame:
    """Combine receiver probabilities with observed outcomes."""
    t = out[out.chosen].set_index("passId")[["gameId", "offTeamId", "passer", "cand", col]].rename(
        columns={"cand": "receiver", col: "p_true"})
    t["unexpected"] = t.p_true < THRESH
    rows = []
    for g in game_ids():
        ev = events(g)
        ps = ev["passes"].set_index("id")
        sh = ev["shots"].assign(sid=lambda d: d.shooterId.map(canon))
        ch = ev["chances"].set_index("id")
        for pid in t.index[t.gameId == g]:
            pa = ps.loc[pid]
            s = sh[(sh.chanceId == pa.chanceId) & (sh.startFrame >= pa.endFrame)
                   & (sh.startFrame <= pa.endFrame + AFTER)]
            first = s.sort_values("startFrame").iloc[0] if len(s) else None
            rows.append(dict(passId=pid, chanceId=pa.chanceId, endFrame=int(pa.endFrame),
                             shot=first is not None,
                             receiver_shot=first is not None and first.sid == canon(pa.receiverId),
                             open_shot=first is not None and float(first.closestDefDist or 0) >= OPEN_FT,
                             chance_pts=float(ch.at[pa.chanceId, "ptsScored"])))
    flags = {"assist_opp": bool, "assist": bool, "sec_assist": bool}
    return (t.join(pd.DataFrame(rows).set_index("passId")).join(assist_labels())
            .fillna({k: False for k in flags}).astype(flags))


def assist_labels() -> pd.DataFrame:
    """Match assists to the recorded passer and shooter.
    The previous pass to the assister gets the secondary assist.
    Assist opportunities include misses."""
    rows = []
    for g in game_ids():
        ev = events(g)
        p = ev["passes"][ev["passes"].complete == True].sort_values("startFrame")    # noqa: E712
        s = ev["shots"]
        ast, sec = set(), set()
        for _, sh in s[(s.assisted == True) & (s.outcome == True)].iterrows():       # noqa: E712
            before = p[(p.chanceId == sh.chanceId) & (p.endFrame <= sh.startFrame)]
            if before.empty:
                continue
            a = before.iloc[-1]
            if canon(a.receiverId) != canon(sh.shooterId) or canon(a.passerId) != canon(sh.passerId):
                continue                                     # last pass does not match the shot record: skip
            ast.add(a.id)
            if len(before) > 1 and canon(before.iloc[-2].receiverId) == canon(a.passerId):
                sec.add(before.iloc[-2].id)
        rows += [dict(passId=i, assist_opp=bool(o), assist=i in ast, sec_assist=i in sec)
                 for i, o in zip(p.id, p.assistOpp)]
    return pd.DataFrame(rows).set_index("passId")
