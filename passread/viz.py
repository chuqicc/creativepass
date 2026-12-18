"""Draw and animate passes on a half court."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

from passread import court as C
from passread.actions import action_events, jerseys
from passread.dataset import DET_MIN, load, option_rows
from passread.kin import FPS, chance_play, play
from passread.loaders import canon, events
from passread.model import apply, predict_new, predictions

INK, MUTED, LINE = "#1E1E1E", "#6E6E6E", "#C9C9C4"
OFF, DEF, KEY, GREY = "#D1495B", "#3A6FB0", "#1F3A5F", "#A8A8A8"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": LINE,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def save(fig, path, svg: bool = False) -> Path:
    """Save a PNG and optionally an SVG."""
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    if svg:
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _court(ax):
    """Draw the half court."""
    L, W, H = C.L, C.W, C.HOOP
    base = -L / 2
    kw = dict(color=LINE, lw=1.4, zorder=0)
    ax.add_patch(Rectangle((base, -W / 2), L / 2, W, fill=False, **kw))
    ax.add_patch(Rectangle((base, -C.KEY_W / 2), C.KEY_D, C.KEY_W, fill=False, **kw))
    ax.add_patch(Circle((base + C.KEY_D, 0), 5.9, fill=False, **kw))
    a = np.degrees(np.arcsin(C.CORNER_Y / C.R3))
    ax.add_patch(Arc((-H, 0), 2 * C.R3, 2 * C.R3, theta1=-a, theta2=a, **kw))
    cx = -H + C.R3 * np.cos(np.radians(a))
    for sgn in (1, -1):
        ax.plot([base, cx], [sgn * C.CORNER_Y] * 2, **kw)
    ax.add_patch(Circle((-H, 0), 0.75, fill=False, **kw))
    ax.plot([base + 3.94] * 2, [-2.95, 2.95], **kw)
    ax.set_xlim(base - 1, 1)
    ax.set_ylim(-W / 2 - 1, W / 2 + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def _pct(x: float) -> str:
    """Avoid rounding probabilities to 0% or 100%."""
    return "<1%" if x < 0.005 else ">99%" if x > 0.995 else f"{x:.0%}"


def passer_jersey(pid: str) -> str:
    gid = int(pid.split("-")[1])
    pa = events(gid)["passes"].set_index("id").loc[pid]
    return jerseys(gid).get(canon(pa.passerId), "?")


def receiver_jersey(pid: str) -> str:
    gid = int(pid.split("-")[1])
    pa = events(gid)["passes"].set_index("id").loc[pid]
    return jerseys(gid).get(canon(pa.receiverId), "?")


def _label_spot(a, b, avoid, ts=np.linspace(0.3, 0.75, 19)) -> np.ndarray:
    """Find space for a label along the arrow."""
    pts = a + ts[:, None] * (b - a)
    gap = np.min(np.linalg.norm(pts[:, None, :] - np.array(avoid)[None, :, :], axis=2), axis=1)
    gap = np.minimum(gap, 4.5) - 0.01 * np.abs(ts - 0.55)        # past 4.5 ft is far enough; prefer the middle
    return pts[int(np.argmax(gap))]


def _option_lookup(options, col):
    """Index option values by pass and candidate."""
    return None if options is None else options.set_index(["passId", "cand"])[col]


def moment(ax, pid: str, options: pd.DataFrame | None = None, values: bool = False, nudge: dict | None = None,
           fs: float = 13) -> float:
    """Draw the four options just before release."""
    gid = int(pid.split("-")[1])
    d = load()
    rows = d[d.passId == pid]
    if rows.empty:
        raise KeyError(f"{pid} is not a completed half-court pass in this data folder")
    pr = _option_lookup(options, "p_logit")
    pr = predictions().set_index(["passId", "cand"]).p_logit if pr is None else pr
    if values:
        V = _option_lookup(options, "V")
        if V is None:
            from passread.value import option_values
            V = option_values().set_index(["passId", "cand"]).V
    pa = events(gid)["passes"].set_index("id").loc[pid]
    f0 = int(rows.frame.iloc[0])
    p = play(gid, f0 - 15, f0 + 15, int(pa.offTeamId), pa.possessionId, anchor=f0)
    k = p.at(0.0)
    jer = jerseys(gid)
    ids = [int(x) for x in p.ids]
    si = ids.index(int(rows.passer.iloc[0]))
    _court(ax)
    p_true = None
    placed = [p.P[k, i] for i in range(10)]
    for cand, chosen in zip(rows.cand, rows.chosen):
        i = ids.index(int(cand))
        prob = float(pr.loc[(pid, cand)])
        p_true = prob if chosen else p_true
        a, b = p.off[k, si], p.off[k, i]
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, shrinkA=14, shrinkB=14,
                                     lw=1 + 10 * prob, color=KEY if chosen else GREY, alpha=0.9, zorder=2))
        mid = _label_spot(a, b, placed)
        if nudge and int(cand) in nudge:
            mid = b + np.array(nudge[int(cand)])
        placed.append(mid)
        label = _pct(prob) + (f"\nshot {float(V.loc[(pid, cand)]):.0%}" if values else "")
        ax.text(*mid, label, fontsize=fs if not values else fs - 1.5, linespacing=1.1,
                fontweight="bold" if chosen else "normal",
                color=KEY if chosen else MUTED, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    for idx, col in ((range(5), OFF), (range(5, 10), DEF)):
        for i in idx:
            ax.add_patch(Circle(tuple(p.P[k, i]), 1.4, color=col, alpha=1 if p.det[k, i] else 0.45, zorder=5))
            ax.text(*p.P[k, i], jer.get(ids[i], "?"), color="white", fontsize=9, fontweight="bold",
                    ha="center", va="center", zorder=6)
    ax.add_patch(Circle(tuple(p.ball[k]), 0.6, color="#E07A1F", zorder=7))
    right = float(np.nanmax(p.P[k, :, 0]))
    if right > -0.5:                                             # someone stands past half court: widen the view
        ax.set_xlim(ax.get_xlim()[0], right + 2.0)
    return p_true


def plot_pass(pass_id: str, options: pd.DataFrame | None = None, values: bool = False, title: str | None = None,
              caption: str | None = None, nudge: dict | None = None, out=None, ax=None):
    """Plot one pass. Wider arrows mean higher receiver probabilities."""
    fig, ax = (plt.subplots(figsize=(7.2, 7.4)) if ax is None else (ax.figure, ax))
    pt = moment(ax, pass_id, options=options, values=values, nudge=nudge)
    ax.set_title(title or f"Real pass to #{receiver_jersey(pass_id)}: model gave it {_pct(pt)}", loc="left",
                 fontsize=15, color=INK, fontweight="bold")
    caption = caption or (f"{pass_id}, 0.2 s before the pass. Arrow width = model probability. Blue = the real pass."
                          + (" Shot = chance of a shot within 2 s if he gets it." if values else ""))
    ax.text(-C.L / 2, -C.W / 2 - 1.5, textwrap.fill(caption, 95), fontsize=10, color=MUTED, va="top")
    if out is not None:
        save(fig, out)
    return fig


def plot_pair(read_id: str, missed_id: str, options: pd.DataFrame | None = None, notes=("", ""), footer: str = "",
              nudge: dict | None = None, out=None):
    """Compare two passes side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6))
    for ax, pid, head, note, col in zip(axes, (read_id, missed_id),
                                        ("The pass the model read", "The pass it did not expect"), notes,
                                        (MUTED, KEY)):
        pt = moment(ax, pid, options=options, nudge=(nudge or {}).get(pid))
        ax.set_title(f"{head}: {_pct(pt)}", loc="left", fontsize=15, color=col if col == KEY else INK,
                     fontweight="bold")
        ax.text(-C.L / 2, -C.W / 2 - 1.5, note.format(r=receiver_jersey(pid)), fontsize=12, color=col,
                va="top", fontweight="bold" if col == KEY else "normal")
    if footer:
        fig.text(0.125, 0.02, footer, fontsize=10.5, color=MUTED, va="bottom")
    fig.subplots_adjust(wspace=0.08, bottom=0.1)
    if out is not None:
        save(fig, out)
    return fig


STEP = 2                                        # every 2nd frame = real time at 12.5 fps
HOLD = 4.0                                      # ball within 4 ft of an attacker = he has it
LINE_COLORS = ["#1F3A5F", "#D1495B", "#E0A000", "#2A9D8F", "#8E5AC8"]


def read_possession(gid: int, chance: str, anchor: int | None = None, model=None):
    """Estimate receiver probabilities while a player holds the ball."""
    GID, CHANCE = gid, chance
    p = chance_play(GID, CHANCE, pad_before=1.0, anchor=anchor)
    ev = events(GID)
    # Stop at the shot to avoid treating rebounds as passes.
    shot = ev["shots"][ev["shots"].chanceId == CHANCE].startFrame
    last = int(shot.min()) if len(shot) else int(p.frames[-1])
    ps = ev["passes"]
    done = ps[ps.complete.astype(bool) & ps.receiverId.notna() & ~ps.inbounds.astype(bool) & ~ps.backcourt.astype(bool)]
    ch = ev["chances"].set_index("id").loc[CHANCE]
    rows = []
    for k in range(0, len(p.t), STEP):
        d = np.linalg.norm(p.off[k] - p.ball[k], axis=1)
        si = int(d.argmin())
        if p.frames[k] >= last or d[si] > HOLD or p.det[k].mean() < DET_MIN or p.ball[k, 0] > 0:
            continue
        meta = dict(passId=f"f{p.frames[k]}", gameId=GID, chanceId=CHANCE, offTeamId=int(ch.offTeamId),
                    shotClock=np.nan)
        rows += option_rows(p, k, si, ev, done, CHANCE, int(p.frames[k]), meta, lead_s=0.0)
    new = pd.DataFrame(rows)
    prob = predict_new(load(), new, load(complete=False)) if model is None else apply(model.params["choice"], new)
    new["prob"] = prob.reindex(pd.MultiIndex.from_frame(new[["passId", "cand"]])).to_numpy()
    return p, new


def animate_possession(gid: int, chance: str, out="possession.mp4", gif: bool = False, model=None,
                       subtitle: str = "Arrows = the model's read while a player holds the ball") -> Path:
    """Animate one scoring chance from the event data."""
    GID, CHANCE = gid, chance
    p, new = read_possession(gid, chance, model=model)
    jer = jerseys(GID)
    ids = [int(x) for x in p.ids]
    acts = action_events(GID, CHANCE)
    acts = acts[acts.kind.isin(["Pick", "Drive", "Shot"])]
    passes = events(GID)["passes"]
    passes = passes[passes.chanceId == CHANCE]
    by_frame = {f: g for f, g in new.groupby("frame")}
    t = p.t
    shot = acts[acts.kind == "Shot"].frame
    end = min(len(t), int(shot.min() - p.frames[0]) + FPS) if len(shot) else len(t)   # end 1 s after the shot
    frames = list(range(0, end, STEP))
    curve = new.pivot_table(index="frame", columns="cand", values="prob").reindex(p.frames[frames])
    ts = t[frames]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    axc = fig.add_axes([0.01, 0.06, 0.47, 0.86])
    axt = fig.add_axes([0.55, 0.14, 0.42, 0.62])
    for n, pid in enumerate(ids[:5]):
        y = curve[pid] if pid in curve else np.full(len(ts), np.nan)
        axt.plot(ts, y, color=LINE_COLORS[n], lw=2.2, label=f"#{jer.get(pid, '?')}")
    in_view = lambda f: p.frames[0] <= f <= p.frames[-1]
    for r in passes[passes.startFrame.map(in_view)].itertuples():
        x = (r.startFrame - p.frames[0]) / FPS + t[0]
        axt.axvline(x, color=LINE, lw=1, ls=":")
        axt.text(x, 1.02, "pass", fontsize=9, color=MUTED, ha="center", transform=axt.get_xaxis_transform())
    for r in acts[acts.frame.map(in_view)].itertuples():
        x = (r.frame - p.frames[0]) / FPS + t[0]
        axt.text(x, 1.08, r.kind.lower(), fontsize=9, color=INK, ha="center", transform=axt.get_xaxis_transform())
    axt.set_xlim(t[0], ts[-1]); axt.set_ylim(0, 1)
    axt.set_xlabel("seconds", color=MUTED); axt.set_ylabel("chance of getting the next pass", color=MUTED)
    axt.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for s in ("top", "right"):
        axt.spines[s].set_visible(False)
    axt.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=10)
    cursor = axt.axvline(t[0], color=OFF, lw=1.8)
    fig.text(0.55, 0.92, "Who gets the pass?", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.55, 0.875, subtitle, fontsize=12, color=MUTED)

    def update(k):
        axc.cla()
        _court(axc)
        g = by_frame.get(int(p.frames[k]))
        if g is not None:
            si = ids.index(int(g.passer.iloc[0]))
            for r in g.itertuples():
                i = ids.index(int(r.cand))
                best = r.prob == g.prob.max()
                axc.add_patch(FancyArrowPatch(p.off[k, si], p.off[k, i], arrowstyle="-|>", mutation_scale=12,
                                              shrinkA=13, shrinkB=13, lw=1 + 9 * r.prob,
                                              color=KEY if best else GREY, alpha=0.85, zorder=2))
                mid = p.off[k, si] + 0.55 * (p.off[k, i] - p.off[k, si])
                axc.text(*mid, f"{r.prob:.0%}", fontsize=11, color=KEY if best else MUTED, ha="center", va="center",
                         zorder=4, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
        for rng, col in ((range(5), OFF), (range(5, 10), DEF)):
            for i in rng:
                axc.add_patch(Circle(tuple(p.P[k, i]), 1.35, color=col, alpha=1 if p.det[k, i] else 0.45, zorder=5))
                axc.text(*p.P[k, i], jer.get(ids[i], "?"), color="white", fontsize=9, fontweight="bold",
                         ha="center", va="center", zorder=6)
        axc.add_patch(Circle(tuple(p.ball[k]), 0.6, color="#E07A1F", zorder=7))
        cursor.set_xdata([t[k], t[k]])
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    out = Path(out).with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=FFMpegWriter(fps=FPS / STEP, bitrate=2500, extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    if gif:
        anim.save(out.with_suffix(".gif"), writer=PillowWriter(fps=FPS / STEP), dpi=80)
    update(frames[len(frames) // 2])
    fig.savefig(out.with_name(out.stem + "_still.png"), dpi=120, facecolor="white")
    plt.close(fig)
    return out


def _draw_frame(axc, p, k, ids, jer, arrows=None, chosen=None, fs: float = 11, nudge: dict | None = None):
    """Draw one frame."""
    axc.cla()
    _court(axc)
    if arrows is not None and len(arrows):
        si = ids.index(int(arrows.passer.iloc[0]))
        top = arrows.prob.max()
        placed = [p.P[k, i] for i in range(10)]
        for r in arrows.itertuples():
            i = ids.index(int(r.cand))
            blue = (int(r.cand) == chosen) if chosen is not None else (r.prob == top)
            axc.add_patch(FancyArrowPatch(p.off[k, si], p.off[k, i], arrowstyle="-|>", mutation_scale=12,
                                          shrinkA=13, shrinkB=13, lw=1 + 9 * r.prob,
                                          color=KEY if blue else GREY, alpha=0.85, zorder=2))
            mid = _label_spot(p.off[k, si], p.off[k, i], placed)
            if nudge and int(r.cand) in nudge:
                mid = p.off[k, i] + np.array(nudge[int(r.cand)])
            placed.append(mid)
            axc.text(*mid, _pct(r.prob), fontsize=fs + (3 if blue and chosen is not None else 0),
                     fontweight="bold" if blue and chosen is not None else "normal",
                     color=KEY if blue else MUTED, ha="center", va="center", zorder=4,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    for rng, col in ((range(5), OFF), (range(5, 10), DEF)):
        for i in rng:
            axc.add_patch(Circle(tuple(p.P[k, i]), 1.35, color=col, alpha=1 if p.det[k, i] else 0.45, zorder=5))
            axc.text(*p.P[k, i], jer.get(ids[i], "?"), color="white", fontsize=9, fontweight="bold",
                     ha="center", va="center", zorder=6)
    axc.add_patch(Circle(tuple(p.ball[k]), 0.6, color="#E07A1F", zorder=7))


def _side(pid: str, before: float = 3.0, after: float = 3.0, options=None, model=None):
    """Prepare one side of the comparison."""
    gid = int(pid.split("-")[1])
    pa = events(gid)["passes"].set_index("id").loc[pid]
    release = int(pa.startFrame)
    p, new = read_possession(gid, pa.chanceId, anchor=release, model=model)
    d = load()
    rows = d[d.passId == pid]
    pr = _option_lookup(options, "p_logit")
    pr = predictions().set_index(["passId", "cand"]).p_logit if pr is None else pr
    still = rows[["passer", "cand"]].assign(prob=[float(pr.loc[(pid, c)]) for c in rows.cand])
    chosen = int(rows[rows.chosen].cand.iloc[0])
    k_read = int(np.argmin(np.abs(p.frames - int(rows.frame.iloc[0]))))
    return dict(p=p, by_frame={f: g for f, g in new.groupby("frame")}, still=still, chosen=chosen, k_read=k_read,
                p_true=float(still[still.cand == chosen].prob.iloc[0]), jer=jerseys(gid),
                ids=[int(x) for x in p.ids], before=before, after=after)


def _writer(fmt: str, fps: float):
    """Use MP4 with ffmpeg, otherwise GIF."""
    if fmt == "auto":
        fmt = "mp4" if FFMpegWriter.isAvailable() else "gif"
    if fmt == "mp4":
        return ".mp4", FFMpegWriter(fps=fps, bitrate=2500, extra_args=["-pix_fmt", "yuv420p"]), 100
    return ".gif", PillowWriter(fps=fps), 70


def animate_pass(pass_id: str, out="pass.mp4", heading: str | None = None, note: str = "", headline: str = "",
                 info: str | None = None, color: str = KEY, hold: float = 1.5, speed: float = 0.6, fmt: str = "auto",
                 options=None, model=None,
                 nudge: dict | None = None) -> Path:
    """Pause before release to show the receiver probabilities.
    Use {p} in the heading for probability and {r} in the note for jersey number.
    Pass options from score(options=True) to reuse the original predictions.
    Set info to an empty string to hide IDs."""
    sd = _side(pass_id, options=options, model=model)
    p = sd["p"]
    step_s = STEP / FPS
    timeline = list(np.arange(-sd["before"], 0, step_s)) + [None] * int(hold / step_s) \
        + list(np.arange(0, sd["after"], step_s))                 # None marks the freeze frame.
    heading = (heading or "The model gave this pass {p}").replace("{p}", _pct(sd["p_true"]))
    info = f"game {pass_id.split('-')[1]}  ·  {pass_id}" if info is None else info
    fig = plt.figure(figsize=(6.8, 7.8), dpi=100, facecolor="white")
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.72])
    fig.text(0.04, 0.965, headline, fontsize=12, color=INK, va="top")
    fig.text(0.04, 0.932, info, fontsize=9.5, color=MUTED, va="top", linespacing=1.5)
    title = fig.text(0.04, 0.835 if info else 0.9, "", fontsize=16, fontweight="bold", color=color)
    note_txt = fig.text(0.04, 0.04, "", fontsize=13, color=color)
    state = {"after_hold": False}

    def update(n):
        tau = timeline[n]
        if tau is None:
            state["after_hold"] = True
            _draw_frame(ax, p, sd["k_read"], sd["ids"], sd["jer"], sd["still"], chosen=sd["chosen"], fs=12,
                        nudge=nudge)
            title.set_text(heading)
            return []
        k = int(np.argmin(np.abs(p.t - tau)))
        g = sd["by_frame"].get(int(p.frames[k])) if tau < 0 else None
        _draw_frame(ax, p, k, sd["ids"], sd["jer"], g)
        if not state["after_hold"]:
            title.set_text("")
        elif tau > 1.0:
            note_txt.set_text(note.format(r=sd["jer"].get(sd["chosen"], "?")))
        return []

    anim = FuncAnimation(fig, update, frames=range(len(timeline)), blit=False)
    suffix, writer, dpi = _writer(fmt, FPS / STEP * speed)
    out = Path(out).with_suffix(suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out


def animate_pair(read_id: str, missed_id: str, out="pair.mp4", notes=("", ""),
                 headline: str = "Can you read the pass?", hold: float = 1.5, speed: float = 0.6, gif: bool = False,
                 options=None, model=None, nudge: dict | None = None) -> Path:
    """Sync two plays at release. Use {r} in each note for the receiver’s jersey.
    Set speed below 1 for slow motion. MP4 requires ffmpeg."""
    sides = [_side(read_id, options=options, model=model), _side(missed_id, options=options, model=model)]
    heads = [("The pass the model read", MUTED, notes[0]), ("The pass it did not expect", KEY, notes[1])]
    step_s = STEP / FPS
    timeline = list(np.arange(-sides[0]["before"], 0, step_s))
    n_hold = int(hold / step_s)
    timeline += [None] * n_hold + list(np.arange(0, sides[0]["after"], step_s))
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    axes = [fig.add_axes([0.02, 0.1, 0.46, 0.76]), fig.add_axes([0.52, 0.1, 0.46, 0.76])]
    titles = [fig.text(0.03 + 0.5 * j, 0.9, "", fontsize=17, fontweight="bold", color=INK) for j in range(2)]
    notes_txt = [fig.text(0.03 + 0.5 * j, 0.05, "", fontsize=13, color=heads[j][1]) for j in range(2)]
    fig.text(0.03, 0.955, headline, fontsize=13, color=MUTED)
    state = {"after_hold": False}

    def update(n):
        tau = timeline[n]
        for j, (sd, ax) in enumerate(zip(sides, axes)):
            p = sd["p"]
            if tau is None:
                state["after_hold"] = True
                _draw_frame(ax, p, sd["k_read"], sd["ids"], sd["jer"], sd["still"], chosen=sd["chosen"], fs=12,
                            nudge=(nudge or {}).get((read_id, missed_id)[j]))
                titles[j].set_text(f"{heads[j][0]}: {_pct(sd['p_true'])}")
                titles[j].set_color(heads[j][1] if j else INK)
                continue
            k = int(np.argmin(np.abs(p.t - tau)))
            g = sd["by_frame"].get(int(p.frames[k])) if tau < 0 else None
            _draw_frame(ax, p, k, sd["ids"], sd["jer"], g)
            if not state["after_hold"]:
                titles[j].set_text("")
            elif tau is not None and tau > 1.0:
                r = sd["jer"].get(sd["chosen"], "?")
                notes_txt[j].set_text(heads[j][2].format(r=r))
        return []

    anim = FuncAnimation(fig, update, frames=range(len(timeline)), blit=False)
    out = Path(out).with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = FPS / STEP * speed
    anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2500, extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    if gif:
        state["after_hold"] = False
        for t_ in notes_txt + titles:
            t_.set_text("")
        anim.save(out.with_suffix(".gif"), writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
    return out
