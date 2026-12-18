"""Draw the workflow for the README."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from passread.viz import INK, KEY, LINE, MUTED, save  # noqa: E402

PAPER = "#F4F4F4"
fig, ax = plt.subplots(figsize=(16.5, 7.5))
ax.set_xlim(0, 24)
ax.set_ylim(-0.5, 10.4)
ax.axis("off")


def box(x, y, w, h, fc="white", ec=LINE, lw=1.3, r=0.18, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(a, b, color=MUTED, cs="arc3", lw=1.6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0, zorder=3))


def badge(x, y, n, color):
    ax.add_patch(plt.Circle((x, y), 0.26, color=color, zorder=5))
    ax.text(x, y, str(n), color="white", fontsize=12, fontweight="bold", ha="center", va="center", zorder=6)


def t(x, y, s, size=11, color=INK, weight="normal", ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=6, **kw)


t(0.2, 10.0, "How passread scores a pass", 19, weight="bold")
t(0.2, 9.45, "Freeze the floor 0.2 s before the pass. Ask two questions about every teammate. Compare.", 12, MUTED)

box(0.2, 2.9, 3.3, 4.6, fc=PAPER, ec=PAPER)
t(0.45, 7.1, "Input", 13, weight="bold")
for i, s in enumerate(["SkillCorner tracking", "+ event data", "10 ACB games", "2,860 passes"]):
    t(0.45, 6.55 - 0.45 * i, s, 11)
ax.plot([0.45, 3.25], [4.55, 4.55], color=LINE, lw=1, zorder=4)
t(0.45, 4.15, "Freeze 0.2 s", 11, weight="bold")
t(0.45, 3.75, "before release", 11)
t(0.45, 3.3, "4 options per pass", 10, MUTED)


def lane(y0, n, color, title, feat_title, feats, model_title, model_lines, sym, sym_text, note):
    box(3.9, y0, 9.2, 3.25, ec=LINE, lw=1.3)
    badge(4.35, y0 + 2.8, n, KEY)
    t(4.8, y0 + 2.8, title, 13.5, weight="bold")
    box(4.15, y0 + 0.3, 4.3, 2.0, fc=PAPER, ec=PAPER, z=2)
    t(4.35, y0 + 2.0, feat_title, 11, INK, "bold")
    for i, s in enumerate(feats):
        t(4.35, y0 + 1.58 - 0.36 * i, s, 10.2)
    arrow((8.55, y0 + 1.3), (9.0, y0 + 1.3))
    box(9.1, y0 + 0.3, 3.75, 2.0, fc=PAPER, ec=PAPER, z=2)
    t(9.3, y0 + 2.0, "Model", 11, INK, "bold")
    t(9.3, y0 + 1.5, model_title, 11.5, weight="bold")
    for i, s in enumerate(model_lines):
        t(9.3, y0 + 1.05 - 0.36 * i, s, 10.2)
    arrow((13.1, y0 + 1.6), (13.7, y0 + 1.6))
    box(13.75, y0 + 0.75, 2.2, 1.7, ec=KEY, lw=1.6, z=2)
    t(14.85, y0 + 1.85, sym, 22, KEY, "bold", ha="center")
    for i, s in enumerate(sym_text):
        t(14.85, y0 + 1.25 - 0.32 * i, s, 9.6, INK, ha="center")
    for i, s in enumerate(note):
        t(3.95, y0 - 0.3 - 0.36 * i, s, 9.6, MUTED)


lane(5.85, 1, KEY, "Who gets the ball?", "Features (9)",
     ["7 geometry: distance, angle,", "   hoop, 3-point spot, movement", "2 physics: can a defender reach",
      "   the passing lane first?*"],
     "Conditional logit", ["picks 1 of the 4 teammates"],
     "p", ["chance for", "each teammate"],
     ["Receiver accuracy: 76% (nearest teammate 48%, random 25%).",
      "*Fitted using completed passes and 59 stolen or lost passes."])
lane(1.55, 2, KEY, "How dangerous is each option?", "Features (13)",
     ["space and defenders", "movement to ball and hoop", "shot-spot value (league data)",
      "screen, pass-back"],
     "Logistic regression", ["label: shot within 2 s", "(made or missed)"],
     "V", ["team shot if", "he gets the ball"],
     ["Leave one game out: each game is scored by a model fitted on the other 9."])

arrow((3.5, 7.0), (3.9, 7.0), MUTED)
arrow((3.5, 3.4), (3.9, 3.4), MUTED)

box(16.7, 3.55, 3.1, 3.3, ec=LINE, lw=1.3)
badge(17.15, 6.4, 3, KEY)
t(17.6, 6.4, "Compare", 13.5, weight="bold")
t(18.25, 5.6, "gain =", 12, MUTED, ha="center")
t(18.25, 5.0, r"$V_{real} - \sum\, p \cdot V$", 15, ha="center")
t(18.25, 4.3, "chosen option vs the", 9.6, MUTED, ha="center")
t(18.25, 3.95, "weighted average", 9.6, MUTED, ha="center")
arrow((15.95, 7.45), (16.7, 6.0), MUTED, "arc3,rad=-0.2")
arrow((15.95, 3.15), (16.7, 4.5), MUTED, "arc3,rad=0.2")

box(20.45, 3.2, 3.3, 4.2, ec=KEY, lw=1.8)
badge(20.9, 6.95, 4, KEY)
t(21.35, 6.95, "Creative", 13.5, INK, "bold")
t(20.75, 6.3, "unexpected: p < 0.15", 10.2, INK)
t(20.75, 5.9, "dangerous: gain > 0", 10.2, INK)
t(22.1, 4.85, "150", 34, KEY, "bold", ha="center")
t(22.1, 4.0, "of 2,860 passes", 10, INK, ha="center")
t(22.1, 3.62, "(5%)", 10, MUTED, ha="center")
arrow((19.8, 5.25), (20.45, 5.25))

t(16.7, 2.55, "Check", 11, INK, "bold")
t(16.7, 2.1, "Shot within 2 s: 51% vs 21%", 10.2)
t(16.7, 1.72, "Assist: 21% vs 8%", 10.2)
t(16.7, 1.34, "Adjusted quick-shot odds ratio: 2.8", 10.2)
ax.plot([16.7, 23.75], [0.95, 0.95], color=LINE, lw=1)
t(16.7, 0.55, "Output:  passread find", 10.2, INK, "bold")
t(16.7, 0.15, "clips.csv: game, clock, game / player ids", 10.2, MUTED)
t(16.7, -0.23, "+ animations of the top 10 passes", 10.2, MUTED)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/fig_roadmap.png")
print(save(fig, out))
