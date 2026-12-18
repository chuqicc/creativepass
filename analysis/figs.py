"""Recreate the two clips from slide 5."""
from __future__ import annotations

from pathlib import Path

from passread.loaders import set_data_dir
from passread.viz import INK, KEY, animate_pass

ROOT = Path(__file__).parents[1]
OUT = ROOT / "figures"
READ = "pass-114243-3-338"
MISSED = "pass-114243-3-335"
HEADLINE = "Same passer, same night. Can you read the pass?"
CLIPS = [
    (READ, "pair_read", "The pass the model read: {p}", INK,
     "Pass to #{r}. The possession ends with no points.", None),
    (MISSED, "pair_unexpected", "The pass it did not expect: {p}", KEY,
     "Skip to the open corner. Made three: an assist.", {15630: (-4.6, -0.2)}),
]


def slide_clips(data=ROOT / "data"):
    set_data_dir(data)
    for pid, name, heading, color, note, nudge in CLIPS:
        out = animate_pass(pid, OUT / name, headline=HEADLINE, info="", heading=heading, color=color, note=note,
                           nudge=nudge)
        print(f"wrote {out}")


if __name__ == "__main__":
    slide_clips()
