"""Filter passes by receiver probability and shot gain."""
from __future__ import annotations

import pandas as pd

from passread.outcomes import THRESH

CLIP_COLS = ["game", "game_id", "period", "game_clock", "team", "passer_name", "passer_jersey", "passer_id",
             "receiver_name", "receiver_jersey", "receiver_id", "p_true", "gain", "shot", "assist", "chance_pts",
             "tracking_time_s", "start_frame"]
IDS = {"gameId": "game_id", "passer": "passer_id", "receiver": "receiver_id"}


def find(passes: pd.DataFrame, p_max: float = THRESH, gain_min: float = 0.0, all_columns: bool = False) -> pd.DataFrame:
    """Keep passes below p_max and above gain_min, sorted by gain.
    Use the game clock for video. Tracking time starts with the recording."""
    c = passes[(passes.p_true < p_max) & (passes.gain > gain_min)].sort_values("gain", ascending=False)
    if all_columns:
        return c
    c = c.rename(columns=IDS)
    return c[[k for k in CLIP_COLS if k in c.columns]]
