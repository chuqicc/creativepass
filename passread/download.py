"""Download SkillCorner’s open ACB games. Skip files with the expected size."""
from __future__ import annotations

import json
import sys
import urllib.request

from passread.loaders import data_dir

REPO = "SkillCorner/opendata-basketball"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/data/"
LFS = f"https://media.githubusercontent.com/media/{REPO}/main/data/"


def _get(rel: str, base: str) -> None:
    dest = data_dir() / rel
    url = base + rel
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        size = int(r.headers.get("Content-Length", -1))
    if dest.exists() and dest.stat().st_size == size:
        print(f"  ok        {rel}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  download  {rel} ({size / 1e6:.0f} MB)", flush=True)
    urllib.request.urlretrieve(url, tmp)          # Rename only after the download finishes.
    tmp.replace(dest)


def main() -> None:
    _get("matches.json", RAW)
    _get("player_id_aliases.csv", RAW)
    _get("aggregates/acb_shotsaggregates_20252026.csv", RAW)
    games = [m["id"] for m in json.loads((data_dir() / "matches.json").read_text())]
    for g in games:
        _get(f"matches/{g}/{g}_game_data.json", RAW)
        _get(f"matches/{g}/{g}_dynamic_events.json", RAW)
        _get(f"matches/{g}/{g}_tracking_data.jsonl.gz", LFS)
    print(f"done: {len(games)} games in {data_dir()}")


if __name__ == "__main__":
    sys.exit(main())
