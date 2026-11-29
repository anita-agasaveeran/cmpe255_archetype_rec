"""Download the UCSD Steam dataset (Kang & McAuley, ICDM 2018; Wan & McAuley, RecSys 2018).

Source page: https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data
Files are used for academic, non-commercial purposes only.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/steam"

# file name -> approximate size, for the confirmation message
FILES = {
    "australian_users_items.json.gz": "74 MB",  # user libraries with playtime
    "steam_games.json.gz": "2.7 MB",  # game metadata: title, genres, tags, price
}


def download(raw_dir: str | Path, overwrite: bool = False) -> list[Path]:
    """Download every file in ``FILES`` into ``raw_dir``; skip files that already exist."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, size in FILES.items():
        dest = raw_dir / name
        if dest.exists() and not overwrite:
            print(f"[skip] {dest} already exists")
        else:
            url = f"{BASE_URL}/{name}"
            print(f"[get ] {url} (~{size}) -> {dest}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
        out.append(dest)
    return out
