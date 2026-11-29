"""Parse the raw Steam files into two tidy tables.

``interactions``: user_id, item_id, playtime_forever, playtime_2weeks (minutes)
``items``:        item_id, title, genres, tags, developer, publisher, price, release_date

The raw files hold one Python-literal dict per line (single quotes, ``True``),
not strict JSON, so lines are read with ``ast.literal_eval``.
"""
from __future__ import annotations

import ast
import gzip
from pathlib import Path
from typing import Iterator

import pandas as pd

INTERACTION_COLUMNS = ["user_id", "item_id", "playtime_forever", "playtime_2weeks"]
ITEM_COLUMNS = ["item_id", "title", "genres", "tags", "developer", "publisher", "price", "release_date"]


def _read_literal_lines(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield ast.literal_eval(line)


def load_interactions(path: str | Path) -> pd.DataFrame:
    rows = []
    for rec in _read_literal_lines(Path(path)):
        uid = str(rec["user_id"])
        for it in rec.get("items", []):
            rows.append((uid, str(it["item_id"]), int(it.get("playtime_forever", 0) or 0),
                         int(it.get("playtime_2weeks", 0) or 0)))
    return pd.DataFrame(rows, columns=INTERACTION_COLUMNS)


def _as_list(v) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return []


def _as_price(v) -> float | None:
    # Prices are floats, or strings such as "Free to Play".
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0 if isinstance(v, str) and "free" in v.lower() else None


def load_items(path: str | Path) -> pd.DataFrame:
    rows = []
    for rec in _read_literal_lines(Path(path)):
        if "id" not in rec:
            continue
        rows.append({
            "item_id": str(rec["id"]),
            "title": rec.get("app_name") or rec.get("title") or "",
            "genres": _as_list(rec.get("genres")),
            "tags": _as_list(rec.get("tags")),
            "developer": rec.get("developer") or "",
            "publisher": rec.get("publisher") or "",
            "price": _as_price(rec.get("price")),
            "release_date": str(rec.get("release_date") or ""),
        })
    items = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    return items.drop_duplicates("item_id", keep="first").reset_index(drop=True)


def load_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    interactions = load_interactions(raw_dir / "australian_users_items.json.gz")
    items = load_items(raw_dir / "steam_games.json.gz")
    return interactions, items
