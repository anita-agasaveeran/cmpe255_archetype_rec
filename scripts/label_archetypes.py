"""Apply Part C's archetype names to a run's archetypes.json.

Training writes placeholder labels ("Archetype 1"..."Archetype N"). The names below
are Part C's, derived from each archetype's distinguishing tags and representative
games and documented in docs/archetype_names.md. They are editorial readings of the
clusters, not model output, so they are applied here rather than during training.

Re-run this after any retrain that keeps k=6 and the same archetype ordering. The
script refuses to run if the count differs, because the names are positional.

    python scripts/label_archetypes.py artifacts/final_lightgcn
    python scripts/label_archetypes.py artifacts/final_lightgcn --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NAMES = [
    "Indie & Platformer",
    "Online Multiplayer",
    "Casual & Adventure",
    "Action & Story",
    "Simulation & Sandbox",
    "Strategy & RPG",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="run folder holding archetypes.json")
    ap.add_argument("--check", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    path = args.run_dir / "archetypes.json"
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 1

    archetypes = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(archetypes, list):
        print(f"error: {path} does not hold a list of archetypes", file=sys.stderr)
        return 1
    if len(archetypes) != len(NAMES):
        print(
            f"error: run has {len(archetypes)} archetypes, {len(NAMES)} names are defined. "
            "The names are positional; re-derive them before applying.",
            file=sys.stderr,
        )
        return 1

    changed = 0
    for entry, name in zip(archetypes, NAMES):
        if entry.get("label") != name:
            changed += 1
        print(f"  [{entry.get('archetype')}] {entry.get('label')!r} -> {name!r}")
        if not args.check:
            entry["label"] = name

    if args.check:
        print(f"\n{changed} label(s) would change. Nothing written (--check).")
        return 0

    path.write_text(json.dumps(archetypes, indent=2) + "\n", encoding="utf-8")
    print(f"\n{changed} label(s) updated in {path}")
    print("Upload the file to S3 for the deployed service to pick it up.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
