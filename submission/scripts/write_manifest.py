"""Write the run manifest (model/dataset revisions, library versions, prompt, seeds, row counts).

    python submission/scripts/write_manifest.py --questions runs/questions.parquet --root runs/full --pair qwen05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cascade_shift.config import PAIRS
from cascade_shift.manifest import write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), required=True)
    ap.add_argument("--no-hub", action="store_true", help="skip hub revision lookup (offline)")
    args = ap.parse_args()
    path = write_manifest(args.root, args.questions, args.pair, fetch_hub=not args.no_hub)
    m = json.loads(path.read_text())
    print(f"wrote {path}")
    print("models:", m.get("hub_revisions", {}).get("models"))
    print("shards:", m["shards"])
    print("questions:", m["questions"]["rows"], "sha256", m["questions"]["sha256"][:16], "...")


if __name__ == "__main__":
    main()
