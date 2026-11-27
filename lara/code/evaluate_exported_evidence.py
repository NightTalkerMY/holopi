"""Regenerate LARA ranking outputs from the compact evidence database."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from evaluate_rankers import evaluate


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path,
        default=PROJECT_DIR / "raw-results" / "lara-ranking-evidence.sqlite3",
    )
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_DIR / "configs" / "ranking_evaluation.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_DIR / "processed-results" / "reproduced-ranking",
    )
    args = parser.parse_args()
    if not args.evidence.exists():
        raise FileNotFoundError(args.evidence)
    db = sqlite3.connect(f"{args.evidence.resolve().as_uri()}?mode=ro", uri=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    evaluate(db, db, config, args.output_dir)
    print(f"Regenerated ranking outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
