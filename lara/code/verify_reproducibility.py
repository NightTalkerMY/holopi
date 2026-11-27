"""Verify retained LARA inputs, outputs, counts, and optional external artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
EXPECTED = {
    "candidate_sha256": "11074c610104831a472788b43f0babad4dcf6c3b512ffa35c5398182534531a4",
    "qrels_sha256": "a1befe0a99974b166b9e09408ccccae471fda5df4953fd6dd86ce4caac691752",
    "evidence_sha256": "9baf5e043f732e0edc9985edbce4acfac31867157d0c9e5927fc7307a1a882c7",
    "evidence_archive_sha256": "b8d7a47472005574b3732db85bfc5f272a2d4c64699187cdd08cb00e10e2f13a",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as stream:
        return sum(1 for _row in csv.DictReader(stream))


def check_hash(path: Path | None, expected: str, label: str) -> None:
    if path is None:
        return
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA-256 mismatch: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--qrels", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()

    check_hash(args.candidates, EXPECTED["candidate_sha256"], "top1000.dev")
    check_hash(args.qrels, EXPECTED["qrels_sha256"], "qrels.dev.tsv")
    if args.evidence:
        key = "evidence_archive_sha256" if args.evidence.suffix == ".zip" else "evidence_sha256"
        check_hash(args.evidence, EXPECTED[key], "ranking evidence")

    summary = json.loads(
        (PROJECT_DIR / "raw-data" / "query_filter_summary.json").read_text(encoding="utf-8")
    )
    expected_summary = {
        "candidate_rows": 6_668_967,
        "candidate_queries": 6_980,
        "eligible_queries": 5_161,
        "tuning_queries": 1_032,
        "test_queries": 4_129,
    }
    for key, expected in expected_summary.items():
        if summary[key] != expected:
            raise RuntimeError(f"Unexpected {key}: {summary[key]} != {expected}")

    expected_rows = {
        "raw-data/query_split.csv": 5_161,
        "processed-results/tuning_grid_results.csv": 40,
        "processed-results/test_aggregate_metrics.csv": 6,
        "processed-results/test_per_query_metrics.csv": 24_774,
        "processed-results/statistical_tests.csv": 36,
        "processed-results/batching_benchmark_runs.csv": 10,
        "processed-results/batching_query_latencies.csv": 2_000,
        "processed-results/retail/batching_benchmark_runs.csv": 10,
        "processed-results/retail/batching_query_latencies.csv": 1_000,
    }
    for relative, expected in expected_rows.items():
        actual = row_count(PROJECT_DIR / relative)
        if actual != expected:
            raise RuntimeError(f"Unexpected rows in {relative}: {actual} != {expected}")

    evidence_manifest = json.loads(
        (PROJECT_DIR / "raw-results" / "ranking_evidence_manifest.json").read_text(encoding="utf-8")
    )
    if evidence_manifest["queries"] != 5_161 or evidence_manifest["feature_rows"] != 5_161_000:
        raise RuntimeError("Ranking evidence manifest counts are inconsistent")
    print("LARA retained evidence verification passed.")


if __name__ == "__main__":
    main()
