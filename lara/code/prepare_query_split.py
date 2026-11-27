"""Create the reproducible LARA query manifest and tuning/test partition.

Eligibility reproduces the retained notebook: a query must have exactly 1,000
rows in top1000.dev and exactly one qrels-relevant passage among those rows.
The script stores query IDs only; it does not copy the public benchmark text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "query_split.json"
DEFAULT_OUTPUT = PROJECT_DIR / "raw-data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="MS MARCO top1000.dev")
    parser.add_argument("--qrels", type=Path, required=True, help="MS MARCO qrels.dev.tsv")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_qrels(path: Path) -> tuple[dict[int, set[int]], str]:
    relevant: defaultdict[int, set[int]] = defaultdict(set)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            fields = raw.decode("utf-8").rstrip("\r\n").split("\t")
            if len(fields) != 4:
                raise ValueError(f"Malformed qrels row {line_number}: expected 4 fields")
            qid, _unused, pid, relevance = map(int, fields)
            if relevance > 0:
                relevant[qid].add(pid)
    return dict(relevant), digest.hexdigest()


def scan_candidates(
    path: Path, relevant: dict[int, set[int]]
) -> tuple[dict[int, int], dict[int, int], str, int]:
    candidate_counts: defaultdict[int, int] = defaultdict(int)
    relevant_counts: defaultdict[int, int] = defaultdict(int)
    digest = hashlib.sha256()
    total_rows = 0
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            fields = raw.decode("utf-8").rstrip("\r\n").split("\t", 3)
            if len(fields) != 4:
                raise ValueError(f"Malformed candidate row {line_number}: expected 4 fields")
            qid = int(fields[0])
            pid = int(fields[1])
            candidate_counts[qid] += 1
            if pid in relevant.get(qid, ()):
                relevant_counts[qid] += 1
            total_rows += 1
            if total_rows % 1_000_000 == 0:
                print(f"Scanned {total_rows:,} candidate rows", flush=True)
    return dict(candidate_counts), dict(relevant_counts), digest.hexdigest(), total_rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    required_candidates = int(config["eligibility"]["required_candidate_count"])
    required_relevant = int(config["eligibility"]["required_relevant_candidates"])

    relevant, qrels_sha256 = read_qrels(args.qrels)
    candidate_counts, relevant_counts, candidates_sha256, total_rows = scan_candidates(
        args.candidates, relevant
    )

    audit_rows = []
    valid_qids = []
    for qid in sorted(candidate_counts):
        candidate_count = candidate_counts[qid]
        relevant_count = relevant_counts.get(qid, 0)
        eligible = (
            candidate_count == required_candidates
            and relevant_count == required_relevant
        )
        reasons = []
        if candidate_count != required_candidates:
            reasons.append(f"candidate_count_{candidate_count}")
        if relevant_count != required_relevant:
            reasons.append(f"relevant_count_{relevant_count}")
        audit_rows.append(
            {
                "qid": qid,
                "candidate_count": candidate_count,
                "relevant_candidate_count": relevant_count,
                "eligible": str(eligible).lower(),
                "exclusion_reason": ";".join(reasons),
            }
        )
        if eligible:
            valid_qids.append(qid)

    shuffled = list(valid_qids)
    seed = int(config["seed"])
    random.Random(seed).shuffle(shuffled)
    tuning_count = round(len(shuffled) * float(config["tuning_fraction"]))
    tuning = set(shuffled[:tuning_count])
    split_rows = [
        {"qid": qid, "split": "tuning" if qid in tuning else "test"}
        for qid in sorted(valid_qids)
    ]

    output = args.output_dir
    write_csv(
        output / "query_eligibility_audit.csv",
        audit_rows,
        ["qid", "candidate_count", "relevant_candidate_count", "eligible", "exclusion_reason"],
    )
    write_csv(output / "query_split.csv", split_rows, ["qid", "split"])
    write_csv(
        output / "valid_queries.csv",
        [{"qid": qid} for qid in sorted(valid_qids)],
        ["qid"],
    )

    summary = {
        "schema_version": 1,
        "candidate_file": args.candidates.name,
        "candidate_file_sha256": candidates_sha256,
        "qrels_file": args.qrels.name,
        "qrels_file_sha256": qrels_sha256,
        "candidate_rows": total_rows,
        "candidate_queries": len(candidate_counts),
        "eligible_queries": len(valid_qids),
        "excluded_queries": len(candidate_counts) - len(valid_qids),
        "tuning_queries": tuning_count,
        "test_queries": len(valid_qids) - tuning_count,
        "seed": seed,
        "tuning_fraction": float(config["tuning_fraction"]),
        "required_candidate_count": required_candidates,
        "required_relevant_candidates": required_relevant,
        "local_cross_encoder_training": False,
    }
    (output / "query_filter_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
