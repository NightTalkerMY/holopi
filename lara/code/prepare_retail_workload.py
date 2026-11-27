"""Build the fixed, public Retail QnA efficiency workload."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sqlite3
import urllib.request
from pathlib import Path


# `sys.maxsize` overflows the signed C long used by the Windows csv module.
# Ten million characters is safely above the largest field in the pinned file.
csv.field_size_limit(10_000_000)
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "retail_workload.json"
DEFAULT_SOURCE = PROJECT_DIR / "raw-data" / "external" / "bitext-retail-ecommerce.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "raw-data" / "retail_workload.sqlite3"
DEFAULT_MANIFEST = PROJECT_DIR / "raw-data" / "retail_workload_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def workload_content_sha256(query_rows: list[dict], passages: list[str]) -> str:
    """Hash logical workload content independently of SQLite serialization."""
    payload = {
        "queries": [row["query"] for row in query_rows],
        "passages": passages,
        "candidate_policy": "all passages for every query",
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def reservoir(rows: list[dict], item: dict, seen: int, size: int, rng: random.Random) -> None:
    if len(rows) < size:
        rows.append(item)
        return
    replacement = rng.randrange(seen)
    if replacement < size:
        rows[replacement] = item


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.source_csv.parent.mkdir(parents=True, exist_ok=True)
    if not args.source_csv.exists():
        if args.no_download:
            raise FileNotFoundError(args.source_csv)
        print(f"Downloading pinned Bitext source to {args.source_csv}", flush=True)
        urllib.request.urlretrieve(config["dataset_url"], args.source_csv)
    actual_hash = sha256(args.source_csv)
    if actual_hash != config["dataset_sha256"]:
        raise RuntimeError(
            f"Dataset hash mismatch: {actual_hash} != {config['dataset_sha256']}"
        )

    query_rng = random.Random(int(config["seed"]))
    passage_rng = random.Random(int(config["seed"]) + 1)
    query_rows: list[dict] = []
    passage_rows: list[dict] = []
    valid_rows = 0
    with args.source_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            query = row[config["query_field"]].strip()
            passage = row[config["passage_field"]].strip()
            if not query or not passage:
                continue
            valid_rows += 1
            item = {"query": query, "passage": passage}
            reservoir(query_rows, item, valid_rows, int(config["queries"]), query_rng)
            reservoir(passage_rows, item, valid_rows, int(config["passages"]), passage_rng)
    if len(query_rows) != int(config["queries"]):
        raise RuntimeError("The source does not contain enough valid query rows")

    # Every selected query's associated response is retained as a candidate.
    passages: list[str] = []
    seen_passages: set[str] = set()
    for row in [*query_rows, *passage_rows]:
        passage = row["passage"]
        if passage not in seen_passages:
            seen_passages.add(passage)
            passages.append(passage)
        if len(passages) == int(config["passages"]):
            break
    if len(passages) != int(config["passages"]):
        raise RuntimeError("The source does not contain enough unique passages")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    db = sqlite3.connect(args.output)
    db.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE queries (
            qid INTEGER PRIMARY KEY, split TEXT NOT NULL, query_text TEXT NOT NULL
        );
        CREATE TABLE candidates (
            qid INTEGER NOT NULL, pid TEXT NOT NULL, source_rank INTEGER NOT NULL,
            relevance INTEGER NOT NULL, passage_text TEXT NOT NULL,
            ce_score REAL, PRIMARY KEY(qid,pid)
        );
        CREATE INDEX candidates_qid_rank ON candidates(qid,source_rank);
        """
    )
    passage_ids = {
        passage: f"RETP{index:04d}" for index, passage in enumerate(passages, 1)
    }
    for qid, row in enumerate(query_rows, 1):
        db.execute(
            "INSERT INTO queries(qid,split,query_text) VALUES(?,?,?)",
            (qid, "test", row["query"]),
        )
        for rank, passage in enumerate(passages, 1):
            db.execute(
                "INSERT INTO candidates(qid,pid,source_rank,relevance,passage_text,ce_score) "
                "VALUES(?,?,?,?,?,NULL)",
                (qid, passage_ids[passage], rank, int(passage == row["passage"]), passage),
            )
    metadata = {
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "dataset_sha256": actual_hash,
        "license": config["license"],
        "seed": int(config["seed"]),
        "source_valid_rows": valid_rows,
        "queries": len(query_rows),
        "passages": len(passages),
        "pairs": len(query_rows) * len(passages),
        "candidate_policy": config["candidate_policy"],
        "workload_content_sha256": workload_content_sha256(query_rows, passages),
    }
    db.executemany(
        "INSERT INTO metadata(key,value) VALUES(?,?)",
        [(key, json.dumps(value)) for key, value in metadata.items()],
    )
    db.commit()
    db.close()
    # This byte-level hash can vary with the SQLite library/platform. Use the
    # content hash above when verifying that two generated workloads are equal.
    metadata["workload_sqlite_sha256"] = sha256(args.output)
    metadata["workload_file"] = args.output.name
    args.manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
