"""Resumably score every eligible MS MARCO query-passage pair.

Scores and source text are stored in SQLite so later rank anchoring, BM25
rescoring and paired analysis do not require another cross-encoder pass. The
input byte offset and per-query source ranks are committed atomically with each
GPU batch, making the run safe to resume after interruption.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import random
import sqlite3
import sys
import time
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "cross_encoder_scoring.json"
DEFAULT_SPLIT = PROJECT_DIR / "raw-data" / "query_split.csv"
DEFAULT_SUMMARY = PROJECT_DIR / "raw-data" / "query_filter_summary.json"
DEFAULT_OUTPUT = PROJECT_DIR / "raw-results" / "cross_encoder_scores.sqlite3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--filter-summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, help="Override batch size; safe when resuming")
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def read_split(path: Path) -> dict[int, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    split = {int(row["qid"]): row["split"] for row in rows}
    if len(split) != 5161:
        raise RuntimeError(f"Expected 5,161 split queries, found {len(split):,}")
    return split


def read_relevant(path: Path) -> dict[int, set[int]]:
    relevant: dict[int, set[int]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 4:
                raise ValueError(f"Malformed qrels row {line_number}")
            qid, _unused, pid, judgement = map(int, fields)
            if judgement > 0:
                relevant.setdefault(qid, set()).add(pid)
    return relevant


def reconstruct_rank_counts(
    path: Path, byte_offset: int, eligible_qids: set[int]
) -> dict[int, int]:
    """Reconstruct small per-query counters when resuming a partial scan."""
    counts: dict[int, int] = {}
    if byte_offset == 0:
        return counts
    print("Reconstructing source ranks up to the saved byte offset ...", flush=True)
    with path.open("rb") as stream:
        while stream.tell() < byte_offset:
            raw = stream.readline()
            if not raw:
                raise RuntimeError("Saved byte offset exceeds the candidate file")
            qid = int(raw.split(b"\t", 1)[0])
            if qid in eligible_qids:
                counts[qid] = counts.get(qid, 0) + 1
        if stream.tell() != byte_offset:
            raise RuntimeError("Saved byte offset is not aligned to a source row")
    return counts


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("PRAGMA synchronous=FULL")
    database.execute("PRAGMA temp_store=MEMORY")
    database.execute("PRAGMA foreign_keys=ON")
    database.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS queries (
            qid INTEGER PRIMARY KEY,
            split TEXT NOT NULL,
            query_text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS candidates (
            qid INTEGER NOT NULL,
            pid INTEGER NOT NULL,
            source_rank INTEGER NOT NULL,
            relevance INTEGER NOT NULL,
            passage_text TEXT NOT NULL,
            ce_score REAL NOT NULL,
            PRIMARY KEY (qid, source_rank),
            FOREIGN KEY (qid) REFERENCES queries(qid)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS candidates_qid_pid
            ON candidates(qid, pid);
        """
    )
    return database


def get_meta(database: sqlite3.Connection, key: str, default=None):
    row = database.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return default if row is None else json.loads(row[0])


def set_meta(database: sqlite3.Connection, key: str, value) -> None:
    database.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value, separators=(",", ":"))),
    )


def status(database: sqlite3.Connection) -> dict:
    return {
        "complete": get_meta(database, "complete", False),
        "input_line": get_meta(database, "input_line", 0),
        "input_byte_offset": get_meta(database, "input_byte_offset", 0),
        "scored_pairs": database.execute("SELECT COUNT(*) FROM candidates").fetchone()[0],
        "scored_queries": database.execute("SELECT COUNT(*) FROM queries").fetchone()[0],
        "model_name": get_meta(database, "model_name"),
        "model_revision": get_meta(database, "model_revision"),
        "batch_size_last_used": get_meta(database, "batch_size_last_used"),
        "elapsed_seconds": get_meta(database, "elapsed_seconds", 0.0),
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    split = read_split(args.split)
    database = connect(args.output)
    if args.status_only:
        print(json.dumps(status(database), indent=2))
        return

    filter_summary = json.loads(args.filter_summary.read_text(encoding="utf-8"))
    expected_candidate_hash = filter_summary["candidate_file_sha256"]
    expected_qrels_hash = filter_summary["qrels_file_sha256"]
    for key, expected in (
        ("candidate_file_sha256", expected_candidate_hash),
        ("qrels_file_sha256", expected_qrels_hash),
    ):
        existing = get_meta(database, key)
        if existing is not None and existing != expected:
            raise RuntimeError(f"Cannot resume: {key} changed")

    model_name = config["model_name"]
    requested_revision = config["model_revision"]
    existing_model = get_meta(database, "model_name")
    if existing_model is not None and existing_model != model_name:
        raise RuntimeError(f"Cannot resume with a different model: {existing_model}")
    existing_revision = get_meta(database, "model_revision")
    if existing_revision is not None and existing_revision != requested_revision:
        raise RuntimeError(
            f"Cannot resume with model revision {existing_revision}; "
            f"expected {requested_revision}"
        )
    if get_meta(database, "complete", False):
        print(json.dumps(status(database), indent=2))
        print("Scoring is already complete.")
        return

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    batch_size = args.batch_size or int(config["batch_size"])
    if batch_size <= 0:
        raise ValueError("batch size must be positive")

    print(f"Loading {model_name} on {device} ...", flush=True)
    model = CrossEncoder(
        model_name,
        revision=requested_revision,
        max_length=int(config["maximum_sequence_length"]),
        device=device,
    )
    try:
        from huggingface_hub import model_info

        model_revision = model_info(model_name, revision=requested_revision).sha
        if model_revision != requested_revision:
            raise RuntimeError(
                f"Resolved model revision {model_revision} differs from {requested_revision}"
            )
    except Exception as error:  # Network metadata is useful but not required.
        model_revision = f"unavailable:{type(error).__name__}"

    relevant = read_relevant(args.qrels)
    byte_offset = int(get_meta(database, "input_byte_offset", 0))
    input_line = int(get_meta(database, "input_line", 0))
    rank_counts = reconstruct_rank_counts(args.candidates, byte_offset, set(split))
    elapsed_before = float(get_meta(database, "elapsed_seconds", 0.0))

    with database:
        set_meta(database, "candidate_file_sha256", expected_candidate_hash)
        set_meta(database, "qrels_file_sha256", expected_qrels_hash)
        set_meta(database, "model_name", model_name)
        set_meta(database, "model_revision", model_revision)
        set_meta(database, "maximum_sequence_length", int(config["maximum_sequence_length"]))
        set_meta(database, "seed", seed)
        set_meta(database, "torch_version", torch.__version__)
        set_meta(database, "sentence_transformers_version", package_version("sentence-transformers"))
        set_meta(database, "transformers_version", package_version("transformers"))
        set_meta(database, "python_version", sys.version)
        set_meta(database, "device_name", torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
        set_meta(database, "complete", False)

    batch: list[dict] = []
    started = time.monotonic()
    last_report = started

    def commit_batch(current_offset: int, current_line: int) -> None:
        nonlocal batch, last_report
        if not batch:
            return
        pairs = [(row["query"], row["passage"]) for row in batch]
        predictions = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        predictions = np.asarray(predictions).reshape(-1)
        if len(predictions) != len(batch):
            raise RuntimeError("Prediction count does not match input batch")
        elapsed_total = elapsed_before + (time.monotonic() - started)
        with database:
            database.executemany(
                "INSERT OR IGNORE INTO queries(qid,split,query_text) VALUES(?,?,?)",
                [(row["qid"], row["split"], row["query"]) for row in batch],
            )
            database.executemany(
                "INSERT INTO candidates(qid,pid,source_rank,relevance,passage_text,ce_score) "
                "VALUES(?,?,?,?,?,?)",
                [
                    (
                        row["qid"], row["pid"], row["source_rank"], row["relevance"],
                        row["passage"], float(score),
                    )
                    for row, score in zip(batch, predictions)
                ],
            )
            set_meta(database, "input_byte_offset", current_offset)
            set_meta(database, "input_line", current_line)
            set_meta(database, "batch_size_last_used", batch_size)
            set_meta(database, "elapsed_seconds", elapsed_total)
        batch = []
        now = time.monotonic()
        if now - last_report >= 10:
            current_status = status(database)
            rate = current_status["scored_pairs"] / max(elapsed_total, 1e-9)
            print(
                f"Scored {current_status['scored_pairs']:,}/5,161,000 pairs "
                f"({rate:,.1f} pairs/s); source line {current_line:,}",
                flush=True,
            )
            last_report = now

    try:
        with args.candidates.open("rb") as stream:
            stream.seek(byte_offset)
            while True:
                raw = stream.readline()
                if not raw:
                    break
                input_line += 1
                fields = raw.decode("utf-8").rstrip("\r\n").split("\t", 3)
                if len(fields) != 4:
                    raise ValueError(f"Malformed candidate row {input_line}")
                qid = int(fields[0])
                if qid not in split:
                    continue
                pid = int(fields[1])
                rank_counts[qid] = rank_counts.get(qid, 0) + 1
                batch.append(
                    {
                        "qid": qid,
                        "pid": pid,
                        "source_rank": rank_counts[qid],
                        "split": split[qid],
                        "relevance": int(pid in relevant.get(qid, ())),
                        "query": fields[2],
                        "passage": fields[3],
                    }
                )
                if len(batch) >= batch_size:
                    commit_batch(stream.tell(), input_line)
            commit_batch(stream.tell(), input_line)
        bad_counts = database.execute(
            "SELECT COUNT(*) FROM (SELECT qid,COUNT(*) AS n FROM candidates GROUP BY qid HAVING n != 1000)"
        ).fetchone()[0]
        total = database.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        query_total = database.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
        if total != 5_161_000 or query_total != 5_161 or bad_counts != 0:
            raise RuntimeError(
                f"Completeness check failed: pairs={total}, queries={query_total}, bad_counts={bad_counts}"
            )
        with database:
            set_meta(database, "complete", True)
            set_meta(database, "completed_unix_time", time.time())
        database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        print(json.dumps(status(database), indent=2))
    except torch.cuda.OutOfMemoryError:
        print(
            f"CUDA out of memory at batch size {batch_size}. The last committed batch is safe. "
            "Resume with --batch-size 64 (or 32).",
            file=sys.stderr,
        )
        raise
    finally:
        database.close()


if __name__ == "__main__":
    main()
