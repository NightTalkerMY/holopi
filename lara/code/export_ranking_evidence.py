"""Export a compact, shareable LARA ranking-evidence artifact and provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_SCORES = PROJECT_DIR / "raw-results" / "cross_encoder_scores.sqlite3"
DEFAULT_FEATURES = PROJECT_DIR / "raw-results" / "ranking_features.sqlite3"
DEFAULT_OUTPUT = PROJECT_DIR / "raw-results" / "lara-ranking-evidence.sqlite3"
DEFAULT_ARCHIVE = PROJECT_DIR / "raw-results" / "lara-ranking-evidence.sqlite3.zip"
DEFAULT_MANIFEST = PROJECT_DIR / "raw-results" / "ranking_evidence_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata(db: sqlite3.Connection) -> dict:
    return {
        key: json.loads(value)
        for key, value in db.execute("SELECT key,value FROM metadata ORDER BY key")
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment() -> dict:
    result = {
        "python": platform.python_version(),
        "operating_system": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in (
                "numpy", "scipy", "torch", "sentence-transformers",
                "transformers", "rank-bm25",
            )
        },
    }
    try:
        import torch

        result["cuda"] = torch.version.cuda
        result["cudnn"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        result["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except ImportError:
        result.update(cuda=None, cudnn=None, gpu=None)
    return result


def main() -> None:
    args = parse_args()
    for path in (args.scores, args.features):
        if not path.exists():
            raise FileNotFoundError(path)
    scores = sqlite3.connect(f"{args.scores.resolve().as_uri()}?mode=ro", uri=True)
    features = sqlite3.connect(f"{args.features.resolve().as_uri()}?mode=ro", uri=True)
    score_meta = metadata(scores)
    feature_meta = metadata(features)
    if score_meta.get("complete") is not True or feature_meta.get("complete") is not True:
        raise RuntimeError("Both source databases must be complete")
    expected_queries, expected_rows = 5_161, 5_161_000
    if scores.execute("SELECT COUNT(*) FROM queries").fetchone()[0] != expected_queries:
        raise RuntimeError("Unexpected query count in score database")
    if scores.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] != expected_rows:
        raise RuntimeError("Unexpected candidate count in score database")
    if features.execute("SELECT COUNT(*) FROM features").fetchone()[0] != expected_rows:
        raise RuntimeError("Unexpected feature-row count")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    out = sqlite3.connect(args.output)
    out.execute("PRAGMA journal_mode=DELETE")
    out.execute("PRAGMA synchronous=FULL")
    out.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
    out.execute(
        "CREATE TABLE queries (qid INTEGER PRIMARY KEY,split TEXT NOT NULL)"
    )
    out.execute(
        "CREATE TABLE features ("
        "qid INTEGER NOT NULL,pid INTEGER NOT NULL,source_rank INTEGER NOT NULL,"
        "relevance INTEGER NOT NULL,ce_score REAL NOT NULL,ce_rank INTEGER NOT NULL,"
        "bm25_score REAL NOT NULL,bm25_rank INTEGER NOT NULL,"
        "PRIMARY KEY(qid,source_rank),UNIQUE(qid,pid)) WITHOUT ROWID"
    )
    out.executemany(
        "INSERT INTO queries(qid,split) VALUES(?,?)",
        scores.execute("SELECT qid,split FROM queries ORDER BY qid"),
    )
    started = time.monotonic()
    batch: list[tuple] = []
    score_cursor = scores.execute(
        "SELECT qid,pid,source_rank,relevance,ce_score FROM candidates "
        "ORDER BY qid,source_rank"
    )
    feature_cursor = features.execute(
        "SELECT qid,source_rank,relevance,ce_score,ce_rank,bm25_score,bm25_rank "
        "FROM features ORDER BY qid,source_rank"
    )
    inserted = 0
    for score_row, feature_row in zip(score_cursor, feature_cursor):
        qid, pid, source_rank, relevance, ce_score = score_row
        fqid, frank, frelevance, fce, ce_rank, bm25_score, bm25_rank = feature_row
        if (qid, source_rank, relevance) != (fqid, frank, frelevance):
            raise RuntimeError(f"Source database alignment failed at {qid}/{source_rank}")
        if abs(float(ce_score) - float(fce)) > 1e-12:
            raise RuntimeError(f"CE score mismatch at {qid}/{source_rank}")
        batch.append(
            (qid, pid, source_rank, relevance, ce_score, ce_rank, bm25_score, bm25_rank)
        )
        if len(batch) == 20_000:
            out.executemany("INSERT INTO features VALUES(?,?,?,?,?,?,?,?)", batch)
            out.commit()
            inserted += len(batch)
            batch.clear()
            if inserted % 1_000_000 == 0:
                print(f"Exported {inserted:,}/{expected_rows:,} rows", flush=True)
    if batch:
        out.executemany("INSERT INTO features VALUES(?,?,?,?,?,?,?,?)", batch)
        inserted += len(batch)
    if inserted != expected_rows:
        raise RuntimeError(f"Exported {inserted:,} rows, expected {expected_rows:,}")
    relevant_counts = out.execute(
        "SELECT MIN(n),MAX(n) FROM ("
        "SELECT SUM(relevance) AS n FROM features GROUP BY qid)"
    ).fetchone()
    if relevant_counts != (1, 1):
        raise RuntimeError(f"Unexpected relevant counts: {relevant_counts}")
    provenance = {
        "schema_version": 1,
        "source_score_metadata": score_meta,
        "source_feature_metadata": feature_meta,
        "queries": expected_queries,
        "feature_rows": expected_rows,
        "passage_text_included": False,
        "environment": environment(),
        "export_seconds": time.monotonic() - started,
    }
    try:
        provenance["repository_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        provenance["repository_commit"] = None
    out.executemany(
        "INSERT INTO metadata(key,value) VALUES(?,?)",
        [(key, json.dumps(value, separators=(",", ":"))) for key, value in provenance.items()],
    )
    out.commit()
    out.execute("VACUUM")
    out.close()
    scores.close()
    features.close()

    if args.archive.exists():
        args.archive.unlink()
    with zipfile.ZipFile(args.archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(args.output, arcname=args.output.name)
    manifest = {
        **provenance,
        "artifact_file": args.output.name,
        "artifact_bytes": args.output.stat().st_size,
        "artifact_sha256": sha256(args.output),
        "archive_file": args.archive.name,
        "archive_bytes": args.archive.stat().st_size,
        "archive_sha256": sha256(args.archive),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
