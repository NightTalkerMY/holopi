"""Build lexical features, tune rankers, and evaluate the held-out LARA split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from scipy.stats import friedmanchisquare, wilcoxon


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_SCORES = PROJECT_DIR / "raw-results" / "cross_encoder_scores.sqlite3"
DEFAULT_FEATURES = PROJECT_DIR / "raw-results" / "ranking_features.sqlite3"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "ranking_evaluation.json"
DEFAULT_OUTPUT = PROJECT_DIR / "processed-results"
TOKEN_PATTERN = re.compile(r"\w+")
BASE_METHODS = ["source_bm25", "local_bm25", "cross_encoder"]
FINAL_METHODS = [*BASE_METHODS, "rrf", "score_interpolation", "lara"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def connect_features(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS features (
            qid INTEGER NOT NULL,
            source_rank INTEGER NOT NULL,
            relevance INTEGER NOT NULL,
            ce_score REAL NOT NULL,
            ce_rank INTEGER NOT NULL,
            bm25_score REAL NOT NULL,
            bm25_rank INTEGER NOT NULL,
            PRIMARY KEY(qid, source_rank)
        );
        CREATE TABLE IF NOT EXISTS completed_queries (
            qid INTEGER PRIMARY KEY
        );
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    return db


def set_meta(db: sqlite3.Connection, key: str, value) -> None:
    db.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value, separators=(",", ":"))),
    )


def get_meta(db: sqlite3.Connection, key: str, default=None):
    row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return default if row is None else json.loads(row[0])


def descending_ranks(scores: np.ndarray, source_ranks: np.ndarray) -> np.ndarray:
    order = np.lexsort((source_ranks, -scores))
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


def feature_status(db: sqlite3.Connection) -> dict:
    return {
        "complete": get_meta(db, "complete", False),
        "completed_queries": db.execute("SELECT COUNT(*) FROM completed_queries").fetchone()[0],
        "feature_rows": db.execute("SELECT COUNT(*) FROM features").fetchone()[0],
        "elapsed_seconds": get_meta(db, "elapsed_seconds", 0.0),
    }


def build_features(scores: sqlite3.Connection, features: sqlite3.Connection) -> None:
    score_complete = scores.execute(
        "SELECT value FROM metadata WHERE key='complete'"
    ).fetchone()
    if score_complete is None or json.loads(score_complete[0]) is not True:
        raise RuntimeError("Cross-encoder score database is not complete")
    if get_meta(features, "complete", False):
        return
    completed = {row[0] for row in features.execute("SELECT qid FROM completed_queries")}
    query_rows = scores.execute("SELECT qid,query_text FROM queries ORDER BY qid").fetchall()
    started = time.monotonic()
    elapsed_before = float(get_meta(features, "elapsed_seconds", 0.0))
    for index, (qid, query_text) in enumerate(query_rows, 1):
        if qid in completed:
            continue
        rows = scores.execute(
            "SELECT source_rank,relevance,passage_text,ce_score "
            "FROM candidates WHERE qid=? ORDER BY source_rank",
            (qid,),
        ).fetchall()
        if len(rows) != 1000:
            raise RuntimeError(f"Expected 1,000 candidates for qid {qid}, found {len(rows)}")
        source_rank = np.asarray([row[0] for row in rows], dtype=np.int32)
        relevance = np.asarray([row[1] for row in rows], dtype=np.int8)
        ce_score = np.asarray([row[3] for row in rows], dtype=np.float64)
        corpus = [tokenize(row[2]) for row in rows]
        bm25_score = np.asarray(BM25Okapi(corpus).get_scores(tokenize(query_text)), dtype=np.float64)
        ce_rank = descending_ranks(ce_score, source_rank)
        bm25_rank = descending_ranks(bm25_score, source_rank)
        with features:
            features.executemany(
                "INSERT INTO features(qid,source_rank,relevance,ce_score,ce_rank,bm25_score,bm25_rank) "
                "VALUES(?,?,?,?,?,?,?)",
                [
                    (
                        int(qid), int(sr), int(rel), float(ce), int(cr), float(bm), int(br)
                    )
                    for sr, rel, ce, cr, bm, br in zip(
                        source_rank, relevance, ce_score, ce_rank, bm25_score, bm25_rank
                    )
                ],
            )
            features.execute("INSERT INTO completed_queries(qid) VALUES(?)", (qid,))
            set_meta(features, "elapsed_seconds", elapsed_before + time.monotonic() - started)
        if index % 100 == 0:
            print(f"Lexical features: {index:,}/{len(query_rows):,} queries", flush=True)
    total = features.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    completed_total = features.execute("SELECT COUNT(*) FROM completed_queries").fetchone()[0]
    if total != 5_161_000 or completed_total != 5_161:
        raise RuntimeError(f"Feature completeness failed: rows={total}, queries={completed_total}")
    with features:
        set_meta(features, "complete", True)
    features.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def rank_of_relevant(scores: np.ndarray, source_ranks: np.ndarray, relevant_index: int) -> int:
    relevant_score = scores[relevant_index]
    relevant_source = source_ranks[relevant_index]
    return int(
        1
        + np.sum(scores > relevant_score)
        + np.sum((scores == relevant_score) & (source_ranks < relevant_source))
    )


def query_metrics(rank: int) -> dict[str, float]:
    return {
        "MRR@10": 1.0 / rank if rank <= 10 else 0.0,
        "MRR@100": 1.0 / rank if rank <= 100 else 0.0,
        "NDCG@10": 1.0 / math.log2(rank + 1) if rank <= 10 else 0.0,
        "NDCG@100": 1.0 / math.log2(rank + 1) if rank <= 100 else 0.0,
        "Recall@10": float(rank <= 10),
        "Recall@100": float(rank <= 100),
    }


def minmax(values: np.ndarray) -> np.ndarray:
    low = float(values.min())
    high = float(values.max())
    return (values - low) / (high - low + 1e-12)


def load_query_features(
    features: sqlite3.Connection, qids: list[int]
) -> dict[int, dict[str, np.ndarray | int]]:
    output = {}
    for index, qid in enumerate(qids, 1):
        rows = features.execute(
            "SELECT source_rank,relevance,ce_score,ce_rank,bm25_score,bm25_rank "
            "FROM features WHERE qid=? ORDER BY source_rank",
            (qid,),
        ).fetchall()
        values = np.asarray(rows, dtype=np.float64)
        relevant = np.flatnonzero(values[:, 1] == 1)
        if len(relevant) != 1:
            raise RuntimeError(f"Expected one relevant candidate for qid {qid}")
        output[qid] = {
            "source_rank": values[:, 0].astype(np.int32),
            "relevant_index": int(relevant[0]),
            "ce_score": values[:, 2],
            "ce_rank": values[:, 3].astype(np.int32),
            "bm25_score": values[:, 4],
            "bm25_rank": values[:, 5].astype(np.int32),
        }
        if index % 1000 == 0:
            print(f"Loaded {index:,}/{len(qids):,} query feature sets", flush=True)
    return output


def method_rank(data: dict, method: str, parameter: float | int | None = None) -> int:
    rel = data["relevant_index"]
    if method == "source_bm25":
        return int(data["source_rank"][rel])
    if method == "local_bm25":
        return int(data["bm25_rank"][rel])
    if method == "cross_encoder":
        return int(data["ce_rank"][rel])
    if method == "lara":
        scores = data["ce_score"] + float(parameter) / data["bm25_rank"]
    elif method == "score_interpolation":
        alpha = float(parameter)
        scores = (1.0 - alpha) * minmax(data["ce_score"]) + alpha * minmax(data["bm25_score"])
    elif method == "rrf":
        k = float(parameter)
        scores = 1.0 / (k + data["ce_rank"]) + 1.0 / (k + data["bm25_rank"])
    else:
        raise ValueError(method)
    return rank_of_relevant(scores, data["source_rank"], rel)


def aggregate(ranks: list[int]) -> dict[str, float]:
    metrics = [query_metrics(rank) for rank in ranks]
    return {name: float(np.mean([row[name] for row in metrics])) for name in metrics[0]}


def choose_parameter(data: dict[int, dict], method: str, grid: list) -> tuple[float | int, list[dict]]:
    reports = []
    for parameter in grid:
        ranks = [method_rank(row, method, parameter) for row in data.values()]
        metrics = aggregate(ranks)
        reports.append({"method": method, "parameter": parameter, **metrics})
    # Primary MRR@10, then NDCG@10, then the smaller parameter.
    best = max(reports, key=lambda row: (row["MRR@10"], row["NDCG@10"], -float(row["parameter"])))
    return best["parameter"], reports


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm(probabilities: list[float]) -> list[float]:
    order = sorted(range(len(probabilities)), key=probabilities.__getitem__)
    adjusted = [1.0] * len(probabilities)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(probabilities) - rank) * probabilities[index]))
        adjusted[index] = running
    return adjusted


def evaluate(scores: sqlite3.Connection, features: sqlite3.Connection, config: dict, output: Path) -> None:
    split_rows = scores.execute("SELECT qid,split FROM queries ORDER BY qid").fetchall()
    tuning_qids = [qid for qid, split in split_rows if split == "tuning"]
    test_qids = [qid for qid, split in split_rows if split == "test"]
    tuning = load_query_features(features, tuning_qids)
    selected = {}
    tuning_reports = []
    for method, grid_name in (
        ("lara", "lara_alpha_grid"),
        ("score_interpolation", "interpolation_alpha_grid"),
        ("rrf", "rrf_k_grid"),
    ):
        parameter, reports = choose_parameter(tuning, method, config[grid_name])
        selected[method] = parameter
        tuning_reports.extend(reports)
        print(f"Selected {method} parameter: {parameter}")
    write_csv(output / "tuning_grid_results.csv", tuning_reports)

    test = load_query_features(features, test_qids)
    per_query = []
    metric_vectors: dict[str, dict[str, list[float]]] = {
        metric: {method: [] for method in FINAL_METHODS}
        for metric in query_metrics(1)
    }
    aggregate_rows = []
    for method in FINAL_METHODS:
        parameter = selected.get(method)
        ranks = []
        for qid, row in test.items():
            rank = method_rank(row, method, parameter)
            ranks.append(rank)
            metrics = query_metrics(rank)
            per_query.append({"qid": qid, "method": method, "parameter": "" if parameter is None else parameter, "relevant_rank": rank, **metrics})
            for metric, value in metrics.items():
                metric_vectors[metric][method].append(value)
        aggregate_rows.append({"split": "test", "method": method, "parameter": "" if parameter is None else parameter, **aggregate(ranks)})
    write_csv(output / "test_per_query_metrics.csv", per_query)
    write_csv(output / "test_aggregate_metrics.csv", aggregate_rows)

    tests = []
    for metric, vectors in metric_vectors.items():
        statistic, probability = friedmanchisquare(*(vectors[method] for method in FINAL_METHODS))
        tests.append({"metric": metric, "test": "Friedman", "comparison": "all_methods", "n": len(test_qids), "statistic": statistic, "p_value": probability, "p_holm": "", "wins": "", "ties": "", "losses": "", "median_lara_minus_comparator": ""})
        pair_rows = []
        probabilities = []
        lara = np.asarray(vectors["lara"])
        for comparator in [method for method in FINAL_METHODS if method != "lara"]:
            other = np.asarray(vectors[comparator])
            difference = lara - other
            if np.all(difference == 0):
                stat, p_value = 0.0, 1.0
            else:
                result = wilcoxon(lara, other, zero_method="wilcox", alternative="two-sided", method="approx")
                stat, p_value = float(result.statistic), float(result.pvalue)
            probabilities.append(p_value)
            pair_rows.append({"metric": metric, "test": "Wilcoxon_signed_rank_approx", "comparison": f"lara_vs_{comparator}", "n": len(test_qids), "statistic": stat, "p_value": p_value, "p_holm": "", "wins": int(np.sum(difference > 0)), "ties": int(np.sum(difference == 0)), "losses": int(np.sum(difference < 0)), "median_lara_minus_comparator": float(np.median(difference))})
        for row, adjusted in zip(pair_rows, holm(probabilities)):
            row["p_holm"] = adjusted
        tests.extend(pair_rows)
    write_csv(output / "statistical_tests.csv", tests)
    summary = {
        "tuning_queries": len(tuning_qids),
        "test_queries": len(test_qids),
        "selected_parameters": selected,
        "selection_metric": config["selection_metric"],
        "methods": FINAL_METHODS,
        "score_database": "raw-results/cross_encoder_scores.sqlite3",
        "feature_database": "raw-results/ranking_features.sqlite3",
    }
    (output / "EVALUATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not args.scores.exists():
        raise FileNotFoundError(args.scores)
    scores = sqlite3.connect(f"{args.scores.resolve().as_uri()}?mode=ro", uri=True)
    features = connect_features(args.features)
    if args.status_only:
        print(json.dumps(feature_status(features), indent=2))
        return
    config = json.loads(args.config.read_text(encoding="utf-8"))
    build_features(scores, features)
    evaluate(scores, features, config, args.output_dir)
    print(json.dumps(feature_status(features), indent=2))
    print(f"Saved final ranking outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
