"""Explore a scale-aware guarded LARA anchor on tuning queries only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
from pathlib import Path

import numpy as np


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_SCORES = PROJECT_DIR / "raw-results" / "cross_encoder_scores.sqlite3"
DEFAULT_FEATURES = PROJECT_DIR / "raw-results" / "ranking_features.sqlite3"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "guarded_anchor_exploration.json"
DEFAULT_OUTPUT = PROJECT_DIR / "processed-results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def rank_of_relevant(scores: np.ndarray, source_ranks: np.ndarray, relevant_index: int) -> int:
    relevant_score = scores[relevant_index]
    relevant_source = source_ranks[relevant_index]
    return int(
        1
        + np.sum(scores > relevant_score)
        + np.sum((scores == relevant_score) & (source_ranks < relevant_source))
    )


def metrics(rank: int) -> tuple[float, float, float]:
    return (
        1.0 / rank if rank <= 10 else 0.0,
        1.0 / math.log2(rank + 1) if rank <= 10 else 0.0,
        float(rank <= 10),
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_tuning_data(
    scores: sqlite3.Connection, features: sqlite3.Connection
) -> dict[int, dict]:
    qids = [
        row[0]
        for row in scores.execute(
            "SELECT qid FROM queries WHERE split='tuning' ORDER BY qid"
        )
    ]
    if len(qids) != 1032:
        raise RuntimeError(f"Expected 1,032 tuning queries, found {len(qids)}")
    data = {}
    for index, qid in enumerate(qids, 1):
        rows = features.execute(
            "SELECT source_rank,relevance,ce_score,ce_rank,bm25_rank "
            "FROM features WHERE qid=? ORDER BY source_rank",
            (qid,),
        ).fetchall()
        if len(rows) != 1000:
            raise RuntimeError(f"Incomplete features for tuning qid {qid}")
        values = np.asarray(rows, dtype=np.float64)
        relevant = np.flatnonzero(values[:, 1] == 1)
        if len(relevant) != 1:
            raise RuntimeError(f"Expected one relevant passage for tuning qid {qid}")
        data[qid] = {
            "source_rank": values[:, 0].astype(np.int32),
            "relevant_index": int(relevant[0]),
            "ce_score": values[:, 2],
            "ce_rank": values[:, 3].astype(np.int32),
            "bm25_rank": values[:, 4].astype(np.int32),
            "ce_std": float(np.std(values[:, 2])),
        }
        if index % 250 == 0:
            print(f"Loaded {index:,}/{len(qids):,} tuning queries", flush=True)
    return data


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    scores = sqlite3.connect(f"{args.scores.resolve().as_uri()}?mode=ro", uri=True)
    features = sqlite3.connect(f"{args.features.resolve().as_uri()}?mode=ro", uri=True)
    data = load_tuning_data(scores, features)

    qids = sorted(data)
    random.Random(int(config["seed"])).shuffle(qids)
    folds = int(config["folds"])
    fold_of = {qid: index % folds for index, qid in enumerate(qids)}

    baseline = {}
    for qid, row in data.items():
        rank = int(row["ce_rank"][row["relevant_index"]])
        baseline[qid] = {"rank": rank, "metrics": metrics(rank)}

    fold_rows = []
    grid_rows = []
    for alpha in config["alpha_grid"]:
        for top_k in config["bm25_top_k_grid"]:
            for top_m in config["ce_top_m_grid"]:
                results = {}
                for qid, row in data.items():
                    eligible = (row["bm25_rank"] <= int(top_k)) & (
                        row["ce_rank"] <= int(top_m)
                    )
                    boost = (
                        eligible.astype(np.float64)
                        * float(alpha)
                        * row["ce_std"]
                        / row["bm25_rank"]
                    )
                    guarded_scores = row["ce_score"] + boost
                    rank = rank_of_relevant(
                        guarded_scores, row["source_rank"], row["relevant_index"]
                    )
                    results[qid] = {"rank": rank, "metrics": metrics(rank)}

                positive_folds = 0
                all_differences = []
                all_rank_differences = []
                for fold in range(folds):
                    members = [qid for qid in qids if fold_of[qid] == fold]
                    base_values = np.asarray([baseline[qid]["metrics"] for qid in members])
                    guarded_values = np.asarray([results[qid]["metrics"] for qid in members])
                    deltas = guarded_values.mean(axis=0) - base_values.mean(axis=0)
                    if deltas[0] > 0:
                        positive_folds += 1
                    fold_rows.append(
                        {
                            "alpha": alpha,
                            "bm25_top_k": top_k,
                            "ce_top_m": top_m,
                            "fold": fold,
                            "queries": len(members),
                            "mrr10_delta": deltas[0],
                            "ndcg10_delta": deltas[1],
                            "recall10_delta": deltas[2],
                        }
                    )
                    all_differences.extend(
                        guarded_values[:, 0] - base_values[:, 0]
                    )
                    all_rank_differences.extend(
                        baseline[qid]["rank"] - results[qid]["rank"]
                        for qid in members
                    )

                differences = np.asarray(all_differences)
                rank_differences = np.asarray(all_rank_differences)
                base_all = np.asarray([baseline[qid]["metrics"] for qid in qids])
                guarded_all = np.asarray([results[qid]["metrics"] for qid in qids])
                overall_delta = guarded_all.mean(axis=0) - base_all.mean(axis=0)
                wins = int(np.sum(differences > 0))
                ties = int(np.sum(differences == 0))
                losses = int(np.sum(differences < 0))
                eligible = (
                    positive_folds >= int(config["minimum_positive_folds"])
                    and overall_delta[2] >= float(config["minimum_recall_delta"])
                    and (
                        not config["require_more_wins_than_losses"]
                        or wins > losses
                    )
                )
                grid_rows.append(
                    {
                        "alpha": alpha,
                        "bm25_top_k": top_k,
                        "ce_top_m": top_m,
                        "positive_mrr_folds": positive_folds,
                        "mrr10_delta": overall_delta[0],
                        "ndcg10_delta": overall_delta[1],
                        "recall10_delta": overall_delta[2],
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "mean_relevant_rank_improvement": float(rank_differences.mean()),
                        "passes_stability_criteria": str(eligible).lower(),
                    }
                )

    passing = [row for row in grid_rows if row["passes_stability_criteria"] == "true"]
    selected = None
    if passing:
        selected = max(
            passing,
            key=lambda row: (
                row["mrr10_delta"],
                row["ndcg10_delta"],
                -float(row["alpha"]),
                -int(row["bm25_top_k"]),
                -int(row["ce_top_m"]),
            ),
        )

    write_csv(args.output_dir / "guarded_anchor_cv_grid.csv", grid_rows)
    write_csv(args.output_dir / "guarded_anchor_fold_results.csv", fold_rows)
    summary = {
        "scope": config["scope"],
        "tuning_queries": len(qids),
        "folds": folds,
        "configurations": len(grid_rows),
        "passing_configurations": len(passing),
        "selected_configuration": selected,
        "test_queries_accessed": 0,
    }
    (args.output_dir / "GUARDED_ANCHOR_EXPLORATION.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
