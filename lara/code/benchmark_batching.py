"""Repeated, resumable standard-versus-length-sorted LARA benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sentence_transformers import CrossEncoder


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_SCORES = PROJECT_DIR / "raw-results" / "cross_encoder_scores.sqlite3"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "batching_benchmark.json"
DEFAULT_OUTPUT = PROJECT_DIR / "processed-results"
RUN_FIELDS = [
    "repeat", "method", "queries", "pairs", "batches", "actual_tokens",
    "padding_tokens", "padding_waste_percent", "attention_mflops_per_batch",
    "wall_seconds", "tokens_per_second", "peak_vram_gb",
]
LATENCY_FIELDS = ["repeat", "method", "qid", "latency_ms"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def append_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def remove_incomplete_latency_rows(
    path: Path, repeat: int, method: str
) -> None:
    """Remove an orphan latency block before safely rerunning it."""
    rows = read_csv(path)
    retained = [
        row for row in rows
        if not (int(row["repeat"]) == repeat and row["method"] == method)
    ]
    if len(retained) == len(rows):
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LATENCY_FIELDS)
        writer.writeheader()
        writer.writerows(retained)


def select_queries(db: sqlite3.Connection, count: int, seed: int) -> list[int]:
    qids = [row[0] for row in db.execute("SELECT qid FROM queries WHERE split='test' ORDER BY qid")]
    random.Random(seed).shuffle(qids)
    return sorted(qids[:count])


def load_workload(db: sqlite3.Connection, qids: list[int], tokenizer, max_length: int):
    workload = {}
    started = time.perf_counter()
    for index, qid in enumerate(qids, 1):
        query = db.execute("SELECT query_text FROM queries WHERE qid=?", (qid,)).fetchone()[0]
        rows = db.execute(
            "SELECT source_rank,passage_text FROM candidates WHERE qid=? ORDER BY source_rank",
            (qid,),
        ).fetchall()
        if not rows:
            raise RuntimeError(f"No candidates found for qid {qid}")
        pairs = [(query, passage) for _rank, passage in rows]
        lengths = np.asarray(
            [
                len(tokenizer(query, passage, truncation=True, max_length=max_length)["input_ids"])
                for _rank, passage in rows
            ],
            dtype=np.int32,
        )
        source = np.asarray([row[0] for row in rows], dtype=np.int32)
        workload[qid] = {"pairs": pairs, "lengths": lengths, "source": source}
        if index % 25 == 0:
            print(f"Prepared token lengths for {index}/{len(qids)} queries", flush=True)
    return workload, time.perf_counter() - started


def order_for(item: dict, method: str) -> np.ndarray:
    if method == "standard":
        return np.argsort(item["source"], kind="stable")
    if method == "length_sorted":
        return np.lexsort((item["source"], item["lengths"]))
    raise ValueError(method)


def analytical_counts(workload: dict, method: str, batch_size: int) -> dict:
    actual = padding = batches = 0
    attention_proxy = 0.0
    hidden_size, layers = 384, 6
    for item in workload.values():
        ordered = item["lengths"][order_for(item, method)]
        for start in range(0, len(ordered), batch_size):
            lengths = ordered[start : start + batch_size]
            maximum = int(lengths.max())
            size = len(lengths)
            actual += int(lengths.sum())
            padding += size * maximum - int(lengths.sum())
            attention_proxy += 4 * size * maximum**2 * hidden_size * layers
            batches += 1
    return {
        "actual_tokens": actual,
        "padding_tokens": padding,
        "batches": batches,
        "padding_waste_percent": 100.0 * padding / (actual + padding),
        "attention_mflops_per_batch": attention_proxy / batches / 1_000_000,
    }


def run_method(model, workload: dict, method: str, batch_size: int) -> tuple[float, list[dict], float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    latencies = []
    for qid, item in workload.items():
        order = order_for(item, method)
        pairs = [item["pairs"][int(index)] for index in order]
        torch.cuda.synchronize()
        query_start = time.perf_counter()
        model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        torch.cuda.synchronize()
        latencies.append({"qid": qid, "latency_ms": (time.perf_counter() - query_start) * 1000})
    torch.cuda.synchronize()
    wall = time.perf_counter() - wall_start
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    return wall, latencies, peak


def create_summary(run_rows: list[dict], latency_rows: list[dict], preparation_seconds: float, manifest: dict) -> dict:
    methods = sorted({row["method"] for row in run_rows})
    summary = {
        "protocol": manifest,
        "token_length_preparation_seconds": preparation_seconds,
        "methods": {},
    }
    for method in methods:
        runs = [row for row in run_rows if row["method"] == method]
        lats = [float(row["latency_ms"]) for row in latency_rows if row["method"] == method]
        expected_latencies = len(runs) * int(manifest["queries"])
        if len(lats) != expected_latencies:
            raise RuntimeError(
                f"Incomplete latency records for {method}: "
                f"found {len(lats)}, expected {expected_latencies}"
            )
        summary["methods"][method] = {
            "repeats": len(runs),
            "padding_waste_percent": float(runs[0]["padding_waste_percent"]),
            "attention_mflops_per_batch": float(runs[0]["attention_mflops_per_batch"]),
            "wall_seconds_mean": statistics.mean(float(row["wall_seconds"]) for row in runs),
            "wall_seconds_sd": statistics.stdev(float(row["wall_seconds"]) for row in runs) if len(runs) > 1 else 0.0,
            "tokens_per_second_mean": statistics.mean(float(row["tokens_per_second"]) for row in runs),
            "peak_vram_gb_mean": statistics.mean(float(row["peak_vram_gb"]) for row in runs),
            "query_latency_ms_mean": statistics.mean(lats),
            "query_latency_ms_median": statistics.median(lats),
        }
    if set(methods) == {"length_sorted", "standard"}:
        # Repeats reduce timing noise; they are not independent observations.
        # Average each query across repeats before the paired query-level test.
        paired = {}
        for row in latency_rows:
            query = paired.setdefault(int(row["qid"]), {})
            query.setdefault(row["method"], []).append(float(row["latency_ms"]))
        complete = [
            values for values in paired.values()
            if set(values) == {"length_sorted", "standard"}
        ]
        standard = np.asarray([statistics.mean(row["standard"]) for row in complete])
        sorted_values = np.asarray(
            [statistics.mean(row["length_sorted"]) for row in complete]
        )
        result = wilcoxon(sorted_values, standard, zero_method="wilcox", alternative="two-sided", method="approx")
        summary["paired_latency_test"] = {
            "pairs": len(complete),
            "unit": "query mean across repeats",
            "test": "two-sided Wilcoxon signed-rank approximate",
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "median_difference_ms_sorted_minus_standard": float(np.median(sorted_values - standard)),
        }
    return summary


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    runs_path = args.output_dir / "batching_benchmark_runs.csv"
    latency_path = args.output_dir / "batching_query_latencies.csv"
    summary_path = args.output_dir / "BATCHING_BENCHMARK_SUMMARY.json"
    if args.status_only:
        rows = read_csv(runs_path)
        print(json.dumps({"completed_method_repeats": len(rows), "expected_method_repeats": 2 * int(config["repeats"]), "summary_exists": summary_path.exists()}, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the hardware benchmark")
    db = sqlite3.connect(f"{args.scores.resolve().as_uri()}?mode=ro", uri=True)
    qids = select_queries(db, int(config["test_queries"]), int(config["seed"]))
    if len(qids) != int(config["test_queries"]):
        raise RuntimeError(
            f"Requested {config['test_queries']} test queries, found {len(qids)}"
        )
    candidate_counts = {
        int(qid): int(count)
        for qid, count in db.execute(
            "SELECT qid,COUNT(*) FROM candidates "
            f"WHERE qid IN ({','.join('?' for _ in qids)}) GROUP BY qid",
            qids,
        )
    }
    if set(candidate_counts) != set(qids):
        raise RuntimeError("Candidate counts are incomplete for the selected queries")
    total_pairs = sum(candidate_counts.values())
    manifest = {
        "seed": int(config["seed"]),
        "query_ids": qids,
        "queries": len(qids),
        "pairs": total_pairs,
        "candidate_counts": {
            "minimum": min(candidate_counts.values()),
            "maximum": max(candidate_counts.values()),
        },
        "batch_size": int(config["batch_size"]),
        "maximum_sequence_length": int(config["maximum_sequence_length"]),
        "warmup_batches": int(config["warmup_batches"]),
        "repeats": int(config["repeats"]),
        "model_name": config["model_name"],
        "gpu": torch.cuda.get_device_name(0),
    }
    manifest_path = args.output_dir / "batching_query_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Existing benchmark manifest differs from the requested protocol")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Loading {config['model_name']} on CUDA", flush=True)
    model = CrossEncoder(
        config["model_name"],
        revision=config["model_revision"],
        max_length=int(config["maximum_sequence_length"]),
        device=config["device"],
    )
    workload, preparation_seconds = load_workload(db, qids, model.tokenizer, int(config["maximum_sequence_length"]))
    counts = {method: analytical_counts(workload, method, int(config["batch_size"])) for method in ("standard", "length_sorted")}

    first_item = workload[qids[0]]
    warm_count = min(len(first_item["pairs"]), int(config["warmup_batches"]) * int(config["batch_size"]))
    model.predict(first_item["pairs"][:warm_count], batch_size=int(config["batch_size"]), show_progress_bar=False, convert_to_numpy=True)
    torch.cuda.synchronize()

    completed_rows = read_csv(runs_path)
    completed = {(int(row["repeat"]), row["method"]) for row in completed_rows}
    for repeat in range(1, int(config["repeats"]) + 1):
        order = ["standard", "length_sorted"] if repeat % 2 else ["length_sorted", "standard"]
        for method in order:
            if (repeat, method) in completed:
                print(f"Using completed repeat {repeat} {method}")
                continue
            print(f"Running repeat {repeat}/{config['repeats']}: {method}", flush=True)
            remove_incomplete_latency_rows(latency_path, repeat, method)
            wall, latency, peak = run_method(model, workload, method, int(config["batch_size"]))
            run_row = {
                "repeat": repeat, "method": method, "queries": len(qids), "pairs": total_pairs,
                **counts[method], "wall_seconds": wall,
                "tokens_per_second": counts[method]["actual_tokens"] / wall,
                "peak_vram_gb": peak,
            }
            # The run row is the completion marker and is deliberately written
            # only after all per-query measurements have reached disk.
            append_rows(latency_path, [{"repeat": repeat, "method": method, **row} for row in latency], LATENCY_FIELDS)
            append_rows(runs_path, [run_row], RUN_FIELDS)
    run_rows = read_csv(runs_path)
    latency_rows = read_csv(latency_path)
    summary = create_summary(run_rows, latency_rows, preparation_seconds, manifest)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
