"""Participant-level statistical analysis for the final DART study.

The confirmatory analysis uses only the four real recording conditions. Each
participant contributes one mean value per method. Temporal IoU is defined as
zero for a session with no correct activation so complete detection failures
are not silently excluded from the comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
INPUT = PROJECT_DIR / "results" / "final" / "participant_session_results.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "final"

METHODS = [
    "dart",
    "fixed_anchor",
    "adapted_time_series_difference",
    "adapted_simao_motion",
]
COMPARATORS = METHODS[1:]
METRICS = {
    "detection_recall_percent": "higher",
    "activation_reliability_percent": "higher",
    "mean_temporal_iou": "higher",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def numeric(row: dict, field: str) -> float | None:
    value = row[field].strip()
    return None if not value else float(value)


def average_ranks(values: list[float]) -> tuple[list[float], int]:
    """Return ascending average ranks and the Friedman tie term."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    tie_term = 0
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        average = ((index + 1) + end) / 2.0
        for position in order[index:end]:
            ranks[position] = average
        size = end - index
        tie_term += size**3 - size
        index = end
    return ranks, tie_term


def chi_square_sf_df3(value: float) -> float:
    """Chi-square survival function for three degrees of freedom."""
    if value <= 0:
        return 1.0
    root = math.sqrt(value / 2.0)
    return min(1.0, math.erfc(root) + 2.0 * root * math.exp(-(root**2)) / math.sqrt(math.pi))


def friedman_test(matrix: list[list[float]]) -> tuple[float, float]:
    participants = len(matrix)
    methods = len(matrix[0])
    rank_sums = [0.0] * methods
    tie_total = 0
    for row in matrix:
        ranks, tie_term = average_ranks(row)
        rank_sums = [total + rank for total, rank in zip(rank_sums, ranks)]
        tie_total += tie_term
    statistic = (
        12.0 / (participants * methods * (methods + 1))
        * sum(total**2 for total in rank_sums)
        - 3.0 * participants * (methods + 1)
    )
    correction = 1.0 - tie_total / (participants * (methods**3 - methods))
    statistic = statistic / correction if correction > 0 else 0.0
    # There are four methods, hence three degrees of freedom.
    return statistic, chi_square_sf_df3(statistic)


def wilcoxon_exact(first: list[float], second: list[float]) -> tuple[float, float, int, float, float]:
    differences = [a - b for a, b in zip(first, second) if a != b]
    count = len(differences)
    if count == 0:
        return 0.0, 1.0, 0, 0.0, 0.0
    absolute = [abs(value) for value in differences]
    ranks, _ = average_ranks(absolute)
    positive = sum(rank for rank, difference in zip(ranks, differences) if difference > 0)
    negative = sum(rank for rank, difference in zip(ranks, differences) if difference < 0)
    statistic = min(positive, negative)

    # Average ranks are integer or half-integer. Doubling them permits an
    # exact dynamic-programming subset-sum distribution, including tied ranks.
    doubled = [int(round(2 * rank)) for rank in ranks]
    distribution = {0: 1}
    for rank in doubled:
        updated = dict(distribution)
        for total, ways in distribution.items():
            updated[total + rank] = updated.get(total + rank, 0) + ways
        distribution = updated
    observed = int(round(2 * statistic))
    tail = sum(ways for total, ways in distribution.items() if total <= observed)
    probability = min(1.0, 2.0 * tail / (2**count))
    rank_biserial = (positive - negative) / (positive + negative)
    return statistic, probability, count, rank_biserial, median(differences)


def holm_adjust(probabilities: list[float]) -> list[float]:
    total = len(probabilities)
    order = sorted(range(total), key=probabilities.__getitem__)
    adjusted = [1.0] * total
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * probabilities[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.input.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["condition_type"] == "real"]

    grouped: defaultdict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["participant_id"], row["method"])].append(row)
    participants = sorted({row["participant_id"] for row in rows}, key=lambda item: int(item[1:]))

    participant_rows: list[dict] = []
    values: dict[str, dict[str, list[float]]] = {
        metric: {method: [] for method in METHODS} for metric in METRICS
    }
    for participant in participants:
        for method in METHODS:
            method_rows = grouped[(participant, method)]
            if len(method_rows) != 4:
                raise RuntimeError(f"Expected four real conditions for {participant}/{method}")
            output = {"participant_id": participant, "method": method}
            for metric in METRICS:
                session_values = []
                for row in method_rows:
                    value = numeric(row, metric)
                    if metric == "mean_temporal_iou" and value is None:
                        value = 0.0
                    if value is None:
                        raise RuntimeError(f"Missing {metric} for {participant}/{method}")
                    session_values.append(value)
                participant_mean = mean(session_values)
                output[metric] = participant_mean
                values[metric][method].append(participant_mean)
            participant_rows.append(output)

    participant_path = args.output_dir / "participant_method_summary.csv"
    with participant_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["participant_id", "method", *METRICS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(participant_rows)

    test_rows: list[dict] = []
    for metric, direction in METRICS.items():
        matrix = [
            [values[metric][method][index] for method in METHODS]
            for index in range(len(participants))
        ]
        statistic, probability = friedman_test(matrix)
        test_rows.append(
            {
                "metric": metric,
                "test": "Friedman",
                "comparison": "all_four_methods",
                "n": len(participants),
                "statistic": statistic,
                "p_value": probability,
                "p_holm": "",
                "rank_biserial_dart_minus_comparator": "",
                "median_difference_dart_minus_comparator": "",
                "direction": direction,
            }
        )
        pair_rows = []
        probabilities = []
        for comparator in COMPARATORS:
            result = wilcoxon_exact(values[metric]["dart"], values[metric][comparator])
            stat, p_value, count, effect, median_difference = result
            probabilities.append(p_value)
            pair_rows.append(
                {
                    "metric": metric,
                    "test": "exact_Wilcoxon_signed_rank",
                    "comparison": f"dart_vs_{comparator}",
                    "n": count,
                    "statistic": stat,
                    "p_value": p_value,
                    "p_holm": "",
                    "rank_biserial_dart_minus_comparator": effect,
                    "median_difference_dart_minus_comparator": median_difference,
                    "direction": direction,
                }
            )
        for row, adjusted in zip(pair_rows, holm_adjust(probabilities)):
            row["p_holm"] = adjusted
        test_rows.extend(pair_rows)

    tests_path = args.output_dir / "statistical_tests.csv"
    with tests_path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(test_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(test_rows)

    methodology = {
        "analysis_unit": "participant mean across four real recording conditions",
        "participants": len(participants),
        "methods": METHODS,
        "metrics": list(METRICS),
        "temporal_iou_no_correct_match": 0.0,
        "omnibus_test": "Friedman test with tie correction and chi-square approximation",
        "pairwise_test": "exact two-sided Wilcoxon signed-rank test",
        "multiple_comparisons": "Holm correction across the three planned DART comparisons within each metric",
        "synthetic_conditions_in_confirmatory_tests": False,
        "latency_in_confirmatory_tests": False,
    }
    (args.output_dir / "STATISTICAL_ANALYSIS.json").write_text(
        json.dumps(methodology, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved participant summaries to {participant_path}")
    print(f"Saved statistical tests to {tests_path}")


if __name__ == "__main__":
    main()
