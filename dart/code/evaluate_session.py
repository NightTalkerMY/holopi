"""Match automatic trigger events to manual boundaries for one DART session."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_ANNOTATIONS = PROJECT_DIR / "annotations"
DEFAULT_RAW_RESULTS = PROJECT_DIR / "results" / "intermediate" / "replays"
DEFAULT_PROCESSED = PROJECT_DIR / "results" / "intermediate" / "evaluations"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Raw session directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations-root", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--replay-results-root", type=Path, default=DEFAULT_RAW_RESULTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PROCESSED)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start) + 1)


def temporal_iou(event: dict, truth: dict) -> float:
    event_start = int(event["start_recorded_index"])
    event_end = int(event["end_recorded_index"])
    truth_start = int(truth["start_recorded_index"])
    truth_end = int(truth["end_recorded_index"])
    overlap = interval_overlap(event_start, event_end, truth_start, truth_end)
    if overlap == 0:
        return 0.0
    union = max(event_end, truth_end) - min(event_start, truth_start) + 1
    return overlap / union


def milliseconds(timestamps: list[int], first: int, second: int) -> float:
    """Return timestamp(second) - timestamp(first) in milliseconds."""
    return (timestamps[second] - timestamps[first]) / 1_000_000.0


def successful_event(event: dict, evaluation_config: dict) -> bool:
    if event["method"] in {"dart", "fixed_anchor"}:
        successful_statuses = evaluation_config.get(
            "successful_dart_statuses",
            [evaluation_config["successful_dart_status"]],
        )
        return event["status"] in successful_statuses
    if event["method"] in {
        "adapted_time_series_difference",
        "adapted_simao_motion",
    }:
        return event["status"] == evaluation_config["successful_baseline_status"]
    return False


def safe_mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def evaluate_method(
    method: str,
    events: list[dict],
    truths: list[dict],
    timestamps: list[int],
    evaluation_config: dict,
) -> tuple[list[dict], dict]:
    threshold = float(evaluation_config["temporal_iou_threshold"])
    completed = [event for event in events if successful_event(event, evaluation_config)]
    diagnostics = [event for event in events if event not in completed]

    candidates: list[tuple[float, int, int]] = []
    for event_index, event in enumerate(completed):
        for truth_index, truth in enumerate(truths):
            predicted_label = event.get("gesture_label", "")
            if predicted_label and predicted_label != truth["gesture_class"]:
                continue
            score = temporal_iou(event, truth)
            if score >= threshold:
                candidates.append((score, event_index, truth_index))
    candidates.sort(reverse=True)

    matched_events: dict[int, int] = {}
    matched_truths: dict[int, int] = {}
    for _score, event_index, truth_index in candidates:
        if event_index in matched_events or truth_index in matched_truths:
            continue
        matched_events[event_index] = truth_index
        matched_truths[truth_index] = event_index

    detail_rows: list[dict] = []
    matched_ious: list[float] = []
    start_errors_ms: list[float] = []
    end_errors_ms: list[float] = []
    latencies_ms: list[float] = []
    repeated_truth_indices: set[int] = set()

    for event_index, event in enumerate(completed):
        if event_index in matched_events:
            truth = truths[matched_events[event_index]]
            outcome = "correct"
        else:
            overlapping = [
                (truth_index, temporal_iou(event, truth))
                for truth_index, truth in enumerate(truths)
                if (
                    not event.get("gesture_label", "")
                    or event["gesture_label"] == truth["gesture_class"]
                )
                and interval_overlap(
                    int(event["start_recorded_index"]),
                    int(event["end_recorded_index"]),
                    int(truth["start_recorded_index"]),
                    int(truth["end_recorded_index"]),
                )
                > 0
            ]
            overlapping.sort(key=lambda item: item[1], reverse=True)
            if overlapping and overlapping[0][0] in matched_truths:
                truth = truths[overlapping[0][0]]
                outcome = "repeated"
                repeated_truth_indices.add(overlapping[0][0])
            else:
                truth = truths[overlapping[0][0]] if overlapping else None
                outcome = "false"

        score = temporal_iou(event, truth) if truth else 0.0
        start_error = (
            milliseconds(
                timestamps,
                int(truth["start_recorded_index"]),
                int(event["start_recorded_index"]),
            )
            if truth
            else None
        )
        end_error = (
            milliseconds(
                timestamps,
                int(truth["end_recorded_index"]),
                int(event["end_recorded_index"]),
            )
            if truth
            else None
        )
        latency = (
            milliseconds(
                timestamps,
                int(truth["start_recorded_index"]),
                int(event["trigger_recorded_index"]),
            )
            if truth
            else None
        )
        if outcome == "correct":
            matched_ious.append(score)
            start_errors_ms.append(start_error)
            end_errors_ms.append(end_error)
            latencies_ms.append(latency)

        detail_rows.append(
            {
                "method": method,
                "outcome": outcome,
                "gesture_id": truth["gesture_id"] if truth else "",
                "gesture_class": truth["gesture_class"] if truth else "",
                "predicted_gesture_class": event.get("gesture_label", ""),
                "trigger_family": event["trigger_family"],
                "event_start": event["start_recorded_index"],
                "event_trigger": event["trigger_recorded_index"],
                "event_end": event["end_recorded_index"],
                "truth_start": truth["start_recorded_index"] if truth else "",
                "truth_end": truth["end_recorded_index"] if truth else "",
                "temporal_iou": f"{score:.6f}",
                "start_error_ms": "" if start_error is None else f"{start_error:.3f}",
                "end_error_ms": "" if end_error is None else f"{end_error:.3f}",
                "activation_latency_ms": "" if latency is None else f"{latency:.3f}",
                "source_status": event["status"],
            }
        )

    for truth_index, truth in enumerate(truths):
        if truth_index not in matched_truths:
            detail_rows.append(
                {
                    "method": method,
                    "outcome": "missed",
                    "gesture_id": truth["gesture_id"],
                    "gesture_class": truth["gesture_class"],
                    "predicted_gesture_class": "",
                    "trigger_family": truth["trigger_family"],
                    "event_start": "",
                    "event_trigger": "",
                    "event_end": "",
                    "truth_start": truth["start_recorded_index"],
                    "truth_end": truth["end_recorded_index"],
                    "temporal_iou": "0.000000",
                    "start_error_ms": "",
                    "end_error_ms": "",
                    "activation_latency_ms": "",
                    "source_status": "",
                }
            )

    correct = len(matched_truths)
    repeated = sum(row["outcome"] == "repeated" for row in detail_rows)
    false = sum(row["outcome"] == "false" for row in detail_rows)
    missed = len(truths) - correct
    reliable_single = correct - len(repeated_truth_indices)
    summary = {
        "method": method,
        "intended_gestures": len(truths),
        "completed_activations": len(completed),
        "correct_activations": correct,
        "reliable_single_activations": reliable_single,
        "missed_activations": missed,
        "false_activations": false,
        "repeated_activations": repeated,
        "diagnostic_rejected_or_interrupted": len(diagnostics),
        "detection_recall_percent": 100.0 * correct / len(truths) if truths else None,
        "activation_reliability_percent": (
            100.0 * reliable_single / len(completed) if completed else 0.0
        ),
        "mean_temporal_iou": safe_mean(matched_ious),
        "mean_start_error_ms": safe_mean(start_errors_ms),
        "mean_end_error_ms": safe_mean(end_errors_ms),
        "mean_activation_latency_ms": safe_mean(latencies_ms),
        "iou_threshold": threshold,
    }
    return detail_rows, summary


def main() -> None:
    args = parse_args()
    metadata = json.loads((args.session / "session.json").read_text(encoding="utf-8"))
    participant = metadata["participant_id"]
    condition = metadata["condition"]
    session_id = metadata["session_id"]
    annotation_path = (
        args.annotations_root / participant / condition / session_id / "boundaries.csv"
    )
    event_path = (
        args.replay_results_root / participant / condition / session_id / "trigger_events.csv"
    )
    truths = read_csv(annotation_path)
    events = read_csv(event_path)
    frames = read_csv(args.session / "frames.csv")
    timestamps = [int(frame["monotonic_ns"]) for frame in frames]
    config = json.loads(args.config.read_text(encoding="utf-8"))

    if not truths:
        raise RuntimeError("The session contains no manual ground-truth boundaries")
    methods = [
        "dart",
        "fixed_anchor",
        "adapted_time_series_difference",
        "adapted_simao_motion",
    ]

    all_details: list[dict] = []
    summaries: list[dict] = []
    for method in methods:
        method_events = [event for event in events if event["method"] == method]
        details, summary = evaluate_method(
            method,
            method_events,
            truths,
            timestamps,
            config["evaluation"],
        )
        all_details.extend(details)
        summaries.append(summary)

    output_dir = args.output_root / participant / condition / session_id
    detail_fields = [
        "method",
        "outcome",
        "gesture_id",
        "gesture_class",
        "predicted_gesture_class",
        "trigger_family",
        "event_start",
        "event_trigger",
        "event_end",
        "truth_start",
        "truth_end",
        "temporal_iou",
        "start_error_ms",
        "end_error_ms",
        "activation_latency_ms",
        "source_status",
    ]
    summary_fields = list(summaries[0].keys())
    write_csv(output_dir / "event_matches.csv", all_details, detail_fields)
    write_csv(output_dir / "session_summary.csv", summaries, summary_fields)
    (output_dir / "session_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )

    for summary in summaries:
        print(
            f"{summary['method']}: correct={summary['correct_activations']} "
            f"missed={summary['missed_activations']} false={summary['false_activations']} "
            f"repeated={summary['repeated_activations']} "
            f"IoU={summary['mean_temporal_iou']}"
        )
    print(f"Saved evaluation to {output_dir}")


if __name__ == "__main__":
    main()

