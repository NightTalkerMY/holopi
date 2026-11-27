"""Tune literature-baseline parameters using development sessions only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from literature_baselines import (
    SimaoMotionGate,
    TimeSeriesDifferenceGate,
    landmark_feature,
    motion_feature,
)


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_REPORT = PROJECT_DIR / "results" / "intermediate" / "tuning" / "selected_parameters.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations-root", type=Path, default=PROJECT_DIR / "annotations")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--apply", action="store_true", help="Write selected values to the config")
    return parser.parse_args()


def iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    overlap = max(0, min(first[1], second[1]) - max(first[0], second[0]) + 1)
    if not overlap:
        return 0.0
    return overlap / (max(first[1], second[1]) - min(first[0], second[0]) + 1)


def load_session(path: Path, annotations_root: Path) -> dict:
    metadata = json.loads((path / "session.json").read_text(encoding="utf-8"))
    annotation_path = (
        annotations_root / metadata["participant_id"] / metadata["condition"]
        / metadata["session_id"] / "boundaries.csv"
    )
    with annotation_path.open(newline="", encoding="utf-8") as stream:
        truths = list(csv.DictReader(stream))
    arrays = np.load(path / "landmarks.npz")
    return {
        "path": path,
        "landmarks": arrays["landmarks"],
        "valid": arrays["valid"],
        "truths": truths,
    }


def score_intervals(events: list[tuple[int, int]], truths: list[tuple[int, int]], threshold: float) -> dict:
    pairs = sorted(
        ((iou(event, truth), ei, ti) for ei, event in enumerate(events)
         for ti, truth in enumerate(truths) if iou(event, truth) >= threshold),
        reverse=True,
    )
    matched_events: set[int] = set()
    matched_truths: set[int] = set()
    matched_ious: list[float] = []
    for value, event_index, truth_index in pairs:
        if event_index in matched_events or truth_index in matched_truths:
            continue
        matched_events.add(event_index)
        matched_truths.add(truth_index)
        matched_ious.append(value)
    tp = len(matched_truths)
    fp = len(events) - len(matched_events)
    fn = len(truths) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1,
            "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0}


def tune_time_series(sessions: list[dict], base: dict, iou_threshold: float) -> tuple[dict, dict]:
    trials: list[dict] = []
    for start in np.arange(0.0010, 0.0051, 0.00025):
        for ratio in (0.4, 0.6, 0.8):
            for end_windows in (2, 3, 4):
                config = dict(base)
                config.update(start_threshold=float(start), end_threshold=float(start * ratio),
                              required_end_windows=end_windows)
                totals = {"tp": 0, "fp": 0, "fn": 0}
                ious: list[float] = []
                for session in sessions:
                    gate = TimeSeriesDifferenceGate(config)
                    events: list[tuple[int, int]] = []
                    for index, (coords, valid) in enumerate(zip(session["landmarks"], session["valid"])):
                        if not bool(valid):
                            gate.reset()
                            continue
                        event = gate.process(landmark_feature(coords), index)
                        if event is not None:
                            events.append((event.start_index, event.end_index))
                    truths = [(int(row["start_recorded_index"]), int(row["end_recorded_index"]))
                              for row in session["truths"]]
                    result = score_intervals(events, truths, iou_threshold)
                    for key in totals:
                        totals[key] += result[key]
                    if result["mean_iou"]:
                        ious.append(result["mean_iou"])
                denom = 2 * totals["tp"] + totals["fp"] + totals["fn"]
                trial = {**config, **totals,
                         "f1": 2 * totals["tp"] / denom if denom else 0.0,
                         "mean_session_iou": float(np.mean(ious)) if ious else 0.0}
                trials.append(trial)
    best = max(trials, key=lambda row: (row["f1"], row["mean_session_iou"], -row["fp"]))
    selected = {key: best[key] for key in
                ("window_length", "start_threshold", "end_threshold", "required_end_windows")}
    return selected, best


def tune_simao(sessions: list[dict], base: dict, iou_threshold: float) -> tuple[dict, dict]:
    """Select only the three stream-segmentation parameters on development data."""
    trials: list[dict] = []
    for motion_threshold in np.arange(0.0005, 0.0051, 0.00025):
        for dynamic_frames in (1, 2, 3):
            for static_frames in (2, 4, 6, 8, 10, 12):
                config = dict(base)
                config.update(
                    motion_threshold=float(motion_threshold),
                    required_dynamic_frames=dynamic_frames,
                    maximum_static_gap_frames=static_frames,
                )
                totals = {"tp": 0, "fp": 0, "fn": 0}
                ious: list[float] = []
                for session in sessions:
                    gate = SimaoMotionGate(config)
                    events: list[tuple[int, int]] = []
                    for index, (coords, valid) in enumerate(
                        zip(session["landmarks"], session["valid"])
                    ):
                        if not bool(valid):
                            gate.reset()
                            continue
                        event = gate.process(motion_feature(coords), index)
                        if event is not None:
                            events.append((event.start_index, event.end_index))
                    truths = [
                        (int(row["start_recorded_index"]), int(row["end_recorded_index"]))
                        for row in session["truths"]
                    ]
                    result = score_intervals(events, truths, iou_threshold)
                    for key in totals:
                        totals[key] += result[key]
                    if result["mean_iou"]:
                        ious.append(result["mean_iou"])
                denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
                trials.append(
                    {
                        **config,
                        **totals,
                        "f1": 2 * totals["tp"] / denominator if denominator else 0.0,
                        "mean_session_iou": float(np.mean(ious)) if ious else 0.0,
                    }
                )
    best = max(trials, key=lambda row: (row["f1"], row["mean_session_iou"], -row["fp"]))
    selected = {
        key: best[key]
        for key in (
            "motion_threshold",
            "required_dynamic_frames",
            "maximum_static_gap_frames",
        )
    }
    return selected, best


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sessions = [load_session(path, args.annotations_root) for path in args.session]
    threshold = float(config["evaluation"]["temporal_iou_threshold"])
    time_selected, time_report = tune_time_series(
        sessions, config["adapted_time_series_difference"], threshold
    )
    time_report["tuning_status"] = "selected_on_development_sessions"
    simao_selected, simao_report = tune_simao(
        sessions, config["adapted_simao_motion"], threshold
    )
    simao_report["tuning_status"] = "selected_on_development_sessions"
    report = {
        "development_only": True,
        "sessions": [str(path.resolve()) for path in args.session],
        "temporal_iou_threshold": threshold,
        "adapted_time_series_difference": {"selected": time_selected, "performance": time_report},
        "adapted_simao_motion": {"selected": simao_selected, "performance": simao_report},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.apply:
        config["adapted_time_series_difference"].update(time_selected)
        config["adapted_time_series_difference"]["tuning_status"] = "selected_on_development_sessions"
        config["adapted_simao_motion"].update(simao_selected)
        config["adapted_simao_motion"]["tuning_status"] = "selected_on_development_sessions"
        args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
