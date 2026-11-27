"""Tune existing DART gate parameters using development sessions only."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from gates import DartGate
from replay_triggers import replay_dart
from tune_literature_baselines import score_intervals


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_REPORT = PROJECT_DIR / "results" / "intermediate" / "tuning" / "dart_parameters.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations-root", type=Path, default=PROJECT_DIR / "annotations")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--apply", action="store_true", help="Write selected values to the config")
    return parser.parse_args()


def load_session(path: Path, annotations_root: Path) -> dict:
    metadata = json.loads((path / "session.json").read_text(encoding="utf-8"))
    annotation_path = (
        annotations_root / metadata["participant_id"] / metadata["condition"]
        / metadata["session_id"] / "boundaries.csv"
    )
    with annotation_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    arrays = np.load(path / "landmarks.npz")
    return {
        "path": path,
        "landmarks": arrays["landmarks"],
        "valid": arrays["valid"],
        "frame_indices": arrays["frame_index"],
        "truths": [
            (int(row["start_recorded_index"]), int(row["end_recorded_index"]))
            for row in rows
        ],
    }


def evaluate_config(sessions: list[dict], config: dict, iou_threshold: float) -> dict:
    totals = {"tp": 0, "fp": 0, "fn": 0}
    matched_ious: list[float] = []
    for session in sessions:
        rows = replay_dart(
            "dart",
            DartGate(config, adaptive_anchors=True),
            session["landmarks"],
            session["valid"],
            session["frame_indices"],
        )
        events = [
            (int(row["start_recorded_index"]), int(row["end_recorded_index"]))
            for row in rows if row["status"] == "FINISHED"
        ]
        result = score_intervals(events, session["truths"], iou_threshold)
        for key in totals:
            totals[key] += result[key]
        if result["mean_iou"]:
            matched_ious.append(result["mean_iou"])
    denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
    return {
        **totals,
        "f1": 2 * totals["tp"] / denominator if denominator else 0.0,
        "mean_session_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
    }


def rank(row: dict) -> tuple:
    return row["f1"], row["mean_session_iou"], -row["fp"], row["tp"]


def main() -> None:
    args = parse_args()
    full_config = json.loads(args.config.read_text(encoding="utf-8"))
    original = dict(full_config["dart_legacy"])
    sessions = [load_session(path, args.annotations_root) for path in args.session]
    iou_threshold = float(full_config["evaluation"]["temporal_iou_threshold"])

    boundary_trials: list[dict] = []
    for wrist_stability, scale_stability, stable_frames, prebuffer in product(
        (0.0025, 0.005, 0.0075, 0.01),
        (0.00025, 0.0005, 0.00075, 0.001),
        (2, 3, 4, 5),
        (4, 6, 8, 10),
    ):
        candidate = {
            **original,
            "wrist_stability_threshold": wrist_stability,
            "scale_stability_threshold": scale_stability,
            "required_stable_frames": stable_frames,
            "prebuffer_frames": prebuffer,
        }
        boundary_trials.append({**candidate, **evaluate_config(sessions, candidate, iou_threshold)})
    boundary_best = max(boundary_trials, key=rank)

    activation_trials: list[dict] = []
    for wrist_radius, scale_threshold, minimum_frames in product(
        (0.06, 0.08, 0.10),
        (0.008, 0.010, 0.012),
        (6, 8, 10),
    ):
        candidate = {
            **original,
            "wrist_stability_threshold": boundary_best["wrist_stability_threshold"],
            "scale_stability_threshold": boundary_best["scale_stability_threshold"],
            "required_stable_frames": boundary_best["required_stable_frames"],
            "prebuffer_frames": boundary_best["prebuffer_frames"],
            "wrist_radius": wrist_radius,
            "scale_threshold": scale_threshold,
            "minimum_segment_frames": minimum_frames,
        }
        activation_trials.append({**candidate, **evaluate_config(sessions, candidate, iou_threshold)})
    best = max(activation_trials, key=rank)
    parameter_names = (
        "minimum_segment_frames",
        "wrist_radius",
        "scale_threshold",
        "wrist_stability_threshold",
        "scale_stability_threshold",
        "required_stable_frames",
        "prebuffer_frames",
    )
    selected = {name: best[name] for name in parameter_names}
    performance = {key: best[key] for key in ("tp", "fp", "fn", "f1", "mean_session_iou")}
    report = {
        "development_only": True,
        "sessions": [str(session["path"].resolve()) for session in sessions],
        "temporal_iou_threshold": iou_threshold,
        "selection_priority": ["f1", "mean_session_iou", "fewer_false_activations", "tp"],
        "original": original,
        "selected": selected,
        "performance": performance,
        "boundary_trial_count": len(boundary_trials),
        "activation_trial_count": len(activation_trials),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.apply:
        full_config["dart_legacy"].update(selected)
        full_config["dart_legacy"]["tuning_status"] = "selected_on_development_sessions_PDEV01_to_PDEV04"
        args.config.write_text(json.dumps(full_config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
