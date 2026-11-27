"""Replay one immutable landmark session through all automatic triggers."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gates import DartGate
from literature_baselines import (
    SimaoMotionGate,
    TimeSeriesDifferenceGate,
    landmark_feature,
    motion_feature,
)


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "intermediate" / "replays"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Session directory containing landmarks.npz")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace generated files for an existing intermediate replay",
    )
    return parser.parse_args()


def replay_dart(
    name: str,
    gate: DartGate,
    landmarks: np.ndarray,
    valid: np.ndarray,
    frame_indices: np.ndarray,
) -> list[dict]:
    events: list[dict] = []
    active: dict | None = None
    prebuffer = int(gate.config["prebuffer_frames"])
    previous_frame: int | None = None
    for recorded_index, (coords, is_valid, frame_index) in enumerate(
        zip(landmarks, valid, frame_indices)
    ):
        frame_index = int(frame_index)
        if not bool(is_valid):
            if active is not None:
                minimum_frames = int(gate.config["minimum_segment_frames"])
                status = (
                    "FINISHED_HAND_LOSS"
                    if gate.frame_count >= minimum_frames
                    else "INTERRUPTED_HAND_LOSS"
                )
                active.update(
                    {
                        "end_recorded_index": recorded_index - 1,
                        "end_frame": previous_frame,
                        "status": status,
                    }
                )
                events.append(active)
                active = None
            gate.reset()
            previous_frame = frame_index
            continue

        was_recording = gate.is_recording
        update = gate.process(coords)
        if not was_recording and update.state == "RECORDING":
            active = {
                "method": name,
                "trigger_family": update.trigger_family,
                "start_recorded_index": max(0, recorded_index - prebuffer + 1),
                "trigger_recorded_index": recorded_index,
                "start_frame": int(frame_indices[max(0, recorded_index - prebuffer + 1)]),
                "trigger_frame": frame_index,
                "trigger_score": update.score,
            }
        elif was_recording and update.state in {"FINISHED", "REJECTED"}:
            if active is not None:
                active.update(
                    {
                        "end_recorded_index": recorded_index,
                        "end_frame": frame_index,
                        "status": update.state,
                    }
                )
                events.append(active)
            active = None
        previous_frame = frame_index

    if active is not None:
        active.update(
            {
                "end_recorded_index": len(frame_indices) - 1,
                "end_frame": int(frame_indices[-1]),
                "status": "INTERRUPTED_SESSION_END",
            }
        )
        events.append(active)
    return events


def _event_row(event, frame_indices: np.ndarray) -> dict:
    start = max(0, min(int(event.start_index), len(frame_indices) - 1))
    trigger = max(0, min(int(event.trigger_index), len(frame_indices) - 1))
    end = max(start, min(int(event.end_index), len(frame_indices) - 1))
    return {
        "method": event.method,
        "gesture_label": event.label or "",
        "trigger_family": event.trigger_family or "all",
        "start_recorded_index": start,
        "trigger_recorded_index": trigger,
        "end_recorded_index": end,
        "start_frame": int(frame_indices[start]),
        "trigger_frame": int(frame_indices[trigger]),
        "end_frame": int(frame_indices[end]),
        "trigger_score": event.score,
        "status": event.status,
    }


def replay_landmark_gate(
    gate,
    landmarks: np.ndarray,
    valid: np.ndarray,
    frame_indices: np.ndarray,
    feature_function=landmark_feature,
) -> list[dict]:
    events: list[dict] = []
    for recorded_index, (coords, is_valid, _frame_index) in enumerate(
        zip(landmarks, valid, frame_indices)
    ):
        if not bool(is_valid):
            gate.reset()
            continue
        event = gate.process(feature_function(coords), recorded_index)
        if event is not None:
            events.append(_event_row(event, frame_indices))
    final = gate.finish(len(frame_indices) - 1)
    if final is not None:
        events.append(_event_row(final, frame_indices))
    return events


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    session_meta = json.loads((args.session / "session.json").read_text(encoding="utf-8"))
    arrays = np.load(args.session / "landmarks.npz")
    landmarks = arrays["landmarks"]
    valid = arrays["valid"]
    frame_indices = arrays["frame_index"]

    events = []
    events.extend(
        replay_dart(
            "dart",
            DartGate(config["dart_legacy"], adaptive_anchors=True),
            landmarks,
            valid,
            frame_indices,
        )
    )
    events.extend(
        replay_dart(
            "fixed_anchor",
            DartGate(config["dart_legacy"], adaptive_anchors=False),
            landmarks,
            valid,
            frame_indices,
        )
    )
    events.extend(replay_landmark_gate(
        TimeSeriesDifferenceGate(config["adapted_time_series_difference"]),
        landmarks, valid, frame_indices,
    ))
    events.extend(replay_landmark_gate(
        SimaoMotionGate(config["adapted_simao_motion"]),
        landmarks, valid, frame_indices,
        motion_feature,
    ))

    output_dir = (
        args.output_root
        / session_meta["participant_id"]
        / session_meta["condition"]
        / session_meta["session_id"]
    )
    output_dir.mkdir(parents=True, exist_ok=args.overwrite)
    output_path = output_dir / "trigger_events.csv"
    fieldnames = [
        "method",
        "gesture_label",
        "trigger_family",
        "start_recorded_index",
        "trigger_recorded_index",
        "end_recorded_index",
        "start_frame",
        "trigger_frame",
        "end_frame",
        "trigger_score",
        "status",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(events)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "session": str(args.session.resolve()),
                "config": config,
                "event_count": len(events),
                "adaptation_scope": (
                    "Both literature baselines retain their published segmentation "
                    "mechanisms but use the common MediaPipe landmark representation."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(events)} events to {output_path}")


if __name__ == "__main__":
    main()

