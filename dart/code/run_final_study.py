"""Process, evaluate, and aggregate the complete DART participant study.

This is the single user-facing command after video annotation. It keeps raw
participant MP4 files in participant-videos/ and writes only derived landmark
streams, provenance, replay events, evaluations, and aggregate tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from annotate_participant_videos import CONDITIONS, discover_videos, output_path
from hand_tracker import HandTracker


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_VIDEOS = PROJECT_DIR / "participant-videos"
DEFAULT_RAW_DATA = PROJECT_DIR / "raw-data"
DEFAULT_ANNOTATIONS = PROJECT_DIR / "annotations"
DEFAULT_FINAL = PROJECT_DIR / "results" / "final"
MANIFEST_FIELDS = [
    "participant_id",
    "session_id",
    "condition",
    "video_file",
    "landmark_file",
    "timestamp_file",
    "sha256",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--raw-data-root", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--annotations-root", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--final-root", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--from-derived",
        action="store_true",
        help=(
            "Reproduce evaluations, aggregate tables, and statistical tests from "
            "the retained landmark sessions without requiring participant videos"
        ),
    )
    parser.add_argument("--allow-partial", action="store_true", help="Process fewer than 40 videos")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing sessions")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def discover_derived_sessions(raw_root: Path) -> list[Path]:
    """Return complete retained sessions without reading participant videos."""
    sessions: list[Path] = []
    for metadata_path in raw_root.glob("p*/**/session.json"):
        session = metadata_path.parent
        missing = [name for name in ("landmarks.npz", "frames.csv") if not (session / name).exists()]
        if missing:
            raise RuntimeError(f"Incomplete derived session {session}: missing {', '.join(missing)}")
        sessions.append(session)

    variant_order = {
        "": 0,
        "gamma15": 1,
        "gamma20": 2,
        "scale75": 3,
        "scale50": 4,
        "shift_left15": 5,
        "shift_right15": 6,
    }

    def key(session: Path) -> tuple[int, int, int]:
        metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
        participant = str(metadata["participant_id"])
        session_id = str(metadata["session_id"])
        base, separator, variant = session_id.partition("__")
        video_number = int(base.rsplit("_v", 1)[1])
        return (
            int(participant.removeprefix("p")),
            video_number,
            variant_order.get(variant if separator else "", 99),
        )

    return sorted(sessions, key=key)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transform_frame(frame: np.ndarray, variant: dict | None) -> np.ndarray:
    if variant is None:
        return frame
    operation = variant["operation"]
    value = float(variant["value"])
    if operation == "gamma":
        lookup = np.asarray(
            [255.0 * ((index / 255.0) ** value) for index in range(256)],
            dtype=np.uint8,
        )
        return cv.LUT(frame, lookup)
    height, width = frame.shape[:2]
    if operation == "scale":
        scaled_width = max(1, int(round(width * value)))
        scaled_height = max(1, int(round(height * value)))
        resized = cv.resize(frame, (scaled_width, scaled_height), interpolation=cv.INTER_AREA)
        left = (width - scaled_width) // 2
        right = width - scaled_width - left
        top = (height - scaled_height) // 2
        bottom = height - scaled_height - top
        return cv.copyMakeBorder(resized, top, bottom, left, right, cv.BORDER_REPLICATE)
    if operation == "shift_x":
        offset = int(round(width * value))
        matrix = np.asarray([[1.0, 0.0, offset], [0.0, 1.0, 0.0]], dtype=np.float32)
        return cv.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
    raise ValueError(f"Unsupported synthetic operation: {operation}")


def read_annotations(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing manual boundaries: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 12:
        raise RuntimeError(f"Expected 12 boundaries in {path}, found {len(rows)}")
    return rows


def propagate_annotations(
    source: list[dict],
    path: Path,
    participant_id: str,
    condition: str,
    session_id: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(source[0].keys())
    rows: list[dict] = []
    occurrence: defaultdict[str, int] = defaultdict(int)
    for source_row in source:
        row = dict(source_row)
        label = row["gesture_class"]
        occurrence[label] += 1
        row.update(
            participant_id=participant_id,
            condition=condition,
            session_id=session_id,
            gesture_id=f"{session_id}_{label}_{occurrence[label]:02d}",
            notes=(row.get("notes", "") + " synthetic_variant_boundary_copy").strip(),
        )
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def session_identity(participant: int, video_number: int, variant: dict | None) -> tuple[str, str]:
    base = f"p{participant}_v{video_number}"
    if variant is None:
        return CONDITIONS[video_number], base
    name = variant["name"]
    return f"natural_white__{name}", f"{base}__{name}"


def extract_session(
    video_path: Path,
    participant: int,
    video_number: int,
    variant: dict | None,
    config: dict,
    raw_root: Path,
    annotations_root: Path,
    overwrite: bool,
) -> Path:
    participant_id = f"p{participant}"
    condition, session_id = session_identity(participant, video_number, variant)
    session_dir = raw_root / participant_id / condition / session_id
    landmark_path = session_dir / "landmarks.npz"
    metadata_path = session_dir / "session.json"
    if landmark_path.exists() and metadata_path.exists() and not overwrite:
        print(f"Using existing derived session: {session_id}")
        return session_dir

    source_annotation_path = output_path(annotations_root, participant, video_number)
    source_annotations = read_annotations(source_annotation_path)
    source_hash = sha256(video_path)
    capture = cv.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open participant video: {video_path}")
    fps = float(capture.get(cv.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))
    tracker_cfg = config["mediapipe"]
    tracker = HandTracker(
        max_hands=int(tracker_cfg["max_hands"]),
        min_detection_confidence=float(tracker_cfg["min_detection_confidence"]),
        min_tracking_confidence=float(tracker_cfg["min_tracking_confidence"]),
        model_path=PROJECT_DIR / tracker_cfg["model_asset_path"],
    )

    landmarks: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    valid: list[bool] = []
    frame_indices: list[int] = []
    timestamps_ns: list[int] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            processed = transform_frame(frame, variant)
            timestamp_ns = int(round(frame_index * 1_000_000_000 / fps))
            hands = tracker.process(
                processed,
                draw=False,
                timestamp_ms=int(round(frame_index * 1000 / fps)),
            )
            frame_indices.append(frame_index)
            timestamps_ns.append(timestamp_ns)
            if hands:
                landmarks.append(hands[0]["landmarks"])
                boxes.append(hands[0]["bbox"])
                valid.append(True)
            else:
                landmarks.append(np.full((21, 3), np.nan, dtype=np.float32))
                boxes.append(np.full(4, -1, dtype=np.int32))
                valid.append(False)
            frame_index += 1
    finally:
        capture.release()
        tracker.close()
    if not frame_indices:
        raise RuntimeError(f"No frames decoded from {video_path}")
    if max(int(row["end_recorded_index"]) for row in source_annotations) >= len(frame_indices):
        raise RuntimeError(f"Annotation exceeds decoded frame count for {video_path.name}")

    session_dir.mkdir(parents=True, exist_ok=True)
    unix_base_ns = video_path.stat().st_mtime_ns
    unix_ns = np.asarray([unix_base_ns + value for value in timestamps_ns], dtype=np.int64)
    np.savez_compressed(
        landmark_path,
        landmarks=np.asarray(landmarks, dtype=np.float32),
        valid=np.asarray(valid, dtype=np.bool_),
        bbox=np.asarray(boxes, dtype=np.int32),
        frame_index=np.asarray(frame_indices, dtype=np.int64),
        monotonic_ns=np.asarray(timestamps_ns, dtype=np.int64),
        unix_ns=unix_ns,
    )
    frames_path = session_dir / "frames.csv"
    with frames_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["recorded_index", "camera_frame_index", "monotonic_ns", "unix_ns", "hand_detected"]
        )
        for index, (mono, unix, detected) in enumerate(zip(timestamps_ns, unix_ns, valid)):
            writer.writerow([index, index, mono, int(unix), detected])
    metadata = {
        "schema_version": 2,
        "participant_id": participant_id,
        "condition": condition,
        "session_id": session_id,
        "source_video_filename": video_path.name,
        "source_video_sha256": source_hash,
        "source_video_stored_outside_derived_session": True,
        "synthetic_variant": variant,
        "frame_width": width,
        "frame_height": height,
        "reported_video_fps": fps,
        "recorded_frames": len(frame_indices),
        "frames_with_hand": int(sum(valid)),
        "tracking_availability_percent": 100.0 * sum(valid) / len(valid),
        "mediapipe": tracker_cfg,
        "boundary_labels_collected_during_recording": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "source_video": str(video_path.resolve()),
        "source_sha256": source_hash,
        "config": str(DEFAULT_CONFIG.resolve()),
        "transform": variant or {"name": "original", "operation": "none"},
        "raw_pixels_copied_to_session": False,
    }
    (session_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    if variant is not None:
        target_annotation = (
            annotations_root / participant_id / condition / session_id / "boundaries.csv"
        )
        propagate_annotations(
            source_annotations, target_annotation, participant_id, condition, session_id
        )
    print(
        f"Extracted {session_id}: {len(frame_indices)} frames, "
        f"tracking={metadata['tracking_availability_percent']:.1f}%"
    )
    return session_dir


def update_manifest(raw_root: Path, sessions: list[Path]) -> None:
    rows: list[dict] = []
    for session in sorted(sessions):
        metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
        landmarks = session / "landmarks.npz"
        frames = session / "frames.csv"
        rows.append(
            {
                "participant_id": metadata["participant_id"],
                "session_id": metadata["session_id"],
                "condition": metadata["condition"],
                "video_file": metadata["source_video_filename"],
                "landmark_file": str(landmarks.relative_to(raw_root)),
                "timestamp_file": str(frames.relative_to(raw_root)),
                "sha256": sha256(landmarks),
                "notes": (
                    f"source_video_sha256={metadata['source_video_sha256']}; "
                    f"tracking_availability_percent={metadata['tracking_availability_percent']:.4f}"
                ),
            }
        )
    manifest = raw_root / "MANIFEST.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def evaluation_summary_path(session: Path) -> Path:
    metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
    return (
        PROJECT_DIR
        / "results"
        / "intermediate"
        / "evaluations"
        / metadata["participant_id"]
        / metadata["condition"]
        / metadata["session_id"]
        / "session_summary.csv"
    )


def evaluate_sessions(
    sessions: list[Path],
    config_path: Path,
    annotations_root: Path,
    overwrite: bool,
) -> None:
    for index, session in enumerate(sessions, 1):
        summary_path = evaluation_summary_path(session)
        if summary_path.exists() and not overwrite:
            print(f"Using existing evaluation {index}/{len(sessions)}: {session.name}")
            continue
        print(f"Evaluating {index}/{len(sessions)}: {session.name}")
        subprocess.run(
            [
                sys.executable,
                str(CODE_DIR / "replay_triggers.py"),
                str(session),
                "--config",
                str(config_path),
                "--overwrite",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(CODE_DIR / "evaluate_session.py"),
                str(session),
                "--config",
                str(config_path),
                "--annotations-root",
                str(annotations_root),
            ],
            check=True,
        )


def percentile_interval(values: list[float], seed: int) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], values[0]
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    samples = rng.choice(array, size=(10_000, len(array)), replace=True).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def aggregate_results(sessions: list[Path], final_root: Path) -> None:
    evaluation_root = PROJECT_DIR / "results" / "intermediate" / "evaluations"
    rows: list[dict] = []
    metadata_by_key: dict[tuple[str, str, str], dict] = {}
    for session in sessions:
        metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
        key = (metadata["participant_id"], metadata["condition"], metadata["session_id"])
        metadata_by_key[key] = metadata
        summary_path = evaluation_root.joinpath(*key) / "session_summary.csv"
        with summary_path.open(newline="", encoding="utf-8") as stream:
            for result in csv.DictReader(stream):
                result.update(
                    participant_id=key[0],
                    condition=key[1],
                    session_id=key[2],
                    condition_type="synthetic" if "__" in key[1] else "real",
                    tracking_availability_percent=(
                        f"{metadata['tracking_availability_percent']:.6f}"
                    ),
                )
                rows.append(result)
    final_root.mkdir(parents=True, exist_ok=True)
    participant_fields = [
        "participant_id",
        "condition",
        "condition_type",
        "session_id",
        "tracking_availability_percent",
    ] + [key for key in rows[0] if key not in {
        "participant_id", "condition", "condition_type", "session_id",
        "tracking_availability_percent"
    }]
    with (final_root / "participant_session_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=participant_fields)
        writer.writeheader()
        writer.writerows(rows)

    metrics = (
        "detection_recall_percent",
        "activation_reliability_percent",
        "mean_temporal_iou",
        "mean_start_error_ms",
        "mean_end_error_ms",
        "mean_activation_latency_ms",
        "tracking_availability_percent",
    )
    grouped: defaultdict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row["method"])].append(row)
    aggregate_rows: list[dict] = []
    for group_index, ((condition, method), group) in enumerate(sorted(grouped.items())):
        output = {
            "condition": condition,
            "condition_type": "synthetic" if "__" in condition else "real",
            "method": method,
            "participants": len(group),
            "intended_gestures": sum(int(row["intended_gestures"]) for row in group),
            "correct_activations": sum(int(row["correct_activations"]) for row in group),
            "false_activations": sum(int(row["false_activations"]) for row in group),
            "repeated_activations": sum(int(row["repeated_activations"]) for row in group),
        }
        for metric_index, metric in enumerate(metrics):
            values = [float(row[metric]) for row in group if row.get(metric, "") not in ("", None)]
            if not values:
                output.update({f"{metric}_mean": "", f"{metric}_median": "",
                               f"{metric}_ci95_low": "", f"{metric}_ci95_high": ""})
                continue
            low, high = percentile_interval(values, 20261117 + group_index * 20 + metric_index)
            output.update(
                {
                    f"{metric}_mean": float(np.mean(values)),
                    f"{metric}_median": float(np.median(values)),
                    f"{metric}_ci95_low": low,
                    f"{metric}_ci95_high": high,
                }
            )
        aggregate_rows.append(output)
    fields = list(aggregate_rows[0].keys())
    with (final_root / "condition_method_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    status = {
        "participants": sorted({row["participant_id"] for row in rows}),
        "source_videos": len([session for session in sessions if "__" not in session.name]),
        "derived_sessions": len(sessions),
        "evaluated_method_rows": len(rows),
        "outputs": ["participant_session_results.csv", "condition_method_summary.csv"],
    }
    (final_root / "STUDY_STATUS.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved final aggregate outputs to {final_root}")


def main() -> None:
    args = parse_args()
    if args.from_derived:
        sessions = discover_derived_sessions(args.raw_data_root)
        if not sessions:
            raise RuntimeError(f"No derived sessions found under {args.raw_data_root}")
        if len(sessions) != 100 and not args.allow_partial:
            raise RuntimeError(
                f"Expected 100 retained sessions, found {len(sessions)}. "
                "Use --allow-partial only for development checks."
            )
        if not args.skip_evaluation:
            evaluate_sessions(sessions, args.config, args.annotations_root, args.overwrite)
            aggregate_results(sessions, args.final_root)
            subprocess.run(
                [
                    sys.executable,
                    str(CODE_DIR / "statistical_analysis.py"),
                    "--input",
                    str(args.final_root / "participant_session_results.csv"),
                    "--output-dir",
                    str(args.final_root),
                ],
                check=True,
            )
        print(f"Complete: reproduced the study from {len(sessions)} retained derived sessions.")
        return

    videos = discover_videos(args.video_root)
    expected = {(participant, video) for participant in range(1, 11) for video in range(1, 5)}
    available = {(participant, video) for participant, video, _path in videos}
    missing = sorted(expected - available)
    if missing and not args.allow_partial:
        names = ", ".join(f"p{participant}_v{video}" for participant, video in missing)
        raise RuntimeError(f"Missing {len(missing)} of 40 required videos: {names}")
    if not videos:
        raise RuntimeError("No correctly named participant videos were found")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    variants = config["synthetic_variants"]
    sessions: list[Path] = []
    for video_index, (participant, video_number, path) in enumerate(videos, 1):
        print(f"\nSource video {video_index}/{len(videos)}: {path.name}")
        sessions.append(
            extract_session(
                path, participant, video_number, None, config,
                args.raw_data_root, args.annotations_root, args.overwrite,
            )
        )
        if video_number == 1:
            for variant in variants:
                sessions.append(
                    extract_session(
                        path, participant, video_number, variant, config,
                        args.raw_data_root, args.annotations_root, args.overwrite,
                    )
                )
    update_manifest(args.raw_data_root, sessions)
    if not args.skip_evaluation:
        evaluate_sessions(sessions, args.config, args.annotations_root, args.overwrite)
        aggregate_results(sessions, args.final_root)
    print(
        f"Complete: {len(videos)} source videos produced {len(sessions)} derived sessions."
    )


if __name__ == "__main__":
    main()
