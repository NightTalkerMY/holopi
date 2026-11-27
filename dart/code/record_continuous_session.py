"""Record an immutable continuous DART experiment session.

SPACE starts and stops the whole session. It never marks gesture boundaries.
Boundary labels are created later from the saved video.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2 as cv
import numpy as np

from hand_tracker import HandTracker


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_OUTPUT = PROJECT_DIR / "raw-data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--participant",
        required=True,
        help="Pseudonymous ID, e.g. P001 or PDEV01 for development data",
    )
    parser.add_argument("--condition", required=True)
    parser.add_argument("--session", help="Session ID; generated when omitted")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--camera", type=int)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_manifest(root: Path, metadata: dict, files: dict[str, Path]) -> None:
    manifest = root / "MANIFEST.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest}")
    notes = "; ".join(
        f"{name}_sha256={sha256(path)}" for name, path in files.items() if path.exists()
    )
    relative = {
        name: str(path.resolve().relative_to(root.resolve()))
        for name, path in files.items()
        if path.exists()
    }
    with manifest.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(
            [
                metadata["participant_id"],
                metadata["session_id"],
                metadata["condition"],
                relative.get("video", ""),
                relative["landmarks"],
                relative["timestamps"],
                sha256(files["landmarks"]),
                notes,
            ]
        )


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.condition not in config["conditions"]:
        raise ValueError(f"Unknown condition {args.condition!r}: {config['conditions']}")
    if re.fullmatch(r"P(?:DEV)?\d{2,4}", args.participant) is None:
        raise ValueError("Use a pseudonymous participant ID such as P001 or PDEV01")

    camera_cfg = config["camera"]
    camera_index = camera_cfg["device"] if args.camera is None else args.camera
    session_id = args.session or datetime.now().strftime("S%Y%m%d_%H%M%S")
    session_dir = args.output_root / args.participant / args.condition / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    cap = cv.VideoCapture(camera_index)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, int(camera_cfg["width"]))
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, int(camera_cfg["height"]))
    cap.set(cv.CAP_PROP_FPS, float(camera_cfg["requested_fps"]))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    actual_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    reported_camera_fps = float(cap.get(cv.CAP_PROP_FPS))
    encoding_fps = float(camera_cfg["requested_fps"])
    tracker = HandTracker(
        max_hands=int(config["mediapipe"]["max_hands"]),
        min_detection_confidence=float(
            config["mediapipe"]["min_detection_confidence"]
        ),
        min_tracking_confidence=float(config["mediapipe"]["min_tracking_confidence"]),
        model_path=(PROJECT_DIR / config["mediapipe"]["model_asset_path"]),
    )

    video_path = session_dir / "video.mp4"
    writer = None
    if not args.no_video:
        fourcc = cv.VideoWriter_fourcc(*camera_cfg["codec"])
        writer = cv.VideoWriter(
            str(video_path), fourcc, encoding_fps, (actual_width, actual_height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create video writer: {video_path}")

    landmarks: list[np.ndarray] = []
    valid: list[bool] = []
    bounding_boxes: list[np.ndarray] = []
    frame_indices: list[int] = []
    monotonic_ns: list[int] = []
    unix_ns: list[int] = []
    recording = False
    first_recorded_ns: int | None = None
    frame_index = 0
    started_utc: str | None = None

    print("SPACE=start/stop continuous session | ESC=abort/close")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now_mono = time.perf_counter_ns()
            now_unix = time.time_ns()
            hands = tracker.process(frame, draw=False)
            detected = bool(hands)
            display = frame.copy()
            if detected:
                x, y, w, h = hands[0]["bbox"].tolist()
                cv.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if recording:
                if first_recorded_ns is None:
                    first_recorded_ns = now_mono
                    started_utc = datetime.now(timezone.utc).isoformat()
                if writer is not None:
                    writer.write(frame)
                frame_indices.append(frame_index)
                monotonic_ns.append(now_mono)
                unix_ns.append(now_unix)
                if detected:
                    landmarks.append(hands[0]["landmarks"])
                    bounding_boxes.append(hands[0]["bbox"])
                    valid.append(True)
                else:
                    landmarks.append(np.full((21, 3), np.nan, dtype=np.float32))
                    bounding_boxes.append(np.full(4, -1, dtype=np.int32))
                    valid.append(False)
                cv.circle(display, (actual_width - 35, 35), 14, (0, 0, 255), -1)
                elapsed = (now_mono - first_recorded_ns) / 1e9
                cv.putText(
                    display,
                    f"REC {elapsed:.1f}s | frames={len(frame_indices)}",
                    (15, 30),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                if args.max_seconds > 0 and elapsed >= args.max_seconds:
                    break
            else:
                cv.putText(
                    display,
                    f"READY {args.participant} | {args.condition}",
                    (15, 30),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv.imshow("DART continuous session", cv.flip(display, 1))
            key = cv.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                if recording:
                    break
                recording = True
            frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        tracker.close()
        cv.destroyAllWindows()

    if not frame_indices:
        raise RuntimeError(f"No frames recorded; empty session directory: {session_dir}")

    landmark_path = session_dir / "landmarks.npz"
    timestamp_path = session_dir / "frames.csv"
    metadata_path = session_dir / "session.json"
    np.savez_compressed(
        landmark_path,
        landmarks=np.asarray(landmarks, dtype=np.float32),
        valid=np.asarray(valid, dtype=np.bool_),
        bbox=np.asarray(bounding_boxes, dtype=np.int32),
        frame_index=np.asarray(frame_indices, dtype=np.int64),
        monotonic_ns=np.asarray(monotonic_ns, dtype=np.int64),
        unix_ns=np.asarray(unix_ns, dtype=np.int64),
    )
    with timestamp_path.open("w", newline="", encoding="utf-8") as stream:
        writer_csv = csv.writer(stream)
        writer_csv.writerow(
            ["recorded_index", "camera_frame_index", "monotonic_ns", "unix_ns", "hand_detected"]
        )
        for index, values in enumerate(zip(frame_indices, monotonic_ns, unix_ns, valid)):
            writer_csv.writerow([index, *values])

    metadata = {
        "schema_version": 1,
        "participant_id": args.participant,
        "condition": args.condition,
        "session_id": session_id,
        "started_utc": started_utc,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "camera_index": camera_index,
        "frame_width": actual_width,
        "frame_height": actual_height,
        "reported_camera_fps": reported_camera_fps,
        "video_encoding_fps": encoding_fps,
        "recorded_frames": len(frame_indices),
        "frames_with_hand": int(sum(valid)),
        "video_recorded": writer is not None,
        "config_file": str(args.config.resolve()),
        "boundary_labels_collected_during_recording": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    files = {
        "landmarks": landmark_path,
        "timestamps": timestamp_path,
        "metadata": metadata_path,
    }
    if video_path.exists():
        files["video"] = video_path
    append_manifest(args.output_root, metadata, files)
    print(f"Saved immutable session: {session_dir}")


if __name__ == "__main__":
    main()

