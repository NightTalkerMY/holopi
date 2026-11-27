"""Batch boundary annotation for p1_v1 through p10_v4 participant videos."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2 as cv

from annotate_boundaries import draw_status_panel, load_annotations, save_annotations


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_VIDEOS = PROJECT_DIR / "participant-videos"
DEFAULT_ANNOTATIONS = PROJECT_DIR / "annotations"
VIDEO_PATTERN = re.compile(r"^p([1-9]|10)_v([1-4])\.(mp4|mov)$", re.IGNORECASE)
CONDITIONS = {
    1: "natural_white",
    2: "natural_furnished",
    3: "fast_white",
    4: "slow_white",
}
FIELDNAMES = [
    "participant_id",
    "condition",
    "session_id",
    "gesture_id",
    "gesture_class",
    "trigger_family",
    "start_recorded_index",
    "end_recorded_index",
    "start_camera_frame",
    "end_camera_frame",
    "annotator",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotator", required=True, help="Pseudonymous ID, e.g. A01")
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--annotations-root", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--expected-boundaries", type=int, default=12)
    return parser.parse_args()


def discover_videos(root: Path) -> list[tuple[int, int, Path]]:
    found: list[tuple[int, int, Path]] = []
    invalid: list[str] = []
    identities: dict[tuple[int, int], Path] = {}
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov"}:
            continue
        match = VIDEO_PATTERN.fullmatch(path.name)
        if match:
            participant = int(match.group(1))
            video = int(match.group(2))
            identity = (participant, video)
            if identity in identities:
                raise RuntimeError(
                    f"Duplicate participant video {path.stem}: "
                    f"{identities[identity].name} and {path.name}"
                )
            identities[identity] = path
            found.append((participant, video, path))
        else:
            invalid.append(path.name)
    if invalid:
        print("Ignored MP4 files with unsupported names: " + ", ".join(sorted(invalid)))
    return sorted(found, key=lambda item: (item[0], item[1]))


def output_path(root: Path, participant: int, video: int) -> Path:
    session_id = f"p{participant}_v{video}"
    return root / f"p{participant}" / CONDITIONS[video] / session_id / "boundaries.csv"


def annotate_one(
    participant: int,
    video_number: int,
    video_path: Path,
    annotation_path: Path,
    gestures: list[dict],
    annotator: str,
    expected: int,
) -> str:
    """Return 'complete', 'next', or 'quit'."""
    annotations = load_annotations(annotation_path)
    if len(annotations) == expected:
        print(f"Already complete: {video_path.name} ({expected}/{expected})")
        return "complete"
    if len(annotations) > expected:
        raise RuntimeError(f"{annotation_path} contains more than {expected} boundaries")

    capture = cv.VideoCapture(str(video_path))
    total_frames = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        raise RuntimeError(f"Video contains no readable frames: {video_path}")

    study_index = (participant - 1) * 4 + video_number
    condition = CONDITIONS[video_number]
    session_id = f"p{participant}_v{video_number}"
    window = "DART final-study boundary annotation"
    cv.namedWindow(window, cv.WINDOW_NORMAL)
    position = 0
    playing = False
    pending_start: int | None = None
    previous_position = -1
    frame = None

    def selected_gesture() -> tuple[int, dict]:
        index = len(annotations) % len(gestures)
        return index + 1, gestures[index]

    def seek(_value: int) -> None:
        nonlocal position
        position = cv.getTrackbarPos("frame", window)

    cv.createTrackbar("frame", window, 0, total_frames - 1, seek)
    print(f"\n[{study_index}/40] {session_id}: {condition} | saved {len(annotations)}/{expected}")
    print("Gesture order advances automatically after every saved boundary.")
    print("S=start | E=end/save | A/D=±1 | J/L=±10 | P=play | U=undo")
    print("N=save and move to next video | Q=save and stop batch")

    try:
        while True:
            position = max(0, min(position, total_frames - 1))
            if position != previous_position:
                capture.set(cv.CAP_PROP_POS_FRAMES, position)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {position} from {video_path}")
                previous_position = position

            gesture_number, selected = selected_gesture()
            display = frame.copy()
            draw_status_panel(
                display,
                [
                    (
                        f"Study video {study_index}/40 | {session_id} | {condition}",
                        (0, 255, 255),
                    ),
                    (
                        f"Frame {position}/{total_frames - 1} | boundaries {len(annotations)}/{expected}",
                        (0, 255, 255),
                    ),
                    (
                        f"Next gesture {gesture_number}/6: {selected['display_name']} [{selected['trigger_family']}]",
                        (0, 255, 0),
                    ),
                    (
                        f"Pending start: {pending_start if pending_start is not None else '-'}",
                        (0, 165, 255),
                    ),
                    ("S start | E end/save | P play/pause | U undo", (255, 255, 255)),
                    ("A/D +/-1 | J/L +/-10 | N next video | Q stop batch", (220, 220, 220)),
                ],
            )
            cv.imshow(window, display)

            key = cv.waitKey(30 if playing else 0) & 0xFF
            if playing and key == 255:
                position = min(position + 1, total_frames - 1)
                cv.setTrackbarPos("frame", window, position)
                if position == total_frames - 1:
                    playing = False
                continue
            if key in (ord("q"), 27):
                return "quit"
            if key == ord("n"):
                return "next"
            if key in (ord("p"), 32):
                playing = not playing
            elif key == ord("a"):
                position -= 1
            elif key == ord("d"):
                position += 1
            elif key == ord("j"):
                position -= 10
            elif key == ord("l"):
                position += 10
            elif key == ord("s"):
                pending_start = position
                print(f"Start marked at frame {position}")
            elif key == ord("x"):
                pending_start = None
            elif key == ord("u"):
                if annotations:
                    removed = annotations.pop()
                    save_annotations(annotation_path, annotations, FIELDNAMES)
                    pending_start = None
                    print(f"Removed {removed['gesture_id']}")
            elif key == ord("e"):
                if pending_start is None:
                    print("Mark a start frame with S first")
                elif position < pending_start:
                    print("End frame must not precede start frame")
                else:
                    repetition = 1 + sum(
                        row["gesture_class"] == selected["label"] for row in annotations
                    )
                    row = {
                        "participant_id": f"p{participant}",
                        "condition": condition,
                        "session_id": session_id,
                        "gesture_id": f"{session_id}_{selected['label']}_{repetition:02d}",
                        "gesture_class": selected["label"],
                        "trigger_family": selected["trigger_family"],
                        "start_recorded_index": pending_start,
                        "end_recorded_index": position,
                        "start_camera_frame": pending_start,
                        "end_camera_frame": position,
                        "annotator": annotator,
                        "notes": "",
                    }
                    annotations.append(row)
                    save_annotations(annotation_path, annotations, FIELDNAMES)
                    print(f"Saved {row['gesture_id']}: {pending_start}-{position}")
                    pending_start = None
                    if len(annotations) == expected:
                        completed = display.copy()
                        draw_status_panel(
                            completed,
                            [
                                (f"COMPLETE: {session_id}", (0, 255, 0)),
                                (f"Saved {expected}/{expected}; opening next video...", (255, 255, 255)),
                            ],
                        )
                        cv.imshow(window, completed)
                        cv.waitKey(800)
                        return "complete"

            position = max(0, min(position, total_frames - 1))
            cv.setTrackbarPos("frame", window, position)
    finally:
        capture.release()
        cv.destroyAllWindows()
        save_annotations(annotation_path, annotations, FIELDNAMES)


def main() -> None:
    args = parse_args()
    videos = discover_videos(args.video_root)
    if not videos:
        raise FileNotFoundError(
            f"No participant videos found in {args.video_root}. "
            "Expected names such as p1_v1.mp4 or p1_v1.mov."
        )
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for participant, video_number, path in videos:
        result = annotate_one(
            participant,
            video_number,
            path,
            output_path(args.annotations_root, participant, video_number),
            config["gestures"],
            args.annotator,
            args.expected_boundaries,
        )
        if result == "quit":
            print("Batch stopped. Existing annotations were saved.")
            break
    else:
        print("All currently available participant videos are annotated or skipped.")


if __name__ == "__main__":
    main()
