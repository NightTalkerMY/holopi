"""Frame-level boundary annotation for an immutable DART video session."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2 as cv


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "dart_experiment.json"
DEFAULT_ANNOTATIONS = PROJECT_DIR / "annotations"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Raw session directory")
    parser.add_argument("--annotator", required=True, help="Pseudonymous ID, e.g. A01")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations-root", type=Path, default=DEFAULT_ANNOTATIONS)
    return parser.parse_args()


def load_frame_map(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [int(row["camera_frame_index"]) for row in csv.DictReader(stream)]


def load_annotations(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_annotations(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def draw_status_panel(
    frame,
    lines: list[tuple[str, tuple[int, int, int]]],
) -> None:
    """Draw a compact readable panel without covering most of the video."""
    panel_width = min(frame.shape[1], 780)
    panel_height = 14 + 24 * len(lines)
    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
    cv.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for index, (text, color) in enumerate(lines):
        y = 22 + index * 24
        cv.putText(
            frame,
            text,
            (10, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv.LINE_AA,
        )


def main() -> None:
    args = parse_args()
    session = args.session.resolve()
    metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    gestures = config["gestures"]
    gesture_by_key = {str(i + 1): gesture for i, gesture in enumerate(gestures)}
    frame_map = load_frame_map(session / "frames.csv")
    video_path = session / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Session has no video: {video_path}")

    output_path = (
        args.annotations_root
        / metadata["participant_id"]
        / metadata["condition"]
        / metadata["session_id"]
        / "boundaries.csv"
    )
    fieldnames = [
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
    annotations = load_annotations(output_path)

    capture = cv.VideoCapture(str(video_path))
    total_frames = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    usable_frames = min(total_frames, len(frame_map))
    if usable_frames <= 0:
        raise RuntimeError("Video or timestamp map contains no usable frames")

    window = "DART boundary annotation"
    cv.namedWindow(window, cv.WINDOW_NORMAL)
    position = 0
    playing = False
    selected_key = "1"
    selected = gesture_by_key[selected_key]
    pending_start: int | None = None
    previous_position = -1

    def seek(_value: int) -> None:
        nonlocal position
        position = cv.getTrackbarPos("frame", window)

    cv.createTrackbar("frame", window, 0, usable_frames - 1, seek)

    print("1-6=gesture | S=start | E=end/save | A/D=±1 | J/L=±10")
    print("P=play/pause | X=cancel pending | U=undo last | Q=save/quit")
    try:
        while True:
            position = max(0, min(position, usable_frames - 1))
            if position != previous_position:
                capture.set(cv.CAP_PROP_POS_FRAMES, position)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read recorded frame {position}")
                previous_position = position

            display = frame.copy()
            draw_status_panel(
                display,
                [
                    (
                        f"Frame {position}/{usable_frames - 1} | source {frame_map[position]}",
                        (0, 255, 255),
                    ),
                    (
                        f"Gesture {selected_key}/6: {selected['display_name']} [{selected['trigger_family']}]",
                        (0, 255, 0),
                    ),
                    (
                        f"Start: {pending_start if pending_start is not None else '-'} | saved: {len(annotations)}",
                        (0, 165, 255),
                    ),
                    ("S start | E end/save | 1-6 gesture | P play/pause", (255, 255, 255)),
                    ("A/D +/-1 | J/L +/-10 | X cancel | U undo | Q quit", (220, 220, 220)),
                ],
            )
            cv.imshow(window, display)

            key = cv.waitKey(30 if playing else 0) & 0xFF
            if playing and key == 255:
                position = min(position + 1, usable_frames - 1)
                cv.setTrackbarPos("frame", window, position)
                if position == usable_frames - 1:
                    playing = False
                continue
            if key in (ord("q"), 27):
                break
            if key == ord("p") or key == 32:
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
                print(f"Start marked at recorded frame {position}")
            elif key == ord("x"):
                pending_start = None
                print("Pending start cancelled")
            elif key == ord("u"):
                if annotations:
                    removed = annotations.pop()
                    save_annotations(output_path, annotations, fieldnames)
                    print(f"Removed {removed['gesture_id']}")
            elif chr(key) in gesture_by_key:
                selected_key = chr(key)
                selected = gesture_by_key[selected_key]
                print(f"Selected {selected['display_name']}")
            elif key == ord("e"):
                if pending_start is None:
                    print("Mark a start frame with S first")
                elif position < pending_start:
                    print("End frame must not precede start frame")
                else:
                    gesture_number = 1 + sum(
                        row["gesture_class"] == selected["label"] for row in annotations
                    )
                    row = {
                        "participant_id": metadata["participant_id"],
                        "condition": metadata["condition"],
                        "session_id": metadata["session_id"],
                        "gesture_id": f"{metadata['session_id']}_{selected['label']}_{gesture_number:02d}",
                        "gesture_class": selected["label"],
                        "trigger_family": selected["trigger_family"],
                        "start_recorded_index": pending_start,
                        "end_recorded_index": position,
                        "start_camera_frame": frame_map[pending_start],
                        "end_camera_frame": frame_map[position],
                        "annotator": args.annotator,
                        "notes": "",
                    }
                    annotations.append(row)
                    save_annotations(output_path, annotations, fieldnames)
                    print(
                        f"Saved {row['gesture_id']}: {pending_start}-{position}"
                    )
                    pending_start = None

            position = max(0, min(position, usable_frames - 1))
            cv.setTrackbarPos("frame", window, position)
    finally:
        capture.release()
        cv.destroyAllWindows()
        save_annotations(output_path, annotations, fieldnames)
    print(f"Saved {len(annotations)} boundaries to {output_path}")


if __name__ == "__main__":
    main()

