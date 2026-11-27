"""Build Machete templates from manually annotated development sessions only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from literature_baselines import landmark_feature


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "intermediate" / "models" / "machete_templates.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="+", type=Path, help="Development session directories")
    parser.add_argument("--annotations-root", type=Path, default=PROJECT_DIR / "annotations")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels: list[str] = []
    families: list[str] = []
    features: list[np.ndarray] = []
    sources: list[dict] = []
    seen: set[str] = set()
    for session in args.session:
        metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
        annotation_path = (
            args.annotations_root / metadata["participant_id"] / metadata["condition"]
            / metadata["session_id"] / "boundaries.csv"
        )
        with annotation_path.open(newline="", encoding="utf-8") as stream:
            annotations = list(csv.DictReader(stream))
        arrays = np.load(session / "landmarks.npz")
        landmarks, valid = arrays["landmarks"], arrays["valid"]
        for row in annotations:
            label = row["gesture_class"]
            if label in seen:
                continue
            start, end = int(row["start_recorded_index"]), int(row["end_recorded_index"])
            if not np.all(valid[start : end + 1]):
                raise RuntimeError(f"Template {row['gesture_id']} contains missing landmarks")
            trajectory = np.asarray([landmark_feature(item) for item in landmarks[start : end + 1]])
            labels.append(label)
            families.append(row["trigger_family"])
            features.append(trajectory)
            sources.append({"gesture_id": row["gesture_id"], "session": str(session.resolve())})
            seen.add(label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        labels=np.asarray(labels),
        families=np.asarray(families),
        features=np.asarray(features, dtype=object),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps({"development_only": True, "templates": sources}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(labels)} templates to {args.output}: {', '.join(labels)}")


if __name__ == "__main__":
    main()
