"""Build a portable, video-free DART reproducibility package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_DIR / "release" / "dart-reproducibility"
INCLUDE = (
    "README.md",
    "DART_CHECKPOINT.md",
    "code",
    "configs",
    "models",
    "protocol",
    "raw-data",
    "annotations",
    "results",
    "tuning-evidence",
)
EXCLUDED_NAMES = {"__pycache__", ".DS_Store"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def excluded(path: Path) -> bool:
    return any(part in EXCLUDED_NAMES for part in path.parts) or path.suffix == ".pyc"


def copy_selected(output: Path) -> None:
    for name in INCLUDE:
        source = PROJECT_DIR / name
        target = output / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=lambda _root, names: [n for n in names if n in EXCLUDED_NAMES or n.endswith(".pyc")])
        elif source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def portable_path(value: str) -> str:
    normalized = value.replace("\\", "/")
    marker = "revision-experiments/dart/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    name = Path(normalized).name
    if re.match(r"^p\d+_v\d+\.(mp4|mov)$", name, flags=re.IGNORECASE):
        return f"participant-videos/{name}"
    return value


def sanitize_json(value: object) -> object:
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, str):
        return portable_path(value)
    return value


def sanitize_package(output: Path) -> None:
    for path in output.rglob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(sanitize_json(value), indent=2) + "\n", encoding="utf-8")


def environment_record() -> dict:
    packages = {}
    for name in ("numpy", "opencv-contrib-python", "mediapipe", "certifi"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "packages": packages,
        "mediapipe_model_sha256": sha256(PROJECT_DIR / "models" / "hand_landmarker.task"),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(output: Path) -> None:
    manifest = output / "RELEASE_MANIFEST.csv"
    files = sorted(path for path in output.rglob("*") if path.is_file() and path != manifest)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "bytes", "sha256"])
        for path in files:
            writer.writerow([path.relative_to(output).as_posix(), path.stat().st_size, sha256(path)])


def verify(output: Path) -> None:
    forbidden = ("/Users/", "C:\\Users\\", "D:\\")
    violations = []
    for path in output.rglob("*"):
        if not path.is_file() or path.suffix.lower() in {".npz", ".task", ".pyc"}:
            continue
        if path.name == "build_release_package.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(token in text for token in forbidden):
            violations.append(str(path.relative_to(output)))
    if violations:
        raise RuntimeError(f"Non-portable or raw-video references remain in: {violations}")


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    copy_selected(output)
    sanitize_package(output)
    (output / "ENVIRONMENT.json").write_text(
        json.dumps(environment_record(), indent=2) + "\n", encoding="utf-8"
    )
    verify(output)
    write_manifest(output)
    archive = shutil.make_archive(str(output), "zip", root_dir=output)
    print(f"Built portable package: {output}")
    print(f"Built archive: {archive}")


if __name__ == "__main__":
    main()
