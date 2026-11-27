"""Build a portable LARA code, provenance, and retained-results package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_DIR / "release" / "lara-reproducibility"
INCLUDE = (
    "README.md", "DATA_ACQUISITION.md", "ENVIRONMENT.md", "RUN_LOG.csv", "code", "configs",
    "raw-data", "raw-results", "processed-results",
)
EXCLUDED = {"__pycache__", ".DS_Store", "lara-venv", "release"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    for name in INCLUDE:
        source = PROJECT_DIR / name
        target = output / name
        if source.is_dir():
            shutil.copytree(
                source, target,
                ignore=lambda _root, names: [n for n in names if n in EXCLUDED or n.endswith((".pyc", ".sqlite3", ".zip"))],
            )
        elif source.exists():
            shutil.copy2(source, target)

    absolute = re.compile(r"(?:[A-Za-z]:\\\\|[A-Za-z]:\\|/Users/|/home/)")
    violations = []
    for path in output.rglob("*"):
        if not path.is_file() or path.name == "build_release_package.py":
            continue
        if absolute.search(path.read_text(encoding="utf-8", errors="ignore")):
            violations.append(path.relative_to(output).as_posix())
    if violations:
        raise RuntimeError(f"Absolute paths remain in release files: {violations}")

    manifest = output / "RELEASE_MANIFEST.csv"
    files = sorted(path for path in output.rglob("*") if path.is_file() and path != manifest)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "bytes", "sha256"])
        for path in files:
            writer.writerow([path.relative_to(output).as_posix(), path.stat().st_size, sha256(path)])
    archive = shutil.make_archive(str(output), "zip", root_dir=output)
    print(json.dumps({"files": len(files), "directory": str(output), "archive": archive}, indent=2))


if __name__ == "__main__":
    main()
