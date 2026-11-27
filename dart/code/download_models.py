"""Download the official MediaPipe Hand Landmarker model bundle."""

from __future__ import annotations

import hashlib
import ssl
import urllib.request
from pathlib import Path

import certifi


URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
TARGET = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Model already exists: {TARGET}")
        print(f"sha256={sha256(TARGET)}")
        return
    temporary = TARGET.with_suffix(".download")
    print(f"Downloading official MediaPipe model to {TARGET} ...")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, context=context) as response:
        with temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    temporary.replace(TARGET)
    print(f"sha256={sha256(TARGET)}")


if __name__ == "__main__":
    main()
