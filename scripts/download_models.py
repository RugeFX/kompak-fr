#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelDownload:
    filename: str
    url: str
    sha256: str


MODELS = (
    ModelDownload(
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    ModelDownload(
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def download(model: ModelDownload, model_dir: Path) -> None:
    target = model_dir / model.filename
    if target.exists() and digest(target) == model.sha256:
        print(f"Ready: {model.filename}")
        return

    temporary = target.with_suffix(".download")
    print(f"Downloading {model.filename} ...")
    try:
        urllib.request.urlretrieve(model.url, temporary)
        actual = digest(temporary)
        if actual != model.sha256:
            raise RuntimeError(
                f"Checksum mismatch for {model.filename}: expected {model.sha256}, got {actual}"
            )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        download(model, model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
