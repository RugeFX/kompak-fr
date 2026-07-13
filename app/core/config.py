from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_DEV_API_KEY = "dev-only-change-me"


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


@dataclass(frozen=True, slots=True)
class Settings:
    api_key: str = DEFAULT_DEV_API_KEY
    database_path: Path = Path("data/faces.db")
    model_dir: Path = Path("models")
    match_threshold: float = 0.45
    max_upload_bytes: int = 10 * 1024 * 1024
    min_face_size: int = 80
    min_blur_score: float = 60.0

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.getenv("FACE_API_KEY", DEFAULT_DEV_API_KEY),
            database_path=_project_path(os.getenv("FACE_DATABASE_PATH", "data/faces.db")),
            model_dir=_project_path(os.getenv("FACE_MODEL_DIR", "models")),
            match_threshold=float(os.getenv("FACE_MATCH_THRESHOLD", "0.45")),
            max_upload_bytes=int(os.getenv("FACE_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            min_face_size=int(os.getenv("FACE_MIN_FACE_SIZE", "80")),
            min_blur_score=float(os.getenv("FACE_MIN_BLUR_SCORE", "60")),
        )

    @property
    def detector_model_path(self) -> Path:
        return self.model_dir / "face_detection_yunet_2023mar.onnx"

    @property
    def recognizer_model_path(self) -> Path:
        return self.model_dir / "face_recognition_sface_2021dec.onnx"


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
