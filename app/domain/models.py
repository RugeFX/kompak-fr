from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

MODEL_NAME = "opencv-sface"
MODEL_VERSION = "2021dec"


@dataclass(frozen=True, slots=True)
class FaceRecord:
    face_id: str
    embedding: np.ndarray
    model_name: str
    model_version: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class StoredFace:
    face_id: str
    model_name: str
    model_version: str
    created_at: datetime


def utc_now() -> datetime:
    return datetime.now(UTC)
