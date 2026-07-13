from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.models import MODEL_NAME, MODEL_VERSION, StoredFace
from app.infrastructure.repository import FaceRepository


@dataclass(frozen=True, slots=True)
class MatchResult:
    matched: bool
    face_id: str | None
    similarity: float | None
    threshold: float


class FaceService:
    def __init__(self, engine: object, repository: FaceRepository, match_threshold: float) -> None:
        self.engine = engine
        self.repository = repository
        self.match_threshold = match_threshold

    def register(self, image_bytes: bytes) -> StoredFace:
        embedding = self.engine.extract_embedding(image_bytes)
        return self.repository.create(embedding, MODEL_NAME, MODEL_VERSION)

    def search(self, image_bytes: bytes) -> MatchResult:
        query = self.engine.extract_embedding(image_bytes)
        candidates = self.repository.all(MODEL_NAME, MODEL_VERSION)
        if not candidates:
            return MatchResult(False, None, None, self.match_threshold)

        scores = np.asarray(
            [float(np.dot(query, candidate.embedding)) for candidate in candidates],
            dtype=np.float32,
        )
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        matched = best_score >= self.match_threshold
        return MatchResult(
            matched=matched,
            face_id=candidates[best_index].face_id if matched else None,
            similarity=best_score,
            threshold=self.match_threshold,
        )
