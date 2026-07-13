from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from app.domain.errors import ImageValidationError


class OpenCVFaceEngine:
    def __init__(
        self,
        detector_model_path: Path,
        recognizer_model_path: Path,
        min_face_size: int,
        min_blur_score: float,
    ) -> None:
        missing = [
            path for path in (detector_model_path, recognizer_model_path) if not path.exists()
        ]
        if missing:
            names = ", ".join(path.name for path in missing)
            raise RuntimeError(
                f"Missing face model files: {names}. Run python scripts/download_models.py"
            )

        self._detector = cv2.FaceDetectorYN.create(
            str(detector_model_path), "", (320, 320), 0.9, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_model_path), "")
        self._min_face_size = min_face_size
        self._min_blur_score = min_blur_score
        self._lock = threading.Lock()

    def extract_embedding(self, image_bytes: bytes) -> np.ndarray:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ImageValidationError("invalid_image", "The upload is not a readable image.")

        height, width = image.shape[:2]
        with self._lock:
            self._detector.setInputSize((width, height))
            _, faces = self._detector.detect(image)

            if faces is None or len(faces) == 0:
                raise ImageValidationError("face_not_found", "No face was detected in the image.")
            if len(faces) > 1:
                raise ImageValidationError(
                    "multiple_faces", "The image must contain exactly one visible face."
                )

            face = faces[0]
            face_width, face_height = float(face[2]), float(face[3])
            if min(face_width, face_height) < self._min_face_size:
                raise ImageValidationError(
                    "face_too_small",
                    "Move closer to the camera; "
                    f"the face must be at least {self._min_face_size}px.",
                )

            aligned = self._recognizer.alignCrop(image, face)
            blur_score = float(cv2.Laplacian(aligned, cv2.CV_64F).var())
            if blur_score < self._min_blur_score:
                raise ImageValidationError(
                    "image_too_blurry",
                    "The face is too blurry. Hold still and use better lighting.",
                )

            embedding = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)

        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm == 0:
            raise ImageValidationError("invalid_embedding", "A face template could not be created.")
        return embedding / norm
