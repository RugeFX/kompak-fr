from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.domain.errors import ImageValidationError
from app.main import create_app


class FakeFaceEngine:
    def extract_embedding(self, image_bytes: bytes) -> np.ndarray:
        if image_bytes == b"invalid":
            raise ImageValidationError("face_not_found", "No face was detected in the image.")
        if image_bytes == b"different":
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def client(tmp_path: Path, **overrides: object) -> TestClient:
    values: dict[str, object] = {
        "api_key": "test-secret",
        "database_path": tmp_path / "faces.db",
        "model_dir": tmp_path / "models",
        "match_threshold": 0.45,
        "max_upload_bytes": 1024,
        "min_face_size": 80,
        "min_blur_score": 60.0,
    }
    values.update(overrides)
    return TestClient(create_app(settings=Settings(**values), engine=FakeFaceEngine()))


def image(data: bytes = b"same") -> dict[str, tuple[str, bytes, str]]:
    return {"image": ("face.jpg", data, "image/jpeg")}


def auth() -> dict[str, str]:
    return {"X-API-Key": "test-secret"}


def test_registration_search_lookup_and_delete(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        registration = api.post("/api/v1/faces", headers=auth(), files=image())
        assert registration.status_code == 201
        face_id = registration.json()["face_id"]

        lookup = api.get(f"/api/v1/faces/{face_id}", headers=auth())
        assert lookup.status_code == 200
        assert lookup.json()["face_id"] == face_id

        match = api.post("/api/v1/faces/search", headers=auth(), files=image())
        assert match.status_code == 200
        assert match.json() == {
            "matched": True,
            "face_id": face_id,
            "similarity": 1.0,
            "threshold": 0.45,
        }

        no_match = api.post("/api/v1/faces/search", headers=auth(), files=image(b"different"))
        assert no_match.status_code == 200
        assert no_match.json()["matched"] is False
        assert no_match.json()["face_id"] is None

        deleted = api.delete(f"/api/v1/faces/{face_id}", headers=auth())
        assert deleted.status_code == 204
        assert api.get(f"/api/v1/faces/{face_id}", headers=auth()).status_code == 404


def test_search_with_empty_registry_is_not_an_error(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        response = api.post("/api/v1/faces/search", headers=auth(), files=image())
    assert response.status_code == 200
    assert response.json()["matched"] is False
    assert response.json()["similarity"] is None


def test_api_key_is_required(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        response = api.post("/api/v1/faces", files=image())
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"


def test_face_validation_error_has_stable_shape(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        response = api.post("/api/v1/faces", headers=auth(), files=image(b"invalid"))
    assert response.status_code == 422
    assert response.json() == {
        "code": "face_not_found",
        "message": "No face was detected in the image.",
    }


def test_upload_size_and_type_are_validated(tmp_path: Path) -> None:
    with client(tmp_path, max_upload_bytes=4) as api:
        too_large = api.post("/api/v1/faces", headers=auth(), files=image(b"12345"))
        wrong_type = api.post(
            "/api/v1/faces",
            headers=auth(),
            files={"image": ("face.gif", b"gif", "image/gif")},
        )
    assert too_large.status_code == 413
    assert too_large.json()["code"] == "image_too_large"
    assert wrong_type.status_code == 422
    assert wrong_type.json()["code"] == "unsupported_image_type"


def test_health_and_demo_are_public(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        health = api.get("/health")
        demo = api.get("/demo")
    assert health.status_code == 200
    assert health.json()["registered_faces"] == 0
    assert demo.status_code == 200
    assert "Face Lab" in demo.text
