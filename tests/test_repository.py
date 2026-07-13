from pathlib import Path

import numpy as np

from app.infrastructure.repository import FaceRepository


def test_repository_persists_embeddings_without_images(tmp_path: Path) -> None:
    repository = FaceRepository(tmp_path / "faces.db")
    repository.initialize()
    created = repository.create(np.array([1.0, 0.0, 0.0], dtype=np.float32), "test-model", "v1")

    reloaded = FaceRepository(tmp_path / "faces.db")
    record = reloaded.all("test-model", "v1")[0]

    assert record.face_id == created.face_id
    np.testing.assert_array_equal(record.embedding, np.array([1.0, 0.0, 0.0]))
    assert reloaded.count() == 1
