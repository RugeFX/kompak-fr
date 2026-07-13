from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from app.domain.models import FaceRecord, StoredFace, utc_now


class FaceRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._write_lock = threading.Lock()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS faces (
                    face_id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def create(self, embedding: np.ndarray, model_name: str, model_version: str) -> StoredFace:
        face_id = str(uuid.uuid4())
        created_at = utc_now()
        normalized = np.asarray(embedding, dtype="<f4").reshape(-1)

        with self._write_lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO faces (
                    face_id, embedding, embedding_dimension, model_name, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    face_id,
                    normalized.tobytes(),
                    normalized.size,
                    model_name,
                    model_version,
                    created_at.isoformat(),
                ),
            )

        return StoredFace(face_id, model_name, model_version, created_at)

    def get(self, face_id: str) -> StoredFace | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT face_id, model_name, model_version, created_at
                FROM faces WHERE face_id = ?
                """,
                (face_id,),
            ).fetchone()
        if row is None:
            return None
        return StoredFace(row["face_id"], row["model_name"], row["model_version"], _date(row))

    def all(self, model_name: str, model_version: str) -> list[FaceRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    face_id, embedding, embedding_dimension,
                    model_name, model_version, created_at
                FROM faces
                WHERE model_name = ? AND model_version = ?
                ORDER BY created_at
                """,
                (model_name, model_version),
            ).fetchall()

        records: list[FaceRecord] = []
        for row in rows:
            embedding = np.frombuffer(row["embedding"], dtype="<f4").copy()
            if embedding.size != row["embedding_dimension"]:
                raise RuntimeError(f"Stored embedding for {row['face_id']} is corrupted")
            records.append(
                FaceRecord(
                    face_id=row["face_id"],
                    embedding=embedding,
                    model_name=row["model_name"],
                    model_version=row["model_version"],
                    created_at=_date(row),
                )
            )
        return records

    def delete(self, face_id: str) -> bool:
        with self._write_lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM faces WHERE face_id = ?", (face_id,))
        return cursor.rowcount > 0

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM faces").fetchone()
        return int(row["count"])

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()


def _date(row: sqlite3.Row) -> datetime:
    return datetime.fromisoformat(row["created_at"])
