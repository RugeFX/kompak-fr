from datetime import datetime

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    code: str
    message: str


class FaceRegistrationResponse(BaseModel):
    face_id: str = Field(description="Service-generated UUID for this enrollment")
    created_at: datetime
    model: str


class FaceSearchResponse(BaseModel):
    matched: bool
    face_id: str | None = None
    similarity: float | None = Field(default=None, ge=-1, le=1)
    threshold: float = Field(ge=-1, le=1)


class FaceResponse(BaseModel):
    face_id: str
    created_at: datetime
    model: str


class HealthResponse(BaseModel):
    status: str
    model: str
    registered_faces: int
