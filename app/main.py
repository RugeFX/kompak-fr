import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Request, Security, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader

from app.api.schemas import (
    ErrorResponse,
    FaceRegistrationResponse,
    FaceResponse,
    FaceSearchResponse,
    HealthResponse,
)
from app.core.config import DEFAULT_DEV_API_KEY, Settings, get_settings
from app.domain.errors import ServiceError
from app.domain.models import MODEL_NAME, MODEL_VERSION
from app.domain.service import FaceService
from app.infrastructure.face_engine import OpenCVFaceEngine
from app.infrastructure.repository import FaceRepository

logger = logging.getLogger(__name__)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}


def create_app(
    settings: Settings | None = None,
    engine: object | None = None,
    repository: FaceRepository | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_repository = repository or FaceRepository(active_settings.database_path)
        active_repository.initialize()
        active_engine = engine or OpenCVFaceEngine(
            active_settings.detector_model_path,
            active_settings.recognizer_model_path,
            active_settings.min_face_size,
            active_settings.min_blur_score,
        )
        application.state.face_service = FaceService(
            active_engine, active_repository, active_settings.match_threshold
        )
        application.state.repository = active_repository
        if active_settings.api_key == DEFAULT_DEV_API_KEY:
            logger.warning("Using the development API key. Set FACE_API_KEY before deployment.")
        yield

    application = FastAPI(
        title="Kompak Face Service",
        version="0.1.0",
        description=(
            "Embeddings-only face enrollment and best-match recognition. "
            "This version does not perform liveness detection."
        ),
        lifespan=lifespan,
    )

    async def require_api_key(
        supplied_key: Annotated[str | None, Security(api_key_header)],
    ) -> None:
        valid_key = supplied_key is not None and secrets.compare_digest(
            supplied_key, active_settings.api_key
        )
        if not valid_key:
            raise ServiceError("unauthorized", "A valid X-API-Key header is required.", 401)

    def service(request: Request) -> FaceService:
        return request.app.state.face_service

    def repo(request: Request) -> FaceRepository:
        return request.app.state.repository

    ApiKeyDependency = Annotated[None, Security(require_api_key)]
    FaceServiceDependency = Annotated[FaceService, Depends(service)]
    RepositoryDependency = Annotated[FaceRepository, Depends(repo)]
    ImageUpload = Annotated[
        UploadFile,
        File(description="A JPEG, PNG, or WebP image containing one face"),
    ]

    @application.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message},
            headers={"WWW-Authenticate": "APIKey"} if exc.status_code == 401 else None,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_error = exc.errors()[0] if exc.errors() else {}
        return JSONResponse(
            status_code=422,
            content={
                "code": "invalid_request",
                "message": str(first_error.get("msg", "The request is invalid.")),
            },
        )

    @application.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        return FileResponse(_static_file("demo.html"))

    @application.get("/demo", include_in_schema=False)
    async def demo() -> FileResponse:
        return FileResponse(_static_file("demo.html"))

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(repository: RepositoryDependency) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=f"{MODEL_NAME}:{MODEL_VERSION}",
            registered_faces=repository.count(),
        )

    error_responses = {
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    }

    @application.post(
        "/api/v1/faces",
        response_model=FaceRegistrationResponse,
        status_code=status.HTTP_201_CREATED,
        responses=error_responses,
        tags=["Faces"],
    )
    async def register_face(
        image: ImageUpload,
        _: ApiKeyDependency,
        face_service: FaceServiceDependency,
    ) -> FaceRegistrationResponse:
        image_bytes = await _read_image(image, active_settings)
        record = face_service.register(image_bytes)
        return FaceRegistrationResponse(
            face_id=record.face_id,
            created_at=record.created_at,
            model=f"{record.model_name}:{record.model_version}",
        )

    @application.post(
        "/api/v1/faces/search",
        response_model=FaceSearchResponse,
        responses=error_responses,
        tags=["Faces"],
    )
    async def search_faces(
        image: ImageUpload,
        _: ApiKeyDependency,
        face_service: FaceServiceDependency,
    ) -> FaceSearchResponse:
        image_bytes = await _read_image(image, active_settings)
        result = face_service.search(image_bytes)
        return FaceSearchResponse(
            matched=result.matched,
            face_id=result.face_id,
            similarity=result.similarity,
            threshold=result.threshold,
        )

    @application.get(
        "/api/v1/faces/{face_id}",
        response_model=FaceResponse,
        responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
        tags=["Faces"],
    )
    async def get_face(
        face_id: str,
        _: ApiKeyDependency,
        repository: RepositoryDependency,
    ) -> FaceResponse:
        record = repository.get(face_id)
        if record is None:
            raise ServiceError("face_not_found", "No registered face has that ID.", 404)
        return FaceResponse(
            face_id=record.face_id,
            created_at=record.created_at,
            model=f"{record.model_name}:{record.model_version}",
        )

    @application.delete(
        "/api/v1/faces/{face_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
        tags=["Faces"],
    )
    async def delete_face(
        face_id: str,
        _: ApiKeyDependency,
        repository: RepositoryDependency,
    ) -> Response:
        if not repository.delete(face_id):
            raise ServiceError("face_not_found", "No registered face has that ID.", 404)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return application


async def _read_image(upload: UploadFile, settings: Settings) -> bytes:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise ServiceError("unsupported_image_type", "Upload a JPEG, PNG, or WebP image.", 422)
    content = await upload.read(settings.max_upload_bytes + 1)
    if not content:
        raise ServiceError("empty_image", "The uploaded image is empty.", 422)
    if len(content) > settings.max_upload_bytes:
        raise ServiceError(
            "image_too_large",
            f"The image exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
            413,
        )
    return content


def _static_file(name: str) -> Path:
    return Path(__file__).parent / "static" / name


app = create_app()
