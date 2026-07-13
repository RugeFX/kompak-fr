# Kompak Face Service

A small HTTP service for registering and finding faces in an attendance workflow. It stores
only normalized face embeddings and service-generated UUIDs; uploaded images are decoded in
memory and are not persisted.

This first version performs **face recognition, not liveness detection**. A photograph shown
to the camera may be accepted. Use it for development or supervised attendance until a
liveness layer is added.

## What it provides

- Register exactly one visible face and receive a new `face_id` UUID.
- Find the strongest registered match above a configurable similarity threshold.
- Check or delete a registration by `face_id`.
- Shared API-key authentication for all face operations.
- A file upload and camera test interface at `/demo`.
- SQLite storage, CPU inference, and a Docker deployment path.

The main backend should store the returned `face_id` beside its own person ID. Attendance
events and person details remain outside this service.

## Local setup

Python 3.11–3.14 is supported.

```bash
make setup
cp .env.example .env
```

Replace the development API key in `.env`, then start the service:

```bash
make run
```

Open:

- Test interface: <http://localhost:8000/demo>
- Interactive API documentation: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

The model downloader retrieves checksum-pinned YuNet and SFace files from OpenCV Zoo.
Their notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## API

Every `/api/v1` request requires `X-API-Key`.

### Register a face

```bash
curl -X POST http://localhost:8000/api/v1/faces \
  -H "X-API-Key: $FACE_API_KEY" \
  -F "image=@person.jpg"
```

```json
{
  "face_id": "4f454f1c-cc13-47d1-89b3-17b6c6807e22",
  "created_at": "2026-07-13T12:00:00Z",
  "model": "opencv-sface:2021dec"
}
```

### Find the best match

```bash
curl -X POST http://localhost:8000/api/v1/faces/search \
  -H "X-API-Key: $FACE_API_KEY" \
  -F "image=@attendance.jpg"
```

A rejected comparison returns HTTP 200 with `matched: false`; that is a valid recognition
result, not an API error.

```json
{
  "matched": false,
  "face_id": null,
  "similarity": 0.38,
  "threshold": 0.45
}
```

Other operations:

```text
GET    /api/v1/faces/{face_id}
DELETE /api/v1/faces/{face_id}
GET    /health
```

Images must be JPEG, PNG, or WebP, no larger than 10 MB, and contain exactly one clear face.
The defaults also reject faces smaller than 80 pixels and visibly blurred captures.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `FACE_API_KEY` | `dev-only-change-me` | Shared key; replace before any deployment |
| `FACE_DATABASE_PATH` | `data/faces.db` | SQLite database file |
| `FACE_MODEL_DIR` | `models` | Downloaded ONNX models |
| `FACE_MATCH_THRESHOLD` | `0.45` | Minimum cosine similarity for an accepted match |
| `FACE_MAX_UPLOAD_BYTES` | `10485760` | Upload size limit |
| `FACE_MIN_FACE_SIZE` | `80` | Smallest accepted face width or height in pixels |
| `FACE_MIN_BLUR_SCORE` | `60` | Minimum Laplacian sharpness score |

`0.45` is a deliberately conservative starting threshold, not a final attendance policy.
Before production use, test genuine and non-matching captures from the actual cameras and
lighting, then adjust the threshold based on false accepts and false rejects.

## Docker

```bash
FACE_API_KEY='replace-with-a-long-random-secret' docker compose up --build
```

SQLite data is kept in the `face-data` volume. A small Linux VPS with persistent disk is a
better fit for this native inference workload than a serverless edge worker.

## Verification

```bash
make test
make lint
```
