# Continuous Face Recognition Attendance

An AI-powered attendance service that detects, tracks and recognizes students throughout a lecture, then calculates each student's attendance from how long they were present, not from a single check-in.

Built with **FastAPI**, **SCRFD** (detection), **ByteTrack** (tracking) and **ArcFace** (recognition), running on **ONNX Runtime**.

<p align="center">
  <img src="src/assets/Gemini_Generated_Image_eya0xbeya0xbeya0.png" alt="Project illustration" width="800">
</p>

## Features

- **Continuous attendance:** the session is split into fixed time windows (30 s by default), and a student is counted at most once per window.
- **Multi-camera sessions:** a student seen by several cameras is not counted twice.
- **Shared camera pipelines:** each camera is processed once, even when several sessions use it.
- **Guided enrollment:** a WebSocket flow that checks photos for face count, detection confidence, blur and brightness.
- **Course database caching:** face embeddings are fetched from your backend and cached on disk.

## How it works

```mermaid
flowchart LR
    C[Camera] --> D[SCRFD<br>detect] --> T[ByteTrack<br>track] --> A[Align] --> E[ArcFace<br>embed]
    B[(Backend<br>course database)] --> M
    E --> M[Cosine similarity<br>match] --> W[Time-window<br>attendance]
```

Embeddings are computed only for tracks that still need to be identified, at most once every 5 frames per track.

## Pipeline examples

| Face detection (SCRFD) | Facial landmarks |
|:---:|:---:|
| <img src="src/assets/scrfd_10g_bnkps.onnx_confidence_0.29_nms_0.4_bboxes.jpg" alt="Detected face bounding boxes" width="400"> | <img src="src/assets/scrfd_10g_bnkps.onnx_confidence_0.29_nms_0.4_landmarks.jpg" alt="Detected facial landmarks" width="400"> |

*Detection examples from `scrfd_10g_bnkps` (confidence 0.29, NMS 0.4).*

## Project structure

```
├── docker/              Dockerfile, Compose file, entrypoint
└── src/
    ├── main.py          Application entry point and model loading
    ├── routes/          REST and WebSocket endpoints
    ├── controllers/     Camera, recognition and enrollment logic
    ├── services/        Sessions, cameras, backend client, caching
    ├── vision/          Detection, alignment, quality, recognition, tracking
    ├── helpers/         Settings
    ├── schemas/         Request and response models
    ├── enums/           Status and response values
    ├── exceptions/      Custom errors
    ├── utils/           Embedding, NMS, queue and drawing helpers
    ├── scripts/         Model weight downloaders
    └── weights/         ONNX models (not committed)
```

## Getting started

### Requirements

- Python 3.11
- A webcam or video stream
- An NVIDIA GPU is recommended; CPU execution is available as a fallback
- A backend that serves course embeddings (needed for attendance sessions)

### Run locally

The commands below use Windows syntax.

```bash
cd src
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env        # skip if you already have a .env

python -m scripts.download_scrfd_weights
python -m scripts.download_arcface_weights

uvicorn main:app --host 0.0.0.0 --port 7000 --workers 1
```

Interactive API docs are then available at `http://localhost:7000/docs`.

Use a single worker, because sessions and cameras are held in memory.

### Run with Docker

Create `src/.env` first, then from the project root:

```bash
docker compose -f docker/docker-compose.yml up --build
```

The container downloads the model weights on first start and listens on port `7000`.

The Compose file requires an NVIDIA GPU (with the NVIDIA Container Toolkit) and a camera at `/dev/video0`. It is written for a Linux host. On Windows or macOS, or without a GPU, remove or change the `deploy` and `devices` sections and use a network stream as the camera.

## Configuration

Settings are read from `src/.env`. The defaults below come from `helpers/config.py`; values in your `.env` override them.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | required | Application name |
| `APP_VERSION` | required | Application version |
| `ONNX_PROVIDER` | CUDA, then CPU | ONNX Runtime execution providers |
| `DETECTION_MODEL` | `scrfd_2.5g_bnkps.onnx` | Detection weights file |
| `DETECTION_CONFIDENCE_THRESHOLD` | `0.29` | Minimum detection score |
| `RECOGNITION_THRESHOLD` | `0.4` | Minimum cosine similarity for a match |
| `ATTENDANCE_WINDOW_SECONDS` | `30` | Length of one attendance window |
| `CAMERA_REGISTRY` | `{"laptop": 0}` | Camera ID to device index or stream URL |
| `REQUIRED_PHOTOS` | `3` | Accepted photos needed to enroll |
| `BACKEND_BASE_URL` | empty | Backend address |
| `BACKEND_COURSE_DATABASE_PATH` | `/courses/{course_id}/embeddings` | Course database endpoint |
| `BACKEND_API_KEY` | none | Sent as a Bearer token |

## API

All endpoints are under `/api/v1`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | App name and version |
| WS | `/ws/enrollment` | Enroll a student's face |
| POST | `/sessions/start` | Start an attendance session |
| POST | `/sessions/{session_id}/stop` | Stop a session and return attendance |
| GET | `/sessions` | List sessions |
| GET | `/sessions/{session_id}` | Session status |
| GET | `/sessions/{session_id}/attendance` | Attendance of an ended session |

### Start a session

```http
POST /api/v1/sessions/start
Content-Type: application/json

{
  "course_id": "CS101",
  "camera_ids": ["laptop"],
  "re_download": false
}
```

`session_id` is optional and generated if omitted. Set `re_download` to `true` to refresh the cached course database.

### Attendance result

```json
{
  "session_id": "abc123",
  "course_id": "CS101",
  "camera_ids": ["laptop"],
  "status": "...",
  "started_at": "2026-12-26T10:00:00+02:00",
  "error": null,
  "total_windows": 120,
  "attendance": { "student-1": 95.0, "student-2": 72.5 }
}
```

`attendance` maps student IDs to percentages. Students who were never recognized are not listed.

### Enrollment protocol

1. Connect to `ws://localhost:7000/api/v1/ws/enrollment`.
2. Send `{"action": "start"}`.
3. Send photos as binary messages (up to 5 MB each). Each one is answered with `photo_accepted` or `photo_rejected`.
4. After enough accepted photos, the server returns `completed` with a 512-value averaged embedding, then closes the connection.

Send `{"action": "cancel"}` to discard the current photos. The service does not store the enrollment embedding, so the client or backend must save it.

### Backend contract

The course database endpoint must return:

```json
{
  "model": "w600k_r50",
  "students_ids": ["student-1", "student-2"],
  "embeddings": [[0.01, "... 512 values"], [0.02, "... 512 values"]]
}
```

`embeddings[i]` belongs to `students_ids[i]`.

## Privacy and security

Face embeddings are biometric data. Cached course databases in `src/cashed_database/` should be protected and never committed. The API has no built-in authentication, so run it only on a trusted network or behind an authenticating gateway. Obtain students' consent before enrolling them.

## License

The code is released under the [MIT License](LICENSE), © 2026 Tarek Saber.

The pretrained models have their own terms. InsightFace models, for example, are provided for non-commercial research use, so check each model's license before deployment.
