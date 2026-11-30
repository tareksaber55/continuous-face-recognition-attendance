from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from helpers.config import get_settings
from vision.face_detection.SCRFDProvider import SCRFDProvider
from vision.face_recognition.ArcFaceProvider import ArcFaceProvider
from vision.face_alignment.FaceAligner import FaceAligner
from vision.face_tracking.ByteTrack import ByteTracker
from routes import enrollment


BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"


def create_detection_model(settings):
    model_path = WEIGHTS_DIR / settings.DETECTION_MODEL

    if not model_path.is_file():
        model_path = WEIGHTS_DIR / "scrfd_2.5g_bnkps.onnx"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"SCRFD weights not found: {model_path}"
        )

    return SCRFDProvider(
        model_path=str(model_path),
        confidence_threshold=settings.DETECTION_CONFIDENCE_THRESHOLD,
        nms_threshold=settings.NMS_IOU_THRESHOLD,
        providers=settings.ONNX_PROVIDER,
    )


def create_embedding_model(settings):
    model_path = WEIGHTS_DIR / "w600k_r50.onnx"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"ArcFace weights not found: {model_path}"
        )

    return ArcFaceProvider(
        model_path=str(model_path),
        providers=settings.ONNX_PROVIDER,
    )


def create_tracker(settings):
    return ByteTracker(
        track_thresh=settings.TRACK_THRESHOLD,
        track_buffer=settings.TRACK_BUFFER,
        match_thresh=settings.MATCH_THRESHOLD,
        frame_rate=settings.FRAME_RATE,
        low_thresh=settings.LOW_TRACK_THRESHOLD,
        mot20=settings.BYTETRACK_MOT20,
    )


def release_resource(resource):
    if resource is None:
        return

    release = getattr(resource, "release_model", None)
    if not callable(release):
        release = getattr(resource, "close", None)

    if callable(release):
        release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    detection_model = None
    embedding_model = None
    alignment_model = None

    try:
        detection_model = create_detection_model(settings)
        embedding_model = create_embedding_model(settings)
        alignment_model = FaceAligner()

        app.state.detection_model = detection_model
        app.state.embedding_model = embedding_model
        app.state.alignment_model = alignment_model

        yield

    except Exception as e:
        raise RuntimeError(
            "Failed to initialize or run the application"
        ) from e

    finally:
        for resource in (
            alignment_model,
            embedding_model,
            detection_model,
        ):
            try:
                release_resource(resource)
            except Exception:
                # Log cleanup errors in production.
                pass


app = FastAPI(lifespan=lifespan)

app.include_router(enrollment.enrollment_router)
