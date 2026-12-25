import asyncio
import logging
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import onnxruntime as ort
from fastapi import FastAPI

from controllers.CameraController import CameraController
from helpers.config import Settings, get_settings
from routes import base, enrollment, session
from services import (
    BackendClient,
    CameraManager,
    CameraPipelineManager,
    CourseDatabaseManager,
    SessionManager,
)
from vision import ArcFaceProvider, FaceAligner, FaceQualityAssessment, SCRFDProvider

logger = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_DETECTION_MODEL = "scrfd_2.5g_bnkps.onnx"
EMBEDDING_MODEL = "w600k_r50.onnx"


def create_detection_model(settings: Settings) -> SCRFDProvider:
    model_path = WEIGHTS_DIR / settings.DETECTION_MODEL

    if not model_path.is_file():
        logger.warning(
            "%s not found, falling back to %s",
            settings.DETECTION_MODEL, DEFAULT_DETECTION_MODEL,
        )
        model_path = WEIGHTS_DIR / DEFAULT_DETECTION_MODEL

    if not model_path.is_file():
        raise FileNotFoundError(f"SCRFD weights not found: {model_path}")

    return SCRFDProvider(
        model_path=str(model_path),
        confidence_threshold=settings.DETECTION_CONFIDENCE_THRESHOLD,
        nms_threshold=settings.NMS_IOU_THRESHOLD,
        providers=settings.ONNX_PROVIDER,
    )


def create_embedding_model(settings: Settings) -> ArcFaceProvider:
    # ArcFaceProvider raises FileNotFoundError if the weights are missing.
    return ArcFaceProvider(
        model_path=str(WEIGHTS_DIR / EMBEDDING_MODEL),
        providers=settings.ONNX_PROVIDER,
    )


async def _stop_all_sessions(session_manager: SessionManager) -> None:
    sessions = await session_manager.list_sessions()
    await asyncio.gather(
        *(session_manager.stop_session(s.session_id) for s in sessions),
        return_exceptions=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()

    detection_model = None
    embedding_model = None
    session_manager = None
    backend_client = None

    try:
        ort.preload_dlls()
        logger.info("STARTUP 1: ONNX DLLs loaded")

        detection_model = create_detection_model(settings)
        logger.info("STARTUP 2: SCRFD loaded")

        embedding_model = create_embedding_model(settings)
        logger.info("STARTUP 3: ArcFace loaded")

        alignment_model = FaceAligner()
        logger.info("STARTUP 4: FaceAligner initialized")

        app.state.detection_model = detection_model
        app.state.embedding_model = embedding_model
        app.state.alignment_model = alignment_model
        app.state.face_quality_model = FaceQualityAssessment(config=settings)
        logger.info("STARTUP 5: FaceQualityAssessment initialized")

        app.state.enrollment_semaphore = asyncio.Semaphore(
            settings.MAX_ENROLLMENT_CONNECTIONS
        )

        backend_client = BackendClient(
            base_url=settings.BACKEND_BASE_URL,
            course_database_path=settings.BACKEND_COURSE_DATABASE_PATH,
            api_key=settings.BACKEND_API_KEY,
            timeout=settings.BACKEND_TIMEOUT,
            max_retries=settings.BACKEND_MAX_RETRIES,
        )
        logger.info("STARTUP 6: BackendClient initialized")
        camera_pipeline_manager = CameraPipelineManager(
            camera_manager=CameraManager(),
            camera_controller_factory=partial(
                CameraController,
                detection_model=detection_model,
                alignment_model=alignment_model,
                embedding_model=embedding_model,
            ),
        )
        logger.info("STARTUP 7: CameraPipelineManager initialized")
        session_manager = SessionManager(
            camera_pipeline_manager=camera_pipeline_manager,
            course_database_manager=CourseDatabaseManager(
                backend_client=backend_client,
                cache_dir=settings.COURSE_CACHE_DIR,
            ),
        )
        logger.info("STARTUP 8: SessionManager initialized")
        app.state.session_manager = session_manager
        yield

    except Exception:
        logger.exception("APPLICATION STARTUP FAILED")
        raise

    finally:
        logger.info("SHUTDOWN: Cleaning up")
        # 1. Stop active sessions while models are still alive
        if session_manager is not None:
            await _stop_all_sessions(session_manager)

        if backend_client is not None:
            await backend_client.aclose()

        # 2. Release models
        if detection_model is not None:
            detection_model.release_model()
        if embedding_model is not None:
            embedding_model.release_model()
        logger.info("SHUTDOWN COMPLETE")

app = FastAPI(lifespan=lifespan)

app.include_router(enrollment.enrollment_router)
app.include_router(base.base_router)
app.include_router(session.session_router)
