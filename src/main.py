from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from helpers.config import get_settings
from vision import SCRFDProvider,FaceQualityAssessment,ArcFaceProvider,FaceAligner
from routes import enrollment,base,session
import onnxruntime as ort
import asyncio
import logging
from services import SessionManager,CameraPipelineManager,CourseDatabaseManager,CameraManager,BackendClient
from controllers.CameraController import CameraController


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



@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()

    detection_model = None
    embedding_model = None
    alignment_model = None
    session_manager = None
    backend_client = None

    try:
        ort.preload_dlls()
        detection_model = create_detection_model(settings)
        embedding_model = create_embedding_model(settings)
        alignment_model = FaceAligner()
        face_quality_model = FaceQualityAssessment(config=settings)

        app.state.detection_model = detection_model
        app.state.embedding_model = embedding_model
        app.state.alignment_model = alignment_model
        app.state.face_quality_model = face_quality_model
        app.state.enrollment_semaphore = asyncio.Semaphore(
            settings.MAX_ENROLLMENT_CONNECTIONS
        )

        def camera_controller_factory():
            return CameraController(
                detection_model=app.state.detection_model,
                alignment_model=app.state.alignment_model,
                embedding_model=app.state.embedding_model,
            )

        backend_client = BackendClient(
            base_url=settings.BACKEND_BASE_URL,
            course_database_path=settings.BACKEND_COURSE_DATABASE_PATH,
            api_key=settings.BACKEND_API_KEY,
            timeout=settings.BACKEND_TIMEOUT,
            max_retries=settings.BACKEND_MAX_RETRIES,
        )
        course_database_manager = CourseDatabaseManager(
            backend_client=backend_client,
            cache_dir=settings.COURSE_CACHE_DIR,
        )
        camera_manager = CameraManager()
        camera_pipeline_manager = CameraPipelineManager(
            camera_manager=camera_manager,
            camera_controller_factory=camera_controller_factory,
        )
        session_manager = SessionManager(
            camera_pipeline_manager=camera_pipeline_manager,
            course_database_manager=course_database_manager,
        )
        app.state.session_manager = session_manager
        yield

    except Exception as e:
        raise RuntimeError("Failed to initialize the application") from e

    finally:
        # 1. Stop active sessions while models are still alive
        if session_manager is not None:
            sessions = await session_manager.list_sessions()
            await asyncio.gather(
                *[
                    session_manager.stop_session(session_id=s.id)
                    for s in sessions
                ],
                return_exceptions=True,
            )
            app.state.session_manager = None

        if backend_client is not None:
            await backend_client.aclose()

        # 2. Release models
        if detection_model is not None:
            detection_model.release_model()
        if embedding_model is not None:
            embedding_model.release_model()
        app.state.detection_model = None
        app.state.embedding_model = None
        app.state.alignment_model = None
        app.state.face_quality_model = None

    


app = FastAPI(lifespan=lifespan)

app.include_router(enrollment.enrollment_router)
app.include_router(base.base_router)
app.include_router(session.session_router)