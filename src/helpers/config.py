from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

SRC_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=SRC_DIR / ".env",  # independent of the working directory
        env_file_encoding="utf-8",
        env_ignore_empty=True,      # "KEY=" keeps the default
        case_sensitive=False,
        extra="ignore",
    )
    # ################ App ################
    APP_NAME: str
    APP_VERSION: str

    # ################ Detection ################
    DETECTION_MODEL: str = "scrfd_2.5g_bnkps.onnx"
    SESSION_DETECTION_THRESHOLD: float = 0.25
    ENROLLMENT_DETECTION_THRESHOLD: float = 0.3
    NMS_IOU_THRESHOLD: float = 0.4
    ONNX_PROVIDER: list[str] = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    # ################ ByteTrack ################
    TRACK_THRESHOLD: float = 0.5
    LOW_TRACK_THRESHOLD: float = 0.29
    MATCH_THRESHOLD: float = 0.8
    TRACK_BUFFER: int = 10
    FRAME_RATE: int = 30
    BYTETRACK_MOT20: bool = False

    # ################ Enrollment ################
    REQUIRED_PHOTOS: int = 3
    PERSON_MIN_CONFIDENCE_THRESHOLD: float = 0.6
    MAX_IMAGE_SIZE: int = 5242880
    MAX_SESSION_DURATION: int = 300  # seconds
    MIN_IMAGE_INTERVAL: float = 0.5  # seconds
    MAX_ENROLLMENT_CONNECTIONS: int = 10
    MESSAGE_TIME_OUT: float = 50.0
    ENROLLMENT_ACQUIRING_TIME_OUT: float = 5.0
    DUPLICATE_THRESHOLD: float = 0.95
    # ################ Face quality ################
    MIN_BLUR_SCORE: float = 80.0
    MIN_BRIGHTNESS: float = 40.0
    MAX_BRIGHTNESS: float = 220.0

    # ################ Cameras ################
    CAMERA_REGISTRY: dict[str, int | str] = None
    QUEUE_SIZE: int = 10
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 640
    # Consecutive failed reads before a camera is reported as broken (~5 s).
    CAMERA_MAX_READ_FAILURES: int = 100

    # ################ Recognition ################
    RECOGNITION_INTERVAL_PER_TRACK: int = 15
    RECOGNITION_THRESHOLD: float = 0.5
    EMBEDDINGS_DIM: int = 512

    # ################ Backend ################
    BACKEND_BASE_URL: str = ""
    # {course_id} is replaced with the requested course
    BACKEND_COURSE_DATABASE_PATH: str = "/courses/{course_id}/embeddings"
    BACKEND_API_KEY: str | None = None
    BACKEND_TIMEOUT: float = 30.0  # seconds
    BACKEND_MAX_RETRIES: int = 3  # total attempts
    COURSE_CACHE_DIR: str = "cached_database"

    # ################ Attendance ################
    # A student is counted at most once per window, no matter how many cameras see them.
    ATTENDANCE_WINDOW_SECONDS: float = 30.0


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
