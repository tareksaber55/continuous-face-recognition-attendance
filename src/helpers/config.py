from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    # ################ App ################
    APP_NAME: str
    APP_VERSION: str
    # ################ DETECTION ################
    DETECTION_MODEL:str = "scrfd_2.5g_bnkps.onnx"
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.29
    NMS_IOU_THRESHOLD: float = 0.4

    ONNX_PROVIDER: list[str] = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]
    DETECTION_MODEL_LITERAL: list[str] = [
        "scrfd_2.5g_bnkps.onnx",
        "scrfd_10g_bnkps.onnx",
        "scrfd_34g_gnkps.onnx",
    ]
    # ################ BYTE TRACK ################

    TRACK_THRESHOLD: float = 0.5
    LOW_TRACK_THRESHOLD: float = 0.35
    MATCH_THRESHOLD: float = 0.8
    TRACK_BUFFER: int = 30
    FRAME_RATE: int = 30
    BYTETRACK_MOT20: bool = False

    # ################ ENROLLMENT ################

    REQUIRED_PHOTOS: int = 5
    PERSON_MIN_CONFIDENCE_THRESHOLD: float = 0.6
    MAX_IMAGE_SIZE : int = 5242880
    MAX_SESSION_DURATION:int = 300  # seconds
    MIN_IMAGE_INTERVAL:float = 0.5  # seconds
    MAX_ENROLLMENT_CONNECTIONS:int = 10
    MESSAGE_TIME_OUT:float = 50.0
    ENROLLMENT_ACQUIRING_TIME_OUT:float = 5.0

    ################# FaceQualityAssesment ##################
    MIN_BLUR_SCORE:float=80.0
    MIN_BRIGHTNESS:float= 40.0
    MAX_BRIGHTNESS:float= 220.0
    MIN_FACE_WIDTH:float= 80
    MIN_FACE_HEIGHT:float= 80
    MAX_YAW:float= 25.0
    MAX_PITCH:float= 20.0

    ################# Cameras ##################
    CAMERA_REGISTRY: dict[str, int | str] = {
    "laptop": 0
    }
    QUEUE_SIZE: int = 10
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 640
    
    ################# Recognition ##################
    RECOGNITION_INTERVAL_PER_TRACK:int = 10
    RECOGNITION_THRESHOLD:float = 0.4
    EMBEDDINGS_DIM: int = 512


    ################# Backend ##################
    BACKEND_BASE_URL: str = "http://localhost:5000"
    # {course_id} is replaced with the requested course
    BACKEND_COURSE_DATABASE_PATH: str = "/api/v1/courses/{course_id}/embeddings"
    BACKEND_API_KEY: str | None = None
    BACKEND_TIMEOUT: float = 30.0  # seconds
    BACKEND_MAX_RETRIES: int = 3  # total attempts
    COURSE_CACHE_DIR: str = "cashed_database"

    ################# Attendance ##################
    # A student is counted at most once per window, no matter how many cameras see them.
    ATTENDANCE_WINDOW_SECONDS: float = 60.0



'''
@lru_cache is a Python decorator that stores the result of a function 
so Python doesn't have to execute it again when called with the same arguments.
'''
@lru_cache
def get_settings() -> Settings:
    return Settings()


