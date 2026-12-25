from enum import Enum

class ResponseEnums(Enum):
    INVALID_JSON = 'invalid_json'
    ENROLLMENT_ALREADY_ACTIVE = 'enrollment_already_active'
    STARTED = 'started'
    CANCELLED = 'cancelled'
    UNKNOWN_ACTION = 'unknown_action'
    ERROR = 'error'
    PHOTO_REJECTED = 'photo_rejected'
    PHOTO_ACCEPTED = 'photo_accepted'
    COMPLETED = 'completed'
    UNEXPECTED_ERROR = 'unexpected_error'
    START_ENROLLMENT_FIRST = 'start_enrollment_first'
    SERVER_IS_BUSY = 'server_is_busy'
    ENROLLMENT_SESSION_EXPIRED = 'enrollment_session_expired'
    DUPLICATE_CAMERA_IDS = 'duplicate_camera_ids'