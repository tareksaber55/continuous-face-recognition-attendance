import logging
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from exceptions.BackendExceptions import (
    BackendError,
    BackendUnavailableError,
    CourseNotFoundError,
)
from exceptions.SessionExceptions import (
    SessionAlreadyExistsError,
    UnsupportedCameraError,
)
from helpers.config import get_settings
from schemas.session_schemas import (
    SessionAttendanceResponse,
    SessionStatusResponse,
    StartSessionRequest,
    StartSessionResponse,
)
from services.session_manager import SessionRecord
from enums.ResponseEnums import ResponseEnums


logger = logging.getLogger(__name__)

settings = get_settings()

session_router = APIRouter(prefix="/api/v1")


def _validate_cameras(camera_ids: list[str]) -> None:
    # Checked here because the cameras are opened in a background task,
    # where an error can no longer be returned by the start request.
    if len(camera_ids) != len(set(camera_ids)):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, ResponseEnums.DUPLICATE_CAMERA_IDS.value)

    unsupported = [c for c in camera_ids if c not in settings.CAMERA_REGISTRY]
    if unsupported:
        error = UnsupportedCameraError(unsupported, settings.CAMERA_REGISTRY)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error))


async def _get_session_or_404(request: Request, session_id: str) -> SessionRecord:
    session = await request.app.state.session_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    return session


def _status_fields(session: SessionRecord) -> dict:
    return {
        "session_id": session.session_id,
        "course_id": session.course_id,
        "camera_ids": session.camera_ids,
        "status": session.status,
        "started_at": session.started_at,
        "error": session.error,
    }


def _attendance_response(session: SessionRecord) -> SessionAttendanceResponse:
    return SessionAttendanceResponse(
        **_status_fields(session),
        total_windows=session.total_windows,
        attendance=session.attendance_percentages,
    )


@session_router.post("/sessions/start", status_code=status.HTTP_202_ACCEPTED)
async def start_session(data: StartSessionRequest, request: Request) -> StartSessionResponse:
    _validate_cameras(data.camera_ids)

    try:
        session = await request.app.state.session_manager.start_session(
            session_id=data.session_id or uuid.uuid4().hex,
            course_id=data.course_id,
            camera_ids=data.camera_ids,
            re_download=data.re_download,
        )

    except SessionAlreadyExistsError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e)) from e

    except CourseNotFoundError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found") from e

    except BackendUnavailableError as e:
        logger.exception("Backend unavailable for course %s", data.course_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Backend is unavailable"
        ) from e

    except BackendError as e:
        logger.exception("Invalid course database for course %s", data.course_id)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Could not load the course database"
        ) from e

    except Exception as e:
        logger.exception("Failed to start session for course %s", data.course_id)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Failed to start session"
        ) from e

    return StartSessionResponse(
        session_id=session.session_id,
        course_id=session.course_id,
        camera_ids=session.camera_ids,
        status=session.status,
    )


@session_router.post("/sessions/{session_id}/stop")
async def stop_session(session_id: str, request: Request) -> SessionAttendanceResponse:
    session = await request.app.state.session_manager.stop_session(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")

    return _attendance_response(session)


@session_router.get("/sessions")
async def list_sessions(request: Request) -> list[SessionStatusResponse]:
    sessions = await request.app.state.session_manager.list_sessions()
    return [SessionStatusResponse(**_status_fields(s)) for s in sessions]


@session_router.get("/sessions/{session_id}")
async def get_session(session_id: str, request: Request) -> SessionStatusResponse:
    session = await _get_session_or_404(request, session_id)
    return SessionStatusResponse(**_status_fields(session))


@session_router.get("/sessions/{session_id}/attendance")
async def get_attendance(session_id: str, request: Request) -> SessionAttendanceResponse:
    session = await _get_session_or_404(request, session_id)

    if session.task is None or not session.task.done():
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Attendance is available after the session ends"
        )

    return _attendance_response(session)
