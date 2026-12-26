import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime

from enums.ProcessingEnums import ProcessingEnums
from controllers.CourseRecognitionController import CourseRecognitionController
from exceptions.SessionExceptions import SessionAlreadyExistsError
from helpers.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class SessionRecord:

    session_id: str
    course_id: str
    camera_ids: list[str]

    status: str = ProcessingEnums.SESSION_STARTING_STATUS.value

    started_at: str | None = None
    started_mono: float | None = None
    ended_mono: float | None = None
    total_windows: int = 0
    error: str | None = None

    stop_event: asyncio.Event = field(
        default_factory=asyncio.Event
    )

    task: asyncio.Task | None = None

    # student_id -> number of distinct time windows the student was seen in (any camera)
    students_attendance: dict[str, int] = field(default_factory=dict)

    # student_id -> final attendance percentage (0.0 to 100.0), populated on stop
    attendance_percentages: dict[str, float] = field(default_factory=dict)

    # student_id -> index of the last global time window in which they were counted
    last_counted_window: dict[str, int] = field(default_factory=dict)

    # camera_id -> CourseRecognitionController (course database + track->student map)
    recognizers: dict = field(default_factory=dict)


class SessionManager:

    def __init__(
        self,
        camera_pipeline_manager,
        course_database_manager,
    ):
        self.camera_pipeline_manager = camera_pipeline_manager
        self.course_database_manager = course_database_manager
        self.sessions: dict[str, SessionRecord] = {}
        self.lock = asyncio.Lock()

    async def start_session(
        self,
        session_id: str,
        course_id: str,
        camera_ids: list[str],
        re_download: bool = False,
    ) -> SessionRecord:

        # Fail early: reject bad requests before downloading anything.
        if not camera_ids:
            raise ValueError("At least one camera is required")
        self._ensure_id_available(session_id)

        # Get the course database before starting video processing.
        course_database = await self.course_database_manager.get_course_database(
            course_id=course_id,
            re_download=re_download,
        )

        session = SessionRecord(
            session_id=session_id,
            course_id=course_id,
            camera_ids=camera_ids,
        )

        # One lightweight recognizer per camera (track ids are camera-specific).
        # The heavy detect/track/embed work is shared and lives in the camera pipeline.
        for camera_id in camera_ids:
            session.recognizers[camera_id] = CourseRecognitionController(
                course_database
            )

        async with self.lock:
            # Checked again: another request may have used the ID during the download.
            self._ensure_id_available(session_id)
            self.sessions[session_id] = session
            session.task = asyncio.create_task(self._run_session(session))

        logger.info("Session %s created for course %s", session_id, course_id)
        return session

    def _ensure_id_available(self, session_id: str) -> None:
        existing = self.sessions.get(session_id)
        if existing is not None and not existing.task.done():
            raise SessionAlreadyExistsError(session_id)

    async def _run_session(self, session: SessionRecord):
        subscriptions = {}
        camera_tasks = []

        try:
            # Subscribe to the shared pipeline of every requested camera.
            for camera_id in session.camera_ids:
                queue = await self.camera_pipeline_manager.subscribe(
                    camera_id,
                    session.recognizers[camera_id],
                )
                subscriptions[camera_id] = queue

            session.started_at = datetime.now().astimezone().isoformat()
            session.started_mono = time.monotonic()
            session.status = ProcessingEnums.SESSION_RUNNING_STATUS.value

            logger.info("Session %s started", session.session_id)

            # One asynchronous consumer per camera.
            for camera_id, queue in subscriptions.items():
                task = asyncio.create_task(
                    self._process_camera(
                        session=session,
                        camera_id=camera_id,
                        queue=queue,
                    )
                )
                camera_tasks.append(task)

            await session.stop_event.wait()

        except Exception as e:
            logger.exception("Session %s failed", session.session_id)
            session.error = str(e)
            session.status = ProcessingEnums.SESSION_FAILED_STATUS.value

        finally:
            session.stop_event.set()
            session.ended_mono = time.monotonic()

            for task in camera_tasks:
                task.cancel()

            if camera_tasks:
                await asyncio.gather(*camera_tasks, return_exceptions=True)

            for camera_id in subscriptions:
                try:
                    await self.camera_pipeline_manager.unsubscribe(
                        camera_id,
                        session.recognizers[camera_id],
                    )
                except Exception:
                    logger.exception("Could not release camera %s", camera_id)

            self._finalize_attendance(session)
            # Free the course database and track state of the finished session.
            session.recognizers.clear()

            if session.status != ProcessingEnums.SESSION_FAILED_STATUS.value:
                session.status = ProcessingEnums.SESSION_STOPPED_STATUS.value

            logger.info("Session %s stopped", session.session_id)

    async def _process_camera(
        self,
        session: SessionRecord,
        camera_id: str,
        queue: asyncio.Queue,
    ):
        try:
            while not session.stop_event.is_set():
                # Cancelled by _run_session when the session stops.
                item = await queue.get()

                # The camera pipeline reports its own crash through the queue.
                if isinstance(item, Exception):
                    raise item

                self._count_attendance(session, item.student_ids)

        except Exception:
            logger.exception(
                "Camera %s failed in session %s",
                camera_id,
                session.session_id,
            )
            session.error = f"Processing failed for camera {camera_id}"
            session.status = ProcessingEnums.SESSION_FAILED_STATUS.value
            session.stop_event.set()
            raise

    @staticmethod
    def _count_attendance(session: SessionRecord, student_ids):
        """
        Buckets detections into fixed global time windows aligned to session start.
        Every student is evaluated against the same grid, so brief occlusions or
        camera jitter don't cause per-student cooldown drift.
        """
        if session.started_mono is None:
            return

        elapsed = max(0.0, time.monotonic() - session.started_mono)
        window_idx = int(elapsed // settings.ATTENDANCE_WINDOW_SECONDS)

        for student_id in student_ids:
            if session.last_counted_window.get(student_id) == window_idx:
                continue

            session.last_counted_window[student_id] = window_idx
            session.students_attendance[student_id] = (
                session.students_attendance.get(student_id, 0) + 1
            )

    @staticmethod
    def _finalize_attendance(session: SessionRecord):
        """
        Computes final attendance percentages once the session ends using the
        total number of elapsed fixed windows.
        """
        if session.started_mono is None or session.ended_mono is None:
            session.total_windows = 0
            session.attendance_percentages = {}
            return

        duration = max(0.0, session.ended_mono - session.started_mono)
        total_windows = max(
            1, math.ceil(duration / settings.ATTENDANCE_WINDOW_SECONDS)
        )
        session.total_windows = total_windows

        session.attendance_percentages = {
            student_id: round(min(100.0, (count / total_windows) * 100.0), 2)
            for student_id, count in session.students_attendance.items()
        }

    async def stop_session(self, session_id: str) -> SessionRecord | None:
        """Stop a session and wait until its final attendance is ready."""
        session = await self.get_session(session_id)
        if session is None:
            return None

        session.stop_event.set()
        # wait() does not cancel the session task if the caller is cancelled.
        await asyncio.wait([session.task])
        return session

    async def get_session(self, session_id: str) -> SessionRecord | None:
        async with self.lock:
            return self.sessions.get(session_id)

    async def list_sessions(self) -> list[SessionRecord]:
        async with self.lock:
            return list(self.sessions.values())