import asyncio
import logging
import time

from dataclasses import dataclass, field
from datetime import datetime
from enums.ProcessingEnums import ProcessingEnums
from controllers.CourseRecognitionController import CourseRecognitionController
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
    error: str | None = None

    stop_event: asyncio.Event = field(
        default_factory=asyncio.Event
    )

    task: asyncio.Task | None = None

    # student_id -> number of time windows the student was seen in (any camera)
    students_attendance: dict[str, int] = field(default_factory=dict)

    # student_id -> index of the last time window in which they were counted
    last_counted_time: dict[str, int] = field(default_factory=dict)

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

        self.sessions = {}

        self.lock = asyncio.Lock()

    async def start_session(
        self,
        session_id: str,
        course_id: str,
        camera_ids: list[str],
        re_download: bool = False
    ):

        # Validate camera IDs before downloading anything.
        if not camera_ids:
            raise ValueError("At least one camera is required")

        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("Duplicate camera IDs")

        # Get the course database before starting video processing.
        course_database = (
            await self.course_database_manager.get_course_database(
                course_id=course_id,
                re_download=re_download
            )
        )

        session = SessionRecord(
            session_id=session_id,
            course_id=course_id,
            camera_ids=camera_ids
        )

        # One lightweight recognizer per camera (track ids are camera-specific).
        # The heavy detect/track/embed work is shared and lives in the camera pipeline.
        for camera_id in camera_ids:

            session.recognizers[camera_id] = (
                CourseRecognitionController(course_database)
            )

        async with self.lock:

            self.sessions[session_id] = session

            session.task = asyncio.create_task(
                self._run_session(session)
            )

        logger.info(
            "Session %s created for course %s",
            session_id,
            course_id
        )

        return session


    async def _run_session(self, session: SessionRecord):

        subscriptions = {}
        camera_tasks = []

        try:

            # Subscribe to the shared pipeline of every requested camera.
            for camera_id in session.camera_ids:

                queue = await self.camera_pipeline_manager.subscribe(
                    camera_id,
                    session.recognizers[camera_id]
                )

                subscriptions[camera_id] = queue

            session.started_at = datetime.now().astimezone().isoformat()

            session.status = ProcessingEnums.SESSION_RUNNING_STATUS.value

            logger.info(
                "Session %s started",
                session.session_id
            )

            # One asynchronous consumer per camera.
            for camera_id, queue in subscriptions.items():

                task = asyncio.create_task(
                    self._process_camera(
                        session=session,
                        camera_id=camera_id,
                        queue=queue
                    )
                )

                camera_tasks.append(task)

            await session.stop_event.wait()

        except asyncio.CancelledError:
            raise

        except Exception as e:

            logger.exception(
                "Session %s failed",
                session.session_id
            )

            session.error = str(e)
            session.status = ProcessingEnums.SESSION_FAILED_STATUS.value

        finally:

            session.stop_event.set()

            for task in camera_tasks:
                task.cancel()

            if camera_tasks:
                await asyncio.gather(*camera_tasks, return_exceptions=True)

            for camera_id in subscriptions:
                await self.camera_pipeline_manager.unsubscribe(
                    camera_id,
                    session.recognizers[camera_id]
                )

            if session.status != ProcessingEnums.SESSION_FAILED_STATUS.value:
                session.status = ProcessingEnums.SESSION_STOPPED_STATUS.value

            logger.info(
                "Session %s stopped",
                session.session_id
            )

    async def _process_camera(
        self,
        session: SessionRecord,
        camera_id: str,
        queue: asyncio.Queue
    ):

        try:

            while not session.stop_event.is_set():

                try:
                    item = await asyncio.wait_for(
                        queue.get(),
                        timeout=1.0
                    )

                except asyncio.TimeoutError:
                    continue

                # The camera pipeline reports its own crash through the queue.
                if isinstance(item, Exception):
                    raise item

                self._count_attendance(session, item.student_ids)

        except asyncio.CancelledError:
            raise

        except Exception:

            logger.exception(
                "Camera %s failed in session %s",
                camera_id,
                session.session_id
            )

            session.error = (
                f"Processing failed for camera {camera_id}"
            )

            session.status = ProcessingEnums.SESSION_FAILED_STATUS.value
            session.stop_event.set()

            raise

    @staticmethod
    def _count_attendance(session: SessionRecord, student_ids):
        """
        Cameras are not frame-synchronized, so de-duplicate by wall-clock time:
        a student is counted at most once per ATTENDANCE_WINDOW_SECONDS across
        ALL cameras of the session. No awaits here, so the check-and-set is
        atomic with respect to the other camera tasks.
        """
        now = time.monotonic()

        for student_id in student_ids:
            last_counted = session.last_counted_time.get(student_id)
            if last_counted is not None:
                elapsed = now - last_counted
                if elapsed <= settings.ATTENDANCE_WINDOW_SECONDS:
                    continue
            session.last_counted_time[student_id] = now
            session.students_attendance[student_id] = (
                session.students_attendance.get(student_id, 0) + 1
            )

    async def stop_session(self, session_id: str):

        async with self.lock:

            session = self.sessions.get(session_id)

            if session is None:
                return None

            if session.status in (
                ProcessingEnums.SESSION_STOPPED_STATUS.value,
                ProcessingEnums.SESSION_FAILED_STATUS.value,
            ):
                return session

            session.stop_event.set()

        if session.task:
            await session.task

        return session

    async def get_session(self, session_id: str):

        async with self.lock:
            return self.sessions.get(session_id)

    async def list_sessions(self):

        async with self.lock:
            return list(self.sessions.values())
