import asyncio
import logging
import uuid

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enums.ProcessingEnums import ProcessingEnums

logger = logging.getLogger(__name__)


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

    students_attendance: dict[str, int] = field(default_factory=dict)

    frames: dict[str,set] = field(default_factory=dict)

    controllers: dict = field(default_factory=dict)


class SessionManager:

    def __init__(
        self,
        camera_manager,
        course_database_manager,
        controller_factory
    ):

        self.camera_manager = camera_manager
        self.course_database_manager = course_database_manager
        self.controller_factory = controller_factory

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

        # One independent controller per camera.
        for camera_id in camera_ids:

            session.controllers[camera_id] = (
                self.controller_factory(course_database)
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

            # Subscribe to all requested cameras.
            for camera_id in session.camera_ids:

                queue = await self.camera_manager.subscribe(
                    camera_id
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

            for camera_id, queue in subscriptions.items():
                await self.camera_manager.unsubscribe(camera_id, queue)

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

        controller = session.controllers[camera_id]

        try:

            while not session.stop_event.is_set():

                try:
                    frame = await asyncio.wait_for(
                        queue.get(),
                        timeout=1.0
                    )

                except asyncio.TimeoutError:
                    continue

                results,frame_no = await asyncio.to_thread(
                    controller.process_frame,
                    frame
                )
                if results is not None:
                    if not session.frames.get(frame_no):
                        session.frames[frame_no] = set()
                    for student_id in results:
                        if session.frames.get(student_id):
                            continue
                        if not session.students_attendance.get(student_id):
                            session.students_attendance[student_id] = 1
                        else:
                            session.students_attendance[student_id] += 1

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

            session.status = "failed"
            session.stop_event.set()

            raise

    async def stop_session(self, session_id: str):

        async with self.lock:

            session = self.sessions.get(session_id)

            if session is None:
                return None

            if session.status in ("stopped", "failed"):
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