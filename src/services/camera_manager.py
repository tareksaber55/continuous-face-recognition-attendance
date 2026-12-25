import asyncio
import logging

import cv2

from helpers.config import get_settings
from utils.queues import put_latest

logger = logging.getLogger(__name__)
settings = get_settings()

READ_RETRY_DELAY = 0.05  # seconds


def open_camera(camera_index: int | str) -> cv2.VideoCapture:
    """Open a local device index or a stream URL and apply the configured format."""
    capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera: {camera_index}")

    try:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, settings.FRAME_RATE)

        # The driver may ignore requests, so log what was actually applied.
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        logger.info(
            "Camera %s opened: %sx%s @ %s FPS, format=%s",
            camera_index,
            capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            capture.get(cv2.CAP_PROP_FPS),
            "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)),
        )
        return capture

    except Exception:
        capture.release()
        raise


class CameraSource:

    def __init__(self, camera_id: str, capture: cv2.VideoCapture):
        self.camera_id = camera_id
        self.capture = capture
        # One queue per client watching this camera.
        self.subscribers: set[asyncio.Queue] = set()
        self.stop_event = asyncio.Event()
        # Background job that reads frames and sends them to the subscribers.
        self.task: asyncio.Task | None = None


class CameraManager:
    def __init__(self):
        self.sources: dict[str, CameraSource] = {}
        self.lock = asyncio.Lock()

    async def subscribe(self, camera_id: str) -> asyncio.Queue:
        """
        Return a queue of frames. If the camera stops delivering, the queue
        receives an Exception instance instead.
        """
        if camera_id not in settings.CAMERA_REGISTRY:
            raise ValueError("Unsupported camera ID")

        async with self.lock:
            source = self.sources.get(camera_id)
            if source is None:
                capture = await asyncio.to_thread(
                    open_camera, settings.CAMERA_REGISTRY[camera_id]
                )
                source = CameraSource(camera_id, capture)
                self.sources[camera_id] = source
                source.task = asyncio.create_task(self._capture_loop(source))

            queue = asyncio.Queue(maxsize=settings.QUEUE_SIZE)
            source.subscribers.add(queue)
            return queue

    async def unsubscribe(self, camera_id: str, queue: asyncio.Queue) -> None:
        async with self.lock:
            source = self.sources.get(camera_id)
            if source is None:
                return

            source.subscribers.discard(queue)
            if source.subscribers:
                return

            self.sources.pop(camera_id, None)

            # Not cancel(): that would leave read() running in its thread
            # while the capture is being released.
            source.stop_event.set()
            await asyncio.gather(source.task, return_exceptions=True)
            await asyncio.to_thread(source.capture.release)

            logger.info("Camera %s released", camera_id)

    async def _capture_loop(self, source: CameraSource) -> None:
        failures = 0
        try:
            while not source.stop_event.is_set():
                success, frame = await asyncio.to_thread(source.capture.read)

                if success:
                    failures = 0
                    for queue in source.subscribers:
                        put_latest(queue, frame.copy())
                    continue

                failures += 1
                if failures == 1:
                    logger.warning("Failed to read camera %s", source.camera_id)
                if failures >= settings.CAMERA_MAX_READ_FAILURES:
                    raise RuntimeError(f"Camera {source.camera_id} stopped delivering frames")
                await asyncio.sleep(READ_RETRY_DELAY)

        except Exception as exc:
            logger.exception("Camera capture error: %s", source.camera_id)
            for queue in source.subscribers:
                put_latest(queue, exc)
