import asyncio
import logging
import cv2
from helpers.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

def open_camera(camera_index: int):
    capture = cv2.VideoCapture(
        camera_index
    )

    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open camera index: {camera_index}"
        )

    try:
        # Request MJPG format
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        capture.set(cv2.CAP_PROP_FOURCC, fourcc)

        # Configure resolution
        capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            settings.FRAME_WIDTH
        )
        capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            settings.FRAME_HEIGHT
        )

        # Configure FPS
        capture.set(
            cv2.CAP_PROP_FPS,
            settings.FRAME_RATE
        )

        # Read actual camera configuration
        actual_width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = capture.get(cv2.CAP_PROP_FPS)

        actual_fourcc = int(
            capture.get(cv2.CAP_PROP_FOURCC)
        )

        fourcc_name = "".join(
            chr((actual_fourcc >> (8 * i)) & 0xFF)
            for i in range(4)
        )

        logger.info(
            "Camera %s opened: %sx%s @ %s FPS, format=%s",
            camera_index,
            actual_width,
            actual_height,
            actual_fps,
            fourcc_name
        )

        return capture

    except Exception:
        capture.release()
        raise

    
class CameraSource:

    def __init__(self, camera_id: str, camera_index: int):
        self.camera_id = camera_id
        self.camera_index = camera_index
        # hold the actual camera connection
        self.capture = None
        # list of clients that want to watch this camera.
        self.subscribers = set()
        # hold the background job that keeps reading frames from the camera and sends them to the subscribers
        self.task = None
        # the lock makes sure only one coroutine at a time changes the camera's state, so they don't step on each other.
        self.lock = asyncio.Lock()

class CameraManager:
    def __init__(self):
        self.sources = {}
        self.lock = asyncio.Lock()

    async def subscribe(self, camera_id: str):
        if camera_id not in settings.CAMERA_REGISTRY:
            raise ValueError("Unsupported camera ID")

        # all waits until finish this block
        async with self.lock: 
            source = self.sources.get(camera_id)
            if source is None:
                source = CameraSource(
                    camera_id=camera_id,
                    camera_index=settings.CAMERA_REGISTRY[camera_id]
                )

                capture = await asyncio.to_thread(
                    open_camera,
                    source.camera_index
                )
                source.capture = capture
                self.sources[camera_id] = source
                # returns immediately, loop runs in background
                source.task = asyncio.create_task(
                    self._capture_loop(source)
                )
        queue = asyncio.Queue(maxsize=settings.QUEUE_SIZE)
        # registers the queue in a set.
        # The capture loop iterates over this set and pushes each new frame to every subscriber.
        source.subscribers.add(queue)
        return queue

    async def unsubscribe(self, camera_id: str, queue):

        async with self.lock:

            source = self.sources.get(camera_id)

            if source is None:
                return

            source.subscribers.discard(queue)

            if not source.subscribers:

                self.sources.pop(camera_id, None)

                source.task.cancel()

                await asyncio.gather(
                    source.task,
                    return_exceptions=True
                )

                await asyncio.to_thread(
                    source.capture.release
                )

                logger.info(f"Camera {camera_id} released")
    
    async def _capture_loop(self, source: CameraSource):

        try:

            while True:

                success, frame = await asyncio.to_thread(
                    source.capture.read
                )

                if not success:
                    logger.warning(f"Failed to read camera {source.camera_id}")
                    await asyncio.sleep(0.05)
                    continue

                for queue in list(source.subscribers):

                    if queue.full():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass

                    try:
                        queue.put_nowait(frame.copy())
                    except asyncio.QueueFull:
                        pass

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception(f"Camera capture error: {source.camera_id}")
