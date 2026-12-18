import asyncio
import logging
from dataclasses import dataclass, field
from helpers.config import get_settings


logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class _Subscriber:
    recognizer: object
    queue: asyncio.Queue


@dataclass
class CameraPipeline:
    camera_id: str
    controller: object
    raw_queue: asyncio.Queue
    subscribers: dict = field(default_factory=dict)  # subscriber_id -> _Subscriber
    task: asyncio.Task | None = None


class CameraPipelineManager:
    """
    Sits between CameraManager and the sessions.

        CameraManager --frames--> CameraPipeline (ONE CameraController per camera)
                                      |  FrameResult (embeddings)
                                      +--> CourseRecognitionController (session A) --> queue A
                                      +--> CourseRecognitionController (session B) --> queue B

    Each camera is subscribed to exactly once and processed exactly once per
    frame, regardless of how many sessions use it.
    """

    def __init__(self, camera_manager, camera_controller_factory):
        self.camera_manager = camera_manager
        self.camera_controller_factory = camera_controller_factory
        self.pipelines: dict[str, CameraPipeline] = {}
        self.lock = asyncio.Lock()

    async def subscribe(self, camera_id: str, recognizer) -> asyncio.Queue:
        """
        Register a recognizer on a camera.
        Returns a queue that yields RecognitionResult objects (or an Exception
        instance if the camera pipeline crashed).
        """
        async with self.lock:
            pipeline = self.pipelines.get(camera_id)
            is_new = pipeline is None

            if is_new:
                raw_queue = await self.camera_manager.subscribe(camera_id)
                try:
                    pipeline = CameraPipeline(
                        camera_id=camera_id,
                        controller=self.camera_controller_factory(),
                        raw_queue=raw_queue,
                    )
                except Exception:
                    await self.camera_manager.unsubscribe(camera_id, raw_queue)
                    raise

            queue = asyncio.Queue(maxsize=settings.QUEUE_SIZE)
            pipeline.subscribers[recognizer.subscriber_id] = _Subscriber(recognizer, queue)

            if is_new:
                self.pipelines[camera_id] = pipeline
                pipeline.task = asyncio.create_task(self._run(pipeline))

            return queue

    async def unsubscribe(self, camera_id: str, recognizer):
        async with self.lock:
            pipeline = self.pipelines.get(camera_id)
            if pipeline is None:
                return

            pipeline.subscribers.pop(recognizer.subscriber_id, None)
            pipeline.controller.drop_subscriber(recognizer.subscriber_id)

            if pipeline.subscribers:
                return

            self.pipelines.pop(camera_id, None)

            pipeline.task.cancel()
            await asyncio.gather(pipeline.task, return_exceptions=True)
            await self.camera_manager.unsubscribe(camera_id, pipeline.raw_queue)

            logger.info("Camera pipeline %s stopped", camera_id)

    async def _run(self, pipeline: CameraPipeline):
        controller = pipeline.controller

        try:
            while True:
                try:
                    frame = await asyncio.wait_for(pipeline.raw_queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

                subscriber_ids = frozenset(pipeline.subscribers)
                if not subscriber_ids:
                    continue

                # Heavy part: runs ONCE per frame for all subscribers.
                frame_result = await asyncio.to_thread(
                    controller.process_frame, frame, subscriber_ids
                )

                # Cheap part: one small matrix product per subscriber.
                for sid, sub in list(pipeline.subscribers.items()):
                    result = sub.recognizer.recognize(frame_result)

                    for track_id in result.resolved_track_ids:
                        controller.mark_resolved(track_id, sid)

                    self._publish(sub.queue, result)

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logger.exception("Camera pipeline failed: %s", pipeline.camera_id)
            for sub in list(pipeline.subscribers.values()):
                self._publish(sub.queue, exc)

    @staticmethod
    def _publish(queue: asyncio.Queue, item):
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
