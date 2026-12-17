import threading
from dataclasses import dataclass, field

import numpy as np

from vision.face_tracking.ByteTrack import ByteTracker
from .BaseController import BaseController


@dataclass(frozen=True)
class FrameResult:
    """
    Course-independent output of the camera pipeline for ONE frame.
    Shared (read-only) by every subscriber of the camera.
    """

    frame_no: int
    # ids of every confirmed track visible in this frame, shape (T,)
    active_track_ids: np.ndarray
    # Subset of active_track_ids that actually had a new embedding computed in this frame (M <= T)., shape (M,)
    embedding_track_ids: np.ndarray
    # L2-normalized face embedding vectors. Row i corresponds to embedding_track_ids[i], shape (M, D)
    embeddings: np.ndarray
    # tracks the tracker dropped in this frame (subscribers must forget them)
    removed_track_ids: tuple = field(default_factory=tuple)


class CameraController(BaseController):
    """
    ONE instance per camera, no matter how many sessions/courses subscribe to it.

    Responsibilities (everything that does NOT depend on a course database):
      detect -> track -> align -> embed

    To avoid wasted work, an embedding is only computed for a track when at
    least one current subscriber has not recognized that track yet.
    """

    def __init__(self, detection_model, alignment_model, embedding_model):
        super().__init__()
        self.detection_model = detection_model
        self.alignment_model = alignment_model
        self.embedding_model = embedding_model

        self.embedding_interval = self.settings.RECOGNITION_INTERVAL_PER_TRACK

        self.tracker = ByteTracker(
            track_thresh=self.settings.TRACK_THRESHOLD,
            track_buffer=self.settings.TRACK_BUFFER,
            match_thresh=self.settings.MATCH_THRESHOLD,
            frame_rate=self.settings.FRAME_RATE,
            low_thresh=self.settings.LOW_TRACK_THRESHOLD,
            mot20=self.settings.BYTETRACK_MOT20,
        )

        # Maps track_id -> frame_no of the last time an embedding was computed for that track.
        self._last_attempt: dict[int, int] = {}
        # Maps track_id -> set of subscriber_ids that have already successfully identified that person.
        self._resolved: dict[int, set] = {}

        # Prevents race conditions when the worker thread updates _last_attempt/_resolved
        #  at the same time the event loop calls mark_resolved, drop_subscriber, or reset.
        self._lock = threading.Lock()


    def process_frame(self, frame: np.ndarray, subscriber_ids: frozenset) -> FrameResult:
        '''
        frame (np.ndarray): The input video frame image.
        subscriber_ids (frozenset): IDs of all courses/sessions currently listening to this camera.
        '''
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Invalid or empty frame")

        # 1. Detect: (N,4), (N,), (N,5,2)
        bboxes, scores, landmarks = self.detection_model.detect(frame)

        # 2. Track
        detections = np.empty((len(scores), 5), dtype=np.float32)
        detections[:, :4] = bboxes
        detections[:, 4] = scores
        tracks = self.tracker.update(detections)

        frame_no = self.tracker.frame_id
        removed = self._forget_removed_tracks()

        empty_ids = np.empty((0,), dtype=np.int64)
        empty_emb = np.empty((0, self.settings.EMBEDDINGS_DIM), dtype=np.float32)

        if not tracks:
            return FrameResult(frame_no, empty_ids, empty_ids, empty_emb, removed)

        track_ids = np.fromiter((t.track_id for t in tracks), np.int64, len(tracks))
        det_idx = np.fromiter((t.det_idx for t in tracks), np.int64, len(tracks))

        # 3. Which tracks need an embedding for at least one subscriber?
        todo = self._select_for_embedding(track_ids, frame_no, subscriber_ids)
        if todo.size == 0:
            return FrameResult(frame_no, track_ids, empty_ids, empty_emb, removed)

        # 4. Align + embed
        todo_ids = track_ids[todo]
        aligned = self.alignment_model.align(frame, landmarks[det_idx[todo]])  # (M,112,112,3)
        embeddings = self.embedding_model.get_embeddings(aligned)              # (M,512)

        return FrameResult(
            frame_no=frame_no,
            active_track_ids=track_ids,
            embedding_track_ids=todo_ids,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            removed_track_ids=removed,
        )

    def _select_for_embedding(self, track_ids, frame_no, subscriber_ids):
        selected = []
        with self._lock:
            for i, tid in enumerate(track_ids.tolist()):
                resolved = self._resolved.get(tid, ())
                waiting = any(s not in resolved for s in subscriber_ids)
                last = self._last_attempt.get(tid, -10**9)
                if waiting and frame_no - last >= self.embedding_interval:
                    selected.append(i)
                    self._last_attempt[tid] = frame_no
        return np.asarray(selected, dtype=np.int64)

    def _forget_removed_tracks(self) -> tuple:
        removed = tuple(t.track_id for t in self.tracker.removed_stracks)
        with self._lock:
            for tid in removed:
                self._last_attempt.pop(tid, None)
                self._resolved.pop(tid, None)
        return removed


    def mark_resolved(self, track_id: int, subscriber_id: str):
        """A subscriber identified this track; stop computing embeddings for it."""
        with self._lock:
            if track_id in self._last_attempt:
                self._resolved.setdefault(track_id, set()).add(subscriber_id)

    def drop_subscriber(self, subscriber_id: str):
        with self._lock:
            for resolved in self._resolved.values():
                resolved.discard(subscriber_id)

    def reset(self):
        with self._lock:
            self.tracker.reset()
            self._last_attempt.clear()
            self._resolved.clear()
