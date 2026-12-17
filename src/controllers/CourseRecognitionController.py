import uuid
from dataclasses import dataclass, field

import numpy as np

from .BaseController import BaseController
from .CameraController import FrameResult


@dataclass
class RecognitionResult:
    frame_no: int
    # IDs of all recognized students currently visible in this frame 
    # (including ones recognized in earlier frames who are still being tracked).
    student_ids: set = field(default_factory=set)
    # Track IDs identified for the first time in this frame, 
    # used to call mark_resolved() on CameraController.
    resolved_track_ids: list = field(default_factory=list)


class CourseRecognitionController(BaseController):
    """
    ONE instance per (session, camera).

    Holds the course database and the track_id -> student mapping for this
    subscriber. It never touches video frames: it only consumes the embeddings
    produced by the shared CameraController (via FrameResult).
    """

    def __init__(self, course_database):
        super().__init__()
        self.subscriber_id = uuid.uuid4().hex

        self.student_ids = np.asarray(course_database["student_ids"])
        db = np.asarray(course_database["embeddings"], dtype=np.float32)
        self.embeddings = db.reshape(len(self.student_ids), -1)

        self.recognition_threshold = self.settings.RECOGNITION_THRESHOLD

        # track_id -> (student_id, similarity)
        self.track_id_to_student: dict[int, tuple[str, float]] = {}

    def recognize(self, frame_result: FrameResult) -> RecognitionResult:
        result = RecognitionResult(frame_no=frame_result.frame_no)

        for tid in frame_result.removed_track_ids:
            self.track_id_to_student.pop(tid, None)

        self._match_new_embeddings(frame_result, result)

        # Everyone recognized and still on screen counts as present in this frame.
        for tid in frame_result.active_track_ids.tolist():
            match = self.track_id_to_student.get(tid)
            if match is not None:
                result.student_ids.add(match[0])

        return result

    def _match_new_embeddings(self, frame_result: FrameResult, result: RecognitionResult):
        if len(self.embeddings) == 0 or frame_result.embeddings.shape[0] == 0:
            return

        track_ids = frame_result.embedding_track_ids
        # The camera may have computed these for another subscriber; skip the ones already known.
        unknown = np.fromiter(
            (t not in self.track_id_to_student for t in track_ids.tolist()),
            bool,
            len(track_ids),
        )
        if not unknown.any():
            return

        emb = frame_result.embeddings[unknown]
        ids = track_ids[unknown]

        sims = emb @ self.embeddings.T                      # (M,S)
        best = sims.argmax(axis=1)
        best_sim = sims[np.arange(len(best)), best]
        accepted = best_sim >= self.recognition_threshold

        for tid, b, s in zip(
            ids[accepted].tolist(), best[accepted].tolist(), best_sim[accepted].tolist()
        ):
            sid = self.student_ids[b].item()
            self.track_id_to_student[tid] = (sid, s)
            result.resolved_track_ids.append(tid)

    def reset(self):
        self.track_id_to_student.clear()
