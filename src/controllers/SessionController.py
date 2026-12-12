import numpy as np
from vision.face_tracking.ByteTrack import ByteTracker
from helpers.config import get_settings
from .BaseController import BaseController


class SessionController(BaseController):

    def __init__(
        self,
        detection_model,
        alignment_model,
        embedding_model,
        course_database,
    ):
        self.detection_model = detection_model
        self.alignment_model = alignment_model
        self.embedding_model = embedding_model

        self.student_ids = np.asarray(course_database["student_ids"])
        db = np.asarray(course_database["embeddings"], dtype=np.float32)
        db = db.reshape(len(self.student_ids), -1)
        self.embeddings = db

        self.recognition_threshold = self.settings.RECOGNITION_THRESHOLD
        self.recognition_interval = self.settings.RECOGNITION_INTERVAL_PER_TRACK

        # Each camera session owns its own tracker.
        self.tracker = ByteTracker(
            track_thresh=self.settings.TRACK_THRESHOLD,
            track_buffer=self.settings.TRACK_BUFFER,
            match_thresh=self.settings.MATCH_THRESHOLD,
            frame_rate=self.settings.FRAME_RATE,
            low_thresh=self.settings.LOW_TRACK_THRESHOLD,
            mot20=self.settings.BYTETRACK_MOT20,
        )

        # track_id -> (student_id, similarity)
        self.track_id_to_student: dict[int, tuple[str, float]] = {}
        # track_id -> last frame a recognition was attempted
        self.track_last_attempt: dict[int, int] = {}
        # Attendance is stored by student ID, not track ID.
        self.attendance: set = set()

    def process_frame(self, frame: np.ndarray):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Invalid or empty frame")

        # 1. Detect (arrays: (N,4), (N,), (N,5,2)).
        bboxes, scores, landmarks = self.detection_model.detect(frame)

        # 2. Track.
        detections = np.empty((len(scores), 5), dtype=np.float32)
        detections[:, :4] = bboxes
        detections[:, 4] = scores
        tracks = self.tracker.update(detections)

        self._forget_removed_tracks()
        if not tracks:
            return []

        track_ids = np.fromiter((t.track_id for t in tracks), np.int64, len(tracks))
        det_idx = np.fromiter((t.det_idx for t in tracks), np.int64, len(tracks))
        frame_no = self.tracker.frame_id

        # 3-6. Recognize only the tracks that need it.
        todo = self._select_for_recognition(track_ids, frame_no)
        if todo.size:
            self._recognize(
                frame, track_ids[todo], landmarks[det_idx[todo]], frame_no
            )

        # 7. Build output.
        results = list(self.attendance)
        
        return results

    def _select_for_recognition(self, track_ids, frame_no):
        '''
        return new indices & ones that passes recognition_interval
        '''
        ids = track_ids.tolist()
        unknown = np.fromiter(
            (i not in self.track_id_to_student for i in ids), bool, len(ids)
        )
        last = np.fromiter(
            (self.track_last_attempt.get(i, -10**9) for i in ids), np.int64, len(ids)
        )
        due = unknown & (frame_no - last >= self.recognition_interval)

        idx = np.flatnonzero(due)

        return idx

    def _recognize(self, frame, track_ids, landmarks, frame_no):
        for tid in track_ids.tolist():
            self.track_last_attempt[tid] = frame_no

        if len(self.embeddings) == 0:
            return

        aligned = self.alignment_model.align(frame, landmarks)        # (M,112,112,3)
        emb = self.embedding_model.get_embeddings(aligned)            # (M,512) L2-normalized

        sims = emb @ self.embeddings.T                                # (M,S)
        best = sims.argmax(axis=1)
        best_sim = sims[np.arange(len(best)), best]
        accepted = best_sim >= self.recognition_threshold

        for tid, b, s in zip(
            track_ids[accepted].tolist(), best[accepted].tolist(), best_sim[accepted].tolist()
        ):
            sid = self.student_ids[b].item()
            self.track_id_to_student[tid] = (sid, s)
            self.attendance.add(sid)

    def _forget_removed_tracks(self):
        for track in self.tracker.removed_stracks:
            self.track_id_to_student.pop(track.track_id, None)
            self.track_last_attempt.pop(track.track_id, None)

    def get_attendance(self) -> list:
        return sorted(self.attendance)

    def reset(self):
        self.tracker.reset()
        self.track_id_to_student.clear()
        self.track_last_attempt.clear()
        self.attendance.clear()