import numpy as np

from .BaseTrack import BaseTrack, TrackState
from .KalmanFilter import KalmanFilter


class STrack(BaseTrack):

    shared_kalman = KalmanFilter()

    def __init__(self, tlbr, score, det_idx=-1):
        super().__init__()

        self._xyah = self.tlbr_to_xyah(tlbr)

        self.kalman_filter = None
        self.mean = None
        self.covariance = None

        self.is_activated = False
        self.score = float(score)

        # Row index of the matched detection in the current frame's input.
        self.det_idx = det_idx

        self.tracklet_len = 0

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) == 0:
            return

        multi_mean = np.asarray([t.mean.copy() for t in stracks])
        multi_covariance = np.asarray([t.covariance for t in stracks])

        for i, track in enumerate(stracks):
            if track.state != TrackState.Tracked:
                multi_mean[i][7] = 0

        multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(
            multi_mean, multi_covariance
        )

        for track, mean, covariance in zip(stracks, multi_mean, multi_covariance):
            track.mean = mean
            track.covariance = covariance

    def activate(self, kalman_filter, frame_id):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()

        self.mean, self.covariance = self.kalman_filter.initiate(self._xyah)

        self.tracklet_len = 0
        self.state = TrackState.Tracked

        # Confirm immediately only on the first frame.
        if frame_id == 1:
            self.is_activated = True

        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah
        )

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id

        if new_id:
            self.track_id = self.next_id()

        self.score = new_track.score
        self.det_idx = new_track.det_idx

    def update(self, new_track, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah
        )

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score
        self.det_idx = new_track.det_idx

    @property
    def xyah(self):
        """(cx, cy, aspect, height): Kalman estimate if available, else the raw box."""
        return self._xyah if self.mean is None else self.mean[:4]

    @property
    def tlbr(self):
        cx, cy, a, h = self.xyah
        half_w = 0.5 * a * h
        half_h = 0.5 * h
        return np.array(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h], dtype=np.float32
        )

    @staticmethod
    def tlbr_to_xyah(tlbr):
        x1, y1, x2, y2 = tlbr
        w = x2 - x1
        h = y2 - y1
        return np.array(
            [x1 + w / 2, y1 + h / 2, w / max(h, 1e-6), h], dtype=np.float32
        )

    def __repr__(self):
        return f"Track_{self.track_id}_({self.start_frame}-{self.end_frame})"