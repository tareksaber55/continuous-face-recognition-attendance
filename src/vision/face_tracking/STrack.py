
import numpy as np

from .BaseTrack import BaseTrack, TrackState
from .KalmanFilter import KalmanFilter


class STrack(BaseTrack):

    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score):

        super().__init__()

        self._tlwh = np.asarray(tlwh, dtype=np.float32)

        self.kalman_filter = None

        self.mean = None
        self.covariance = None

        self.is_activated = False

        self.score = float(score)

        self.tracklet_len = 0

    def predict(self):

        mean_state = self.mean.copy()

        if self.state != TrackState.Tracked:
            mean_state[7] = 0

        self.mean, self.covariance = (
            self.kalman_filter.predict(
                mean_state,
                self.covariance
            )
        )

    @staticmethod
    def multi_predict(stracks):

        if len(stracks) == 0:
            return

        multi_mean = np.asarray(
            [track.mean.copy() for track in stracks]
        )

        multi_covariance = np.asarray(
            [track.covariance for track in stracks]
        )

        for i, track in enumerate(stracks):

            if track.state != TrackState.Tracked:
                multi_mean[i][7] = 0

        multi_mean, multi_covariance = (
            STrack.shared_kalman.multi_predict(
                multi_mean,
                multi_covariance
            )
        )

        for track, mean, covariance in zip(
            stracks,
            multi_mean,
            multi_covariance
        ):

            track.mean = mean
            track.covariance = covariance

    def activate(self, kalman_filter, frame_id):

        self.kalman_filter = kalman_filter

        self.track_id = self.next_id()

        self.mean, self.covariance = (
            self.kalman_filter.initiate(
                self.tlwh_to_xyah(self._tlwh)
            )
        )

        self.tracklet_len = 0

        self.state = TrackState.Tracked

        # Confirm immediately only on the first frame.

        if frame_id == 1:
            self.is_activated = True

        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):

        self.mean, self.covariance = (
            self.kalman_filter.update(
                self.mean,
                self.covariance,
                self.tlwh_to_xyah(new_track.tlwh)
            )
        )

        self.tracklet_len = 0

        self.state = TrackState.Tracked
        self.is_activated = True

        self.frame_id = frame_id

        if new_id:
            self.track_id = self.next_id()

        self.score = new_track.score

    def update(self, new_track, frame_id):

        self.frame_id = frame_id

        self.tracklet_len += 1

        new_tlwh = new_track.tlwh

        self.mean, self.covariance = (
            self.kalman_filter.update(
                self.mean,
                self.covariance,
                self.tlwh_to_xyah(new_tlwh)
            )
        )

        self.state = TrackState.Tracked

        self.is_activated = True

        self.score = new_track.score

    @property
    def tlwh(self):

        if self.mean is None:
            return self._tlwh.copy()

        ret = self.mean[:4].copy()

        ret[2] *= ret[3]

        ret[:2] -= ret[2:] / 2

        return ret

    @property
    def tlbr(self):

        ret = self.tlwh.copy()

        ret[2:] += ret[:2]

        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):

        ret = np.asarray(tlwh, dtype=np.float32).copy()

        ret[:2] += ret[2:] / 2

        ret[2] /= max(ret[3], 1e-6)

        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):

        ret = np.asarray(tlbr, dtype=np.float32).copy()

        ret[2:] -= ret[:2]

        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):

        ret = np.asarray(tlwh, dtype=np.float32).copy()

        ret[2:] += ret[:2]

        return ret

    def __repr__(self):

        return (
            f"Track_{self.track_id}"
            f"_({self.start_frame}-{self.end_frame})"
        )
