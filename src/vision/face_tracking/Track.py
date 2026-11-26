
import numpy as np

from .KalmanFilter import KalmanFilter


class Track:

    _next_id = 0

    def __init__(self, tlbr, score):

        self.tlbr = np.asarray(tlbr, dtype=np.float32)
        self.score = float(score)

        self.track_id = None

        self.mean = None
        self.covariance = None

        self.state = "new"

        self.start_frame = 0
        self.frame_id = 0

    @classmethod
    def next_id(cls):
        cls._next_id += 1
        return cls._next_id

    def activate(self, kalman_filter, frame_id):

        self.track_id = self.next_id()

        measurement = kalman_filter.to_xyah(self.tlbr)

        self.mean, self.covariance = (
            kalman_filter.initiate(measurement)
        )

        self.state = "tracked"

        self.start_frame = frame_id
        self.frame_id = frame_id

    def predict(self, kalman_filter):

        if self.state != "tracked":
            self.mean[7] = 0

        self.mean, self.covariance = (
            kalman_filter.predict(
                self.mean,
                self.covariance
            )
        )

    def update(self, detection, kalman_filter, frame_id):

        measurement = kalman_filter.to_xyah(detection.tlbr)

        self.mean, self.covariance = (
            kalman_filter.update(
                self.mean,
                self.covariance,
                measurement
            )
        )

        self.score = detection.score

        self.state = "tracked"
        self.frame_id = frame_id

    def re_activate(self, detection, kalman_filter, frame_id):

        self.update(detection, kalman_filter, frame_id)

    def mark_lost(self):
        self.state = "lost"

    def mark_removed(self):
        self.state = "removed"

    @property
    def tlbr(self):

        if self.mean is None:
            return self._tlbr

        return KalmanFilter.to_tlbr(self.mean)

    @tlbr.setter
    def tlbr(self, value):
        self._tlbr = value
