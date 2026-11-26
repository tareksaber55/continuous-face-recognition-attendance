
from enum import IntEnum


class TrackState(IntEnum):

    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack:

    _count = 0

    def __init__(self):

        self.track_id = 0

        self.state = TrackState.New

        self.is_activated = False

        self.start_frame = 0
        self.frame_id = 0

        self.score = 0.0

    @property
    def end_frame(self):
        return self.frame_id

    @classmethod
    def next_id(cls):

        BaseTrack._count += 1

        return BaseTrack._count

    @classmethod
    def reset_id(cls):

        BaseTrack._count = 0

    def mark_lost(self):

        self.state = TrackState.Lost

    def mark_removed(self):

        self.state = TrackState.Removed
