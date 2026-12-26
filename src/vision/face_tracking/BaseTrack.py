import itertools
from enum import IntEnum


class TrackState(IntEnum):

    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack:

    # Shared by all trackers. next() on itertools.count is safe across the
    # worker threads that process different cameras.
    _ids = itertools.count(1)

    def __init__(self):
        self.track_id = 0
        self.state = TrackState.New
        self.start_frame = 0
        self.frame_id = 0

    @property
    def end_frame(self):
        return self.frame_id

    @staticmethod
    def next_id() -> int:
        return next(BaseTrack._ids)

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed
