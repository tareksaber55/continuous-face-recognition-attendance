import numpy as np

from .BaseTrack import TrackState
from .KalmanFilter import KalmanFilter
from .STrack import STrack
from . import Matching


class ByteTracker:


    def __init__(
        self,
        track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        frame_rate=30,
        low_thresh=0.1,
        mot20=False,
    ):
        self.track_thresh = track_thresh
        self.det_thresh = track_thresh + 0.1  # same as original ByteTrack
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.track_buffer = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.track_buffer
        self.mot20 = mot20

        self.frame_id = 0
        self.kalman_filter = KalmanFilter()

        self.tracked_stracks = []
        self.lost_stracks = []
        # Tracks removed during the LAST update only
        self.removed_stracks = []

    @staticmethod
    def _make_stracks(boxes, scores, indices):
        return [
            STrack(b, s, i)
            for b, s, i in zip(boxes, scores.tolist(), indices.tolist())
        ]

    def update(self, output_results: np.ndarray):
        self.frame_id += 1

        activated_stracks, refind_stracks = [], []
        lost_stracks, removed_stracks = [], []

        output_results = np.asarray(output_results, dtype=np.float32)
        if output_results.size == 0:
            output_results = np.empty((0, 5), dtype=np.float32)
        if output_results.ndim != 2 or output_results.shape[1] != 5:
            raise ValueError("Expected detections (N, 5): [x1, y1, x2, y2, score]")
        if not np.isfinite(output_results).all():
            raise ValueError("Detections contain NaN or infinity.")

        # ---- Step 1: split high / low confidence detections ----
        scores = output_results[:, 4]
        boxes = output_results[:, :4]

        high_mask = scores > self.track_thresh
        low_mask = (scores > self.low_thresh) & ~high_mask
        high_idx = np.flatnonzero(high_mask)
        low_idx = np.flatnonzero(low_mask)

        detections = self._make_stracks(boxes[high_idx], scores[high_idx], high_idx)
        detections_second = self._make_stracks(boxes[low_idx], scores[low_idx], low_idx)

        unconfirmed, tracked_stracks = [], []
        for track in self.tracked_stracks:
            (tracked_stracks if track.is_activated else unconfirmed).append(track)

        # ---- Step 2: first association (high score) ----
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool)

        dists = Matching.iou_distance(strack_pool, detections)
        if not self.mot20:
            dists = Matching.fuse_score(dists, detections)

        matches, u_track, u_detection = Matching.linear_assignment(
            dists, self.match_thresh
        )

        for itracked, idet in matches:
            track, det = strack_pool[itracked], detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.update(det, self.frame_id)
                refind_stracks.append(track)

        # ---- Step 3: second association (low score) ----
        remaining = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]

        dists = Matching.iou_distance(remaining, detections_second)
        matches, u_track, _ = Matching.linear_assignment(dists, 0.5)

        for itracked, idet in matches:
            remaining[itracked].update(detections_second[idet], self.frame_id)
            activated_stracks.append(remaining[itracked])

        for it in u_track:
            track = remaining[it]
            track.mark_lost()
            lost_stracks.append(track)

        # ---- Step 4: unconfirmed tracks ----
        detections = [detections[i] for i in u_detection]

        dists = Matching.iou_distance(unconfirmed, detections)
        if not self.mot20:
            dists = Matching.fuse_score(dists, detections)

        matches, u_unconfirmed, u_detection = Matching.linear_assignment(dists, 0.7)

        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            unconfirmed[it].mark_removed()
            removed_stracks.append(unconfirmed[it])

        # ---- Step 5: new tracks ----
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        # ---- Step 6: expire lost tracks ----
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # ---- Step 7: update pools ----
        self.tracked_stracks = [
            t for t in self.tracked_stracks if t.state == TrackState.Tracked
        ]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)

        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, removed_stracks)
        # ---- Step 8: remove duplicates ----
        candidates = self.tracked_stracks + self.lost_stracks
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        # Dropped duplicates are reported as removed too, so that subscribers
        # can free the state they keep for those track ids.
        kept = {t.track_id for t in self.tracked_stracks + self.lost_stracks}
        self.removed_stracks = removed_stracks + [
            t for t in candidates if t.track_id not in kept
        ]

        return [t for t in self.tracked_stracks if t.is_activated]


def joint_stracks(lista, listb):
    seen = {t.track_id for t in lista}
    result = list(lista)
    for track in listb:
        if track.track_id not in seen:
            seen.add(track.track_id)
            result.append(track)
    return result


def sub_stracks(lista, listb):
    drop = {t.track_id for t in listb}
    return [t for t in lista if t.track_id not in drop]


def remove_duplicate_stracks(tracks_a, tracks_b):
    if not tracks_a or not tracks_b:
        return tracks_a, tracks_b

    dists = Matching.iou_distance(tracks_a, tracks_b)
    ia, ib = np.nonzero(dists < 0.15)
    if ia.size == 0:
        return tracks_a, tracks_b

    age_a = np.fromiter(
        (t.frame_id - t.start_frame for t in tracks_a), np.int64, len(tracks_a)
    )
    age_b = np.fromiter(
        (t.frame_id - t.start_frame for t in tracks_b), np.int64, len(tracks_b)
    )

    # Keep the older track of every overlapping pair.
    a_older = age_a[ia] > age_b[ib]
    drop_b = set(ib[a_older].tolist())
    drop_a = set(ia[~a_older].tolist())

    return (
        [t for i, t in enumerate(tracks_a) if i not in drop_a],
        [t for i, t in enumerate(tracks_b) if i not in drop_b],
    )