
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
        mot20=False
    ):

        self.track_thresh = track_thresh

        # Original ByteTrack uses track_thresh + 0.1.
        self.det_thresh = track_thresh + 0.1

        self.low_thresh = low_thresh

        self.match_thresh = match_thresh

        self.track_buffer = int(
            frame_rate / 30.0 * track_buffer
        )

        self.max_time_lost = self.track_buffer

        self.mot20 = mot20

        self.frame_id = 0

        self.kalman_filter = KalmanFilter()

        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []

    def update(self, output_results):

        self.frame_id += 1

        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        output_results = np.asarray(
            output_results,
            dtype=np.float32
        )

        if output_results.size == 0:

            output_results = np.empty(
                (0, 5),
                dtype=np.float32
            )

        if (
            output_results.ndim != 2
            or output_results.shape[1] != 5
        ):

            raise ValueError(
                "Expected detections with shape (N, 5): "
                "[x1, y1, x2, y2, score]"
            )

        if not np.all(np.isfinite(output_results)):
            raise ValueError("Detections contain NaN or infinity.")

        # --------------------------------------------------
        # Step 1: Separate high and low confidence detections.
        # --------------------------------------------------

        scores = output_results[:, 4]
        bboxes = output_results[:, :4]

        remain_inds = scores > self.track_thresh

        inds_low = scores > self.low_thresh
        inds_high = scores < self.track_thresh

        inds_second = np.logical_and(
            inds_low,
            inds_high
        )

        dets = bboxes[remain_inds]
        scores_keep = scores[remain_inds]

        dets_second = bboxes[inds_second]
        scores_second = scores[inds_second]

        detections = [
            STrack(
                STrack.tlbr_to_tlwh(tlbr),
                score
            )
            for tlbr, score in zip(dets, scores_keep)
        ]

        # --------------------------------------------------
        # Separate confirmed and unconfirmed tracks.
        # --------------------------------------------------

        unconfirmed = []
        tracked_stracks = []

        for track in self.tracked_stracks:

            if not track.is_activated:
                unconfirmed.append(track)

            else:
                tracked_stracks.append(track)

        # --------------------------------------------------
        # Step 2: First association.
        # Match tracked/lost tracks with high-score detections.
        # --------------------------------------------------

        strack_pool = joint_stracks(
            tracked_stracks,
            self.lost_stracks
        )

        STrack.multi_predict(strack_pool)

        dists = Matching.iou_distance(
            strack_pool,
            detections
        )

        if not self.mot20:

            dists = Matching.fuse_score(
                dists,
                detections
            )

        matches, u_track, u_detection = (
            Matching.linear_assignment(
                dists,
                self.match_thresh
            )
        )

        for itracked, idet in matches:

            track = strack_pool[itracked]
            detection = detections[idet]

            if track.state == TrackState.Tracked:

                track.update(
                    detection,
                    self.frame_id
                )

                activated_stracks.append(track)

            else:

                track.re_activate(
                    detection,
                    self.frame_id,
                    new_id=False
                )

                refind_stracks.append(track)

        # --------------------------------------------------
        # Step 3: Second association.
        # Match remaining tracked tracks with low-score detections.
        # --------------------------------------------------

        detections_second = [
            STrack(
                STrack.tlbr_to_tlwh(tlbr),
                score
            )
            for tlbr, score in zip(
                dets_second,
                scores_second
            )
        ]

        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]

        dists = Matching.iou_distance(
            r_tracked_stracks,
            detections_second
        )

        matches, u_track, u_detection_second = (
            Matching.linear_assignment(
                dists,
                thresh=0.5
            )
        )

        for itracked, idet in matches:

            track = r_tracked_stracks[itracked]
            detection = detections_second[idet]

            track.update(
                detection,
                self.frame_id
            )

            activated_stracks.append(track)

        # Mark unmatched tracks as lost.

        for it in u_track:

            track = r_tracked_stracks[it]

            if track.state != TrackState.Lost:

                track.mark_lost()

                lost_stracks.append(track)

        # --------------------------------------------------
        # Step 4: Deal with unconfirmed tracks.
        # --------------------------------------------------

        detections = [
            detections[i]
            for i in u_detection
        ]

        dists = Matching.iou_distance(
            unconfirmed,
            detections
        )

        if not self.mot20:

            dists = Matching.fuse_score(
                dists,
                detections
            )

        matches, u_unconfirmed, u_detection = (
            Matching.linear_assignment(
                dists,
                thresh=0.7
            )
        )

        for itracked, idet in matches:

            track = unconfirmed[itracked]
            detection = detections[idet]

            track.update(
                detection,
                self.frame_id
            )

            activated_stracks.append(track)

        # Remove unconfirmed tracks that failed matching.

        for it in u_unconfirmed:

            track = unconfirmed[it]

            track.mark_removed()

            removed_stracks.append(track)

        # --------------------------------------------------
        # Step 5: Initialize new tracks.
        # --------------------------------------------------

        for inew in u_detection:

            track = detections[inew]

            if track.score < self.det_thresh:
                continue

            track.activate(
                self.kalman_filter,
                self.frame_id
            )

            activated_stracks.append(track)

        # --------------------------------------------------
        # Step 6: Remove expired lost tracks.
        # --------------------------------------------------

        for track in self.lost_stracks:

            if (
                self.frame_id - track.end_frame
                > self.max_time_lost
            ):

                track.mark_removed()

                removed_stracks.append(track)

        # --------------------------------------------------
        # Step 7: Update track pools.
        # --------------------------------------------------

        self.tracked_stracks = [
            track
            for track in self.tracked_stracks
            if track.state == TrackState.Tracked
        ]

        self.tracked_stracks = joint_stracks(
            self.tracked_stracks,
            activated_stracks
        )

        self.tracked_stracks = joint_stracks(
            self.tracked_stracks,
            refind_stracks
        )

        self.lost_stracks = sub_stracks(
            self.lost_stracks,
            self.tracked_stracks
        )

        self.lost_stracks.extend(lost_stracks)

        self.lost_stracks = sub_stracks(
            self.lost_stracks,
            self.removed_stracks
        )

        self.removed_stracks.extend(removed_stracks)

        # --------------------------------------------------
        # Step 8: Remove duplicate tracks.
        # --------------------------------------------------

        (
            self.tracked_stracks,
            self.lost_stracks
        ) = remove_duplicate_stracks(
            self.tracked_stracks,
            self.lost_stracks
        )

        # Return activated tracks.

        output_stracks = [
            track
            for track in self.tracked_stracks
            if track.is_activated
        ]

        return output_stracks

    def reset(self):

        self.frame_id = 0

        self.tracked_stracks.clear()
        self.lost_stracks.clear()
        self.removed_stracks.clear()

        self.kalman_filter = KalmanFilter()


# ------------------------------------------------------
# Track pool management.
# ------------------------------------------------------

def joint_stracks(tlista, tlistb):

    exists = {}

    result = []

    for track in tlista:

        exists[track.track_id] = True

        result.append(track)

    for track in tlistb:

        track_id = track.track_id

        if not exists.get(track_id, False):

            exists[track_id] = True

            result.append(track)

    return result


def sub_stracks(tlista, tlistb):

    stracks = {
        track.track_id: track
        for track in tlista
    }

    for track in tlistb:

        track_id = track.track_id

        if track_id in stracks:
            del stracks[track_id]

    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):

    pdist = Matching.iou_distance(
        stracksa,
        stracksb
    )

    pairs = np.where(pdist < 0.15)

    dupa = []
    dupb = []

    for p, q in zip(*pairs):

        timep = (
            stracksa[p].frame_id
            - stracksa[p].start_frame
        )

        timeq = (
            stracksb[q].frame_id
            - stracksb[q].start_frame
        )

        if timep > timeq:

            dupb.append(q)

        else:

            dupa.append(p)

    resa = [
        track
        for i, track in enumerate(stracksa)
        if i not in dupa
    ]

    resb = [
        track
        for i, track in enumerate(stracksb)
        if i not in dupb
    ]

    return resa, resb
