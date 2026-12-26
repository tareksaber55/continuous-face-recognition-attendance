import numpy as np
from scipy.optimize import linear_sum_assignment

from utils.nms import compute_iou


def iou_distance(tracks, detections):
    track_boxes = [t.tlbr for t in tracks]
    det_boxes = [d.tlbr for d in detections]
    return 1.0 - compute_iou(track_boxes, det_boxes)


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    scores = np.fromiter((d.score for d in detections), np.float32, len(detections))
    return 1.0 - (1.0 - cost_matrix) * scores[None, :]


def linear_assignment(cost_matrix, thresh):
    """
    Rows = tracks, cols = detections.
    Returns (matches (K,2) int array, unmatched_rows array, unmatched_cols array).
    """
    rows, cols = cost_matrix.shape

    if rows == 0 or cols == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(rows),
            np.arange(cols),
        )

    r, c = linear_sum_assignment(cost_matrix)
    ok = cost_matrix[r, c] <= thresh
    r, c = r[ok], c[ok]

    matches = np.stack([r, c], axis=1).astype(int)
    unmatched_rows = np.setdiff1d(np.arange(rows), r, assume_unique=True)
    unmatched_cols = np.setdiff1d(np.arange(cols), c, assume_unique=True)

    return matches, unmatched_rows, unmatched_cols
