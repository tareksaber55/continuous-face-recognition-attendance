import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou(boxes1, boxes2):
    """Pairwise IoU between two sets of tlbr boxes -> (len1, len2)."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    boxes1 = np.asarray(boxes1, dtype=np.float32)
    boxes2 = np.asarray(boxes2, dtype=np.float32)

    top_left = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(bottom_right - top_left, 0)
    intersection = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - intersection

    return intersection / np.maximum(union, 1e-6)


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