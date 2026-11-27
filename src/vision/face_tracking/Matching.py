
import numpy as np

from scipy.optimize import linear_sum_assignment


def compute_iou(boxes1, boxes2):

    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros(
            (len(boxes1), len(boxes2)),
            dtype=np.float32
        )

    boxes1 = np.asarray(boxes1, dtype=np.float32)
    boxes2 = np.asarray(boxes2, dtype=np.float32)

    top_left = np.maximum(
        boxes1[:, None, :2],
        boxes2[None, :, :2]
    )

    bottom_right = np.minimum(
        boxes1[:, None, 2:],
        boxes2[None, :, 2:]
    )

    intersection_wh = np.maximum(
        bottom_right - top_left,
        0
    )

    intersection = (
        intersection_wh[..., 0]
        * intersection_wh[..., 1]
    )

    area1 = (
        (boxes1[:, 2] - boxes1[:, 0])
        * (boxes1[:, 3] - boxes1[:, 1])
    )

    area2 = (
        (boxes2[:, 2] - boxes2[:, 0])
        * (boxes2[:, 3] - boxes2[:, 1])
    )

    union = (
        area1[:, None]
        + area2[None, :]
        - intersection
    )

    return intersection / np.maximum(union, 1e-6)


def iou_distance(tracks, detections):

    track_boxes = [track.tlbr for track in tracks]
    detection_boxes = [det.tlbr for det in detections]

    ious = compute_iou(track_boxes, detection_boxes)

    return 1.0 - ious


def fuse_score(cost_matrix, detections):

    if cost_matrix.size == 0:
        return cost_matrix

    detection_scores = np.asarray(
        [det.score for det in detections],
        dtype=np.float32
    )

    iou_similarities = 1.0 - cost_matrix

    fused_similarities = (
        iou_similarities
        * detection_scores[None, :]
    )

    return 1.0 - fused_similarities


def linear_assignment(cost_matrix, thresh):
    # row represents tracks , col represents detections
    rows, cols = cost_matrix.shape

    if rows == 0 or cols == 0:

        return (
            np.empty((0, 2), dtype=int),
            tuple(range(rows)),
            tuple(range(cols))
        )

    row_indices, col_indices = linear_sum_assignment(
        cost_matrix
    )

    matches = []

    unmatched_rows = set(range(rows))
    unmatched_cols = set(range(cols))

    for row, col in zip(row_indices, col_indices):

        if cost_matrix[row, col] > thresh:
            continue

        matches.append((row, col))

        unmatched_rows.remove(row)
        unmatched_cols.remove(col)

    matches = np.asarray(matches, dtype=int).reshape(-1, 2)

    return (
        matches,
        tuple(sorted(unmatched_rows)),
        tuple(sorted(unmatched_cols))
    )
