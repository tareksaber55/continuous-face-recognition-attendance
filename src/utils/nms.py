import numpy as np


def compute_iou(boxes1, boxes2) -> np.ndarray:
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


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.6) -> np.ndarray:
    """Greedy non-maximum suppression. Returns the indices of the boxes to keep."""
    order = np.argsort(scores)[::-1]
    keep = []

    while order.size > 0:
        best, rest = order[0], order[1:]
        keep.append(best)
        iou = compute_iou(boxes[best : best + 1], boxes[rest])[0]
        order = rest[iou < threshold]

    return np.array(keep, dtype=np.int64)
