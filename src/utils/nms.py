import numpy as np


def nms(boxes, scores, threshold: float = 0.6):

    sorted_indices = np.argsort(scores)[::-1]
    keep = []

    while sorted_indices.size > 0:

        idx = sorted_indices[0]
        keep.append(idx)

        remaining_indices = sorted_indices[1:]

        if remaining_indices.size == 0:
            break

        iou = compute_iou(
            boxes[idx],
            boxes[remaining_indices]
        )

        sorted_indices = remaining_indices[iou < threshold]

    return np.array(keep)


def compute_iou(box1, boxes2):

    x11, y11, x12, y12 = box1 # one box
    x21, y21, x22, y22 = boxes2.T

    area1 = (x12 - x11) * (y12 - y11)
    area2 = (x22 - x21) * (y22 - y21)

    xx1 = np.maximum(x11, x21)
    yy1 = np.maximum(y11, y21)
    xx2 = np.minimum(x12, x22)
    yy2 = np.minimum(y12, y22)

    w = np.maximum(0, xx2 - xx1)
    h = np.maximum(0, yy2 - yy1)

    intersection = w * h

    union = area1 + area2 - intersection

    return intersection / np.maximum(union, 1e-10)