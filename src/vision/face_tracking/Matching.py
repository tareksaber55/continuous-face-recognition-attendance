import numpy as np
from scipy.optimize import linear_sum_assignment


'''
This module handles IoU calculation and Hungarian assignment.
'''

def compute_iou(boxes1, boxes2):
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    boxes1, boxes2 = np.asarray(boxes1),np.asarray(boxes2)

    top_left = np.maximum(
        boxes1[:, None, :2],
        boxes2[None, :, :2]
    )

    bottom_right = np.minimum(
        boxes1[:,None,2:],
        boxes2[None,:,2:]
    )

    intersection_wh = np.maximum(
        bottom_right - top_left,
        0
    )

    intersection = (
        intersection_wh[..., 0]
        * intersection_wh[..., 1]
    )

    area1 = (boxes1[:,2] - boxes1[:,0]) * (boxes1[:,3] - boxes1[:,1])
    area2 = (boxes2[:,2] - boxes2[:,0]) * (boxes2[:,3] - boxes2[:,1])

    union = area1[:,None] + area2[None,:] - intersection

    return intersection / np.maximum(union,1e-6)



def iou_distance(tracks, detections):

    track_boxes = [track.tlbr for track in tracks]
    detection_boxes = [det.tlbr for det in detections]

    ious = compute_iou(track_boxes, detection_boxes)

    return 1.0 - ious

def linear_assignment(cost_matrix, threshold):
    # If there are no possible assignments, return empty matches and all rows/columns as unmatched.
    if cost_matrix.size() == 0:
        return (
            [],
            list(range(cost_matrix.shape[0])),
            list(range(cost_matrix.shape[1]))
        )
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_rows = set(range(cost_matrix.shape[0]))
    unmatched_cols = set(range(cost_matrix.shape[1]))

    for row, col in zip(row_indices, col_indices):

        if cost_matrix[row, col] <= threshold:
            matches.append((row, col))
            unmatched_rows.remove(row)
            unmatched_cols.remove(col)

    return (
        matches,
        list(unmatched_rows),
        list(unmatched_cols)
    )

    
    



    
