import cv2

def draw_bbox(image, bbox, label=None, color=(0, 255, 0), thickness=2):
    """
    Draws a bounding box on the image.

    Args:
        image (numpy.ndarray): The input image.
        bbox (tuple): The bounding box coordinates (x1, y1, x2, y2).
        label (str, optional): The label to display on the bounding box. Defaults to None.
        color (tuple, optional): The color of the bounding box in BGR format. Defaults to green.
        thickness (int, optional): The thickness of the bounding box lines. Defaults to 2.

    Returns:
        numpy.ndarray: The image with the bounding box drawn on it.
    """
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    if label:
        font, scale, weight = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, weight)
        top = max(y1 - text_h - baseline - 4, 0)          # keep label on-screen
        # filled background so the text is readable
        cv2.rectangle(image, (x1, top), (x1 + text_w + 4, top + text_h + baseline + 4), color, -1)
        cv2.putText(image, label, (x1 + 2, top + text_h + 2), font, scale, (0, 0, 0), weight, cv2.LINE_AA)
    return image
