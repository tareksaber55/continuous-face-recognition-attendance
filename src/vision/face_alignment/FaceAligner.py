import cv2
import numpy as np
from vision.face_detection.SCRFDProvider import SCRFDProvider
from pathlib import Path

class FaceAligner:
    """
    Align faces using 5 facial landmarks.

    Landmarks:
        0: Left eye
        1: Right eye
        2: Nose
        3: Left mouth corner
        4: Right mouth corner
    """

    def __init__(self, image_size: int = 112):
        self.image_size = image_size

        self.reference_landmarks = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )

        self.reference_landmarks *= image_size / 112.0

    def align(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
    ) -> np.ndarray:

        landmarks = np.asarray(landmarks, dtype=np.float32)

        if landmarks.shape != (5, 2):
            raise ValueError(
                f"Expected landmarks shape (5, 2), got {landmarks.shape}"
            )

        matrix, _ = cv2.estimateAffinePartial2D(
            landmarks,
            self.reference_landmarks,
            method=cv2.LMEDS,
        )

        if matrix is None:
            raise ValueError("Failed to estimate alignment transformation.")

        aligned_face = cv2.warpAffine(
            image,
            matrix,
            (self.image_size, self.image_size),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        return aligned_face

if __name__ == '__main__':
    root = Path(__file__).parents[2]
    model_path = str((root / "weights" / "scrfd_10g_bnkps.onnx").resolve())
    image_path = str((root / "assets" / "Gemini_Generated_Image_eya0xbeya0xbeya0.png").resolve())
    output_dir = root / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)

    detection_model = SCRFDProvider(
        model_path=model_path,
        confidence_threshold=0.29,
        nms_threshold=0.4,
    )

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detections = detection_model.detect_faces(image=image)
    if not detections:
        raise RuntimeError("No faces detected")

    # Highest-confidence face
    detection = min(detections, key=lambda d: d["score"])

    bbox = np.array(detection["bbox"], dtype=np.float32)
    landmarks = np.array(detection["landmarks"], dtype=np.float32)  # shape (5, 2)

    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)

    # Expand box by 25% on each side, clipped to the image
    mw, mh = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
    cx1, cy1 = max(x1 - mw, 0), max(y1 - mh, 0)
    cx2, cy2 = min(x2 + mw, w), min(y2 + mh, h)

    face = image[cy1:cy2, cx1:cx2]

    landmarks[:, 0] -= cx1
    landmarks[:, 1] -= cy1

    aligner = FaceAligner(image_size=112)
    aligned_face = aligner.align(image=face, landmarks=landmarks)

    cv2.imwrite(str(output_dir / "cropped_face.png"), face)
    cv2.imwrite(str(output_dir / "aligned_face.png"), aligned_face)