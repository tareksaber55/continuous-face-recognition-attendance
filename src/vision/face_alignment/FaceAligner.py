import cv2
import numpy as np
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

    `align` accepts either:
        landmarks (5, 2)    -> returns one face   (S, S, 3)
        landmarks (N, 5, 2) -> returns N faces    (N, S, S, 3)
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

        
        self._ref_mean = self.reference_landmarks.mean(axis=0)
        self._ref_centered = self.reference_landmarks - self._ref_mean

    def estimate_transforms(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Closed-form least-squares similarity transform (rotation, uniform
        scale, translation) for every face at once.

        landmarks (N, 5, 2) -> affine matrices (N, 2, 3).
        """
        src_mean = landmarks.mean(axis=1, keepdims=True)       # (N, 1, 2)
        s = landmarks - src_mean                               # (N, 5, 2)
        d = self._ref_centered[None]                           # (1, 5, 2)

        denom = np.maximum((s ** 2).sum(axis=(1, 2)), 1e-6)    # (N,)
        a = (s * d).sum(axis=(1, 2)) / denom
        b = (s[..., 0] * d[..., 1] - s[..., 1] * d[..., 0]).sum(axis=1) / denom

        matrices = np.empty((len(landmarks), 2, 3), dtype=np.float32)
        matrices[:, 0, 0] = a
        matrices[:, 0, 1] = -b
        matrices[:, 1, 0] = b
        matrices[:, 1, 1] = a
        matrices[:, :, 2] = self._ref_mean - np.einsum(
            "nij,nj->ni", matrices[:, :, :2], src_mean[:, 0]
        )
        return matrices

    def align(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
    ) -> np.ndarray:

        landmarks = np.asarray(landmarks, dtype=np.float32)

        single = landmarks.shape == (5, 2)
        if single:
            landmarks = landmarks[None]
        elif landmarks.ndim != 3 or landmarks.shape[1:] != (5, 2):
            raise ValueError(
                f"Expected landmarks shape (5, 2) or (N, 5, 2), got {landmarks.shape}"
            )

        if not np.isfinite(landmarks).all():
            raise ValueError("Landmarks contain NaN or infinity.")

        aligned = np.empty((len(landmarks), self.image_size, self.image_size, 3), dtype=np.uint8)

        if len(landmarks):
            matrices = self.estimate_transforms(landmarks)
            for i, matrix in enumerate(matrices):
                cv2.warpAffine(
                    image,
                    matrix,
                    (self.image_size, self.image_size),
                    dst=aligned[i],
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )

        return aligned[0] if single else aligned


if __name__ == '__main__':
    import onnxruntime as ort
    from vision.face_detection.SCRFDProvider import SCRFDProvider

    root = Path(__file__).parents[2]
    model_path = str((root / "weights" / "scrfd_10g_bnkps.onnx").resolve())
    image_path = str((root / "assets" / "Gemini_Generated_Image_eya0xbeya0xbeya0.png").resolve())
    output_dir = root / "assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    ort.preload_dlls()
    detection_model = SCRFDProvider(
        model_path=model_path,
        confidence_threshold=0.29,
        nms_threshold=0.4,
    )

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    bboxes, scores, landmarks = detection_model.detect(image)
    if len(scores) == 0:
        raise RuntimeError("No faces detected")

    aligner = FaceAligner(image_size=112)

    # Batch: align every detected face in one call.
    aligned_faces = aligner.align(image=image, landmarks=landmarks)  # (N,112,112,3)

    min_score_idx = np.argmin(scores)
    
    aligned_face = aligned_faces[min_score_idx]

    x1,y1,x2,y2 = bboxes[min_score_idx].astype(int)
    cropped_face = image[y1:y2, x1:x2]
    
    cv2.imwrite(str(output_dir / f"aligned_face.png"), aligned_face)
    cv2.imwrite(str(output_dir / f"cropped_face.png"), cropped_face)