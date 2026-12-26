from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from helpers.config import Settings, get_settings


@dataclass
class FaceQualityResult:
    is_acceptable: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class FaceQualityAssessment:
    """Blur and illumination checks on an aligned face crop."""

    def __init__(self, config: Optional[Settings] = None):
        self.config = config or get_settings()

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        raise ValueError("Unsupported image format")

    def assess(self, face_image: np.ndarray) -> FaceQualityResult:
        if (
            not isinstance(face_image, np.ndarray)
            or face_image.size == 0
            or face_image.dtype != np.uint8
        ):
            raise ValueError("Invalid face image")

        gray = self._to_gray(face_image)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))

        reasons = []
        if blur_score < self.config.MIN_BLUR_SCORE:
            reasons.append("Face image is blurry")
        if not self.config.MIN_BRIGHTNESS <= brightness <= self.config.MAX_BRIGHTNESS:
            reasons.append("Poor face illumination")

        return FaceQualityResult(
            is_acceptable=not reasons,
            reasons=reasons,
            metrics={"blur_score": blur_score, "brightness": brightness},
        )
