import cv2
import numpy as np
from dataclasses import dataclass,field
from helpers.config import get_settings,Settings
from typing import Optional 

@dataclass
class FaceQualityResult:
    is_acceptable: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

class FaceQualityAssessment:

    def __init__(self, config:Settings = get_settings()):
        self.config = config

    @staticmethod
    def _to_gray(image:np.ndarray):
        
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        raise ValueError("Unsupported image format")

    def assess(
        self,
        face_image: np.ndarray,
        face_size: Optional[tuple[int, int]] = None, # (width, height)
        yaw: Optional[float] = None, # head's left/right rotation angle
        pitch: Optional[float] = None, # The head's up/down tilt angle
    ) -> FaceQualityResult:
        if (
            not isinstance(face_image, np.ndarray)
            or face_image.size == 0
            or face_image.dtype != np.uint8
        ):
            raise ValueError("Invalid face image")
        gray = self._to_gray(face_image)

        reasons = []
        metrics = {}

        # Blur Assesment
        blur_score = cv2.Laplacian(
            face_image,
            cv2.CV_64F
        ).var()

        metrics["blur_score"] = float(blur_score)
        if blur_score < self.config.MIN_BLUR_SCORE:
            reasons.append("Face image is blurry")

        # 2. Brightness assessment
        brightness = float(np.mean(gray))

        metrics["brightness"] = brightness

        if not (
            self.config.MIN_BRIGHTNESS
            <= brightness
            <= self.config.MAX_BRIGHTNESS
        ):
            reasons.append("Poor face illumination")

        # 3. Resolution assessment
        # face_size is (width, height) of the ORIGINAL
        # face crop before resizing/alignment.
        if face_size is not None:
            width, height = face_size

            metrics["face_width"] = width
            metrics["face_height"] = height

            if (
                width < self.config.MIN_FACE_WIDTH
                or height < self.config.MIN_FACE_HEIGHT
            ):
                reasons.append("Face resolution is too low")

        # 4. Head pose assessment
        # Angles must be calculated by a separate
        # head-pose estimation component.
        if yaw is not None:
            metrics["yaw"] = float(yaw)

            if abs(yaw) > self.config.MAX_YAW:
                reasons.append("Excessive horizontal head rotation")

        if pitch is not None:
            metrics["pitch"] = float(pitch)

            if abs(pitch) > self.config.MAX_PITCH:
                reasons.append("Excessive vertical head rotation")

        return FaceQualityResult(
            is_acceptable=len(reasons) == 0,
            reasons=reasons,
            metrics=metrics,
        )


    

    
    

        