from abc import ABC, abstractmethod
from typing import List
import numpy as np

class FaceDetectionInterFace(ABC):
    @abstractmethod
    def detect_faces(self, image:np.ndarray):
        pass

    @abstractmethod
    def load_model(self, model_path:str) -> None:
        pass

    def release_model(self) -> None:
        pass

    @abstractmethod
    def _preprocess_image(self, image:np.ndarray):
        pass

    @abstractmethod
    def _postprocess_detections(self, detections:np.ndarray):
        pass