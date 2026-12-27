import numpy as np

from exceptions import EnrollmentExceptions
from utils.embeddings import l2_normalize

from .BaseController import BaseController


class EnrollmentController(BaseController):
    def __init__(self, detection_model, alignment_model, embedding_model, face_quality_model):
        super().__init__()
        self.detection_model = detection_model
        self.alignment_model = alignment_model
        self.embedding_model = embedding_model
        self.face_quality_model = face_quality_model

    def process_enrollment_image(self, image: np.ndarray) -> np.ndarray:
        """Return the embedding of the single face in `image`, or raise if unusable."""
        faces = self.detection_model.detect_faces(image,self.settings.ENROLLMENT_DETECTION_THRESHOLD)
        if not faces:
            raise EnrollmentExceptions.NoFaceDetectedError()
        if len(faces) > 1:
            raise EnrollmentExceptions.MultipleFacesError()

        face = faces[0]
        aligned_face = self.alignment_model.align(image, face.landmarks)

        # Face size and head pose are not assessed, only blur and brightness.
        quality = self.face_quality_model.assess(face_image=aligned_face)
        low_confidence = face.score < self.settings.PERSON_MIN_CONFIDENCE_THRESHOLD
        if low_confidence or not quality.is_acceptable:
            reasons = ["Low face detection confidence"] if low_confidence else []
            raise EnrollmentExceptions.LowQualityFaceError(reasons + quality.reasons)

        return self.embedding_model.get_embedding(aligned_face)

    @staticmethod
    def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
        return l2_normalize(np.stack(embeddings).mean(axis=0))
