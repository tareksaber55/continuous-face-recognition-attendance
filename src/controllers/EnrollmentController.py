import numpy as np
from .BaseController import BaseController
from .exceptions import ControllerExceptions

class EnrollmentController(BaseController):
    def __init__(self, detection_model, alignment_model, embedding_model, face_quality_model):
        super().__init__()
        self.detection_model = detection_model
        self.alignment_model = alignment_model
        self.embedding_model = embedding_model
        self.face_quality_model = face_quality_model

    def process_enrollment_image(self, image: np.ndarray):
        """Return the highest-confidence face, or raise if none is good enough."""
        
        faces = self.detection_model.detect_faces(image)
        if not faces:
            raise ControllerExceptions.NoFaceDetectedError()
        if len(faces) > 1:
            raise ControllerExceptions.MultipleFacesError()

        face = faces[0]

        aligned_face = self.alignment_model.align(image,face.landmarks)

        # in face quality assesment, I don't asses face size , yaw or pitch
        # so I check only blur, brightness on aligned face
        face_quality_result = self.face_quality_model.assess(face_image=aligned_face)
        if not(face.score >= self.settings.PERSON_MIN_CONFIDENCE_THRESHOLD and 
               face_quality_result.is_acceptable):
            raise ControllerExceptions.LowQualityFaceError(face_quality_result.reasons)

        embeddings = self.embedding_model.get_embedding(aligned_face)

        return embeddings

    def average_embeddings(self,embeddings:list):
        embeddings_array = np.stack(embeddings, axis=0)

        avg_embedding = embeddings_array.mean(axis=0)

        # L2 normalization
        norm = np.linalg.norm(avg_embedding)


        return avg_embedding / np.maximum(norm, 1e-6)    

        
        