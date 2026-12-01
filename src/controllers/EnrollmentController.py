import numpy as np
from .BaseController import BaseController
from .exceptions import ControllerExceptions

class EnrollmentController(BaseController):
    def __init__(self, detection_model, alignment_model, embedding_model):
        super().__init__()
        self.detection_model = detection_model
        self.alignment_model = alignment_model
        self.embedding_model = embedding_model

    def process_enrollment_image(self, image: np.ndarray):
        """Return the highest-confidence face, or raise if none is good enough."""
        
        faces = self.detection_model.detect_faces(image)
        if not faces:
            raise ControllerExceptions.NoFaceDetectedError()
        if len(faces) > 1:
            raise ControllerExceptions.MultipleFacesError()

        face = faces[0]

        if face.score < self.settings.PERSON_MIN_CONFIDENCE_THRESHOLD:
            raise ControllerExceptions.LowQualityFaceError()

        aligned_face = self.alignment_model.align(image,face.landmarks)
    
        embeddings = self.embedding_model.get_embedding(aligned_face)

        return embeddings

    def average_embeddings(self,embeddings:list):
        embeddings_array = np.stack(embeddings, axis=0)

        avg_embedding = embeddings_array.mean(axis=0)

        # L2 normalization
        norm = np.linalg.norm(avg_embedding)


        return avg_embedding / np.maximum(norm, 1e-6)    

        
        