from pathlib import Path
from typing import Optional
import onnxruntime as ort
import cv2
import numpy as np
import os

class ArcFaceProvider:
    """
    ArcFace face recognition provider using ONNX Runtime.

    Input:
        Aligned BGR face image (112, 112, 3).

    Output:
        L2-normalized 512-dimensional face embedding.
    """
    INPUT_SIZE = (112, 112)
    EMBEDDING_SIZE = 512
    INPUT_MEAN = 127.5
    INPUT_STD = 127.5

    def __init__(self,model_path:str,providers: Optional[list[str]] = None):
        self.model_path = model_path

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"ArcFace model not found: {self.model_path}"
            )
        self.providers = ["CUDAExecutionProvider","CPUExecutionProvider"]  if not providers else providers
        self.session = ort.InferenceSession(model_path,providers=self.providers)
        self.input_names = self.session.get_inputs()[0].name
        self.output_names = [
            output.name for output in self.session.get_outputs()
        ] # self.session expect list for output_names
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape

        if len(self.session.get_inputs()) != 1:
            raise ValueError("ArcFace must have exactly one input.")
        if len(self.output_names) != 1:
            raise ValueError("ArcFace must have exactly one output.")
        if len(self.input_shape) != 4:
            raise ValueError(
                f"Expected NCHW input, got {self.input_shape}"
            )
        if self.input_shape[1:] != [3, 112, 112]:
            raise ValueError(
                f"Unexpected ArcFace input shape: {self.input_shape}"
            )
        if self.output_shape[-1] != self.EMBEDDING_SIZE:
            raise ValueError(
                f"Expected 512-D output, got {self.output_shape}"
            )

    
    def validate_image(self,image:np.ndarray):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(image).__name__}")
        if image.shape != (112, 112, 3):
            raise ValueError(
            f"Expected image shape (112, 112, 3), got {image.shape}"
            )   
        if image.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8 image, got {image.dtype}"
            )
    def preprocess(self,images:list[np.ndarray]):
        """
        Convert aligned BGR images into ArcFace input blobs.
        """
        if not images:
            raise ValueError("Images cannot be empty.")
        for image in images:
            self.validate_image(image)
        blob = cv2.dnn.blobFromImages(
            images,
            scalefactor=1/self.INPUT_STD,
            size=self.INPUT_SIZE,
            mean=(
                self.INPUT_MEAN,
                self.INPUT_MEAN,
                self.INPUT_MEAN
            ),
            swapRB=True
        )
        return np.ascontiguousarray(blob, dtype=np.float32)

    def normalize(self,embeddings: np.ndarray):
        """
        L2-normalize face embeddings.
        """
        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        )
        return embeddings / np.maximum(norms, 1e-12)

    
    def get_embeddings(self,images: list[np.ndarray]):
        blob = self.preprocess(images)
        outputs = self.session.run(
            self.output_names,
            {self.input_names:blob}
        )
        embeddings = outputs[0]
        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        ).reshape(len(images),-1)
        
        if embeddings.shape[1] != self.EMBEDDING_SIZE:
            raise RuntimeError(
                f"Unexpected embedding shape: {embeddings.shape}"
            )

        return self.normalize(embeddings)
    
    def get_embedding(self,image: np.ndarray):
        """
        Extract embedding for one aligned face.
        """

        return self.get_embeddings([image])[0]
    
    def release_model(self):
        if self.session is not None:
            self.session = None
        self.input_names = None
        self.output_names = None
        self.input_shape = None
        self.output_shape = None

            

if __name__ == '__main__':
    # model
    model_path = Path(__file__).parents[2] / 'weights' / 'w600k_r50.onnx'
    ort.preload_dlls()
    recognition_model = ArcFaceProvider(str(model_path))

    # image
    image_path = Path(__file__).parents[2] / 'assets' / 'aligned_face.png'
    image = cv2.imread(str(image_path))

    # outputs
    embeddings = recognition_model.get_embedding(image)
    print(embeddings)

            



            



