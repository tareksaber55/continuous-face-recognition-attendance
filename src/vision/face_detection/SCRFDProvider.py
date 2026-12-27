import onnxruntime as ort
import numpy as np
from typing import Optional
from logging import getLogger
import cv2
from utils.nms import nms
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Detection:
    bbox: np.ndarray
    score: float
    landmarks: np.ndarray


class SCRFDProvider:
    def __init__(
        self,
        model_path: str,
        input_size: tuple[int, int] = (640, 640),  # (width, height)
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        strides: tuple[int, ...] = (8, 16, 32),
        num_anchors: int = 2,
        providers: Optional[list[str]] = None,
    ):
        self.logger = getLogger(__name__)
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.strides = strides
        self.num_anchors = num_anchors
        self.input_size = input_size
        self.providers = providers or [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        self.session = None
        self.input_name = None
        self.output_names = None
        self._centers: dict[int, np.ndarray] = {}
        self.load_model(model_path)

    def load_model(self, model_path: str) -> None:
        self.session = ort.InferenceSession(model_path, providers=self.providers)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # If the ONNX has a static input shape, trust it over `input_size`.
        shape = model_input.shape  # [N, C, H, W]
        if isinstance(shape[2], int) and isinstance(shape[3], int):
            model_size = (shape[3], shape[2])
            if model_size != tuple(self.input_size):
                self.logger.warning(
                    f"input_size {self.input_size} differs from model input "
                    f"{model_size}; using the model's."
                )
                self.input_size = model_size

        # Anchor centers depend only on input_size / strides / num_anchors.
        self._centers = {s: self._make_centers(s) for s in self.strides}
        self.logger.info(
            f"Model loaded from {model_path} with providers: {self.session.get_providers()}"
        )

    def release_model(self) -> None:
        self.session = None
        self.input_name = None
        self.output_names = None

    def _make_centers(self, stride: int) -> np.ndarray:
        width, height = self.input_size
        grid_x, grid_y = np.meshgrid(
            np.arange(width // stride), np.arange(height // stride)
        )
        centers = (np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2) * stride).astype(
            np.float32
        )
        # (feat_w * feat_h * num_anchors, 2)
        return np.repeat(centers, self.num_anchors, axis=0)


    def detect(self, image: np.ndarray,detection_threshold:float|None=None):
        detection_threshold = detection_threshold if detection_threshold else self.confidence_threshold
        """Fast path: returns arrays (bboxes (N,4), scores (N,), landmarks (N,5,2))."""
        blob, scale, (pad_x, pad_y), (original_width, original_height) = (
            self._preprocess_image(image)
        )
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        detections = self._decode_outputs(outputs,detection_threshold)
        meta = {
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "original_width": original_width,
            "original_height": original_height,
        }
        return self._postprocess_detections(detections, meta)

    def detect_faces(self, image: np.ndarray,detection_threshold:float|None=None):
        bboxes, scores, landmarks = self.detect(image,detection_threshold)
        return [
            Detection(bbox=b, score=float(s), landmarks=l)
            for b, s, l in zip(bboxes, scores, landmarks)
        ]

    def _preprocess_image(self, image: np.ndarray):
        """Letterbox to input_size, BGR->RGB, (x - 127.5) / 128, NCHW float32."""

        # Accept grayscale / BGRA inputs
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        original_height, original_width = image.shape[:2]
        input_width, input_height = self.input_size

        # Preserve aspect ratio
        scale = min(input_width / original_width, input_height / original_height)
        resized_width = min(int(round(original_width * scale)), input_width)
        resized_height = min(int(round(original_height * scale)), input_height)
        resized = cv2.resize(image, (resized_width, resized_height))

        # Center padding
        pad_x = (input_width - resized_width) // 2
        pad_y = (input_height - resized_height) // 2
        padded = cv2.copyMakeBorder(
            resized,
            pad_y,
            input_height - resized_height - pad_y,
            pad_x,
            input_width - resized_width - pad_x,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        # (x - 127.5) / 128 -> [-0.996, 0.996]; swapRB because the model expects RGB
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 128.0,
            size=(input_width, input_height),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        return blob, scale, (pad_x, pad_y), (original_width, original_height)

    def _decode_outputs(self, outputs: list[np.ndarray],detection_threshold:float|None=None) -> np.ndarray:
        """
        Turn raw head outputs into boxes/landmarks in network-input coordinates.

        Standard SCRFD ONNX ordering (9 tensors, batch size 1):
            scores:    stride 8, 16, 32
            bboxes:    stride 8, 16, 32
            landmarks: stride 8, 16, 32

        Returns (N, 15): [x1, y1, x2, y2, score, 10 landmark coords].
        """

        if len(outputs) != 9:
            raise ValueError(f"Expected 9 output tensors, got {len(outputs)}")

        n_strides = len(self.strides)
        scores_outputs = outputs[:n_strides]
        bboxes_outputs = outputs[n_strides : 2 * n_strides]
        landmarks_outputs = outputs[2 * n_strides : 3 * n_strides]

        all_detections = []
        for i, stride in enumerate(self.strides):
            scores = scores_outputs[i].reshape(-1)

            # Filter first, decode only the survivors
            mask = scores > detection_threshold
            if not mask.any():
                continue

            centers = self._centers[stride][mask]  # (M, 2)
            bbox_d = bboxes_outputs[i].reshape(-1, 4)[mask] * stride  # (M, 4)
            kps_d = landmarks_outputs[i].reshape(-1, 5, 2)[mask] * stride  # (M, 5, 2)

            bboxes = np.concatenate(
                [centers - bbox_d[:, :2], centers + bbox_d[:, 2:]], axis=1
            )
            landmarks = centers[:, None, :] + kps_d

            all_detections.append(
                np.concatenate(
                    [bboxes, scores[mask, None], landmarks.reshape(-1, 10)], axis=1
                )
            )

        if not all_detections:
            self.logger.debug("No detections above the confidence threshold")
            return np.empty((0, 15), dtype=np.float32)

        return np.concatenate(all_detections, axis=0).astype(np.float32, copy=False)

    def _postprocess_detections(self, detections: np.ndarray, meta: dict):
        """NMS, map back to original image coordinates, clip, format."""
        if len(detections) == 0:
            return (
                np.empty((0, 4), np.float32),
                np.empty((0,), np.float32),
                np.empty((0, 5, 2), np.float32),
            )

        bboxes = detections[:, :4]
        scores = detections[:, 4]
        landmarks = detections[:, 5:15].reshape(-1, 5, 2)

        # NMS is invariant to the later shift/scale, so run it first on fewer boxes
        keep = nms(bboxes, scores, self.nms_threshold)
        bboxes, scores, landmarks = bboxes[keep], scores[keep], landmarks[keep]

        pad = np.array([meta["pad_x"], meta["pad_y"]], dtype=np.float32)
        max_xy = np.array(
            [meta["original_width"] - 1, meta["original_height"] - 1], dtype=np.float32
        )

        # Undo letterbox: remove padding, then undo scale, then clip.
        bboxes = ((bboxes.reshape(-1, 2, 2) - pad) / meta["scale"]).clip(0, max_xy)
        bboxes = bboxes.reshape(-1, 4)
        landmarks = ((landmarks - pad) / meta["scale"]).clip(0, max_xy)

        return bboxes, scores, landmarks

if __name__ == "__main__":
    from utils.draw_shapes import draw_bbox

    model_name = "scrfd_10g_bnkps.onnx"

    model_path = Path(__file__).parents[2] / "weights" / model_name
    model_path = str(model_path.resolve())
    if hasattr(ort, "preload_dlls"):       # onnxruntime-gpu >= 1.21
        ort.preload_dlls()
    model = SCRFDProvider(
        model_path=model_path,
        confidence_threshold=0.25,
        nms_threshold=0.5
    )

    image_path = Path(__file__).parents[2] / "assets" / "Gemini_Generated_Image_eya0xbeya0xbeya0.png"
    image_path = str(image_path.resolve())

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    detections = model.detect_faces(image)

    # Separate output images
    bbox_image = image.copy()
    landmarks_image = image.copy()

    for detection in detections:
        bbox = detection.bbox
        score = detection.score

        # Draw bounding box
        bbox_image = draw_bbox(
            bbox_image,
            bbox,
            label=f"{score:.2f}"
        )

        # Draw facial landmarks
        landmarks = detection.landmarks

        for landmark in landmarks:
            x, y = map(int, landmark)

            cv2.circle(
                landmarks_image,
                (x, y),
                radius=3,
                color=(0, 255, 0),
                thickness=-1
            )

    print(f"Detected {len(detections)} faces")

    assets_path = Path(__file__).parents[2] / "assets"

    bbox_output_path = assets_path / (
        f"{model_name}_confidence_{model.confidence_threshold}"
        f"_nms_{model.nms_threshold}_bboxes.jpg"
    )

    landmarks_output_path = assets_path / (
        f"{model_name}_confidence_{model.confidence_threshold}"
        f"_nms_{model.nms_threshold}_landmarks.jpg"
    )

    cv2.imwrite(str(bbox_output_path), bbox_image)
    cv2.imwrite(str(landmarks_output_path), landmarks_image)

    print(f"Bounding boxes saved to: {bbox_output_path.resolve()}")
    print(f"Landmarks saved to: {landmarks_output_path.resolve()}")