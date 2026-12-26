import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a vector (D,) or a batch of vectors (N, D)."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
