"""Feature extraction components for Task A."""
# pylint: disable=invalid-name

from typing import Any, Dict, Tuple

import numpy as np
from skimage.feature import hog  # pylint: disable=no-name-in-module
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


class ImageFlattener(BaseEstimator, TransformerMixin):
    """Convert image tensors/arrays into 2D feature matrices."""

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "ImageFlattener":  # pylint: disable=unused-argument
        """No-op fit for compatibility with pipelines."""
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Reshape images to (n_samples, n_features)."""
        if X.ndim == 3:
            return X.reshape(len(X), -1)
        if X.ndim == 4:
            return X.reshape(len(X), -1)
        raise ValueError(f"Unsupported input shape for flattening: {X.shape}")


class HOGExtractor(BaseEstimator, TransformerMixin):
    """Histogram of Oriented Gradients feature extractor."""

    def __init__(
        self,
        orientations: int,
        pixels_per_cell: Tuple[int, int],
        cells_per_block: Tuple[int, int],
    ):
        self.orientations = orientations
        self.pixels_per_cell = tuple(pixels_per_cell)
        self.cells_per_block = tuple(cells_per_block)

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "HOGExtractor":  # pylint: disable=unused-argument
        """No-op fit to satisfy sklearn API."""
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute HOG descriptors for each image."""
        features = []
        for img in X:
            if img.ndim == 3:
                img = np.mean(img, axis=-1)
            hog_vec = hog(
                img,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                feature_vector=True,
            )
            features.append(hog_vec)
        return np.stack(features)


def _get_scaler(name: str):
    """Return a scaler instance given a config name."""
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "none" or name is None:
        return None
    raise ValueError(f"Unknown scaler option: {name}")


def build_pipeline(features_cfg: Dict[str, Any], model_cfg: Dict[str, Any]) -> Pipeline:
    """Build an sklearn pipeline combining feature extractor, scaler, and SVM."""
    steps = []
    method = features_cfg.get("method", "flatten")
    scaling = features_cfg.get("scaling", "standard")
    params = features_cfg.get("params", {})

    if method == "flatten":
        steps.append(("flatten", ImageFlattener()))
        scaler = _get_scaler(scaling)
        if scaler:
            steps.append(("scaler", scaler))
    elif method == "pca":
        steps.append(("flatten", ImageFlattener()))
        scaler = _get_scaler(scaling)
        if scaler:
            steps.append(("scaler", scaler))
        n_components = int(params.get("pca_n_components", 50))
        steps.append(("pca", PCA(n_components=n_components)))
    elif method == "hog":
        steps.append(
            (
                "hog",
                HOGExtractor(
                    orientations=int(params.get("hog_orientations", 9)),
                    pixels_per_cell=tuple(params.get("hog_pixels_per_cell", (8, 8))),
                    cells_per_block=tuple(params.get("hog_cells_per_block", (2, 2))),
                ),
            )
        )
        scaler = _get_scaler(scaling)
        if scaler:
            steps.append(("scaler", scaler))
    else:
        raise ValueError(f"Unsupported feature method: {method}")

    svc_params = {
        "kernel": model_cfg.get("kernel", "rbf"),
        "C": float(model_cfg.get("C", 1.0)),
        "gamma": model_cfg.get("gamma", "scale"),
        "max_iter": int(model_cfg.get("max_iter", -1)),
        "probability": True,
    }
    steps.append(("clf", SVC(**svc_params)))
    return Pipeline(steps)
