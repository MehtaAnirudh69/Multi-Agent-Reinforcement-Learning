"""Linear reduced-order baseline.

PCA finds orthogonal directions of highest variance in the training
observations and keeps the first ``latent_dim`` of them. The agent then
sees the projection

    z = (o - mean) @ components.T

Fit this only on observations collected with the training seeds. The
inverse projection is a reconstruction of the vector that was projected.
PCA does not receive future frames and it does not receive the clean
window as an input. When observations are dropped, the missing cells are
zeros in ``o``, so the reconstruction cannot be expected to restore a cell
the linear model was not trained to impute.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA

from estimation.base_estimator import StateEstimator


class PCAEstimator(StateEstimator):
    name = "pca"

    def __init__(self, model: PCA) -> None:
        self.model = model
        self.latent_dim = int(model.n_components_)

    @classmethod
    def fit(cls, observations: np.ndarray, latent_dim: int) -> PCAEstimator:
        matrix = np.asarray(observations, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("PCA training data must have shape (samples, features).")
        components = min(int(latent_dim), matrix.shape[0], matrix.shape[1])
        if components < 1:
            raise ValueError("PCA needs at least one component and one sample.")
        model = PCA(n_components=components, svd_solver="full", random_state=0)
        model.fit(matrix)
        return cls(model)

    def transform(self, observations: np.ndarray, previous_actions: np.ndarray) -> np.ndarray:
        del previous_actions
        projected = self.model.transform(np.asarray(observations, dtype=np.float64))
        return projected.astype(np.float32)

    def reconstruct(self, observations: np.ndarray) -> np.ndarray:
        latent = self.model.transform(np.asarray(observations, dtype=np.float64))
        return self.model.inverse_transform(latent).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: Path, **kwargs: object) -> PCAEstimator:
        del kwargs
        return cls(joblib.load(path))
