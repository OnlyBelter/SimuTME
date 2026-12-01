"""Bounded-memory randomized PCA for Mixed-versus-TCGA comparisons."""

import logging
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np


logger = logging.getLogger(__name__)
RANDOMIZED_PCA_VERSION = "streamed-covariance-v1"
RANDOMIZED_PCA_OVERSAMPLES = 10
RANDOMIZED_PCA_POWER_ITERATIONS = 3


@dataclass
class StreamingComparisonPCA:
    """Serializable PCA model with the attributes used by comparison plots."""

    mean_: np.ndarray
    components_: np.ndarray
    explained_variance_: np.ndarray
    explained_variance_ratio_: np.ndarray
    singular_values_: np.ndarray
    n_samples_seen_: int
    n_features_in_: int
    n_components_: int
    whiten: bool = False

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("PCA input feature count differs from the fitted model.")
        centered = np.subtract(values, self.mean_, dtype=np.float32)
        return centered @ self.components_.T.astype(np.float32)


def fit_streaming_comparison_pca(
    batches: Callable[[], Iterator[tuple[int, int, np.ndarray]]],
    n_samples: int,
    n_features: int,
    n_components: int,
    seed: int,
) -> StreamingComparisonPCA:
    """Fit a randomized covariance subspace without materializing the dataset."""
    if n_samples < 2 or n_components < 1 or n_components > min(n_samples, n_features):
        raise ValueError("Comparison PCA has too few samples or features.")

    def checked_batches(phase: str):
        rows_seen = 0
        next_log = max(1, n_samples // 10)
        logger.info("Comparison PCA %s: starting %d samples.", phase, n_samples)
        for start, stop, values in batches():
            values = np.asarray(values)
            if (
                start != rows_seen
                or stop <= start
                or values.shape != (stop - start, n_features)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Comparison PCA batches are invalid or incomplete.")
            rows_seen = stop
            if rows_seen >= next_log or rows_seen == n_samples:
                logger.info("Comparison PCA %s: %d/%d samples.", phase, rows_seen, n_samples)
                next_log = rows_seen + max(1, n_samples // 10)
            yield values
        if rows_seen != n_samples:
            raise ValueError("Comparison PCA batches do not cover all selected samples.")

    sums = np.zeros(n_features, dtype=np.float64)
    for values in checked_batches("mean"):
        sums += np.sum(values, axis=0, dtype=np.float64)
    mean = sums / n_samples

    width = min(n_features, n_samples, n_components + RANDOMIZED_PCA_OVERSAMPLES)
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((n_features, width)), mode="reduced")[0]
    mean32 = mean.astype(np.float32)

    def covariance_product(basis_values: np.ndarray, phase: str, measure_variance: bool):
        basis32 = basis_values.astype(np.float32)
        product = np.zeros((n_features, width), dtype=np.float64)
        total_squares = 0.0
        for values in checked_batches(phase):
            centered = np.subtract(values, mean32, dtype=np.float32)
            product += centered.T @ (centered @ basis32)
            if measure_variance:
                total_squares += np.einsum(
                    "ij,ij->", centered, centered, dtype=np.float64
                )
        return product, total_squares

    for iteration in range(RANDOMIZED_PCA_POWER_ITERATIONS):
        product, _ = covariance_product(
            basis, f"subspace pass {iteration + 1}/{RANDOMIZED_PCA_POWER_ITERATIONS}", False
        )
        basis = np.linalg.qr(product, mode="reduced")[0]

    product, total_squares = covariance_product(basis, "variance", True)
    if not np.isfinite(total_squares) or total_squares <= 0:
        raise ValueError("Comparison PCA requires nonzero finite total variance.")
    reduced = basis.T @ product
    reduced = (reduced + reduced.T) / 2
    eigenvalues, vectors = np.linalg.eigh(reduced)
    order = np.argsort(eigenvalues)[::-1][:n_components]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    components = (basis @ vectors[:, order]).T
    signs = np.sign(components[np.arange(n_components), np.argmax(np.abs(components), axis=1)])
    components *= np.where(signs == 0, 1, signs)[:, None]

    return StreamingComparisonPCA(
        mean_=mean,
        components_=components,
        explained_variance_=eigenvalues / (n_samples - 1),
        explained_variance_ratio_=eigenvalues / total_squares,
        singular_values_=np.sqrt(eigenvalues),
        n_samples_seen_=n_samples,
        n_features_in_=n_features,
        n_components_=n_components,
    )
