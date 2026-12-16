"""Reusable helpers for comparison PCA and its output artifacts."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _nested_pca_sample_indices(
    n_samples: int, sample_counts: Tuple[int, ...], seed: int
) -> Dict[int, np.ndarray]:
    permutation = np.random.default_rng(seed).permutation(n_samples)
    return {count: np.sort(permutation[:count]) for count in sample_counts}


def _comparison_plot_inputs(coordinates, n_simulated, dataset_name, reference_color_code):
    if reference_color_code is None:
        labels = [dataset_name] * n_simulated + ["TCGA"] * (len(coordinates) - n_simulated)
        return coordinates.copy(), np.asarray(labels)
    reference_colors = np.asarray(reference_color_code)
    if reference_colors.ndim != 1 or len(reference_colors) != len(coordinates) - n_simulated:
        raise ValueError("PCA reference plot labels must match the reference sample count.")
    labels = np.asarray([dataset_name] * n_simulated + reference_colors.tolist())
    # Draw the selected cohort last so it remains visible over other TCGA points.
    selected = np.flatnonzero(np.char.startswith(reference_colors.astype(str), "TCGA selected ("))
    others = np.flatnonzero(~np.char.startswith(reference_colors.astype(str), "TCGA selected ("))
    order = np.concatenate((np.arange(n_simulated), n_simulated + others, n_simulated + selected))
    return coordinates.iloc[order].copy(), labels[order]


def _pca_batch_slices(n_rows: int, batch_size: int, min_batch_size: int) -> List[Tuple[int, int]]:
    if batch_size < min_batch_size:
        raise ValueError("PCA batch size must be at least the number of components.")
    if n_rows < min_batch_size:
        raise ValueError(
            f"IncrementalPCA needs at least {min_batch_size} combined samples; found {n_rows}."
        )
    sizes = [batch_size] * (n_rows // batch_size)
    remainder = n_rows % batch_size
    if remainder:
        sizes.append(remainder)
    # IncrementalPCA cannot fit a final batch smaller than its component count.
    if sizes and sizes[-1] < min_batch_size:
        if len(sizes) == 1:
            sizes[0] = n_rows
        else:
            deficit = min_batch_size - sizes[-1]
            if sizes[-2] - deficit < min_batch_size:
                sizes[-2] += sizes[-1]
                sizes.pop()
            else:
                sizes[-2] -= deficit
                sizes[-1] = min_batch_size
    slices = []
    start = 0
    for size in sizes:
        slices.append((start, start + size))
        start += size
    return slices


def _export_pca_gene_loadings(model, genes, model_path):
    """Export one signed PC1/PC2 loading table in descending PC1 order."""
    components = np.asarray(model.components_)
    if components.shape[0] < 2 or components.shape[1] != len(genes):
        raise ValueError("PCA loading shape does not match PC1/PC2 and ordered genes.")
    if not np.isfinite(components[:2]).all():
        raise ValueError("PCA loadings contain non-finite values.")
    table = pd.DataFrame({
        "gene_name": genes, "PC1_loading": components[0], "PC2_loading": components[1],
    })
    model_path = Path(model_path)
    path = model_path.with_name(f"{model_path.stem}_gene_loadings_sorted_PC1.csv")
    table.sort_values(
        ["PC1_loading", "gene_name"], ascending=[False, True], kind="stable",
    ).to_csv(path, index=False, float_format="%.17g")
    return {"pca_gene_loadings_PC1_file": str(path)}
