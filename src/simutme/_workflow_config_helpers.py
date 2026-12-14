"""Shared validation and configuration-resolution helpers."""

from pathlib import Path
from typing import Any, List, Literal, Tuple

import pandas as pd


def _resolve_pca_sample_counts(value: Any, dataset_name: str, configured_n_samples: Any) -> Tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f'"n_sample_for_pca" for Mixed dataset "{dataset_name}" must be a positive integer or a list of positive integers.'
        )
    if isinstance(value, int):
        counts = [value]
    elif isinstance(value, (list, tuple)):
        counts = list(value)
    else:
        raise ValueError(
            f'"n_sample_for_pca" for Mixed dataset "{dataset_name}" must be a positive integer or a list of positive integers.'
        )
    if not counts:
        raise ValueError(f'"n_sample_for_pca" cannot be an empty list for Mixed dataset "{dataset_name}".')
    if any(isinstance(count, bool) or not isinstance(count, int) or count <= 0 for count in counts):
        raise ValueError(
            f'"n_sample_for_pca" for Mixed dataset "{dataset_name}" must contain only positive integers.'
        )
    if len(set(counts)) != len(counts):
        raise ValueError(f'"n_sample_for_pca" contains duplicate values for Mixed dataset "{dataset_name}".')
    if isinstance(configured_n_samples, bool) or not isinstance(configured_n_samples, int) or configured_n_samples <= 0:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" must define a positive integer "n_samples" when PCA sample counts are set.'
        )
    oversized = [count for count in counts if count > configured_n_samples]
    if oversized:
        raise ValueError(
            f'"n_sample_for_pca" values {oversized} exceed n_samples={configured_n_samples} '
            f'for Mixed dataset "{dataset_name}".'
        )
    return tuple(counts)


def _read_gene_list_file(file_path: str | Path) -> List[str]:
    gene_df = pd.read_csv(file_path)
    if "gene_name" in gene_df.columns:
        return gene_df["gene_name"].dropna().astype(str).tolist()
    if gene_df.shape[1] == 1:
        return gene_df.iloc[:, 0].dropna().astype(str).tolist()
    raise ValueError(f"Gene list file must contain a gene_name column: {file_path}")


def _resolve_quantile_triplet(values: Any, field_name: str) -> List[float] | None:
    if values in (None, ""):
        return None
    if isinstance(values, str):
        raise ValueError(f'"{field_name}" must be a 3-value list, not a string.')
    resolved = [float(value) for value in list(values)]
    if len(resolved) != 3:
        raise ValueError(f'"{field_name}" must contain exactly three values.')
    return resolved


def _format_quantile_label(value: float) -> str:
    return f"{int(value * 1000) / 10:g}"


def _resolve_quantile_col_names(q_col_name: Any, quantile_range: List[float] | None, field_name: str) -> List[str] | None:
    if q_col_name in (None, ""):
        if quantile_range is None:
            return None
        return [f"q_{_format_quantile_label(value)}" for value in quantile_range]
    if isinstance(q_col_name, str):
        resolved = [q_col_name]
    else:
        resolved = [str(value) for value in list(q_col_name)]
    if quantile_range is not None and len(resolved) != len(quantile_range):
        raise ValueError(f'"{field_name}" must have the same length as the quantile range.')
    return resolved


def _parse_pca_component_value(value: Any) -> int | float:
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    return float(text) if "." in text else int(text)


def _resolve_mixed_sct_loading_mode(value: Any, context: str) -> Literal["auto", "eager", "lazy"]:
    resolved = str(value).strip().lower()
    allowed = {"auto", "eager", "lazy"}
    if resolved not in allowed:
        raise ValueError(
            f'Invalid "mixed_sct_loading_mode" for {context}: {value!r}. '
            f'Expected one of {sorted(allowed)}.'
        )
    return resolved


def _resolve_positive_float(value: Any, field_name: str, context: str) -> float:
    resolved = float(value)
    if resolved <= 0:
        raise ValueError(f'Invalid "{field_name}" for {context}: {value!r}. Expected a positive number.')
    return resolved
