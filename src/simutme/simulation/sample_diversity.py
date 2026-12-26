from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from .gene_sets import ordered_gene_hash

logger = logging.getLogger(__name__)


def _ensure_dense_float32(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x)
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    return x


def _infer_cell_type_labels(obs_df: pd.DataFrame) -> pd.Series:
    if obs_df.empty:
        raise ValueError("SCT dataset obs is empty; cannot infer sample cell types.")
    return obs_df.idxmax(axis=1).astype(str)


def _read_gene_list(gene_list_path: Path) -> list[str]:
    gene_df = pd.read_csv(gene_list_path)
    if gene_df.empty:
        raise ValueError(f"Provided gene list file is empty: {gene_list_path}")
    gene_series = gene_df.iloc[:, 0].dropna().astype(str)
    gene_list = gene_series.drop_duplicates().tolist()
    if not gene_list:
        raise ValueError(f"No valid genes were found in: {gene_list_path}")
    return gene_list


def _default_reference_gene_variance_path(merged_sc_dataset_file_path: Path) -> Path:
    return merged_sc_dataset_file_path.with_name(f"{merged_sc_dataset_file_path.stem}.gene_variance.csv")


def _compute_gene_variance_table(
    merged_sc_dataset_file_path: Path,
    chunk_size: int = 5000,
) -> pd.DataFrame:
    import scipy.sparse as sp

    adata = ad.read_h5ad(merged_sc_dataset_file_path, backed="r")
    n_obs = int(adata.n_obs)
    n_vars = int(adata.n_vars)
    if n_obs <= 1:
        raise ValueError(f"Reference scRNA-seq dataset has too few cells: {merged_sc_dataset_file_path}")

    col_sum = np.zeros(n_vars, dtype=np.float64)
    col_sumsq = np.zeros(n_vars, dtype=np.float64)

    # Use AnnData's chunk iterator instead of slicing backed sparse datasets
    # directly, which can fail during index validation for some h5ad layouts.
    for x_chunk, _start, _end in adata.chunked_X(int(chunk_size)):
        if sp.issparse(x_chunk):
            col_sum += np.asarray(x_chunk.sum(axis=0)).ravel()
            col_sumsq += np.asarray(x_chunk.multiply(x_chunk).sum(axis=0)).ravel()
        else:
            x_arr = np.asarray(x_chunk, dtype=np.float64)
            col_sum += x_arr.sum(axis=0)
            col_sumsq += np.square(x_arr).sum(axis=0)

    mean = col_sum / float(n_obs)
    var = (col_sumsq / float(n_obs)) - np.square(mean)
    var = np.clip(var, a_min=0.0, a_max=None)

    gene_names = pd.Index(adata.var_names.astype(str))
    var_series = pd.Series(var.astype(float), index=gene_names, name="variance")
    var_series = var_series.sort_values(ascending=False)

    out_df = var_series.reset_index()
    out_df.columns = ["gene_name", "variance"]
    out_df["rank"] = np.arange(1, out_df.shape[0] + 1, dtype=int)
    return out_df


def _load_or_compute_reference_gene_variance(
    merged_sc_dataset_file_path: Path,
    cache_file_path: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    cache_path = _default_reference_gene_variance_path(merged_sc_dataset_file_path) if cache_file_path is None else cache_file_path
    if cache_path.exists():
        gene_var_df = pd.read_csv(cache_path)
        if gene_var_df.empty or "gene_name" not in gene_var_df.columns:
            raise ValueError(f"Invalid cached gene-variance table: {cache_path}")
        gene_var_df["gene_name"] = gene_var_df["gene_name"].astype(str)
        if "variance" in gene_var_df.columns:
            gene_var_df["variance"] = pd.to_numeric(gene_var_df["variance"], errors="coerce").fillna(0.0)
            gene_var_df = gene_var_df.sort_values("variance", ascending=False)
        if "rank" not in gene_var_df.columns:
            gene_var_df = gene_var_df.reset_index(drop=True)
            gene_var_df["rank"] = np.arange(1, gene_var_df.shape[0] + 1, dtype=int)
        return gene_var_df.reset_index(drop=True), cache_path

    gene_var_df = _compute_gene_variance_table(merged_sc_dataset_file_path=merged_sc_dataset_file_path)
    gene_var_df.to_csv(cache_path, index=False, float_format="%.8f")
    return gene_var_df, cache_path


def _select_genes_for_cell_type(
    cell_type_df: pd.DataFrame,
    gene_mode: str,
    provided_gene_list: list[str] | None,
) -> list[str]:
    if cell_type_df.columns.has_duplicates:
        cell_type_df = cell_type_df.loc[:, ~cell_type_df.columns.duplicated()].copy()

    if gene_mode == "all":
        selected = cell_type_df.columns.astype(str).tolist()
    elif gene_mode == "provided_gene_list":
        if provided_gene_list is None:
            raise ValueError('"provided_gene_list" mode requires a gene list file.')
        selected = [gene for gene in provided_gene_list if gene in cell_type_df.columns]
    else:
        raise ValueError(f"Unsupported sample diversity gene mode: {gene_mode}")

    if not selected:
        raise ValueError(
            f"No genes remained after gene selection for cell type {cell_type_df.index.name or 'unknown'}."
        )
    return selected


def _compute_distance_to_centroid(
    x: np.ndarray,
    centroid: np.ndarray,
    metric: str,
) -> np.ndarray:
    if metric == "cosine":
        x = np.asarray(x, dtype=np.float64)
        centroid = np.asarray(centroid, dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(centroid).all():
            raise ValueError("Cannot compute centroid distance with non-finite values.")
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm == 0.0:
            raise ValueError("Cannot compute cosine distance with a zero-norm centroid.")
        x_norm = np.linalg.norm(x, axis=1)
        valid = x_norm > 0
        cosine_similarity = np.ones(x.shape[0], dtype=np.float32)
        dot = np.einsum("ij,j->i", x[valid], centroid, dtype=np.float64, optimize=True)
        cosine_similarity[valid] = dot / (x_norm[valid] * centroid_norm)
        cosine_similarity = np.clip(cosine_similarity, -1.0, 1.0)
        return 1.0 - cosine_similarity
    if metric == "l2":
        return np.linalg.norm(x - centroid[None, :], axis=1)
    raise ValueError(f"Unsupported distance metric: {metric}")


def _safe_filename(text: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized.strip("_") or "unknown"


def _get_distance_axis_label(distance_metric: str) -> str:
    if distance_metric == "cosine":
        return "1-cosine distance to mGEP_log"
    if distance_metric == "l2":
        return "l2 distance to mGEP_log"
    return f"{distance_metric} distance to mGEP_log"


def _save_config_used(
    output_dir: Path,
    dataset_name: str,
    sct_dataset_file_path: str | Path,
    gene_mode: str,
    n_top_genes: int,
    gene_list_path: Path | None,
    distance_metric: str,
    min_samples_per_cell_type: int,
    merged_sc_dataset_file_path: Path | None = None,
    reference_gene_variance_table_path: Path | None = None,
    gene_set_name: str = "primary",
    sct_artifact_version: str = "original",
    gene_set_hash: str | None = None,
    selected_gene_count: int | None = None,
) -> None:
    config_used = {
        "dataset_name": dataset_name,
        "sct_dataset_file_path": str(sct_dataset_file_path),
        "sct_artifact_version": sct_artifact_version,
        "gene_set_name": gene_set_name,
        "gene_set_hash": gene_set_hash,
        "selected_gene_count": selected_gene_count,
        "sample_diversity_gene_mode": gene_mode,
        "sample_diversity_n_top_genes": int(n_top_genes),
        "sample_diversity_gene_list_path": None if gene_list_path is None else str(gene_list_path),
        "sample_diversity_distance_metric": distance_metric,
        "sample_diversity_min_samples_per_cell_type": int(min_samples_per_cell_type),
        "merged_sc_dataset_file_path": None if merged_sc_dataset_file_path is None else str(merged_sc_dataset_file_path),
        "reference_gene_variance_table_path": None
        if reference_gene_variance_table_path is None
        else str(reference_gene_variance_table_path),
    }
    with open(output_dir / "config_used.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_used, fh, sort_keys=False, allow_unicode=False)


def _plot_distance_boxplot(distance_df: pd.DataFrame, figure_dir: Path, distance_metric: str) -> None:
    if distance_df.empty:
        return
    plt.figure(figsize=(max(6, distance_df["cell_type"].nunique() * 0.6), 5))
    ax = sns.boxplot(data=distance_df, x="cell_type", y="distance", color="#8fb3d9")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Cell type")
    plt.ylabel(_get_distance_axis_label(distance_metric))
    plt.tight_layout()
    for suffix in ("png", "pdf"):
        plt.savefig(figure_dir / f"distance_boxplot_by_cell_type.{suffix}", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_per_cell_type_distributions(distance_df: pd.DataFrame, figure_dir: Path) -> None:
    if distance_df.empty:
        return
    for cell_type, current_df in distance_df.groupby("cell_type", sort=False):
        plt.figure(figsize=(5, 4))
        sns.histplot(current_df["distance"], bins=min(30, max(10, current_df.shape[0] // 2)), kde=True, color="#4c78a8")
        plt.xlabel("Distance to mGEP_log")
        plt.ylabel("Sample count")
        plt.title(cell_type)
        plt.tight_layout()
        safe_cell_type = _safe_filename(cell_type)
        for suffix in ("png", "pdf"):
            plt.savefig(
                figure_dir / f"{safe_cell_type}_distance_distribution.{suffix}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close()


def _validate_multi_dataset_distance_df(distance_df: pd.DataFrame, file_path: Path) -> pd.DataFrame:
    required_columns = {"cell_type", "sample_id", "distance", "distance_metric", "n_genes"}
    missing_columns = sorted(required_columns - set(distance_df.columns))
    if missing_columns:
        raise ValueError(
            f"Missing required columns in multi-dataset sample-diversity input {file_path}: {missing_columns}"
        )
    if "dataset_id" not in distance_df.columns:
        distance_df = distance_df.copy()
        distance_df["dataset_id"] = file_path.parent.parent.name
    distance_df["distance"] = pd.to_numeric(distance_df["distance"], errors="coerce")
    if distance_df["distance"].isnull().any():
        raise ValueError(f'Column "distance" contains non-numeric values in {file_path}')
    distance_df["dataset_id"] = distance_df["dataset_id"].astype(str)
    distance_df["cell_type"] = distance_df["cell_type"].astype(str)
    distance_df["sample_id"] = distance_df["sample_id"].astype(str)
    distance_df["distance_metric"] = distance_df["distance_metric"].astype(str)
    if "gene_set_hash" not in distance_df.columns:
        distance_df = distance_df.copy()
        distance_df["gene_set_hash"] = "legacy_unknown"
    if "gene_set_name" not in distance_df.columns:
        distance_df = distance_df.copy()
        distance_df["gene_set_name"] = "legacy_unknown"
    if "sct_artifact_version" not in distance_df.columns:
        distance_df = distance_df.copy()
        distance_df["sct_artifact_version"] = "legacy_unknown"
    distance_df["gene_set_hash"] = distance_df["gene_set_hash"].astype(str)
    distance_df["gene_set_name"] = distance_df["gene_set_name"].astype(str)
    distance_df["sct_artifact_version"] = distance_df["sct_artifact_version"].astype(str)
    return distance_df


def _get_multi_dataset_cell_type_order(distance_df: pd.DataFrame) -> list[str]:
    cell_type_order: list[str] = []
    for cell_type in distance_df["cell_type"].astype(str):
        if cell_type not in cell_type_order:
            cell_type_order.append(cell_type)
    return cell_type_order


def _plot_multi_dataset_distance_boxplot(
    distance_df: pd.DataFrame,
    figure_dir: Path,
    distance_metric: str,
    cell_type_order: list[str],
    y_max: float | None = 0.1,
) -> None:
    if distance_df.empty:
        return
    plt.figure(figsize=(max(8, len(cell_type_order) * 0.9), 5.5))
    ax = sns.boxplot(
        data=distance_df,
        x="cell_type",
        y="distance",
        hue="dataset_id",
        order=cell_type_order,
        flierprops={
            "marker": "o",
            "markerfacecolor": "#808080",
            "markeredgecolor": "#808080",
            "markersize": 4,
            "alpha": 0.8,
        },
    )
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    for boundary_x in np.arange(len(cell_type_order) - 1, dtype=float) + 0.5:
        ax.axvline(boundary_x, color="#b0b0b0", linestyle=":", linewidth=0.8, alpha=0.8, zorder=0)
    if y_max is not None:
        ax.set_ylim(0, float(y_max))
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Cell type")
    plt.ylabel(_get_distance_axis_label(distance_metric))
    plt.legend(title="Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    for suffix in ("png", "pdf"):
        plt.savefig(figure_dir / f"distance_boxplot_by_cell_type.{suffix}", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_multi_dataset_per_cell_type_distributions(
    distance_df: pd.DataFrame,
    figure_dir: Path,
    cell_type_order: list[str],
    distance_metric: str,
) -> None:
    if distance_df.empty:
        return
    for cell_type in cell_type_order:
        current_df = distance_df.loc[distance_df["cell_type"] == cell_type].copy()
        if current_df.empty:
            continue
        plt.figure(figsize=(5.5, 4))
        for dataset_id, dataset_df in current_df.groupby("dataset_id", sort=False):
            distances = dataset_df["distance"].astype(float).to_numpy()
            if distances.size >= 2 and np.ptp(distances) > 0:
                sns.kdeplot(x=distances, label=str(dataset_id), fill=False)
            else:
                plt.axvline(
                    float(distances[0]),
                    label=str(dataset_id),
                    linestyle="--",
                    linewidth=1.5,
                )
        plt.xlabel(_get_distance_axis_label(distance_metric))
        plt.ylabel("Density")
        plt.title(cell_type)
        plt.legend(title="Dataset")
        plt.tight_layout()
        safe_cell_type = _safe_filename(cell_type)
        for suffix in ("png", "pdf"):
            plt.savefig(
                figure_dir / f"{safe_cell_type}_distance_distribution.{suffix}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close()


def compare_sct_sample_diversity_across_datasets(
    distance_csv_paths: list[str | Path],
    output_dir: str | Path,
    dataset_name_map: dict[str, str] | None = None,
    y_max: float | None = 0.1,
) -> Path:
    if len(distance_csv_paths) < 2:
        raise ValueError("At least two per_cell_type_distance.csv files are required for comparison.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    merged_frames: list[pd.DataFrame] = []
    input_paths: list[str] = []
    shared_distance_metric: str | None = None
    shared_gene_set_hash: str | None = None

    for distance_csv_path in distance_csv_paths:
        current_path = Path(distance_csv_path)
        if not current_path.exists():
            raise FileNotFoundError(f"Multi-dataset sample-diversity input does not exist: {current_path}")
        current_df = pd.read_csv(current_path)
        current_df = _validate_multi_dataset_distance_df(distance_df=current_df, file_path=current_path)
        current_metric_values = current_df["distance_metric"].dropna().astype(str).unique().tolist()
        if len(current_metric_values) != 1:
            raise ValueError(f"Expected exactly one distance metric in {current_path}, got: {current_metric_values}")
        current_metric = current_metric_values[0]
        if shared_distance_metric is None:
            shared_distance_metric = current_metric
        elif current_metric != shared_distance_metric:
            raise ValueError(
                "All multi-dataset sample-diversity inputs must use the same distance metric. "
                f"Got {shared_distance_metric!r} and {current_metric!r}."
            )
        current_gene_hashes = current_df["gene_set_hash"].dropna().astype(str).unique().tolist()
        if len(current_gene_hashes) != 1:
            raise ValueError(
                f"Expected exactly one gene-space hash in {current_path}, got: {current_gene_hashes}"
            )
        current_gene_hash = current_gene_hashes[0]
        if current_gene_hash in {"", "legacy_unknown"}:
            raise ValueError(
                "Cannot compare sample-diversity inputs without a recorded ordered "
                f"gene-space hash: {current_path}. Regenerate the diversity analysis."
            )
        if shared_gene_set_hash is None:
            shared_gene_set_hash = current_gene_hash
        elif current_gene_hash != shared_gene_set_hash:
            raise ValueError(
                "All multi-dataset sample-diversity inputs must use the same ordered gene-space hash. "
                f"Got {shared_gene_set_hash!r} and {current_gene_hash!r}."
            )

        if dataset_name_map:
            current_df = current_df.copy()
            current_df["dataset_id"] = current_df["dataset_id"].map(
                lambda x: dataset_name_map.get(str(x), str(x))
            )
        merged_frames.append(current_df)
        input_paths.append(str(current_path))

    merged_distance_df = pd.concat(merged_frames, axis=0, ignore_index=True)
    cell_type_order = _get_multi_dataset_cell_type_order(merged_distance_df)
    summary_df = (
        merged_distance_df.groupby(["dataset_id", "cell_type"], sort=False)
        .agg(
            n_samples=("sample_id", "size"),
            n_genes=("n_genes", "median"),
            gene_set_name=("gene_set_name", "first"),
            gene_set_hash=("gene_set_hash", "first"),
            sct_artifact_version=("sct_artifact_version", "first"),
            median_distance=("distance", "median"),
            mean_distance=("distance", "mean"),
            q75_distance=("distance", lambda x: float(np.percentile(x, 75))),
            q25_distance=("distance", lambda x: float(np.percentile(x, 25))),
            p90_distance=("distance", lambda x: float(np.percentile(x, 90))),
        )
        .reset_index()
    )
    summary_df["iqr_distance"] = summary_df["q75_distance"] - summary_df["q25_distance"]
    summary_df["n_samples"] = summary_df["n_samples"].astype(int)
    summary_df["n_genes"] = summary_df["n_genes"].round().astype(int)
    summary_df = summary_df.loc[
        :,
        [
            "dataset_id",
            "cell_type",
            "n_samples",
            "n_genes",
            "gene_set_name",
            "gene_set_hash",
            "sct_artifact_version",
            "median_distance",
            "mean_distance",
            "iqr_distance",
            "p90_distance",
        ],
    ].copy()

    merged_distance_df.to_csv(
        output_dir / "per_cell_type_distance_all_datasets.csv",
        index=False,
        float_format="%.6f",
    )
    summary_df.to_csv(
        output_dir / "per_dataset_per_cell_type_summary.csv",
        index=False,
        float_format="%.6f",
    )
    config_used = {
        "input_distance_csv_paths": input_paths,
        "resolved_dataset_labels": sorted(merged_distance_df["dataset_id"].astype(str).unique().tolist()),
        "distance_metric": shared_distance_metric,
        "gene_set_hash": shared_gene_set_hash,
        "gene_set_names": sorted(merged_distance_df["gene_set_name"].astype(str).unique().tolist()),
        "sct_artifact_versions": sorted(
            merged_distance_df["sct_artifact_version"].astype(str).unique().tolist()
        ),
        "y_max": y_max,
        "output_dir": str(output_dir),
    }
    with open(output_dir / "config_used.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_used, fh, sort_keys=False, allow_unicode=False)

    _plot_multi_dataset_distance_boxplot(
        distance_df=merged_distance_df,
        figure_dir=figure_dir,
        distance_metric=str(shared_distance_metric),
        cell_type_order=cell_type_order,
        y_max=y_max,
    )
    _plot_multi_dataset_per_cell_type_distributions(
        distance_df=merged_distance_df,
        figure_dir=figure_dir,
        cell_type_order=cell_type_order,
        distance_metric=str(shared_distance_metric),
    )

    logger.info("Multi-dataset sample diversity comparison outputs saved under: %s", output_dir)
    return output_dir


def run_sct_sample_diversity_analysis(
    sct_dataset_file_path: str | Path,
    dataset_name: str,
    output_dir: str | Path,
    gene_mode: str = "all",
    n_top_genes: int = 2000,
    gene_list_path: str | Path | None = None,
    merged_sc_dataset_file_path: str | Path | None = None,
    distance_metric: str = "cosine",
    min_samples_per_cell_type: int = 5,
    gene_set_name: str = "primary",
    sct_artifact_version: str = "original",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    gene_list_file = None if gene_list_path in (None, "") else Path(gene_list_path)
    provided_gene_list = None if gene_list_file is None else _read_gene_list(gene_list_file)

    reference_gene_variance_table_path = None
    shared_hvg_genes: list[str] | None = None
    merged_sc_path = None if merged_sc_dataset_file_path in (None, "") else Path(merged_sc_dataset_file_path)
    if gene_mode == "hvg":
        if merged_sc_path is None:
            raise ValueError('"hvg" gene mode requires "merged_sc_dataset_file_path".')
        if not merged_sc_path.exists():
            raise FileNotFoundError(f"merged_sc_dataset_file_path does not exist: {merged_sc_path}")
        gene_var_df, reference_gene_variance_table_path = _load_or_compute_reference_gene_variance(
            merged_sc_dataset_file_path=merged_sc_path
        )
        shared_hvg_genes = (
            gene_var_df.loc[:, "gene_name"].astype(str).drop_duplicates().head(int(n_top_genes)).tolist()
        )
        if not shared_hvg_genes:
            raise ValueError(f"No HVGs were derived from reference dataset: {merged_sc_path}")

    adata = ad.read_h5ad(sct_dataset_file_path, backed="r")
    distance_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    centroid_records: list[pd.Series] = []
    try:
        obs_names = adata.obs_names.astype(str)
        var_names = pd.Index(adata.var_names.astype(str))
        first_var_mask = ~var_names.duplicated(keep="first")
        unique_var_names = var_names[first_var_mask]
        var_name_to_col = {
            gene: int(pos)
            for pos, gene in zip(np.flatnonzero(first_var_mask), unique_var_names)
        }
        cell_type_labels = _infer_cell_type_labels(adata.obs)
        cell_type_array = cell_type_labels.to_numpy()
        selected_gene_hashes: set[str] = set()
        selected_gene_counts: set[int] = set()
        n_vars_total = int(adata.n_vars)
        read_chunk_rows = max(1, (64 * 1024 * 1024) // max(1, n_vars_total * 4))

        for cell_type in pd.unique(cell_type_array):
            row_positions = np.flatnonzero(cell_type_array == cell_type)
            n_samples_ct = int(row_positions.size)
            if n_samples_ct < min_samples_per_cell_type:
                logger.warning(
                    "Skipping sample diversity analysis for cell type %s in dataset %s: only %d samples (< %d).",
                    cell_type,
                    dataset_name,
                    n_samples_ct,
                    min_samples_per_cell_type,
                )
                continue

            if gene_mode == "hvg":
                selected_genes = list(
                    dict.fromkeys(gene for gene in (shared_hvg_genes or []) if gene in var_name_to_col)
                )
                if not selected_genes:
                    logger.warning(
                        "Skipping sample diversity analysis for cell type %s in dataset %s: no HVGs are present.",
                        cell_type,
                        dataset_name,
                    )
                    continue
            elif gene_mode == "all":
                selected_genes = unique_var_names.tolist()
            elif gene_mode == "provided_gene_list":
                if provided_gene_list is None:
                    raise ValueError('"provided_gene_list" mode requires a gene list file.')
                selected_genes = list(
                    dict.fromkeys(gene for gene in provided_gene_list if gene in var_name_to_col)
                )
                if not selected_genes:
                    raise ValueError(
                        f"No genes remained after gene selection for cell type {cell_type}."
                    )
            else:
                raise ValueError(f"Unsupported sample diversity gene mode: {gene_mode}")

            if not selected_genes:
                logger.warning(
                    "Skipping sample diversity analysis for cell type %s in dataset %s: no genes remained after filtering.",
                    cell_type,
                    dataset_name,
                )
                continue
            gene_hash = ordered_gene_hash(selected_genes)
            selected_gene_hashes.add(gene_hash)
            selected_gene_counts.add(len(selected_genes))

            col_indices = np.fromiter(
                (var_name_to_col[gene] for gene in selected_genes),
                dtype=np.int64,
                count=len(selected_genes),
            )
            x_selected = np.empty((n_samples_ct, len(selected_genes)), dtype=np.float32)
            for start in range(0, n_samples_ct, read_chunk_rows):
                end = min(start + read_chunk_rows, n_samples_ct)
                chunk_rows = row_positions[start:end]
                block = _ensure_dense_float32(adata.X[chunk_rows, :])
                x_selected[start:end, :] = block[:, col_indices]

            centroid_values = np.median(x_selected, axis=0).astype(np.float32, copy=False)
            centroid = pd.Series(centroid_values, index=selected_genes, name=str(cell_type))
            distances = _compute_distance_to_centroid(
                x=x_selected,
                centroid=centroid_values,
                metric=distance_metric,
            )

            sample_ids_ct = obs_names[row_positions]
            distance_frames.append(
                pd.DataFrame(
                    {
                        "dataset_id": dataset_name,
                        "cell_type": str(cell_type),
                        "sample_id": sample_ids_ct,
                        "distance": distances.astype(float),
                        "distance_metric": distance_metric,
                        "n_genes": int(len(selected_genes)),
                        "gene_set_name": gene_set_name,
                        "gene_set_hash": gene_hash,
                        "sct_artifact_version": sct_artifact_version,
                    }
                )
            )
            summary_rows.append(
                {
                    "dataset_id": dataset_name,
                    "cell_type": str(cell_type),
                    "n_samples": n_samples_ct,
                    "n_genes": int(len(selected_genes)),
                    "gene_set_name": gene_set_name,
                    "gene_set_hash": gene_hash,
                    "sct_artifact_version": sct_artifact_version,
                    "median_distance": float(np.median(distances)),
                    "mean_distance": float(np.mean(distances)),
                    "iqr_distance": float(np.percentile(distances, 75) - np.percentile(distances, 25)),
                    "p90_distance": float(np.percentile(distances, 90)),
                }
            )
            centroid_records.append(centroid)
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()

    if not distance_frames:
        raise ValueError(
            f"No cell types in SCT dataset {dataset_name} met the minimum sample requirement "
            f"for sample diversity analysis."
        )
    if len(selected_gene_hashes) != 1 or len(selected_gene_counts) != 1:
        raise ValueError(
            "Sample-diversity cell types used different gene spaces; "
            "one output directory must represent one ordered gene set."
        )

    distance_df = pd.concat(distance_frames, axis=0, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    centroid_df = pd.DataFrame(centroid_records)
    centroid_df.index.name = "cell_type"

    distance_df.to_csv(output_dir / "per_cell_type_distance.csv", index=False, float_format="%.6f")
    summary_df.to_csv(output_dir / "per_cell_type_summary.csv", index=False, float_format="%.6f")
    centroid_df.to_csv(output_dir / "per_cell_type_mGEP_log.csv", float_format="%.6f")

    _save_config_used(
        output_dir=output_dir,
        dataset_name=dataset_name,
        sct_dataset_file_path=sct_dataset_file_path,
        gene_mode=gene_mode,
        n_top_genes=n_top_genes,
        gene_list_path=gene_list_file,
        distance_metric=distance_metric,
        min_samples_per_cell_type=min_samples_per_cell_type,
        merged_sc_dataset_file_path=merged_sc_path,
        reference_gene_variance_table_path=reference_gene_variance_table_path,
        gene_set_name=gene_set_name,
        sct_artifact_version=sct_artifact_version,
        gene_set_hash=next(iter(selected_gene_hashes)),
        selected_gene_count=next(iter(selected_gene_counts)),
    )
    _plot_distance_boxplot(distance_df=distance_df, figure_dir=figure_dir, distance_metric=distance_metric)
    _plot_per_cell_type_distributions(distance_df=distance_df, figure_dir=figure_dir)

    logger.info("Sample diversity analysis outputs saved under: %s", output_dir)
    return output_dir
