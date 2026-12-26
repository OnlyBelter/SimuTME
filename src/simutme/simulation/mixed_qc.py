"""Quantitative, advisory QC for completed Mixed datasets."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from .gene_sets import ordered_gene_hash

logger = logging.getLogger(__name__)

QC_REPORT_VERSION = "mixed-qc-v1"
QC_RANDOM_SEED = 42
QC_MAX_SAMPLES_PER_CLASS = 5000
QC_READ_BLOCK_ROWS = 2048
QC_FRACTION_TOLERANCE = 1e-4

_WARNING_DIRECTIONS = {
    "gene_mean_pearson_min": ("gene_mean_pearson", "below"),
    "gene_mean_mae_max": ("gene_mean_mae", "above"),
    "fraction_abs_delta_gt_1_max": ("fraction_abs_delta_gt_1", "above"),
    "balanced_pca_auc_max": ("balanced_pca_auc", "above"),
    "cancer_cells_below_0p01_max": ("cancer_cells_below_0p01", "above"),
    "cancer_cells_below_0p05_max": ("cancer_cells_below_0p05", "above"),
    "cancer_cells_below_0p10_max": ("cancer_cells_below_0p10", "above"),
}


def _json_number(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def _gene_mean_alignment(
    simulated_mean: np.ndarray,
    reference_mean: np.ndarray,
) -> dict[str, float | None]:
    delta = simulated_mean - reference_mean
    if (
        len(simulated_mean) > 1
        and np.std(simulated_mean) > 0
        and np.std(reference_mean) > 0
    ):
        pearson = float(np.corrcoef(simulated_mean, reference_mean)[0, 1])
    else:
        pearson = None
    return {
        "gene_mean_pearson": _json_number(pearson) if pearson is not None else None,
        "gene_mean_mae": _json_number(np.mean(np.abs(delta))),
        "fraction_abs_delta_gt_1": _json_number(np.mean(np.abs(delta) > 1.0)),
    }


def _file_identity(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _renormalize_log2_cpm(values: np.ndarray, label: str) -> np.ndarray:
    """Convert linear expression to log2(CPM + 1) over the current genes."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{label} expression contains negative or non-finite values.")
    totals = values.sum(axis=1, keepdims=True, dtype=np.float64)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError(f"{label} expression contains zero or invalid selected-gene totals.")
    normalized = values / totals.astype(np.float32) * np.float32(1e6)
    return np.log2(normalized + np.float32(1.0)).astype(np.float32, copy=False)


def _normalize_reference_groups(
    reference_linear: pd.DataFrame,
    cancer_types: pd.Series,
    genes: list[str],
    selected_cancers: list[str] | None,
) -> tuple[dict[str, np.ndarray], dict[str, int], list[str], list[str]]:
    labels = cancer_types.reindex(reference_linear.index)
    valid = labels.notna()
    reference_linear = reference_linear.loc[valid]
    labels = labels.loc[valid].astype(str)
    if selected_cancers:
        keep = labels.isin(selected_cancers)
        reference_linear = reference_linear.loc[keep]
        labels = labels.loc[keep]
    if reference_linear.empty:
        raise ValueError("Mixed QC has no reference samples after cancer-type selection.")
    missing = [gene for gene in genes if gene not in reference_linear.columns]
    shared_genes = [gene for gene in genes if gene in reference_linear.columns]
    if missing:
        logger.warning(
            "Mixed QC reference is missing %d/%d final genes (%s); continuing "
            "with %d shared genes for alignment metrics.",
            len(missing),
            len(genes),
            ", ".join(missing[:10]),
            len(shared_genes),
        )
    if not shared_genes:
        raise ValueError("Mixed QC reference has no genes in common with the final dataset.")

    groups: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for cancer in sorted(labels.unique()):
        rows = np.flatnonzero(labels.to_numpy() == cancer)
        if not len(rows):
            continue
        normalized_log = _renormalize_log2_cpm(
            reference_linear.iloc[rows].loc[:, shared_genes].to_numpy(),
            f"Reference {cancer}",
        )
        groups[cancer] = normalized_log
        counts[cancer] = int(len(rows))
    if not groups:
        raise ValueError("Mixed QC reference has no cancer-type groups.")
    return groups, counts, shared_genes, missing


def _sample_balanced_reference(
    groups: Mapping[str, np.ndarray],
    *,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, int]]:
    per_cancer = max(1, max_samples // len(groups))
    rng = np.random.default_rng(seed)
    sampled = []
    counts = {}
    for cancer, values in groups.items():
        take = min(per_cancer, len(values))
        if take < len(values):
            indices = np.sort(rng.choice(len(values), size=take, replace=False))
            values = values[indices]
        sampled.append(values)
        counts[cancer] = int(take)
    return np.vstack(sampled), counts


def _balanced_pca_auc(
    bulk: ad.AnnData,
    genes: list[str],
    reference_groups: Mapping[str, np.ndarray],
    *,
    seed: int,
    max_samples_per_class: int,
) -> tuple[float | None, dict[str, Any]]:
    reference, ref_counts = _sample_balanced_reference(
        reference_groups,
        max_samples=min(max_samples_per_class, int(bulk.n_obs)),
        seed=seed,
    )
    n = len(reference)
    if len(genes) < 2:
        return None, {
            "status": "insufficient_features",
            "gene_count": int(len(genes)),
            "simulated_sample_count": int(min(int(bulk.n_obs), n)),
            "reference_sample_count": int(len(reference)),
            "reference_samples_by_cancer_type": ref_counts,
        }
    if n < 10:
        return None, {
            "status": "insufficient_samples",
            "gene_count": int(len(genes)),
            "simulated_sample_count": int(min(int(bulk.n_obs), n)),
            "reference_sample_count": int(len(reference)),
            "reference_samples_by_cancer_type": ref_counts,
        }

    rng = np.random.default_rng(seed + 1)
    simulated_rows = np.sort(rng.choice(int(bulk.n_obs), size=n, replace=False))
    gene_positions = pd.Index(bulk.var_names.astype(str)).get_indexer(genes)
    if (gene_positions < 0).any():
        raise ValueError("Mixed QC PCA genes do not match the final H5AD gene order.")
    simulated_raw = bulk.X[simulated_rows][:, gene_positions]
    if hasattr(simulated_raw, "toarray"):
        simulated_raw = simulated_raw.toarray()
    simulated_log = np.asarray(simulated_raw, dtype=np.float32)
    simulated_linear = np.maximum(np.exp2(simulated_log) - 1.0, 0.0)
    simulated = _renormalize_log2_cpm(simulated_linear, "Simulated PCA")
    reference = reference[:n]

    x = np.vstack((simulated, reference))
    y = np.concatenate((np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)))
    folds = min(5, n)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    estimator = make_pipeline(
        PCA(n_components=2, svd_solver="randomized", random_state=seed),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    probabilities = cross_val_predict(
        estimator,
        x,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    return float(roc_auc_score(y, probabilities)), {
        "status": "computed",
        "gene_count": int(len(genes)),
        "simulated_sample_count": int(n),
        "reference_sample_count": int(n),
        "reference_samples_by_cancer_type": ref_counts,
        "folds": int(folds),
    }


def _warn_on_thresholds(
    metrics: Mapping[str, float | None],
    warning_thresholds: Mapping[str, float] | None,
) -> list[dict[str, Any]]:
    warnings = []
    for threshold_name, threshold in (warning_thresholds or {}).items():
        if threshold_name not in _WARNING_DIRECTIONS:
            raise ValueError(
                f"Unsupported Mixed QC warning threshold: {threshold_name!r}."
            )
        if isinstance(threshold, bool) or not np.isfinite(float(threshold)):
            raise ValueError(
                f"Mixed QC warning threshold {threshold_name!r} must be finite."
            )
        threshold = float(threshold)
        metric_name, direction = _WARNING_DIRECTIONS[threshold_name]
        value = metrics.get(metric_name)
        if value is None:
            warnings.append({
                "metric": metric_name,
                "threshold": float(threshold),
                "status": "not_evaluated",
            })
            continue
        failed = value < threshold if direction == "below" else value > threshold
        if failed:
            warnings.append({
                "metric": metric_name,
                "value": float(value),
                "threshold": float(threshold),
                "status": "warn",
            })
    return warnings


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_mixed_qc_report(
    *,
    dataset_name: str,
    bulk_h5ad_path: str | Path,
    cell_fraction_path: str | Path,
    reference_linear: pd.DataFrame,
    reference_cancer_types: pd.Series,
    selected_cancers: list[str] | None,
    result_dir: str | Path,
    candidate_input_count: int | None = None,
    candidate_accepted_count: int | None = None,
    candidate_exported_count: int | None = None,
    candidate_filtering_stages: Mapping[str, Mapping[str, int | None]] | None = None,
    warning_thresholds: Mapping[str, float] | None = None,
    reference_identity: Mapping[str, Any] | None = None,
    cancer_type_map_identity: Mapping[str, Any] | None = None,
    random_seed: int = QC_RANDOM_SEED,
    max_samples_per_class: int = QC_MAX_SAMPLES_PER_CLASS,
) -> dict[str, Any]:
    """Validate and summarize final Mixed expression and fraction artifacts."""
    bulk_h5ad_path = Path(bulk_h5ad_path)
    cell_fraction_path = Path(cell_fraction_path)
    result_dir = Path(result_dir)
    bulk = ad.read_h5ad(bulk_h5ad_path, backed="r")
    try:
        genes = bulk.var_names.astype(str).tolist()
        sample_ids = bulk.obs_names.astype(str)
        if not genes or not sample_ids.is_unique or not pd.Index(genes).is_unique:
            raise ValueError("Mixed QC requires nonempty, unique sample and gene identifiers.")
        fractions = pd.read_csv(cell_fraction_path, index_col=0)
        fractions.index = fractions.index.astype(str)
        if not fractions.index.is_unique or fractions.index.tolist() != sample_ids.tolist():
            raise ValueError("Mixed QC H5AD and cell-fraction sample IDs/order do not match.")
        if (
            fractions.empty
            or not fractions.columns.is_unique
            or "Cancer Cells" not in fractions.columns
        ):
            raise ValueError('Mixed QC fractions must include samples and a "Cancer Cells" column.')
        fraction_values = fractions.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(fraction_values).all()
            or (fraction_values < -QC_FRACTION_TOLERANCE).any()
            or (fraction_values > 1.0 + QC_FRACTION_TOLERANCE).any()
        ):
            raise ValueError("Mixed QC fractions contain invalid, non-finite proportions.")
        row_sums = fraction_values.sum(axis=1)
        if not np.allclose(row_sums, 1.0, rtol=0.0, atol=QC_FRACTION_TOLERANCE):
            raise ValueError("Mixed QC fraction rows do not sum to one within tolerance.")

        (
            reference_groups,
            reference_counts,
            alignment_genes,
            missing_reference_genes,
        ) = _normalize_reference_groups(
            reference_linear,
            reference_cancer_types,
            genes,
            selected_cancers,
        )
        alignment_positions = pd.Index(genes).get_indexer(alignment_genes)
        reference_means = np.vstack(
            [values.mean(axis=0, dtype=np.float64) for values in reference_groups.values()]
        )
        reference_mean = reference_means.mean(axis=0, dtype=np.float64)

        simulated_sum = np.zeros(len(alignment_genes), dtype=np.float64)
        for start in range(0, int(bulk.n_obs), QC_READ_BLOCK_ROWS):
            stop = min(start + QC_READ_BLOCK_ROWS, int(bulk.n_obs))
            values = bulk.X[start:stop]
            if hasattr(values, "toarray"):
                values = values.toarray()
            logged = np.asarray(values[:, alignment_positions], dtype=np.float32)
            linear = np.maximum(np.exp2(logged) - 1.0, 0.0)
            normalized_log = _renormalize_log2_cpm(linear, "Simulated")
            simulated_sum += normalized_log.sum(axis=0, dtype=np.float64)
        simulated_mean = simulated_sum / float(bulk.n_obs)
        delta = simulated_mean - reference_mean
        aggregate_alignment = _gene_mean_alignment(simulated_mean, reference_mean)
        per_cancer_alignment = {
            cancer: {
                **_gene_mean_alignment(
                    simulated_mean,
                    values.mean(axis=0, dtype=np.float64),
                ),
                "reference_sample_count": int(reference_counts[cancer]),
            }
            for cancer, values in reference_groups.items()
        }
        cancer = fractions["Cancer Cells"].to_numpy(dtype=np.float64)
        cell_type_summaries = {}
        for column in fractions.columns:
            values = fractions[column].to_numpy(dtype=np.float64)
            cell_type_summaries[str(column)] = {
                "sample_count": int(len(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "quantiles": {
                    str(q): float(np.quantile(values, q))
                    for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
                },
            }
        cell_fraction_metrics = {
            "cancer_cells_mean": float(np.mean(cancer)),
            "cancer_cells_median": float(np.median(cancer)),
            "cancer_cells_quantiles": {
                str(q): float(np.quantile(cancer, q))
                for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
            },
            "cancer_cells_below_0p01": float(np.mean(cancer < 0.01)),
            "cancer_cells_below_0p05": float(np.mean(cancer < 0.05)),
            "cancer_cells_below_0p10": float(np.mean(cancer < 0.10)),
            "cell_type_mean": {
                cell_type: summary["mean"]
                for cell_type, summary in cell_type_summaries.items()
            },
            "cell_type_summaries": cell_type_summaries,
        }
        balanced_auc, auc_metadata = _balanced_pca_auc(
            bulk,
            alignment_genes,
            reference_groups,
            seed=int(random_seed),
            max_samples_per_class=int(max_samples_per_class),
        )
    finally:
        bulk.file.close()

    input_count = candidate_input_count
    accepted_count = candidate_accepted_count
    exported_count = int(len(sample_ids)) if candidate_exported_count is None else int(candidate_exported_count)
    acceptance_rate = (
        float(accepted_count) / float(input_count)
        if input_count not in (None, 0) and accepted_count is not None
        else None
    )
    metrics = {
        **aggregate_alignment,
        "balanced_pca_auc": _json_number(balanced_auc),
        **cell_fraction_metrics,
    }
    warnings = _warn_on_thresholds(metrics, warning_thresholds)
    if missing_reference_genes:
        warnings.append({
            "metric": "reference_gene_coverage",
            "status": "warn",
            "missing_gene_count": int(len(missing_reference_genes)),
            "missing_genes": missing_reference_genes,
            "used_gene_count": int(len(alignment_genes)),
            "description": (
                "Gene alignment metrics and PCA use genes shared by the Mixed "
                "dataset and reference."
            ),
        })
    report = {
        "schema_version": QC_REPORT_VERSION,
        "dataset_name": dataset_name,
        "status": "review_required",
        "bulk_h5ad_path": str(bulk_h5ad_path),
        "cell_fraction_path": str(cell_fraction_path),
        "input_identity": {
            "bulk_h5ad": _file_identity(bulk_h5ad_path),
            "cell_fractions": _file_identity(cell_fraction_path),
            "reference": dict(reference_identity or {}),
            "cancer_type_map": dict(cancer_type_map_identity or {}),
        },
        "sample_count": int(len(sample_ids)),
        "gene_count": int(len(genes)),
        "gene_mean_alignment_gene_count": int(len(alignment_genes)),
        "reference_gene_alignment": {
            "status": "warn" if missing_reference_genes else "complete",
            "mixed_gene_count": int(len(genes)),
            "shared_gene_count": int(len(alignment_genes)),
            "missing_reference_gene_count": int(len(missing_reference_genes)),
            "missing_reference_genes": missing_reference_genes,
        },
        "ordered_gene_hash": ordered_gene_hash(genes),
        "reference_cancer_types": list(reference_groups),
        "reference_sample_counts_by_cancer_type": reference_counts,
        "gene_mean_alignment_selected_reference_aggregate": {
            **aggregate_alignment,
            "cancer_type_count": int(len(reference_groups)),
            "reference_sample_counts_by_cancer_type": reference_counts,
        },
        "gene_mean_alignment_by_cancer_type": per_cancer_alignment,
        "normalization": "linear subset CPM 1e6 then log2(CPM+1)",
        "random_seed": int(random_seed),
        "metrics": metrics,
        "balanced_pca": auc_metadata,
        "candidate_filtering": {
            "input_count": None if input_count is None else int(input_count),
            "accepted_count": None if accepted_count is None else int(accepted_count),
            "acceptance_rate": acceptance_rate,
            "acceptance_denominator": "input_count",
            "denominator_description": "candidate profiles entering GEP filtering",
            "exported_count": exported_count,
            "stages": {
                str(name): {
                    "input_count": values.get("input_count"),
                    "kept_count": values.get("kept_count"),
                    "acceptance_denominator": "input_count",
                    "denominator_description": "profiles entering this filtering stage",
                    "acceptance_rate": (
                        float(values["kept_count"]) / float(values["input_count"])
                        if values.get("input_count") not in (None, 0)
                        and values.get("kept_count") is not None
                        else None
                    ),
                    **(
                        {
                            "by_cancer_type": {
                                str(cancer): {
                                    "input_count": counts.get("input_count"),
                                    "kept_count": counts.get("kept_count"),
                                    "acceptance_denominator": "input_count",
                                    "acceptance_rate": (
                                        float(counts["kept_count"])
                                        / float(counts["input_count"])
                                        if counts.get("input_count") not in (None, 0)
                                        and counts.get("kept_count") is not None
                                        else None
                                    ),
                                }
                                for cancer, counts in values["by_cancer_type"].items()
                            }
                        }
                        if isinstance(values.get("by_cancer_type"), Mapping)
                        else {}
                    ),
                }
                for name, values in (candidate_filtering_stages or {}).items()
            },
        },
        "integrity": {
            "status": "passed",
            "sample_ids_aligned": True,
            "fractions_sum_to_one": True,
            "expression_and_fractions_finite": True,
        },
        "warnings": warnings,
        "warning_thresholds": dict(warning_thresholds or {}),
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    report_path = result_dir / "mixed_qc_report.json"
    gene_metrics_path = result_dir / "mixed_qc_gene_metrics.csv"
    _write_json(report_path, report)
    gene_metrics = pd.DataFrame({
        "gene_name": alignment_genes,
        "simulated_mean_log2_cpm": simulated_mean,
        "reference_mean_log2_cpm": reference_mean,
        "delta_mean_log2_cpm": delta,
        "abs_delta_gt_1": np.abs(delta) > 1.0,
    })
    for cancer, values in reference_groups.items():
        cancer_mean = values.mean(axis=0, dtype=np.float64)
        cancer_delta = simulated_mean - cancer_mean
        gene_metrics[f"reference_mean_log2_cpm__{cancer}"] = cancer_mean
        gene_metrics[f"delta_mean_log2_cpm__{cancer}"] = cancer_delta
        gene_metrics[f"abs_delta_gt_1__{cancer}"] = np.abs(cancer_delta) > 1.0
    temporary_csv = gene_metrics_path.with_name(gene_metrics_path.name + ".tmp")
    gene_metrics.to_csv(temporary_csv, index=False, float_format="%.8g")
    temporary_csv.replace(gene_metrics_path)
    report["report_path"] = str(report_path)
    report["gene_metrics_path"] = str(gene_metrics_path)
    _write_json(report_path, report)
    logger.info("Mixed QC report saved under %s (status=%s).", report_path, report["status"])
    return report
