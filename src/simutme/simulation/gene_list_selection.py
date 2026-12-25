"""TCGA-versus-sctGEP convex-envelope gene-list selection."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)

GENE_LIST_SELECTION_VERSION = "tcga-sct-convex-envelope-v2"

PLATFORM_BLACKLIST_PATTERN = re.compile(
    r"^(?:MT-|RPS|RPL|MRPS|MRPL|HB[ABDGQZM]|MTRNR)|"
    r"^(?:MALAT1|EEF1A1|EEF2|ACTB|ACTG1)$"
)

PRESETS: dict[str, dict[str, Any]] = {
    "conservative": {
        "dead_q95_max": 0.5,
        "sct_absent_tcga_med": 1.5,
        "sct_absent_min_cancers": 5,
        "tcga_absent_sct_med16": 2.0,
        "tcga_absent_min_cancers": 15,
        "pan_above_med_excess": 2.0,
        "pan_below_med_excess": 2.0,
        "pan_min_cancers": 10,
        "cs_above_q95_excess": 3.0,
        "cs_high_tpm_threshold": 2000.0,
        "cs_high_tpm_med_excess": 2.0,
        "hyper_abundant_tpm_cap": 10000.0,
        "max_iters": 12,
    },
    "balanced": {
        "dead_q95_max": 0.5,
        "sct_absent_tcga_med": 1.5,
        "sct_absent_min_cancers": 5,
        "tcga_absent_sct_med16": 2.0,
        "tcga_absent_min_cancers": 15,
        "pan_above_med_excess": 1.5,
        "pan_below_med_excess": 1.5,
        "pan_min_cancers": 10,
        "cs_above_q95_excess": 2.0,
        "cs_high_tpm_threshold": 1000.0,
        "cs_high_tpm_med_excess": 1.5,
        "hyper_abundant_tpm_cap": 5000.0,
        "max_iters": 12,
    },
    "strict": {
        "dead_q95_max": 0.5,
        "sct_absent_tcga_med": 1.0,
        "sct_absent_min_cancers": 5,
        "tcga_absent_sct_med16": 1.5,
        "tcga_absent_min_cancers": 15,
        "pan_above_med_excess": 1.2,
        "pan_below_med_excess": 1.2,
        "pan_min_cancers": 8,
        "cs_above_q95_excess": 1.25,
        "cs_high_tpm_threshold": 1000.0,
        "cs_high_tpm_med_excess": 1.0,
        "hyper_abundant_tpm_cap": 5000.0,
        "max_iters": 12,
    },
}

def resolve_gene_list_selection(value: Any, context: str) -> str | None:
    """Validate the optional preset selected for one SCT dataset."""
    if value in (None, ""):
        return None
    if not isinstance(value, str) or value not in PRESETS:
        raise ValueError(
            f'Invalid "gene_list_selection" for {context}: {value!r}. '
            f"Expected null or one of {sorted(PRESETS)}."
        )
    return value


def gene_list_selection_version(preset: str) -> str:
    """Return the explicit Mixed-reference version name for a preset."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown gene-list-selection preset: {preset!r}.")
    return f"gene_list_{preset}"


def selected_sct_imputed_version(preset: str) -> str:
    """Return the Mixed-reference version for a selected and imputed SCT."""
    return f"{gene_list_selection_version(preset)}_sorted_bulk_imputed"


def selected_sct_path(source_path: str | Path, preset: str) -> Path:
    """Build a deterministic derived SCT path without changing the source."""
    source_path = Path(source_path)
    gene_version = gene_list_selection_version(preset)
    return source_path.with_name(f"{source_path.stem}_{gene_version}{source_path.suffix}")


def _metadata_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.metadata.json")


def _gene_list_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.genes.txt")


def _audit_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.audit.csv")


def _file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _read_protected_markers() -> set[str]:
    from ..config import DEFAULT_OUTPUT_MARKER_GENE_LIST

    return set(DEFAULT_OUTPUT_MARKER_GENE_LIST)


def _linear_from_log2_cpm(values: np.ndarray) -> np.ndarray:
    return np.maximum(np.exp2(values.astype(np.float32)) - 1.0, 0.0)


def _as_dense_float32(values: Any) -> np.ndarray:
    if sparse.issparse(values):
        return values.toarray().astype(np.float32, copy=False)
    return np.asarray(values, dtype=np.float32)


def _iter_normalized_log_blocks(
    matrix: Any,
    row_indices: np.ndarray,
    gene_indices: np.ndarray,
    *,
    is_log2_cpm: bool,
    block_size: int = 512,
):
    """Yield normalized log2(CPM+1) blocks for one sample group."""
    for start in range(0, len(row_indices), block_size):
        rows = row_indices[start : start + block_size]
        block = _as_dense_float32(matrix[rows, :][:, gene_indices])
        if not np.isfinite(block).all():
            raise ValueError(
                "Gene-list screening found non-finite expression values in an input dataset."
            )
        if not is_log2_cpm and np.any(block < 0.0):
            raise ValueError("TCGA TPM expression values must be non-negative.")
        if is_log2_cpm and np.any(block < 0.0):
            raise ValueError("SCT log2(CPM+1) expression values must be non-negative.")
        linear = _linear_from_log2_cpm(block) if is_log2_cpm else np.maximum(block, 0.0)
        totals = linear.sum(axis=1, keepdims=True, dtype=np.float64)
        if np.any(totals <= 0.0):
            raise ValueError(
                "Gene-list screening found a sample with zero expression in the "
                "shared candidate genes."
            )
        normalized = (
            linear / totals.astype(np.float32) * np.float32(1e6)
        )
        yield np.log2(normalized + np.float32(1.0)).astype(np.float32, copy=False), normalized


def _group_statistics(
    matrix: Any,
    groups: dict[str, np.ndarray],
    group_names: list[str],
    gene_indices: np.ndarray,
    *,
    is_log2_cpm: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    medians, q05s, q95s, mean_linear = [], [], [], []
    for group_name in group_names:
        log_blocks, normalized_blocks = [], []
        for log_block, normalized_block in _iter_normalized_log_blocks(
            matrix,
            groups[group_name],
            gene_indices,
            is_log2_cpm=is_log2_cpm,
        ):
            log_blocks.append(log_block)
            normalized_blocks.append(normalized_block)
        values = np.concatenate(log_blocks, axis=0)
        linear_values = np.concatenate(normalized_blocks, axis=0)
        q05, median, q95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
        q05s.append(q05)
        medians.append(median)
        q95s.append(q95)
        mean_linear.append(linear_values.mean(axis=0, dtype=np.float64))
    return (
        np.vstack(q05s),
        np.vstack(medians),
        np.vstack(q95s),
        np.vstack(mean_linear),
    )


def _preset_selection(
    *,
    preset: str,
    gene_names: list[str],
    sct: ad.AnnData,
    tcga: pd.DataFrame,
    cancer_types: pd.Series,
) -> tuple[list[str], pd.DataFrame, list[int], list[str]]:
    thresholds = PRESETS[preset]
    protected = _read_protected_markers()
    sct_positions = {str(gene): i for i, gene in enumerate(sct.var_names)}
    common_genes = [gene for gene in gene_names if gene in tcga.columns]
    if not common_genes:
        raise ValueError("TCGA TPM and SCT contain no shared gene symbols.")

    tcga = tcga.loc[cancer_types.index, common_genes]
    tcga_groups = {
        cancer: np.flatnonzero(cancer_types.to_numpy() == cancer)
        for cancer in sorted(cancer_types.unique())
    }
    tcga_groups = {
        cancer: rows for cancer, rows in tcga_groups.items() if len(rows) > 0
    }
    if len(tcga_groups) < PRESETS[preset]["pan_min_cancers"]:
        raise ValueError(
            f'Gene-list selection preset "{preset}" requires at least '
            f'{PRESETS[preset]["pan_min_cancers"]} TCGA cancer types, but the '
            f'expression reference and cancer-type map provide {len(tcga_groups)}.'
        )
    sct_cell_types = list(sct.obs.columns)
    if not sct_cell_types:
        raise ValueError("SCT file has no one-hot cell-type columns in obs.")
    for name in sct_cell_types:
        values = pd.to_numeric(sct.obs[name], errors="coerce")
        if values.isna().any() or not values.isin((0, 1)).all():
            raise ValueError(
                f'SCT obs column "{name}" is not a binary cell-type indicator.'
            )
    sct_groups = {
        name: np.flatnonzero(sct.obs[name].to_numpy() == 1)
        for name in sct_cell_types
    }
    empty_types = [name for name, rows in sct_groups.items() if len(rows) == 0]
    if empty_types:
        raise ValueError(f"SCT file has empty cell-type groups: {empty_types}.")

    tcga_values = tcga.to_numpy(dtype=np.float32, copy=True)
    sct_matrix = sct.X
    keep = np.asarray(
        [not bool(PLATFORM_BLACKLIST_PATTERN.match(gene)) for gene in common_genes],
        dtype=bool,
    )
    reasons = np.full(len(common_genes), "keep", dtype=object)
    reasons[~keep] = "T1_platform_blacklist"
    history = [int(keep.sum())]
    rescued: set[str] = set()
    metric_store: dict[str, np.ndarray] = {}
    cancer_names = list(tcga_groups)

    for _ in range(thresholds["max_iters"]):
        gene_indices = np.flatnonzero(keep)
        _, sct_median, sct_q95, _ = _group_statistics(
            sct_matrix, sct_groups, sct_cell_types, gene_indices, is_log2_cpm=True
        )
        _, tcga_median, tcga_q95, tcga_mean = _group_statistics(
            tcga_values, tcga_groups, cancer_names, gene_indices, is_log2_cpm=False
        )

        envelope_high_median = sct_median.max(axis=0)
        envelope_high_q95 = sct_q95.max(axis=0)
        # One unusual cell type must not conceal a cross-lineage low-expression shift.
        envelope_low_median = np.partition(sct_median, 1, axis=0)[1]
        sct_median_across_types = np.median(sct_median, axis=0)

        excess_above_median = np.maximum(
            tcga_median - envelope_high_median[None, :], 0.0
        )
        excess_below_median = np.maximum(
            envelope_low_median[None, :] - tcga_median, 0.0
        )
        excess_above_q95 = np.maximum(
            tcga_median - envelope_high_q95[None, :], 0.0
        )

        dead = (
            (tcga_q95.max(axis=0) < thresholds["dead_q95_max"])
            & (sct_q95.max(axis=0) < thresholds["dead_q95_max"])
        )
        absent_from_sct = (
            ((tcga_median >= thresholds["sct_absent_tcga_med"]).sum(axis=0)
             >= thresholds["sct_absent_min_cancers"])
            & (envelope_high_median < 0.1)
            & (envelope_high_q95 < 0.5)
        )
        absent_from_tcga = (
            (sct_median_across_types >= thresholds["tcga_absent_sct_med16"])
            & ((tcga_median < 0.5).sum(axis=0)
               >= thresholds["tcga_absent_min_cancers"])
        )
        pan_above = (
            (excess_above_median > thresholds["pan_above_med_excess"]).sum(axis=0)
            >= thresholds["pan_min_cancers"]
        )
        pan_below = (
            (excess_below_median > thresholds["pan_below_med_excess"]).sum(axis=0)
            >= thresholds["pan_min_cancers"]
        )
        max_tcga_tpm = tcga_mean.max(axis=0)
        cancer_specific_ood = (
            (excess_above_q95.max(axis=0) > thresholds["cs_above_q95_excess"])
            | (
                (max_tcga_tpm > thresholds["cs_high_tpm_threshold"])
                & (
                    excess_above_median.max(axis=0)
                    > thresholds["cs_high_tpm_med_excess"]
                )
            )
        )
        hyper_abundant = max_tcga_tpm > thresholds["hyper_abundant_tpm_cap"]
        drop = (
            dead | absent_from_sct | absent_from_tcga | pan_above | pan_below
            | cancer_specific_ood | hyper_abundant
        )
        next_keep = keep.copy()
        for local_idx in np.flatnonzero(drop):
            global_idx = gene_indices[local_idx]
            gene = common_genes[global_idx]
            if gene in protected and not dead[local_idx]:
                rescued.add(gene)
                continue
            next_keep[global_idx] = False
            if dead[local_idx]:
                reasons[global_idx] = "T2a_unexpressed_both"
            elif absent_from_sct[local_idx]:
                reasons[global_idx] = "T2b_absent_in_SCT"
            elif absent_from_tcga[local_idx]:
                reasons[global_idx] = "T2c_absent_in_TCGA"
            elif pan_above[local_idx]:
                reasons[global_idx] = "T3a_pan_above_SCT_env"
            elif pan_below[local_idx]:
                reasons[global_idx] = "T3b_pan_below_SCT_env"
            elif cancer_specific_ood[local_idx]:
                reasons[global_idx] = "T4a_cancer_specific_OOD"
            else:
                reasons[global_idx] = "T4b_hyper_abundant_TPM_cap"

        history.append(int(next_keep.sum()))
        metric_store = {
            "gene_indices": gene_indices,
            "sct_envelope_high_median": envelope_high_median,
            "sct_envelope_low_median": envelope_low_median,
            "sct_envelope_high_q95": envelope_high_q95,
            "max_excess_above_q95": excess_above_q95.max(axis=0),
            "max_tcga_mean_tpm": max_tcga_tpm,
            "n_cancers_above_envelope": (
                excess_above_median > thresholds["pan_above_med_excess"]
            ).sum(axis=0),
            "worst_cancer": [
                cancer_names[i] for i in excess_above_q95.argmax(axis=0)
            ],
        }
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    else:
        raise RuntimeError(
            f'Gene-list selection preset "{preset}" did not converge within '
            f'{thresholds["max_iters"]} iterations.'
        )

    selected_genes = [gene for gene, selected in zip(common_genes, keep) if selected]
    audit_rows = []
    final_gene_positions = {
        int(global_i): local_i
        for local_i, global_i in enumerate(metric_store["gene_indices"])
    }
    for i, gene in enumerate(common_genes):
        local_i = final_gene_positions.get(i)
        audit_rows.append({
            "gene_name": gene,
            "selected": bool(keep[i]),
            "reason": reasons[i],
            "protected_marker": gene in protected,
            "sct_envelope_low_median": (
                float(metric_store["sct_envelope_low_median"][local_i])
                if local_i is not None else np.nan
            ),
            "sct_envelope_high_median": (
                float(metric_store["sct_envelope_high_median"][local_i])
                if local_i is not None else np.nan
            ),
            "sct_envelope_high_q95": (
                float(metric_store["sct_envelope_high_q95"][local_i])
                if local_i is not None else np.nan
            ),
            "max_excess_above_sct_q95": (
                float(metric_store["max_excess_above_q95"][local_i])
                if local_i is not None else np.nan
            ),
            "n_cancers_above_sct_envelope": (
                int(metric_store["n_cancers_above_envelope"][local_i])
                if local_i is not None else 0
            ),
            "worst_cancer_above_sct_q95": (
                metric_store["worst_cancer"][local_i]
                if local_i is not None else ""
            ),
            "max_tcga_mean_tpm": (
                float(metric_store["max_tcga_mean_tpm"][local_i])
                if local_i is not None else np.nan
            ),
        })
    return selected_genes, pd.DataFrame(audit_rows), history, sorted(rescued)


def _selection_identity(
    source_sct_path: Path,
    tcga_reference_path: Path,
    cancer_type_path: Path,
    preset: str,
) -> dict[str, Any]:
    return {
        "algorithm_version": GENE_LIST_SELECTION_VERSION,
        "preset": preset,
        "preset_thresholds": PRESETS[preset],
        "source_sct": _file_identity(source_sct_path),
        "tcga_reference": _file_identity(tcga_reference_path),
        "cancer_type_map": _file_identity(cancer_type_path),
        "normalization": "linear subset CPM 1e6 then log2(CPM+1), float32",
    }


def _read_matching_cache(metadata_path: Path, output_path: Path, expected: dict[str, Any]):
    gene_list_path = _gene_list_path(output_path)
    audit_path = _audit_path(output_path)
    if not metadata_path.is_file() or not output_path.is_file():
        return None
    if not gene_list_path.is_file() or not audit_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if metadata.get("identity") != expected:
        return None
    genes = [
        gene.strip()
        for gene in gene_list_path.read_text(encoding="utf-8").splitlines()
        if gene.strip()
    ]
    if len(genes) != metadata.get("selected_gene_count"):
        return None
    try:
        cached = ad.read_h5ad(output_path, backed="r")
        matches = (
            int(cached.n_obs) == metadata.get("source_profile_count")
            and cached.var_names.astype(str).tolist() == genes
        )
        cached.file.close()
    except (OSError, ValueError, KeyError):
        return None
    if not matches:
        return None
    return metadata


def _read_tcga_expression(path: Path) -> pd.DataFrame:
    """Read sample-indexed TPM while parsing only expression columns as float32."""
    header = pd.read_csv(path, nrows=0)
    if len(header.columns) < 2:
        raise ValueError(f"TCGA expression reference has no gene columns: {path}")
    expression_dtypes = {
        column: np.float32 for column in header.columns[1:]
    }
    try:
        return pd.read_csv(path, index_col=0, dtype=expression_dtypes)
    except (TypeError, ValueError, pd.errors.ParserError) as exc:
        raise ValueError(
            f"TCGA expression reference must contain numeric TPM values: {path}"
        ) from exc


def _write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_gene_selection_inputs(
    *,
    sct_path: str | Path,
    tcga_reference_path: str | Path,
    cancer_type_path: str | Path,
    context: str,
) -> tuple[Path, Path, Path]:
    """Check required files and reference columns before starting SCT post-processing."""
    sct_path = Path(sct_path)
    tcga_reference_path = Path(tcga_reference_path)
    cancer_type_path = Path(cancer_type_path)
    validate_gene_selection_references(
        tcga_reference_path=tcga_reference_path,
        cancer_type_path=cancer_type_path,
        context=context,
    )
    if not sct_path.is_file():
        raise FileNotFoundError(
            f'Gene-list selection for SCT dataset "{context}" requires SCT input: {sct_path}'
        )
    return sct_path, tcga_reference_path, cancer_type_path


def validate_gene_selection_references(
    *,
    tcga_reference_path: str | Path,
    cancer_type_path: str | Path,
    context: str,
) -> tuple[Path, Path]:
    """Validate the TCGA files before spending time generating SCT profiles."""
    tcga_reference_path = Path(tcga_reference_path)
    cancer_type_path = Path(cancer_type_path)
    for label, path in (
        ("TCGA expression reference", tcga_reference_path),
        ("TCGA cancer-type map", cancer_type_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f'Gene-list selection for SCT dataset "{context}" requires {label}: {path}'
            )
    try:
        tcga_header = pd.read_csv(tcga_reference_path, nrows=0, index_col=0)
        cancer_header = pd.read_csv(cancer_type_path, nrows=0, index_col=0)
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(
            f'Could not read gene-list selection references for SCT dataset '
            f'"{context}": {exc}'
        ) from exc
    if len(tcga_header.columns) == 0:
        raise ValueError(
            f'TCGA expression reference has no gene columns for SCT dataset "{context}": '
            f"{tcga_reference_path}"
        )
    if "cancer_type" not in cancer_header.columns:
        raise ValueError(
            f'TCGA cancer-type map must contain a "cancer_type" column for SCT '
            f'dataset "{context}": {cancer_type_path}'
        )
    return tcga_reference_path, cancer_type_path


def select_and_renormalize_sct(
    *,
    dataset_name: str,
    source_sct_path: str | Path,
    tcga_reference_path: str | Path,
    cancer_type_path: str | Path,
    output_path: str | Path,
    preset: str,
) -> tuple[Path, dict[str, Any], bool]:
    """Select genes against TCGA and save a renormalized SCT version.

    Returns `(output_path, metadata, reused_cache)`.
    """
    preset = resolve_gene_list_selection(preset, f'SCT dataset "{dataset_name}"')
    if preset is None:
        raise ValueError("A named preset is required to create a selected SCT version.")
    source_sct_path, tcga_reference_path, cancer_type_path = validate_gene_selection_inputs(
        sct_path=source_sct_path,
        tcga_reference_path=tcga_reference_path,
        cancer_type_path=cancer_type_path,
        context=dataset_name,
    )
    output_path = Path(output_path)
    metadata_path = _metadata_path(output_path)
    gene_list_path = _gene_list_path(output_path)
    audit_path = _audit_path(output_path)
    identity = _selection_identity(
        source_sct_path, tcga_reference_path, cancer_type_path, preset
    )
    cached = _read_matching_cache(metadata_path, output_path, identity)
    if cached is not None and gene_list_path.is_file() and audit_path.is_file():
        logger.info(
            'Reusing matching "%s" SCT gene-list output for %s: %s',
            preset,
            dataset_name,
            output_path,
        )
        return output_path, cached, True

    logger.info(
        'Selecting SCT genes for %s with preset "%s" using TCGA reference %s',
        dataset_name,
        preset,
        tcga_reference_path,
    )
    tcga = _read_tcga_expression(tcga_reference_path)
    tcga.index = tcga.index.astype(str).str.strip()
    cancer_df = pd.read_csv(cancer_type_path, index_col=0)
    cancer_df.index = cancer_df.index.astype(str).str.strip()
    if not tcga.index.is_unique:
        raise ValueError(f"TCGA expression reference has duplicate sample IDs: {tcga_reference_path}")
    if not tcga.columns.is_unique:
        raise ValueError(f"TCGA expression reference has duplicate gene symbols: {tcga_reference_path}")
    if not cancer_df.index.is_unique:
        raise ValueError(f"TCGA cancer-type map has duplicate sample IDs: {cancer_type_path}")
    if "cancer_type" not in cancer_df.columns:
        raise ValueError(f'TCGA cancer-type map has no "cancer_type" column: {cancer_type_path}')
    sample_ids = tcga.index.intersection(cancer_df.index, sort=False)
    if len(sample_ids) == 0:
        raise ValueError(
            f"TCGA TPM and cancer-type map have no matching sample IDs for {dataset_name}."
        )
    tcga = tcga.loc[sample_ids]
    cancer_labels = cancer_df.loc[sample_ids, "cancer_type"]
    valid = cancer_labels.notna() & cancer_labels.astype(str).str.strip().ne("")
    tcga = tcga.loc[valid]
    cancer_types = cancer_labels.loc[valid].astype(str).str.strip()
    if tcga.empty:
        raise ValueError(f"No TCGA samples have cancer-type labels for {dataset_name}.")
    if not np.isfinite(tcga.to_numpy()).all():
        raise ValueError(f"TCGA expression reference contains non-finite values: {tcga_reference_path}")
    if np.any(tcga.to_numpy() < 0.0):
        raise ValueError(f"TCGA TPM expression values must be non-negative: {tcga_reference_path}")

    source = ad.read_h5ad(source_sct_path, backed="r")
    source_genes = source.var_names.astype(str).tolist()
    tcga_genes = set(tcga.columns.astype(str))
    common_genes = [gene for gene in source_genes if gene in tcga_genes]
    if not common_genes:
        source.file.close()
        raise ValueError(
            f"TCGA reference and SCT dataset {dataset_name} have no shared gene symbols."
        )
    if len(set(source_genes)) != len(source_genes):
        source.file.close()
        raise ValueError(f"SCT dataset {dataset_name} contains duplicate gene symbols.")

    try:
        selected_genes, audit, history, rescued_markers = _preset_selection(
            preset=preset,
            gene_names=common_genes,
            sct=source,
            tcga=tcga,
            cancer_types=cancer_types,
        )
        if not selected_genes:
            raise ValueError(
                f'Gene-list selection preset "{preset}" selected no genes for {dataset_name}.'
            )
        selected_positions = [source.var_names.get_loc(gene) for gene in selected_genes]
        selected = source[:, selected_positions].to_memory()
    finally:
        source.file.close()
    matrix = selected.X.toarray() if sparse.issparse(selected.X) else np.asarray(selected.X)
    matrix = matrix.astype(np.float32, copy=False)
    for start in range(0, selected.n_obs, 512):
        stop = min(start + 512, selected.n_obs)
        block = np.maximum(np.exp2(matrix[start:stop]) - 1.0, 0.0)
        totals = block.sum(axis=1, keepdims=True, dtype=np.float64)
        zero_rows = np.flatnonzero(totals[:, 0] <= 0.0)
        if len(zero_rows):
            sample_names = selected.obs_names[start + zero_rows[:5]].astype(str).tolist()
            raise ValueError(
                f'Gene-list selection preset "{preset}" leaves zero expression for '
                f"SCT samples in {dataset_name}: {sample_names}"
            )
        block /= totals.astype(np.float32)
        block *= np.float32(1e6)
        np.log2(block + np.float32(1.0), out=matrix[start:stop])
    selected.X = matrix
    selection_metadata = {
        "identity": identity,
        "dataset_name": dataset_name,
        "output_path": str(output_path.resolve()),
        "source_profile_count": int(selected.n_obs),
        "selected_gene_count": len(selected_genes),
        "source_gene_count": len(source_genes),
        "shared_gene_count": len(common_genes),
        "convergence_history": history,
        "protected_markers_rescued": rescued_markers,
        "tcga_sample_count": int(len(tcga)),
        "tcga_cancer_types": sorted(cancer_types.unique().tolist()),
        "selected_gene_list_path": str(gene_list_path.resolve()),
        "audit_path": str(audit_path.resolve()),
    }
    selected.uns["gene_list_selection"] = selection_metadata

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.stem}.tmp.h5ad")
    try:
        if temporary_output.exists():
            temporary_output.unlink()
        selected.write_h5ad(temporary_output, compression="gzip")
        temporary_output.replace(output_path)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()
    gene_list_path.write_text("\n".join(selected_genes) + "\n", encoding="utf-8")
    audit.to_csv(audit_path, index=False)
    _write_json_atomically(metadata_path, selection_metadata)
    logger.info(
        'Selected and renormalized %d genes for %s (%s): %s',
        len(selected_genes),
        dataset_name,
        preset,
        output_path,
    )
    return output_path, selection_metadata, False
