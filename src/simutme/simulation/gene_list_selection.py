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

from .gene_sets import load_named_gmt_files, ordered_gene_hash

logger = logging.getLogger(__name__)

GENE_LIST_SELECTION_VERSION = "tcga-sct-convex-envelope-v3"
GENE_LIST_AUDIT_SCHEMA_VERSION = 2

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


def _safe_report_stem(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    return sanitized or "gene_set"


def _write_csv_atomically(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_gene_audit_reports(
    *,
    audit: pd.DataFrame,
    output_path: Path,
    public_gene_set_files: dict[str, Path],
    audit_top_n: int,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Add pathway evidence and write ranked reports for removed genes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gene_sets_by_catalog = load_named_gmt_files(public_gene_set_files)
    for catalog_name, pathways in gene_sets_by_catalog.items():
        gene_to_pathways: dict[str, list[str]] = {}
        for pathway_name, pathway_genes in pathways.items():
            for gene in pathway_genes:
                gene_to_pathways.setdefault(gene, []).append(pathway_name)
        count_column = f"pathway_membership_count_{_safe_report_stem(catalog_name)}"
        names_column = f"pathway_names_{_safe_report_stem(catalog_name)}"
        memberships = audit["gene_name"].astype(str).map(
            lambda gene: gene_to_pathways.get(gene, [])
        )
        audit[count_column] = memberships.map(len).astype(int)
        audit[names_column] = memberships.map(lambda names: ";".join(names))

    removed = audit.loc[~audit["selected"].astype(bool)].copy()
    report_paths: dict[str, str] = {}
    expression_path = output_path.with_name(
        f"{output_path.stem}.removed_top_tcga_expression.csv"
    )
    expression_top = removed.sort_values(
        ["max_tcga_mean_tpm", "gene_name"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort",
    ).head(audit_top_n)
    _write_csv_atomically(expression_top, expression_path)
    report_paths["top_tcga_expression"] = str(expression_path.resolve())

    for catalog_name in gene_sets_by_catalog:
        count_column = f"pathway_membership_count_{_safe_report_stem(catalog_name)}"
        ranked = audit.loc[~audit["selected"].astype(bool) & (audit[count_column] > 0)].copy()
        ranked = ranked.sort_values(
            [count_column, "gene_name"],
            ascending=[False, True],
            kind="mergesort",
        ).head(audit_top_n)
        report_path = output_path.with_name(
            f"{output_path.stem}.removed_top_pathway_{_safe_report_stem(catalog_name)}.csv"
        )
        _write_csv_atomically(ranked, report_path)
        report_paths[f"top_pathway_{catalog_name}"] = str(report_path.resolve())
    return audit, report_paths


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
    additional_protected_genes: list[str] | None = None,
) -> tuple[list[str], pd.DataFrame, list[int], list[str], list[str]]:
    thresholds = PRESETS[preset]
    default_protected = _read_protected_markers()
    custom_protected = set(additional_protected_genes or ())
    protected = default_protected.union(custom_protected)
    sct_positions = {str(gene): i for i, gene in enumerate(sct.var_names)}
    common_genes = [gene for gene in gene_names if gene in tcga.columns]
    if not common_genes:
        raise ValueError("TCGA TPM and SCT contain no shared gene symbols.")
    unavailable_protected = sorted(protected.difference(common_genes))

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
    blacklisted = np.asarray(
        [bool(PLATFORM_BLACKLIST_PATTERN.match(gene)) for gene in common_genes],
        dtype=bool,
    )
    protected_mask = np.asarray([gene in protected for gene in common_genes], dtype=bool)
    keep = ~blacklisted | protected_mask
    reasons = np.full(len(common_genes), "keep", dtype=object)
    reasons[blacklisted & ~protected_mask] = "T1_platform_blacklist"
    history = [int(keep.sum())]
    rescued: set[str] = {
        gene for gene, is_blacklisted, is_protected in zip(
            common_genes, blacklisted, protected_mask
        )
        if is_blacklisted and is_protected
    }
    decision_iteration = np.full(len(common_genes), -1, dtype=np.int32)
    criterion_names = (
        "platform_blacklist",
        "dead",
        "absent_from_sct",
        "absent_from_tcga",
        "pan_above_sct_envelope",
        "pan_below_sct_envelope",
        "cancer_specific_ood",
        "hyper_abundant_tpm",
    )
    triggered = {
        name: np.zeros(len(common_genes), dtype=bool)
        for name in criterion_names
    }
    decision_criteria: list[str] = [""] * len(common_genes)
    audit_evidence: dict[str, list[Any]] = {}
    for gene_index in np.flatnonzero(blacklisted):
        decision_iteration[gene_index] = 0
        triggered["platform_blacklist"][gene_index] = True
        decision_criteria[gene_index] = "platform_blacklist"
    cancer_names = list(tcga_groups)

    for iteration in range(1, thresholds["max_iters"] + 1):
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
        tcga_high_count = (
            tcga_median >= thresholds["sct_absent_tcga_med"]
        ).sum(axis=0)
        tcga_low_count = (tcga_median < 0.5).sum(axis=0)
        criterion_masks = {
            "dead": dead,
            "absent_from_sct": absent_from_sct,
            "absent_from_tcga": absent_from_tcga,
            "pan_above_sct_envelope": pan_above,
            "pan_below_sct_envelope": pan_below,
            "cancer_specific_ood": cancer_specific_ood,
            "hyper_abundant_tpm": hyper_abundant,
        }
        drop = (
            dead | absent_from_sct | absent_from_tcga | pan_above | pan_below
            | cancer_specific_ood | hyper_abundant
        )
        evidence = {
            "sct_envelope_low_median": envelope_low_median,
            "sct_envelope_high_median": envelope_high_median,
            "sct_envelope_high_q95": envelope_high_q95,
            "max_excess_above_sct_q95": excess_above_q95.max(axis=0),
            "n_cancers_above_sct_envelope": (
                excess_above_median > thresholds["pan_above_med_excess"]
            ).sum(axis=0),
            "max_tcga_mean_tpm": max_tcga_tpm,
            "n_cancers_tcga_median_above_sct_absent_threshold": tcga_high_count,
            "n_cancers_tcga_median_below_0p5": tcga_low_count,
            "sct_median_across_types": sct_median_across_types,
            "worst_cancer_above_sct_q95": [
                cancer_names[i] for i in excess_above_q95.argmax(axis=0)
            ],
        }
        for name, values in evidence.items():
            if name not in audit_evidence:
                if name == "worst_cancer_above_sct_q95":
                    audit_evidence[name] = [""] * len(common_genes)
                else:
                    audit_evidence[name] = [np.nan] * len(common_genes)
            for local_idx, global_idx in enumerate(gene_indices):
                if decision_iteration[global_idx] >= 0:
                    continue
                audit_evidence[name][global_idx] = values[local_idx]

        next_keep = keep.copy()
        for local_idx in np.flatnonzero(drop):
            global_idx = gene_indices[local_idx]
            gene = common_genes[global_idx]
            matched_criteria = [
                criterion
                for criterion in criterion_names[1:]
                if criterion_masks[criterion][local_idx]
            ]
            if decision_iteration[global_idx] < 0:
                decision_iteration[global_idx] = iteration
                decision_criteria[global_idx] = "|".join(matched_criteria)
                for criterion in matched_criteria:
                    triggered[criterion][global_idx] = True
                if dead[local_idx]:
                    primary_reason = "T2a_unexpressed_both"
                elif absent_from_sct[local_idx]:
                    primary_reason = "T2b_absent_in_SCT"
                elif absent_from_tcga[local_idx]:
                    primary_reason = "T2c_absent_in_TCGA"
                elif pan_above[local_idx]:
                    primary_reason = "T3a_pan_above_SCT_env"
                elif pan_below[local_idx]:
                    primary_reason = "T3b_pan_below_SCT_env"
                elif cancer_specific_ood[local_idx]:
                    primary_reason = "T4a_cancer_specific_OOD"
                else:
                    primary_reason = "T4b_hyper_abundant_TPM_cap"
                if gene in protected:
                    rescued.add(gene)
                else:
                    reasons[global_idx] = primary_reason
            if gene in protected:
                continue
            next_keep[global_idx] = False

        history.append(int(next_keep.sum()))
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    else:
        raise RuntimeError(
            f'Gene-list selection preset "{preset}" did not converge within '
            f'{thresholds["max_iters"]} iterations.'
        )

    convergence_iteration = len(history) - 1
    for gene_index in np.flatnonzero(decision_iteration < 0):
        decision_iteration[gene_index] = convergence_iteration
        decision_criteria[gene_index] = "keep"

    selected_genes = [gene for gene, selected in zip(common_genes, keep) if selected]
    audit_rows = []
    for i, gene in enumerate(common_genes):
        row = {
            "gene_name": gene,
            "selected": bool(keep[i]),
            "reason": reasons[i],
            "protected_marker": gene in protected,
            "protected_rescued": gene in rescued,
            "decision_iteration": int(decision_iteration[i]),
            "triggered_criteria": decision_criteria[i],
        }
        row.update({
            f"criterion_{name}": (
                value[i].item() if isinstance(value[i], np.generic) else value[i]
            )
            for name, value in triggered.items()
        })
        for name, values in audit_evidence.items():
            value = values[i]
            row[name] = value.item() if isinstance(value, np.generic) else value
        audit_rows.append(row)
    return (
        selected_genes,
        pd.DataFrame(audit_rows),
        history,
        sorted(rescued),
        unavailable_protected,
    )


def _selection_identity(
    source_sct_path: Path,
    tcga_reference_path: Path,
    cancer_type_path: Path,
    preset: str,
    protected_genes: list[str],
    public_gene_set_files: dict[str, Path],
    audit_top_n: int,
) -> dict[str, Any]:
    return {
        "algorithm_version": GENE_LIST_SELECTION_VERSION,
        "audit_schema_version": GENE_LIST_AUDIT_SCHEMA_VERSION,
        "preset": preset,
        "preset_thresholds": PRESETS[preset],
        "source_sct": _file_identity(source_sct_path),
        "tcga_reference": _file_identity(tcga_reference_path),
        "cancer_type_map": _file_identity(cancer_type_path),
        "additional_protected_genes_hash": ordered_gene_hash(sorted(protected_genes)),
        "public_gene_set_files": {
            name: _file_identity(path)
            for name, path in sorted(public_gene_set_files.items())
        },
        "audit_top_n": int(audit_top_n),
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
    report_paths = metadata.get("gene_audit_report_paths", {})
    if not isinstance(report_paths, dict) or any(
        not Path(report_path).is_file()
        for report_path in report_paths.values()
        if isinstance(report_path, str)
    ):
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
    additional_protected_genes: list[str] | None = None,
    public_gene_set_files: dict[str, str | Path] | None = None,
    audit_top_n: int = 50,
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
    additional_protected_genes = list(
        dict.fromkeys(str(gene).strip() for gene in (additional_protected_genes or []) if str(gene).strip())
    )
    public_gene_set_files = {
        str(name): Path(path)
        for name, path in (public_gene_set_files or {}).items()
    }
    if isinstance(audit_top_n, bool) or not isinstance(audit_top_n, int) or audit_top_n < 1:
        raise ValueError("audit_top_n must be a positive integer.")
    metadata_path = _metadata_path(output_path)
    gene_list_path = _gene_list_path(output_path)
    audit_path = _audit_path(output_path)
    identity = _selection_identity(
        source_sct_path,
        tcga_reference_path,
        cancer_type_path,
        preset,
        additional_protected_genes,
        public_gene_set_files,
        audit_top_n,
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
        (
            selected_genes,
            audit,
            history,
            rescued_markers,
            unavailable_protected,
        ) = _preset_selection(
            preset=preset,
            gene_names=source_genes,
            sct=source,
            tcga=tcga,
            cancer_types=cancer_labels,
            additional_protected_genes=additional_protected_genes,
        )
        if not selected_genes:
            raise ValueError(
                f'Gene-list selection preset "{preset}" selected no genes for {dataset_name}.'
            )
        selected_positions = [source.var_names.get_loc(gene) for gene in selected_genes]
        selected = source[:, selected_positions].to_memory()
    finally:
        source.file.close()
    audit, audit_report_paths = _write_gene_audit_reports(
        audit=audit,
        output_path=output_path,
        public_gene_set_files=public_gene_set_files,
        audit_top_n=audit_top_n,
    )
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
        "unavailable_protected_genes": unavailable_protected,
        "additional_protected_genes": additional_protected_genes,
        "audit_schema_version": GENE_LIST_AUDIT_SCHEMA_VERSION,
        "gene_audit_report_paths": audit_report_paths,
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
