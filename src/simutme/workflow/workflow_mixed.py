"""Mixed bulk simulation orchestration, fixed-gene filtering, and comparison PCA."""

import json
import os
import sys
import yaml
import logging
import numpy as np
import pandas as pd
from contextlib import nullcontext
from pathlib import Path
from joblib import dump, load
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Literal, Optional, Mapping
from threadpoolctl import threadpool_limits

from ..config import DEFAULT_OUTPUT_MARKER_GENE_LIST
from ..utility import (
    do_pca_analysis,
    plot_pca,
    safe_pca_transform,
    cal_corr_gene_exp_with_cell_frac,
    ReadH5AD,
    ReadExp,
    create_h5ad_dataset,
    check_dir,
    non_log2cpm,
    log2_transform,
    get_gene_list_filtered_by_quantile_range,
)
from ..simulation import BulkGEPGenerator, SingleCellTypeGEPGenerator, GEPGenerationConfig
from ..simulation.all_cell_neighbors import validate_cell_cap
from ..simulation.gene_list_selection import (
    PLATFORM_BLACKLIST_PATTERN,
    resolve_gene_list_selection,
)
from ..simulation.mixed_qc import build_mixed_qc_report
from ..simulation.comparison_pca import (
    RANDOMIZED_PCA_OVERSAMPLES,
    RANDOMIZED_PCA_POWER_ITERATIONS,
    RANDOMIZED_PCA_VERSION,
    fit_streaming_comparison_pca,
)
from ..simulation.sampling import (
    estimate_cell_prop_maxima_from_pred_cell_props,
    estimate_dirichlet_alpha_from_pred_cell_props,
    flatten_cell_type2subtype,
    format_segment_fraction_caps,
    get_default_dirichlet_alpha,
    merge_cell_prop_prior_with_maxima,
    normalize_dirichlet_alpha,
    resolve_segment_cell_prop_prior,
    restrict_cell_type2subtype_to_output_types,
)
from ..sct_imputation import run_sorted_bulk_guided_sct_imputation
from ..simulation.sample_diversity import run_sct_sample_diversity_analysis
from ..simulation.simu_helper import normalize_n_base_values
from ..simulation.sampling_seeds import validate_seed
from ..simulation.filtering import (
    FixedGeneFilter,
    NORMALIZATION_VERSION,
    identity_hash,
    identity_differs_only_in_cached_refilter_fields,
    normalize_selected,
    select_fixed_genes,
    reference_variance_mask,
    validate_metadata,
    normalize_cancer_type_overrides,
    validate_cancer_type_pca_target,
    validate_gep_filtering_method,
    write_metadata,
)
from .config_helpers import (
    _resolve_pca_sample_counts,
    _read_gene_list_file,
    _resolve_quantile_triplet,
    _format_quantile_label,
    _resolve_quantile_col_names,
    _parse_pca_component_value,
    _resolve_mixed_sct_loading_mode,
    _resolve_positive_float,
)
from .pca_helpers import (
    _nested_pca_sample_indices,
    _comparison_plot_inputs,
    _pca_batch_slices,
    _export_pca_gene_loadings,
)
from .reporting import (
    _build_mixed_dataset_summary as _build_mixed_summary_impl,
    _write_statistics_summary,
    _write_mixed_n_base_distribution,
)
from .artifacts import (
    _safe_filename,
    _build_filtered_h5ad_path,
    _post_gep_rebuild_marker_path,
    _write_json_atomically,
)
from .dataset_manifest import (
    cleanup_successful_staging,
    publish_dataset_manifest,
    validate_completed_manifest,
)
from .post_gep import (
    _post_gep_gene_quantile_filter as _filter_post_gep_quantiles,
    _post_gep_rebuild_artifacts as _collect_post_gep_rebuild_artifacts,
    _prepare_post_gep_quantile_rebuild as _prepare_post_gep_rebuild,
    _run_cached_post_gep_refilter as _cached_post_gep_refilter_impl,
)


def _wf():
    return sys.modules["simutme.workflow"]

from .workflow_config import (
    AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD,
    _build_sorted_bulk_imputed_sct_path,
    _build_sct_n_base_assignment_path,
    _resolve_sct_aux_output_dir,
    _resolve_mixed_sct_reference_version,
    _register_statistics_inputs,
    _resolve_mixed_sct_dataset_path,
    _resolve_effective_sct_dataset_ids_for_naming,
    ResolvedNBaseValues,
    _resolve_effective_sct_n_base,
    _n_base_output_tag,
    _resolve_output_dir_naming_metadata,
    _resolve_sorted_bulk_imputation_bulk_weight,
    _resolve_sample_diversity_gene_mode,
    _resolve_sample_diversity_distance_metric,
    SimuConfig,
    ResolvedGEPFilteringParams,
    ResolvedGeneFilteringParams,
    _resolve_optional_path_value,
    _resolve_dataset_override,
    _resolve_reusable_high_corr_gene_file,
    _resolve_filtering_ref_types,
    _resolve_gep_filtering_params,
    _resolve_gene_filtering_params,
    _resolve_stratify_by_dataset,
    _resolve_neighbor_sampling_scheme,
    _resolve_selected_subtypes_by_cell_type,
    _resolve_configured_segment_prior,
    preflight_segment_cell_prop_priors,
    _resolve_parallel_candidate_settings,
    _register_cached_mixed_outputs,
)


def _mixed_qc_reference_path(
    gep_params,
    gene_params,
    filtering_space=None,
) -> tuple[Path, str]:
    if filtering_space is not None:
        reference_type = (
            gep_params.ref_exp_type if gep_params.enabled else "TPM"
        ) or "TPM"
        return Path(filtering_space.reference_file), str(reference_type)
    if gep_params.enabled:
        return Path(gep_params.reference_file), str(gep_params.ref_exp_type or "TPM")
    return Path(gene_params.reference_file), "TPM"


def _mixed_qc_file_identity(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _load_mixed_qc_reference(
    *,
    filtering_space,
    gep_params,
    gene_params,
    config,
    final_genes: list[str],
) -> tuple[pd.DataFrame, pd.Series, list[str] | None]:
    if filtering_space is not None:
        reference_linear = filtering_space.output_reference_linear
        reference_index = reference_linear.index.astype(str).str.strip()
        reference_linear = reference_linear.copy()
        reference_linear.index = reference_index
    else:
        reference_file, reference_type = _mixed_qc_reference_path(
            gep_params,
            gene_params,
        )
        reference_file = Path(reference_file)
        if reference_file.suffix.lower() == ".csv":
            header = pd.read_csv(reference_file, nrows=0)
            if header.empty and len(header.columns) == 0:
                raise ValueError(f"Mixed QC reference has no columns: {reference_file}")
            index_column = header.columns[0]
            reference_columns = set(map(str, header.columns[1:]))
            present_genes = [gene for gene in final_genes if gene in reference_columns]
            use_columns = [index_column, *present_genes]
            reference_linear = pd.read_csv(
                reference_file,
                usecols=use_columns,
                index_col=0,
                dtype={gene: np.float32 for gene in present_genes},
            )
        else:
            reference_linear = _wf().ReadExp(
                str(reference_file),
                exp_type=reference_type or "TPM",
            ).exp
        if reference_type == "log_space":
            values = reference_linear.to_numpy(dtype=np.float64)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Mixed QC reference contains invalid log expression.")
            reference_linear = pd.DataFrame(
                np.expm1(values * np.log(2)),
                index=reference_linear.index,
                columns=reference_linear.columns,
            )
        reference_index = reference_linear.index.astype(str).str.strip()
        reference_linear = reference_linear.copy()
        reference_linear.index = reference_index

    mapping = pd.read_csv(config.tcga2cancer_type_file_path, index_col=0)
    mapping.index = mapping.index.astype(str).str.strip()
    if not mapping.index.is_unique:
        raise ValueError("Mixed QC cancer-type map contains duplicate sample IDs.")
    if "cancer_type" not in mapping.columns:
        raise ValueError(
            'Mixed QC cancer-type map must contain a "cancer_type" column.'
        )
    labels = mapping["cancer_type"].reindex(reference_index)
    selected_cancers = (
        list(gep_params.filtering_ref_types)
        if gep_params.enabled and gep_params.filtering_ref_types else None
    )
    if labels.isna().any():
        if selected_cancers:
            missing = int(labels.isna().sum())
            raise ValueError(
                f"Mixed QC reference is missing cancer-type labels for {missing} samples "
                "in the configured cancer subset."
            )
        labels = labels.fillna("UNMAPPED")
    reference_linear = reference_linear.copy()
    reference_linear.index = reference_index
    return reference_linear, labels.astype(str), selected_cancers


def _update_mixed_summary_with_qc(summary_path: Path, qc_report: dict[str, Any]) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["mixed_qc_report_file"] = qc_report["report_path"]
    summary["mixed_qc_gene_metrics_file"] = qc_report["gene_metrics_path"]
    summary["mixed_qc_status"] = qc_report["status"]
    summary["mixed_qc_metrics"] = qc_report["metrics"]
    _write_json_atomically(summary_path, summary)


def _mixed_manifest_artifacts(
    *,
    generated_bulk_gep_fp: Path,
    generated_cell_fraction_fp: Path,
    sampled_sct_cell_id_file: Path | None,
    result_dir: Path,
    summary_path: Path,
    qc_report: dict[str, Any],
    postprocess_outputs: dict[str, Any] | None = None,
) -> dict[str, Path]:
    artifacts = {
        "mixed_bulk_primary": generated_bulk_gep_fp,
        "cell_fractions": generated_cell_fraction_fp,
        "mixed_summary": summary_path,
        "mixed_qc_report": Path(qc_report["report_path"]),
        "mixed_qc_gene_metrics": Path(qc_report["gene_metrics_path"]),
    }
    if sampled_sct_cell_id_file is not None and sampled_sct_cell_id_file.is_file():
        artifacts["sampled_sct_cell_mapping"] = sampled_sct_cell_id_file
    seed_metadata_path = generated_bulk_gep_fp.with_suffix(".sampling-seed.json")
    if seed_metadata_path.is_file():
        artifacts["sampling_seed_metadata"] = seed_metadata_path
    outputs = postprocess_outputs or {}
    for key, role in (
        ("filtered_bulk_gep_file", "mixed_bulk_post_gep_filtered"),
        ("gene_list_file", "selected_gene_list"),
        ("fixed_gene_list_file", "fixed_gene_list"),
        ("full_gene_corr_with_cell_fraction_file", "gene_cell_fraction_correlations"),
    ):
        value = outputs.get(key)
        if value not in (None, "") and Path(value).is_file():
            artifacts[role] = Path(value)
    filtering_metadata = result_dir / "filtering_metadata.json"
    if filtering_metadata.is_file():
        artifacts["filtering_metadata"] = filtering_metadata
    return artifacts


def _mixed_completion_identity(
    *,
    dataset_name: str,
    params: Dict[str, Any],
    bulk_generator,
    filtering_space,
    warning_thresholds: Mapping[str, float],
    reference_identity: Mapping[str, Any],
    cancer_type_map_identity: Mapping[str, Any],
    selected_cancers: list[str] | None,
    ordered_gene_hash: str,
    qc_schema_version: str,
) -> str:
    sct_reference = params.get("sct_reference", {})
    filtering_identity = (
        filtering_space.identity if filtering_space is not None else {}
    )
    sct_path = Path(bulk_generator.sct_dataset_file_path)
    sct_stat = sct_path.stat()
    return identity_hash({
        "dataset_name": dataset_name,
        "dataset_type": "Mixed",
        "source_sct_dataset_name": sct_reference.get("dataset_name"),
        "source_sct_version": sct_reference.get("version", "original"),
        "source_sct_path": str(sct_path.resolve()),
        "source_sct_size_bytes": int(sct_stat.st_size),
        "source_sct_mtime_ns": int(sct_stat.st_mtime_ns),
        "dataset_parameters": params,
        "filtering_identity": filtering_identity,
        "qc_schema_version": qc_schema_version,
        "qc_warning_thresholds": dict(warning_thresholds),
        "reference_identity": dict(reference_identity),
        "cancer_type_map_identity": dict(cancer_type_map_identity),
        "selected_cancers": selected_cancers,
        "final_gene_hash": ordered_gene_hash,
    })


def _mixed_manifest_required_roles(
    *,
    summary: Dict[str, Any],
    generated_bulk_gep_fp: Path,
    generated_cell_fraction_fp: Path,
    sampled_sct_cell_id_file: Path | None,
    mixed_result_dir: Path,
) -> dict[str, Path]:
    required = {
        "mixed_bulk_primary": generated_bulk_gep_fp,
        "cell_fractions": generated_cell_fraction_fp,
        "mixed_summary": mixed_result_dir / "mixed_dataset_summary.json",
        "mixed_qc_report": mixed_result_dir / "mixed_qc_report.json",
        "mixed_qc_gene_metrics": mixed_result_dir / "mixed_qc_gene_metrics.csv",
    }
    if sampled_sct_cell_id_file is not None and sampled_sct_cell_id_file.is_file():
        required["sampled_sct_cell_mapping"] = sampled_sct_cell_id_file
    optional_summary_roles = {
        "filtered_bulk_gep_file": "mixed_bulk_post_gep_filtered",
        "gene_list_file": "selected_gene_list",
        "fixed_gene_list_file": "fixed_gene_list",
        "full_gene_corr_with_cell_fraction_file": "gene_cell_fraction_correlations",
    }
    for summary_key, role in optional_summary_roles.items():
        value = summary.get(summary_key)
        if value not in (None, "") and Path(value).is_file():
            required[role] = Path(value)
    filtering_metadata = mixed_result_dir / "filtering_metadata.json"
    if filtering_metadata.is_file():
        required["filtering_metadata"] = filtering_metadata
    return required


def _cached_mixed_manifest_is_valid(
    *,
    manifest_path: Path,
    report_path: Path,
    required_roles: Mapping[str, Path],
    output_root: Path,
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
    gep_params: ResolvedGEPFilteringParams,
    gene_params: ResolvedGeneFilteringParams,
    bulk_generator,
    filtering_space,
) -> bool:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    warning_thresholds = params.get(
        "mixed_qc_warning_thresholds",
        getattr(config, "mixed_qc_warning_thresholds", {}),
    )
    reference_file, _ = _mixed_qc_reference_path(
        gep_params,
        gene_params,
        filtering_space,
    )
    reference_identity = _mixed_qc_file_identity(reference_file)
    cancer_type_map_identity = _mixed_qc_file_identity(
        config.tcga2cancer_type_file_path
    )
    selected_cancers = (
        list(gep_params.filtering_ref_types)
        if gep_params.enabled and gep_params.filtering_ref_types else None
    )
    expected_identity = _mixed_completion_identity(
        dataset_name=dataset_name,
        params=params,
        bulk_generator=bulk_generator,
        filtering_space=filtering_space,
        warning_thresholds=warning_thresholds,
        reference_identity=reference_identity,
        cancer_type_map_identity=cancer_type_map_identity,
        selected_cancers=selected_cancers,
        ordered_gene_hash=report.get("ordered_gene_hash", ""),
        qc_schema_version=report.get("schema_version", ""),
    )
    return (
        manifest.get("metadata", {}).get("completion_identity_hash") == expected_identity
        and validate_completed_manifest(
            manifest_path,
            output_root=output_root,
            required_roles=required_roles,
        )
    )


def _publish_mixed_qc_and_manifest(
    *,
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
    gep_params: ResolvedGEPFilteringParams,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space,
    bulk_generator,
    generated_bulk_gep_fp: Path,
    generated_cell_fraction_fp: Path,
    mixed_result_dir: Path,
    summary_path: Path,
    postprocess_outputs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    import anndata as ad

    outputs = postprocess_outputs or {}
    final_bulk_path = Path(
        outputs.get("filtered_bulk_gep_file") or generated_bulk_gep_fp
    )
    final_h5ad = ad.read_h5ad(final_bulk_path, backed="r")
    try:
        final_genes = final_h5ad.var_names.astype(str).tolist()
    finally:
        final_h5ad.file.close()
    reference_linear, reference_types, selected_cancers = _load_mixed_qc_reference(
        filtering_space=filtering_space,
        gep_params=gep_params,
        gene_params=gene_params,
        config=config,
        final_genes=final_genes,
    )
    reference_file, _ = _mixed_qc_reference_path(
        gep_params,
        gene_params,
        filtering_space,
    )
    reference_identity = _mixed_qc_file_identity(reference_file)
    cancer_type_map_identity = _mixed_qc_file_identity(
        config.tcga2cancer_type_file_path
    )
    warning_thresholds = params.get(
        "mixed_qc_warning_thresholds",
        getattr(config, "mixed_qc_warning_thresholds", {}),
    )
    if not isinstance(warning_thresholds, dict):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" mixed_qc_warning_thresholds must be a mapping.'
        )
    filtering_stats = (
        filtering_space.stats() if filtering_space is not None else {}
    )
    gep_input_by_cancer = getattr(
        bulk_generator, "gep_filtering_input_n_samples_by_cancer_type", None
    )
    gep_kept_by_cancer = getattr(
        bulk_generator, "gep_filtering_kept_n_samples_by_cancer_type", None
    )
    gep_by_cancer_type = (
        {
            cancer: {
                "input_count": count,
                "kept_count": gep_kept_by_cancer.get(cancer),
            }
            for cancer, count in gep_input_by_cancer.items()
        }
        if isinstance(gep_input_by_cancer, dict)
        and isinstance(gep_kept_by_cancer, dict)
        else None
    )
    candidate_filtering_stages = {
        "gep_filtering": {
            "input_count": getattr(
                bulk_generator, "gep_filtering_input_n_samples", None
            ),
            "kept_count": getattr(
                bulk_generator, "gep_filtering_kept_n_samples", None
            ),
            "by_cancer_type": gep_by_cancer_type,
        },
        "gene_range": {
            "input_count": filtering_stats.get("gene_range_input_n_samples"),
            "kept_count": filtering_stats.get("gene_range_kept_n_samples"),
        },
        "pc_distance": {
            "input_count": filtering_stats.get("pc_distance_input_n_samples"),
            "kept_count": filtering_stats.get("pc_distance_kept_n_samples"),
        },
    }
    candidate_filtering_stages = {
        name: counts
        for name, counts in candidate_filtering_stages.items()
        if (
            counts["input_count"] not in (None, 0)
            or counts["kept_count"] not in (None, 0)
            or counts.get("by_cancer_type")
        )
    }
    qc_report = build_mixed_qc_report(
        dataset_name=dataset_name,
        bulk_h5ad_path=final_bulk_path,
        cell_fraction_path=generated_cell_fraction_fp,
        reference_linear=reference_linear,
        reference_cancer_types=reference_types,
        selected_cancers=selected_cancers,
        result_dir=mixed_result_dir,
        candidate_input_count=getattr(
            bulk_generator, "gep_filtering_input_n_samples", None
        ),
        candidate_accepted_count=getattr(
            bulk_generator, "gep_filtering_kept_n_samples", None
        ),
        candidate_exported_count=None,
        candidate_filtering_stages=candidate_filtering_stages,
        warning_thresholds=warning_thresholds,
        reference_identity=reference_identity,
        cancer_type_map_identity=cancer_type_map_identity,
    )
    _update_mixed_summary_with_qc(summary_path, qc_report)
    sct_reference = params.get("sct_reference", {})
    completion_identity = _mixed_completion_identity(
        dataset_name=dataset_name,
        params=params,
        bulk_generator=bulk_generator,
        filtering_space=filtering_space,
        warning_thresholds=warning_thresholds,
        reference_identity=reference_identity,
        cancer_type_map_identity=cancer_type_map_identity,
        selected_cancers=selected_cancers,
        ordered_gene_hash=qc_report["ordered_gene_hash"],
        qc_schema_version=qc_report["schema_version"],
    )
    artifacts = _mixed_manifest_artifacts(
        generated_bulk_gep_fp=generated_bulk_gep_fp,
        generated_cell_fraction_fp=generated_cell_fraction_fp,
        sampled_sct_cell_id_file=Path(
            bulk_generator.sampled_sc_cell_id_file_path
        ),
        result_dir=mixed_result_dir,
        summary_path=summary_path,
        qc_report=qc_report,
        postprocess_outputs=outputs,
    )
    manifest_path = publish_dataset_manifest(
        result_dir=mixed_result_dir,
        output_root=config.simu_bulk_dir,
        dataset_name=dataset_name,
        dataset_type="Mixed",
        artifacts=artifacts,
        metadata={
            "completion_identity_hash": completion_identity,
            "source_sct_dataset_name": sct_reference.get("dataset_name"),
            "source_sct_version": sct_reference.get("version", "original"),
            "source_sct_path": str(Path(bulk_generator.sct_dataset_file_path).resolve()),
            "normalization": NORMALIZATION_VERSION,
            "expression_space": "log2(CPM+1)",
            "fixed_gene_list_hash": getattr(filtering_space, "gene_hash", None),
            "reference_identity": reference_identity,
            "cancer_type_map_identity": cancer_type_map_identity,
            "qc_status": qc_report["status"],
            "qc_schema_version": qc_report["schema_version"],
        },
    )
    keep_intermediates = _resolve_dataset_override(
        params,
        config,
        "keep_intermediates",
        getattr(config, "keep_intermediates", False),
    )
    if not isinstance(keep_intermediates, bool):
        raise ValueError(f'"keep_intermediates" must be a boolean for "{dataset_name}".')
    checkpoint_paths = (
        [mixed_result_dir / "parallel_candidate_checkpoint.json"]
        if getattr(bulk_generator, "parallel_worker_count", 0) else []
    )
    cleanup_successful_staging(
        manifest_path=manifest_path,
        staging_paths=[bulk_generator.generated_bulk_gep_staging_fp],
        keep_intermediates=keep_intermediates,
        checkpoint_paths=checkpoint_paths,
    )
    return qc_report, manifest_path


def _run_cached_post_gep_refilter(
    dataset_name,
    generated_file,
    fraction_file,
    n_samples,
    config,
    gene_params,
    filtering_space,
    bulk_generator,
):
    """Refresh post-GEP outputs without regenerating Mixed profiles."""
    return _cached_post_gep_refilter_impl(
        dataset_name, generated_file, fraction_file, n_samples, config,
        gene_params, filtering_space, bulk_generator,
        register_outputs=_register_cached_mixed_outputs,
        run_postprocess=_wf()._run_gene_filtering_postprocess,
        hash_identity=identity_hash,
        filtered_path=_build_filtered_h5ad_path,
        marker_path=_post_gep_rebuild_marker_path,
        identity_is_compatible=identity_differs_only_in_cached_refilter_fields,
        prepare_rebuild=_prepare_post_gep_quantile_rebuild,
        read_gene_list=_wf()._read_gene_list_file,
        write_json=_write_json_atomically,
    )


def run_bulk_simulation(dataset_name: str,
                        params: Dict[str, Any],
                        config: SimuConfig,
                        log_file_path: str = None) -> str:
    """
    Executes the complete simulation workflow for a single dataset: Generation -> Filtering -> PCA Analysis.

    :param dataset_name: Name of the dataset (e.g., 'Mixed_N10K_segment')
    :param params: Dataset-specific parameters (sc_dataset_ids, n_samples, etc.)
    :param config: Global configuration object (paths, constants)
    :param log_file_path: Path to the log file
    :return: The file path of the final generated .h5ad file
    """
    logging.info(f"\n=== Starting Simulation for {dataset_name} ===")
    dataset_type = params.get('dataset_type', 'mixed').lower()
    simu_mode = params.get("simu_mode", getattr(config, "simu_mode", "full_simulation"))
    if simu_mode not in ("full_simulation", "simulation_for_stat"):
        raise ValueError('simu_mode must be "full_simulation" or "simulation_for_stat".')
    if dataset_type == "sct" and simu_mode == "simulation_for_stat":
        raise ValueError('simulation_for_stat is supported only for Mixed datasets.')
    max_batches = params.get("max_batches")
    max_samples_per_cancer_type = (
        params.get("max_samples_per_cancer_type")
        if simu_mode == "full_simulation" else None
    )
    if max_samples_per_cancer_type is not None and (
        isinstance(max_samples_per_cancer_type, (bool, np.bool_))
        or not isinstance(max_samples_per_cancer_type, (int, np.integer))
        or max_samples_per_cancer_type <= 0
    ):
        raise ValueError('"max_samples_per_cancer_type" must be a positive integer or null.')
    if simu_mode == "simulation_for_stat" and max_batches is not None and (
        isinstance(max_batches, bool)
        or not isinstance(max_batches, (int, np.integer))
        or max_batches <= 0
    ):
        raise ValueError('"max_batches" must be a positive integer or null.')
    configured_cell_prop_prior = _resolve_configured_segment_prior(dataset_name, params, config)
    mixed_candidate_workers, mixed_candidate_seed = _resolve_parallel_candidate_settings(
        dataset_name, params, config
    )
    dirichlet_only_keys = {
        "dirichlet_alpha",
        "dirichlet_sampling_seed",
    }
    if dataset_type != 'sct':
        if 'n_base' in params:
            raise ValueError(
                f'"n_base" is only supported for SCT datasets; '
                f'Mixed dataset "{dataset_name}" must not define it.'
            )
        if 'n_base_values' in params:
            raise ValueError(
                f'"n_base_values" is only supported for SCT datasets; '
                f'Mixed dataset "{dataset_name}" must not define it.'
            )
        if 'n_base_seed' in params:
            raise ValueError(
                f'"n_base_seed" is only supported for SCT datasets; '
                f'Mixed dataset "{dataset_name}" must not define it.'
            )
        if 'cancer_cell_dataset_ids' in params or 'non_cancer_cell_dataset_ids' in params:
            raise ValueError(
                '"cancer_cell_dataset_ids" and "non_cancer_cell_dataset_ids" are only supported for SCT datasets.'
            )
        if 'filtering' in params:
            raise ValueError(
                '"filtering" is no longer supported for Mixed datasets. '
                'Please rename it to "gep_filtering".'
            )
        if 'stratify_by_dataset' in params:
            raise ValueError(
                '"stratify_by_dataset" override is only supported for SCT datasets. Use the global parameters.stratify_by_dataset for default behavior; Mixed datasets inherit their pool from an upstream SCT dataset via sct_reference.'
            )
        if 'selected_subtypes_by_cell_type' in params:
            raise ValueError(
                '"selected_subtypes_by_cell_type" is only supported for SCT datasets.'
            )
        if 'neighbor_sampling_scheme' in params:
            raise ValueError(
                '"neighbor_sampling_scheme" is only supported for SCT datasets.'
            )
        if 'gene_list_selection' in params:
            raise ValueError(
                '"gene_list_selection" is only supported for SCT datasets.'
            )
    else:
        resolve_gene_list_selection(
            params.get("gene_list_selection"),
            f'SCT dataset "{dataset_name}"',
        )
        if 'sct_dataset_version' in params:
            raise ValueError(
                '"sct_dataset_version" is no longer supported. Use "sct_reference" for Mixed datasets.'
            )
        if 'sct_reference' in params:
            raise ValueError(
                '"sct_reference" is only supported for Mixed datasets.'
            )
        invalid_keys = [
            key for key in dirichlet_only_keys | {"pred_cell_prop_file_path"}
            if params.get(key, None) not in (None, "")
        ]
        if invalid_keys:
            raise ValueError(
                f'{invalid_keys} are only supported for Mixed datasets with '
                '"sampling_method_prop: dirichlet".'
            )

    # Resolve shared inputs before dispatching to SCT or Mixed generation.
    simu_bulk_dir = Path(config.simu_bulk_dir)
    n_sc_datasets, n_base = _resolve_output_dir_naming_metadata(
        dataset_name=dataset_name,
        params=params,
        config=config,
        dataset_type=dataset_type,
    )
    resolved_stratify = _resolve_stratify_by_dataset(params=params, config=config)
    if dataset_type == 'sct':
        logging.info(f"   > stratify_by_dataset: {resolved_stratify}")
        if isinstance(n_base, ResolvedNBaseValues):
            logging.info(
                "   > n_base_values: %s; seed: %d",
                list(n_base.values),
                n_base.seed,
            )
        else:
            logging.info(f"   > n_base: {n_base}")
    if dataset_type == 'sct':
        return _wf()._run_sct_simulation(
            dataset_name, params, config, n_base, n_sc_datasets,
            simu_bulk_dir, resolved_stratify,
        )
    return _wf()._run_mixed_simulation(
        dataset_name, params, config, log_file_path, simu_mode, max_batches,
        max_samples_per_cancer_type, configured_cell_prop_prior,
        mixed_candidate_workers, mixed_candidate_seed, dirichlet_only_keys,
        simu_bulk_dir, n_sc_datasets, n_base, resolved_stratify,
    )


def _run_mixed_simulation(
    dataset_name, params, config, log_file_path, simu_mode, max_batches,
    max_samples_per_cancer_type, configured_cell_prop_prior,
    mixed_candidate_workers, mixed_candidate_seed, dirichlet_only_keys,
    simu_bulk_dir, n_sc_datasets, n_base, resolved_stratify,
):
    """Generate or reuse a Mixed dataset, then publish its outputs."""
    logging.info(f"   > Using Bulk GEP (with Mixed Cell Type) Generation for Dataset {dataset_name}")
    if simu_mode == "simulation_for_stat":
        _wf()._register_statistics_inputs(dataset_name, params, config)
    resolved_sct_dataset_file_path = _resolve_mixed_sct_dataset_path(
        dataset_name=dataset_name,
        params=params,
        config=config,
    )
    n_base_values_for_distribution = None
    n_base_assignment_file = None
    if (simu_mode != "simulation_for_stat"
            and isinstance(n_base, ResolvedNBaseValues) and len(n_base.values) >= 2):
        referenced_dataset_name = str(
            params["sct_reference"]["dataset_name"]
        ).strip()
        original_sct_file = config._generated_sct_outputs[
            referenced_dataset_name
        ]["original"]
        if original_sct_file in (None, ""):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" cannot find the original generated '
                f'SCT file for "{referenced_dataset_name}" to resolve its n_base assignment.'
            )
        n_base_values_for_distribution = list(n_base.values)
        n_base_assignment_file = _build_sct_n_base_assignment_path(original_sct_file)
    resolved_cell_type2subtypes = _resolve_dataset_override(
        params,
        config,
        "cell_type2subtypes",
        config.cell_type2subtypes,
    )
    resolved_total_rna_coefficient = _resolve_dataset_override(
        params,
        config,
        "total_rna_coefficient",
        config.total_rna_coefficient,
    )
    resolved_gep_filtering = _resolve_gep_filtering_params(
        dataset_name=dataset_name,
        params=params,
        config=config,
    )
    if max_samples_per_cancer_type is not None and (
        not resolved_gep_filtering.enabled
        or resolved_gep_filtering.filtering_method != "median_gep"
        or not resolved_gep_filtering.filtering_in_pca_space
        or resolved_gep_filtering.n_subgroup is None
    ):
        raise ValueError(
            '"max_samples_per_cancer_type" requires enabled PCA-space median_gep '
            'filtering with n_subgroup.'
        )
    if simu_mode == "simulation_for_stat" and (
        not resolved_gep_filtering.enabled
        or resolved_gep_filtering.filtering_method != "median_gep"
        or not resolved_gep_filtering.filtering_in_pca_space
        or resolved_gep_filtering.n_subgroup is None
    ):
        raise ValueError(
            'simulation_for_stat requires enabled PCA-space median_gep filtering '
            'with n_subgroup.'
        )
    resolved_gene_filtering = _resolve_gene_filtering_params(
        dataset_name=dataset_name,
        params=params,
        config=config,
    )
    if resolved_gep_filtering.enabled:
        filtering_str = f'with_filtering_{resolved_gep_filtering.gep_filtering_quantile[1]}'
    else:
        filtering_str = 'no_filtering'
    if not 'sampling_method_prop' in params:
        logging.info("   > Warning: 'sampling_method_prop' not specified in params, defaulting to 'segment'")
        sampling_method_prop = 'segment'
    else:
        sampling_method_prop = params.get('sampling_method_prop')
    calculate_gene_cell_prop_correlation = bool(
        _resolve_dataset_override(
            params,
            config,
            "calculate_gene_cell_prop_correlation",
            getattr(config, "calculate_gene_cell_prop_correlation", False),
        )
    )
    if calculate_gene_cell_prop_correlation:
        if sampling_method_prop != "segment":
            raise ValueError(
                f'Mixed dataset "{dataset_name}" can calculate a reusable gene/cell-fraction '
                'correlation file only with "sampling_method_prop: segment".'
            )
        if resolved_gep_filtering.enabled:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" must set "gep_filtering: false" when '
                "calculating a reusable gene/cell-fraction correlation file."
            )
        if resolved_gene_filtering.enabled:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" must set "gene_filtering: false" when '
                "calculating a reusable gene/cell-fraction correlation file."
            )
    resolved_cell_prop_prior = configured_cell_prop_prior
    dataset_pred_cell_prop_file_path = params.get("pred_cell_prop_file_path")
    configured_pred_cell_prop_file_path = params.get(
        "pred_cell_prop_file_path",
        getattr(config, "pred_cell_prop_file_path", None),
    )
    pred_cell_prop_file_path = None
    segment_fraction_max_caps = None
    segment_fraction_cap_metadata = None
    if sampling_method_prop != 'dirichlet':
        invalid_keys = [
            key for key in dirichlet_only_keys
            if params.get(key, None) not in (None, "")
        ]
        if (sampling_method_prop != "segment"
                and dataset_pred_cell_prop_file_path not in (None, "")):
            invalid_keys.append("pred_cell_prop_file_path")
        if invalid_keys:
            raise ValueError(
                f'{invalid_keys} are only supported when "sampling_method_prop" is "dirichlet" '
                f'for Mixed dataset "{dataset_name}".'
            )
        resolved_dirichlet_alpha = None
        dirichlet_alpha_source = None
        dirichlet_sampling_seed = None
        effective_dirichlet_sampling_seed = None
        if sampling_method_prop == "segment":
            if (dataset_pred_cell_prop_file_path not in (None, "")
                    and not resolved_gep_filtering.enabled):
                raise ValueError(
                    f'Mixed dataset "{dataset_name}" can use '
                    '"pred_cell_prop_file_path" with segment sampling only when '
                    '"gep_filtering: true".'
                )
            if resolved_gep_filtering.enabled and resolved_cell_prop_prior is None:
                pred_cell_prop_file_path = configured_pred_cell_prop_file_path
            elif resolved_gep_filtering.enabled and configured_pred_cell_prop_file_path not in (None, ""):
                logging.info(
                    'Mixed dataset %s uses explicit cell_prop_prior; prediction-file caps are ignored.',
                    dataset_name,
                )
            if resolved_gep_filtering.enabled and resolved_cell_prop_prior is not None:
                logging.info(
                    'Segment cell proportion prior for %s: %s',
                    dataset_name,
                    {name: (f"{lower:.3g}", f"{upper:.3g}")
                     for name, (lower, upper) in resolved_cell_prop_prior.items()},
                )
        if pred_cell_prop_file_path not in (None, ""):
            output_type_mapping = restrict_cell_type2subtype_to_output_types(
                resolved_cell_type2subtypes,
                config.output_types,
            )
            segment_cell_types = flatten_cell_type2subtype(output_type_mapping)
            segment_fraction_max_caps, segment_fraction_cap_metadata = (
                _wf().estimate_cell_prop_maxima_from_pred_cell_props(
                    pred_cell_prop_file_path,
                    segment_cell_types,
                )
            )
            segment_fraction_cap_metadata["segment_fraction_cap_hash"] = identity_hash(
                segment_fraction_max_caps
            )
            resolved_cell_prop_prior = merge_cell_prop_prior_with_maxima(
                segment_cell_types,
                resolved_cell_prop_prior,
                segment_fraction_max_caps,
            )
            logging.info(
                'Segment fraction caps from %s: %s',
                pred_cell_prop_file_path,
                format_segment_fraction_caps(segment_fraction_max_caps),
            )
    else:
        pred_cell_prop_file_path = configured_pred_cell_prop_file_path
        output_cell_type2subtypes = restrict_cell_type2subtype_to_output_types(
            resolved_cell_type2subtypes,
            config.output_types,
        )
        dirichlet_cell_types = flatten_cell_type2subtype(output_cell_type2subtypes)
        configured_dirichlet_alpha = params.get("dirichlet_alpha")
        if configured_dirichlet_alpha is None:
            resolved_dirichlet_alpha = get_default_dirichlet_alpha(output_cell_type2subtypes)
        else:
            resolved_dirichlet_alpha = normalize_dirichlet_alpha(
                configured_dirichlet_alpha,
                dirichlet_cell_types,
            )
        if pred_cell_prop_file_path not in (None, ""):
            dirichlet_alpha_source = "pred_cell_prop_file"
        elif configured_dirichlet_alpha is not None:
            dirichlet_alpha_source = "configured"
        else:
            dirichlet_alpha_source = "default_symmetric"
        dirichlet_sampling_seed = _resolve_dataset_override(
            params,
            config,
            "dirichlet_sampling_seed",
            config.dirichlet_sampling_seed,
        )
        effective_dirichlet_sampling_seed = (
            dirichlet_sampling_seed
            if dirichlet_sampling_seed is not None
            else (mixed_candidate_seed if mixed_candidate_workers else None)
        )
    if 'sampling_method_gep' in params:
        logging.info(
            '   > Mixed dataset %s ignores params["sampling_method_gep"]=%r and uses "random" '
            'because Mixed generation samples one SCT profile per cell type from the referenced SCT dataset.',
            dataset_name,
            params.get('sampling_method_gep'),
        )
    sampling_method_gep = 'random'

    if not resolved_gep_filtering.enabled:
        output_tag = "no_filtering"
    elif resolved_gep_filtering.filtering_method == "mgep":
        output_tag = f"{filtering_str}_mgep"
    else:
        output_tag = f"{filtering_str}_median_gep"
    simu_bulk_dir = simu_bulk_dir / (
        f'{sampling_method_prop}_{n_sc_datasets}ds_{_n_base_output_tag(n_base)}_{output_tag}'
    )
    stratify_min_quota = (
        max(n_base.values) if isinstance(n_base, ResolvedNBaseValues) else int(n_base)
    )
    bulk_generator = _wf().BulkGEPGenerator(
        simu_bulk_dir=simu_bulk_dir,
        merged_sc_dataset_file_path=config.merged_sc_dataset_file_path,
        cell_type2subtype=resolved_cell_type2subtypes,
        sc_dataset_ids=config.sc_dataset_ids,
        stratify_by_dataset=resolved_stratify,
        stratify_seed=config.sorted_bulk_imputation_seed,
        stratify_min_quota=stratify_min_quota,
        bulk_dataset_name=dataset_name,
        sct_dataset_file_path=resolved_sct_dataset_file_path,
        check_basic_info=False,
        tcga2cancer_type_file_path=config.tcga2cancer_type_file_path,
        total_rna_coefficient=resolved_total_rna_coefficient,
        cell_type_col_name='cell_type',
        subtype_col_name='cell_type',
        output_types=config.output_types,
        sampling_method_gep=sampling_method_gep,
        mixed_sct_loading_mode=config.mixed_sct_loading_mode,
        mixed_sct_auto_eager_max_gb=config.mixed_sct_auto_eager_max_gb,
    )
    if mixed_candidate_workers:
        probe = _wf().ReadH5AD(resolved_sct_dataset_file_path, backed="r")
        try:
            if bulk_generator._resolve_sct_loading_mode(probe) != "eager":
                raise ValueError(
                    "Parallel candidates require an eager SCT reference; set "
                    '"mixed_sct_loading_mode: eager" or increase the auto threshold.'
                )
        finally:
            bulk_generator._close_backed_reader(probe)

    generated_bulk_gep_fp = bulk_generator.generated_bulk_gep_fp
    stat_summary_path = (
        _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
        / "simulation_for_stat" / "mixed_dataset_summary.json"
    )
    if simu_mode == "simulation_for_stat" and stat_summary_path.exists():
        raise FileExistsError(
            f"Statistics summary already exists: {stat_summary_path}. "
            "Use a new dataset name or output location."
        )
    filtering_space = None
    if resolved_gene_filtering.enabled or resolved_gep_filtering.enabled:
        filtering_space = _wf()._prepare_fixed_gene_filter(
            dataset_name, resolved_sct_dataset_file_path, config.output_types,
            resolved_gep_filtering, resolved_gene_filtering, config,
            (stat_summary_path.parent if simu_mode == "simulation_for_stat"
             else _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)),
        )
        if (
            resolved_gene_filtering.enabled
            and resolved_gene_filtering.save_filtered_h5ad
            and resolved_gene_filtering.filtering_type == "high_corr_gene"
        ):
            filtering_space.additional_artifacts = [
                _build_filtered_h5ad_path(
                    generated_bulk_gep_fp, "high_corr_gene",
                    resolved_gene_filtering.filtered_dataset_postfix,
                )
            ]

    # 2. Generate GEP (if it doesn't exist)
    generated_bulk_gep_was_cached = os.path.exists(generated_bulk_gep_fp)
    if (
        simu_mode != "simulation_for_stat"
        and filtering_space is not None
        and not generated_bulk_gep_was_cached
        and _post_gep_rebuild_marker_path(
            _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
        ).exists()
    ):
        raise ValueError(
            "The accepted Mixed H5AD is missing during an unfinished post-GEP "
            "rebuild; restore it before resuming."
        )
    if not generated_bulk_gep_was_cached or filtering_space is not None:
        gep_gen_config = GEPGenerationConfig(
            n_samples=params['n_samples'],
            simu_method='mul',  # matrix multiplication by cell proportions and sampled GEPs to get bulk GEPs
            sampling_method_prop=sampling_method_prop,
            reference_file=resolved_gep_filtering.reference_file,
            ref_exp_type=resolved_gep_filtering.ref_exp_type,
            filtering=resolved_gep_filtering.enabled,
            filtering_ref_types=resolved_gep_filtering.filtering_ref_types,
            gep_filtering_quantile=resolved_gep_filtering.gep_filtering_quantile,
            n_threads=5,
            log_file_path=log_file_path,
            n_top=resolved_gep_filtering.n_top,
            show_filtering_info=resolved_gep_filtering.show_filtering_info,
            filtering_method=resolved_gep_filtering.filtering_method,
            cell_prop_prior=resolved_cell_prop_prior,
            dirichlet_alpha=resolved_dirichlet_alpha,
            pred_cell_prop_file_path=pred_cell_prop_file_path,
            dirichlet_sampling_seed=dirichlet_sampling_seed,
            segment_fraction_max_caps=segment_fraction_max_caps,
            segment_fraction_cap_metadata=segment_fraction_cap_metadata,
            high_corr_gene_list=resolved_gep_filtering.high_corr_gene_list,
            filtering_by_gene_range=resolved_gep_filtering.filtering_by_gene_range,
            min_percentage_within_gene_range=resolved_gep_filtering.min_percentage_within_gene_range,
            gene_quantile_range=resolved_gep_filtering.gene_quantile_range,
            filtering_in_pca_space=resolved_gep_filtering.filtering_in_pca_space,
            norm_ord=resolved_gep_filtering.norm_ord,
            pca_n_components=resolved_gep_filtering.pca_n_components,
            n_subgroup=resolved_gep_filtering.n_subgroup,
            max_samples_per_cancer_type=max_samples_per_cancer_type,
            filtering_space=filtering_space,
            allow_cached_post_gep_refilter=(
                simu_mode != "simulation_for_stat"
                and generated_bulk_gep_was_cached
                and resolved_gene_filtering.enabled
                and resolved_gene_filtering.filtering_type
                == "high_corr_gene_and_quantile_range"
            ),
            mixed_candidate_workers=mixed_candidate_workers,
            mixed_candidate_seed=mixed_candidate_seed,
            mixed_serial_seed=validate_seed(
                _resolve_dataset_override(
                    params, config, "mixed_serial_seed",
                    getattr(config, "mixed_serial_seed", None),
                ),
                "mixed_serial_seed",
            ),
        )
        if simu_mode == "simulation_for_stat":
            bulk_generator.generate_statistics(gep_gen_config, max_batches=max_batches)
            return str(_write_statistics_summary(
                stat_summary_path, dataset_name, gep_gen_config, bulk_generator,
                max_batches, resolved_gene_filtering,
            ))
        bulk_generator.generate_gep(config=gep_gen_config)
    else:
        logging.info(f"   > GEP file exists: {generated_bulk_gep_fp}")

    mixed_result_dir = _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
    marker_refilter_result = _run_cached_post_gep_refilter(
        dataset_name=dataset_name,
        generated_file=generated_bulk_gep_fp,
        fraction_file=bulk_generator.generated_cell_fraction_fp,
        n_samples=params["n_samples"],
        config=config,
        gene_params=resolved_gene_filtering,
        filtering_space=filtering_space,
        bulk_generator=bulk_generator,
    )
    if marker_refilter_result is not None:
        return marker_refilter_result
    if generated_bulk_gep_was_cached and filtering_space is not None:
        cached_summary = _load_completed_mixed_summary(
            dataset_name=dataset_name,
            generated_bulk_gep_fp=generated_bulk_gep_fp,
            generated_cell_fraction_fp=bulk_generator.generated_cell_fraction_fp,
            filtering_space=filtering_space,
            n_samples=params["n_samples"],
            gene_filtering=resolved_gene_filtering,
            n_base_values=n_base_values_for_distribution,
        )
        if cached_summary is not None:
            _register_cached_mixed_outputs(
                config,
                dataset_name,
                generated_bulk_gep_fp,
                bulk_generator.generated_cell_fraction_fp,
                mixed_result_dir,
                cached_summary,
            )
            summary_path = mixed_result_dir / "mixed_dataset_summary.json"
            manifest_path = mixed_result_dir / "dataset_manifest.json"
            report_path = mixed_result_dir / "mixed_qc_report.json"
            sampled_map = Path(bulk_generator.sampled_sc_cell_id_file_path)
            required_roles = _mixed_manifest_required_roles(
                summary=cached_summary,
                generated_bulk_gep_fp=generated_bulk_gep_fp,
                generated_cell_fraction_fp=bulk_generator.generated_cell_fraction_fp,
                sampled_sct_cell_id_file=sampled_map,
                mixed_result_dir=mixed_result_dir,
            )
            if _cached_mixed_manifest_is_valid(
                manifest_path=manifest_path,
                report_path=report_path,
                required_roles=required_roles,
                output_root=config.simu_bulk_dir,
                dataset_name=dataset_name,
                params=params,
                config=config,
                gep_params=resolved_gep_filtering,
                gene_params=resolved_gene_filtering,
                bulk_generator=bulk_generator,
                filtering_space=filtering_space,
            ):
                keep_intermediates = _resolve_dataset_override(
                    params,
                    config,
                    "keep_intermediates",
                    getattr(config, "keep_intermediates", False),
                )
                if not isinstance(keep_intermediates, bool):
                    raise ValueError(
                        f'"keep_intermediates" must be a boolean for "{dataset_name}".'
                    )
                cleanup_successful_staging(
                    manifest_path=manifest_path,
                    staging_paths=[bulk_generator.generated_bulk_gep_staging_fp],
                    keep_intermediates=keep_intermediates,
                    checkpoint_paths=[mixed_result_dir / "parallel_candidate_checkpoint.json"],
                )
                logging.info(
                    "   > Completed Mixed dataset manifest is valid for %s; "
                    "skipping QC and post-processing.",
                    dataset_name,
                )
                return str(generated_bulk_gep_fp)
            cached_postprocess_outputs = dict(cached_summary)
            _publish_mixed_qc_and_manifest(
                dataset_name=dataset_name,
                params=params,
                config=config,
                gep_params=resolved_gep_filtering,
                gene_params=resolved_gene_filtering,
                filtering_space=filtering_space,
                bulk_generator=bulk_generator,
                generated_bulk_gep_fp=generated_bulk_gep_fp,
                generated_cell_fraction_fp=bulk_generator.generated_cell_fraction_fp,
                mixed_result_dir=mixed_result_dir,
                summary_path=summary_path,
                postprocess_outputs=cached_postprocess_outputs,
            )
            logging.info(
                "   > Completed Mixed dataset cache is valid for %s; "
                "refreshed QC and dataset manifest.",
                dataset_name,
            )
            return str(generated_bulk_gep_fp)

    rebuild_marker = None
    if generated_bulk_gep_was_cached and filtering_space is not None:
        rebuild_marker = _prepare_post_gep_quantile_rebuild(
            dataset_name, generated_bulk_gep_fp, resolved_gene_filtering,
            filtering_space,
        )

    distance_plot_paths = {}
    if resolved_gep_filtering.enabled and filtering_space is not None:
        distance_plot_paths = _wf()._save_gep_distance_distribution(
            generated_bulk_gep_fp, filtering_space
        )
    full_gene_corr_file = mixed_result_dir / "full_gene_corr_with_cell_fraction.csv"
    if calculate_gene_cell_prop_correlation:
        _calculate_full_gene_cell_prop_correlation(
            generated_bulk_gep_fp=generated_bulk_gep_fp,
            result_file_path=full_gene_corr_file,
        )
    elif not full_gene_corr_file.exists():
        full_gene_corr_file = None
    if not hasattr(config, "_generated_mixed_outputs"):
        config._generated_mixed_outputs = {}
    config._generated_mixed_outputs[dataset_name] = {
        "generated_bulk_gep_file": Path(generated_bulk_gep_fp),
        "generated_cell_fraction_file": Path(bulk_generator.generated_cell_fraction_fp),
        "result_dir": mixed_result_dir,
        "full_gene_corr_with_cell_fraction_file": full_gene_corr_file,
    }

    _wf()._save_cancer_cell_fraction_distribution(
        dataset_name=dataset_name,
        cell_fraction_file_path=bulk_generator.generated_cell_fraction_fp,
        output_dir=Path(simu_bulk_dir) / dataset_name,
        plot_all_cell_types=(
            sampling_method_prop == "dirichlet" or resolved_gep_filtering.enabled
        ),
    )
    estimated_alpha_path = None
    if sampling_method_prop == "dirichlet" and pred_cell_prop_file_path not in (None, ""):
        estimated_alpha_path = _wf()._save_estimated_dirichlet_alpha_from_pred_cell_props(
            pred_cell_prop_file_path=pred_cell_prop_file_path,
            cell_types=list(config.output_types),
            output_dir=Path(simu_bulk_dir) / dataset_name,
            cancer_types=(
                resolved_gep_filtering.filtering_ref_types
                if resolved_gep_filtering.enabled
                else None
            ),
        )

    summary_dirichlet_alpha = None
    if sampling_method_prop == "dirichlet":
        if pred_cell_prop_file_path not in (None, ""):
            summary_dirichlet_alpha = getattr(bulk_generator, "resolved_dirichlet_alpha", None)
            if (
                summary_dirichlet_alpha is None
                and isinstance(estimated_alpha_path, (str, Path))
                and Path(estimated_alpha_path).is_file()
            ):
                alpha_df = pd.read_csv(estimated_alpha_path)
                summary_dirichlet_alpha = {
                    str(row["cell_type"]): float(row["alpha"])
                    for _, row in alpha_df.iterrows()
                }
        else:
            summary_dirichlet_alpha = resolved_dirichlet_alpha
        logging.info(
            "   > Dirichlet sampling settings for %s: source=%s, seed=%s, alpha=%s",
            dataset_name,
            dirichlet_alpha_source,
            effective_dirichlet_sampling_seed,
            {name: f"{value:.6g}" for name, value in summary_dirichlet_alpha.items()}
            if isinstance(summary_dirichlet_alpha, dict)
            else summary_dirichlet_alpha,
        )

    comparison_threads = (
        threadpool_limits(
            limits=getattr(resolved_gene_filtering, "comparison_pca_threads", 4)
        )
        if resolved_gene_filtering.plot_pca else nullcontext()
    )
    with comparison_threads:
        postprocess_outputs = _wf()._run_gene_filtering_postprocess(
            dataset_name=dataset_name,
            generated_bulk_gep_fp=generated_bulk_gep_fp,
            params=params,
            config=config,
            resolved_params=resolved_gene_filtering,
            filtering_space=filtering_space,
        )
    postprocess_outputs.update(distance_plot_paths)
    if full_gene_corr_file is not None:
        postprocess_outputs["full_gene_corr_with_cell_fraction_file"] = str(full_gene_corr_file)
    summary_path = _wf()._build_mixed_dataset_summary(
        dataset_name=dataset_name,
        generated_bulk_gep_fp=generated_bulk_gep_fp,
        generated_cell_fraction_fp=bulk_generator.generated_cell_fraction_fp,
        gep_filtering=resolved_gep_filtering,
        gene_filtering=resolved_gene_filtering,
        postprocess_outputs=postprocess_outputs,
        sampling_method_prop=sampling_method_prop,
        dirichlet_alpha_source=dirichlet_alpha_source,
        dirichlet_alpha=summary_dirichlet_alpha,
        dirichlet_sampling_seed=effective_dirichlet_sampling_seed,
        gep_filtering_input_n_samples=bulk_generator.gep_filtering_input_n_samples,
        gep_filtering_kept_n_samples=bulk_generator.gep_filtering_kept_n_samples,
        gep_filtering_kept_n_samples_by_cancer_type=(
            getattr(
                bulk_generator,
                "gep_filtering_kept_n_samples_by_cancer_type",
                None,
            )
        ),
        gep_filtering_input_n_samples_by_cancer_type=getattr(
            bulk_generator,
            "gep_filtering_input_n_samples_by_cancer_type",
            None,
        ),
        gep_filtering_acceptance_rate_by_cancer_type=getattr(
            bulk_generator,
            "gep_filtering_acceptance_rate_by_cancer_type",
            None,
        ),
        gep_filtering_removed_n_samples=bulk_generator.gep_filtering_removed_n_samples,
        retention_summary=(
            {
                "max_samples_per_cancer_type": int(max_samples_per_cancer_type),
                "gep_retained_n_samples_by_cancer_type":
                    bulk_generator.gep_retained_n_samples_by_cancer_type,
                "gep_discarded_by_cancer_type_limit":
                    bulk_generator.gep_discarded_by_cancer_type_limit,
                "gep_discarded_by_total_target":
                    bulk_generator.gep_discarded_by_total_target,
            }
            if max_samples_per_cancer_type is not None else None
        ),
        gep_filtering_pca_target=bulk_generator.gep_filtering_pca_target,
        gep_filtering_n_pcs=bulk_generator.gep_filtering_n_pcs,
        gep_filtering_n_pcs_min=getattr(bulk_generator, "gep_filtering_n_pcs_min", None),
        gep_filtering_n_pcs_max=getattr(bulk_generator, "gep_filtering_n_pcs_max", None),
        gep_filtering_subgroup_pca_batches=(
            getattr(bulk_generator, "gep_filtering_subgroup_pca_batches", 0)
        ),
        preserve_existing_gep_pca_metadata=generated_bulk_gep_was_cached,
        filtering_space=filtering_space,
        n_base_values=n_base_values_for_distribution,
        n_base_assignment_file=n_base_assignment_file,
        sampled_sct_cell_id_file=getattr(
            bulk_generator, "sampled_sc_cell_id_file_path", None
        ),
        serial_sampling_seed_metadata=getattr(
            bulk_generator, "serial_sampling_seed_metadata", None
        ),
    )
    if rebuild_marker is not None:
        rebuild_marker.unlink()
    _publish_mixed_qc_and_manifest(
        dataset_name=dataset_name,
        params=params,
        config=config,
        gep_params=resolved_gep_filtering,
        gene_params=resolved_gene_filtering,
        filtering_space=filtering_space,
        bulk_generator=bulk_generator,
        generated_bulk_gep_fp=generated_bulk_gep_fp,
        generated_cell_fraction_fp=bulk_generator.generated_cell_fraction_fp,
        mixed_result_dir=mixed_result_dir,
        summary_path=summary_path,
        postprocess_outputs=postprocess_outputs,
    )

    return str(generated_bulk_gep_fp)


def _save_gep_distance_distribution(
    generated_file: str | Path,
    filtering_space: FixedGeneFilter,
    batch_size: int | None = None,
) -> Dict[str, str]:
    """Plot reference and final saved-profile distances in the filtering space."""
    if getattr(filtering_space, "uses_subgroup_reference", False):
        logging.info(
            "Skipping pooled GEP distance-distribution plots because reduced "
            "n_subgroup filtering uses batch-specific PCA spaces."
        )
        return {}
    filtering_space.result_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        suffix: filtering_space.result_dir / f"gep_filtering_distance_distribution.{suffix}"
        for suffix in ("png", "svg")
    }
    if all(path.is_file() for path in output_paths.values()):
        logging.info("GEP distance-distribution plots already exist; skipping recomputation.")
        return {
            f"gep_filtering_distance_plot_{suffix}": str(path)
            for suffix, path in output_paths.items()
        }

    import anndata as ad
    import matplotlib.pyplot as plt
    from scipy.sparse import issparse

    if batch_size is None:
        batch_size = _distance_plot_batch_size(len(filtering_space.filtering_genes))
    logging.info(
        "GEP distance-distribution batch size: %d profiles across %d genes.",
        batch_size,
        len(filtering_space.filtering_genes),
    )
    reference_distances = filtering_space.prepare_distance_reference()
    bulk = ad.read_h5ad(generated_file, backed="r")
    try:
        if bulk.var_names.tolist() != filtering_space.genes:
            raise ValueError("Accepted artifact gene order differs from the fixed gene list G.")
        if bulk.n_obs == 0:
            raise ValueError("Cannot plot GEP distances for an empty accepted dataset.")
        simulated_distances = np.empty(bulk.n_obs, dtype=np.float64)
        n_batches = (bulk.n_obs + batch_size - 1) // batch_size
        log_every = max(1, n_batches // 20)
        for batch_index, start in enumerate(range(0, bulk.n_obs, batch_size), start=1):
            stop = min(start + batch_size, bulk.n_obs)
            values = bulk.X[start:stop]
            values = values.toarray() if issparse(values) else np.asarray(values)
            values = np.asarray(values, dtype=np.float64)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Accepted artifact contains negative or non-finite log expression.")
            linear = np.expm1(values * np.log(2))
            output_profiles = pd.DataFrame(
                linear, columns=filtering_space.genes
            ).loc[:, filtering_space.filtering_genes]
            normalized = normalize_selected(
                output_profiles,
                filtering_space.filtering_genes,
                "Accepted profiles",
            )
            simulated_distances[start:stop] = filtering_space.distance_from_normalized(normalized)
            if batch_index % log_every == 0 or batch_index == n_batches:
                logging.info(
                    "GEP distance-distribution progress: %d/%d accepted profiles.",
                    stop,
                    bulk.n_obs,
                )
    finally:
        bulk.file.close()

    gep = filtering_space.gep
    lower, upper = gep.gep_filtering_quantile
    upper_cutoff = float(np.quantile(reference_distances, upper))
    lower_cutoff = (
        float(np.quantile(reference_distances, lower))
        if lower is not None and (gep.filtering_method != "mgep" or lower > 0) else None
    )
    bins = np.histogram_bin_edges(
        np.concatenate((reference_distances, simulated_distances)), bins=50
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    for distances, color, style, label in (
        (reference_distances, "#0072b2", "-", "Reference"),
        (simulated_distances, "#d55e00", "--", "Kept simulated"),
    ):
        density, _ = np.histogram(distances, bins=bins, density=True)
        ax.stairs(density, bins, color=color, linestyle=style, linewidth=1.6,
                  label=f"{label} (n={len(distances):,})")
    ax.axvline(upper_cutoff, color="black", linestyle=":", linewidth=1.5,
               label=f"Upper q={upper:g}: {upper_cutoff:.3g}")
    if lower_cutoff is not None:
        ax.axvline(lower_cutoff, color="#666666", linestyle=":", linewidth=1.5,
                   label=f"Lower q={lower:g}: {lower_cutoff:.3g}")
    if gep.filtering_method == "mgep":
        space_label, metric = "linear TPM", "L1"
    else:
        space_label = "PCA" if gep.filtering_in_pca_space else "log2(TPM + 1)"
        metric = "squared L2" if gep.filtering_method == "linear_mmd" else f"L{gep.norm_ord}"
    ax.set_xlabel(f"{metric} distance in {space_label} space")
    ax.set_ylabel("Density")
    ax.set_title(f"GEP filtering: {gep.filtering_method}")
    ax.legend(fontsize="small")
    fig.tight_layout()
    paths = {}
    try:
        for suffix in ("png", "svg"):
            output = output_paths[suffix]
            fig.savefig(output, dpi=300, bbox_inches="tight")
            paths[f"gep_filtering_distance_plot_{suffix}"] = str(output)
    finally:
        plt.close(fig)
    return paths


def _distance_plot_batch_size(n_genes: int) -> int:
    """Bound dense float64 work batches while avoiding tiny PCA transforms."""
    if n_genes <= 0:
        raise ValueError("Distance-plot batch sizing requires at least one gene.")
    target_bytes = 128 * 1024**2
    bytes_per_row = n_genes * np.dtype(np.float64).itemsize
    return max(256, min(2048, target_bytes // bytes_per_row))


def _save_estimated_dirichlet_alpha_from_pred_cell_props(
    pred_cell_prop_file_path: str | Path,
    cell_types: List[str],
    output_dir: str | Path,
    cancer_types: List[str] | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    alpha_hat = estimate_dirichlet_alpha_from_pred_cell_props(
        pred_cell_prop_file_path=pred_cell_prop_file_path,
        cell_types=cell_types,
        cancer_types=cancer_types,
    )
    alpha_df = pd.DataFrame(
        [{"cell_type": cell_type, "alpha": float(alpha_value)} for cell_type, alpha_value in alpha_hat.items()]
    )
    output_path = output_dir / "dirichlet_alpha_estimated_from_pred_cell_props.csv"
    alpha_df.to_csv(output_path, index=False, float_format="%.6f")
    return output_path


def _save_cancer_cell_fraction_distribution(
    dataset_name: str,
    cell_fraction_file_path: str | Path,
    output_dir: str | Path,
    plot_all_cell_types: bool = False,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    cell_fraction_file_path = Path(cell_fraction_file_path)
    if not cell_fraction_file_path.exists():
        raise FileNotFoundError(f"Cell fraction file not found: {cell_fraction_file_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cell_frac = pd.read_csv(cell_fraction_file_path, index_col=0)
    if "Cancer Cells" not in cell_frac.columns:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" is missing the "Cancer Cells" column in '
            f"{cell_fraction_file_path}."
        )

    cancer_frac = cell_frac.loc[:, "Cancer Cells"].astype(float).copy()
    summary_df = pd.DataFrame(
        [
            {
                "dataset_id": dataset_name,
                "cell_type": "Cancer Cells",
                "n_samples": int(cancer_frac.shape[0]),
                "mean": float(cancer_frac.mean()),
                "median": float(cancer_frac.median()),
                "std": float(cancer_frac.std(ddof=1)) if cancer_frac.shape[0] > 1 else 0.0,
                "min": float(cancer_frac.min()),
                "max": float(cancer_frac.max()),
                "p25": float(cancer_frac.quantile(0.25)),
                "p75": float(cancer_frac.quantile(0.75)),
                "p90": float(cancer_frac.quantile(0.90)),
            }
        ]
    )
    summary_df.to_csv(output_dir / "cancer_cell_fraction_summary.csv", index=False, float_format="%.6f")

    plt.figure(figsize=(6, 4))
    sns.histplot(cancer_frac, bins=min(40, max(10, cancer_frac.shape[0] // 20 or 10)), kde=True, color="#c44e52")
    plt.xlabel("Cancer Cells proportion")
    plt.ylabel("Sample count")
    plt.title(f"{dataset_name}: Cancer Cells proportion")
    plt.tight_layout()
    for suffix in ("png", "pdf"):
        plt.savefig(output_dir / f"cancer_cell_fraction_distribution.{suffix}", dpi=300, bbox_inches="tight")
    plt.close()

    if not plot_all_cell_types:
        return

    summary_rows: list[dict[str, Any]] = []
    for cell_type in cell_frac.columns.astype(str):
        if cell_type == "Cancer Cells":
            continue
        frac = cell_frac.loc[:, cell_type].astype(float).copy()
        summary_rows.append(
            {
                "dataset_id": dataset_name,
                "cell_type": cell_type,
                "n_samples": int(frac.shape[0]),
                "mean": float(frac.mean()),
                "median": float(frac.median()),
                "std": float(frac.std(ddof=1)) if frac.shape[0] > 1 else 0.0,
                "min": float(frac.min()),
                "max": float(frac.max()),
                "p25": float(frac.quantile(0.25)),
                "p75": float(frac.quantile(0.75)),
                "p90": float(frac.quantile(0.90)),
            }
        )

        plt.figure(figsize=(6, 4))
        sns.histplot(frac, bins=min(40, max(10, frac.shape[0] // 20 or 10)), kde=True, color="#4c78a8")
        plt.xlabel(f"{cell_type} proportion")
        plt.ylabel("Sample count")
        plt.title(f"{dataset_name}: {cell_type} proportion")
        plt.tight_layout()
        safe_cell_type = _safe_filename(cell_type)
        for suffix in ("png", "pdf"):
            plt.savefig(
                output_dir / f"{safe_cell_type}_fraction_distribution.{suffix}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close()

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            output_dir / "cell_fraction_summary_all_cell_types.csv",
            index=False,
            float_format="%.6f",
        )


def _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp: str | Path, dataset_name: str) -> Path:
    return Path(generated_bulk_gep_fp).parent / dataset_name


def _comparison_pca_runs_match(
    runs: Any,
    sample_counts: Tuple[int, ...],
    solver: str,
    artifact_subdir: str,
    gene_params: ResolvedGeneFilteringParams,
    generated_file: str | Path,
) -> bool:
    if not isinstance(runs, list) or len(runs) != len(sample_counts):
        return False
    runs_by_count = {}
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("sample_count"), int):
            return False
        runs_by_count[run["sample_count"]] = run
    for count in sample_counts:
        run = runs_by_count.get(count)
        if not run or not run.get("pca_model_file"):
            return False
        expected_solver = _comparison_pca_solver(count, solver)
        expected_dir = (
            f"{artifact_subdir}_randomized"
            if expected_solver == "randomized" else artifact_subdir
        )
        if Path(run["pca_model_file"]).parent.name != expected_dir:
            return False
        if expected_solver == "randomized":
            metadata_path = Path(run["pca_model_file"]).with_suffix(".metadata.json")
            try:
                identity = json.loads(metadata_path.read_text(encoding="utf-8"))["identity"]
                generated_stat = Path(generated_file).stat()
            except (OSError, ValueError, KeyError, TypeError):
                return False
            expected_settings = {
                "comparison_pca_solver": RANDOMIZED_PCA_VERSION,
                "randomized_pca_oversamples": RANDOMIZED_PCA_OVERSAMPLES,
                "randomized_pca_power_iterations": RANDOMIZED_PCA_POWER_ITERATIONS,
                "pca_sample_seed": gene_params.pca_sample_seed,
                "incremental_pca_batch_size": gene_params.incremental_pca_batch_size,
                "comparison_components": gene_params.pca_n_components,
                "generated_file": str(Path(generated_file).resolve()),
                "generated_file_size": generated_stat.st_size,
                "generated_file_mtime_ns": generated_stat.st_mtime_ns,
            }
            if not isinstance(identity, dict) or any(
                identity.get(key) != value for key, value in expected_settings.items()
            ):
                return False
    return True


def _load_completed_mixed_summary(
    dataset_name: str,
    generated_bulk_gep_fp: str | Path,
    generated_cell_fraction_fp: str | Path,
    filtering_space: FixedGeneFilter,
    n_samples: int,
    gene_filtering: ResolvedGeneFilteringParams,
    n_base_values: List[int] | None,
) -> Dict[str, Any] | None:
    """Return a matching completed-run summary when all recorded outputs exist."""
    summary_path = (
        _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
        / "mixed_dataset_summary.json"
    )
    if _post_gep_rebuild_marker_path(summary_path.parent).exists():
        return None
    if not Path(generated_bulk_gep_fp).is_file() or not Path(generated_cell_fraction_fp).is_file():
        return None
    try:
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

    if (
        summary.get("status") == "post_gep_quantile_rebuild_in_progress"
        or summary.get("dataset_type") != "Mixed"
        or summary.get("generated_bulk_gep_file") != str(generated_bulk_gep_fp)
        or summary.get("generated_cell_fraction_file") != str(generated_cell_fraction_fp)
        or summary.get("generated_n_samples") != n_samples
        or summary.get("filtering_cache_identity") != identity_hash(filtering_space.identity)
        or summary.get("gene_filtering_enabled") != gene_filtering.enabled
        or summary.get("gene_filtering_type") != (
            gene_filtering.filtering_type if gene_filtering.enabled else None
        )
    ):
        return None

    if (
        gene_filtering.enabled
        and "quantile_range" in gene_filtering.filtering_type
    ):
        quantile_filter = summary.get("post_gep_gene_quantile_filter") or {}
        if quantile_filter.get("quantile_range") != list(gene_filtering.quantile_range or []):
            return None
        recorded_filtered = summary.get("filtered_bulk_gep_file")
        expected_filtered = _build_filtered_h5ad_path(
            generated_bulk_gep_fp, gene_filtering.filtering_type,
            getattr(gene_filtering, "filtered_dataset_postfix", None),
        )
        if not recorded_filtered or Path(recorded_filtered).resolve() != expected_filtered.resolve():
            return None
    if n_base_values is not None and len(n_base_values) >= 2:
        if summary.get("n_base_distribution_file") is None:
            return None
    if gene_filtering.plot_pca:
        if not (
            summary.get("pca_plot_file")
            or summary.get("pca_runs")
        ):
            return None
        comparison_solver = getattr(gene_filtering, "comparison_pca_solver", "auto")
        sample_counts = _effective_pca_sample_counts(
            n_samples, getattr(gene_filtering, "n_sample_for_pca", None),
            comparison_solver,
        )
        if sample_counts is not None and not _comparison_pca_runs_match(
            summary.get("pca_runs"), sample_counts, comparison_solver,
            "pca_by_sample_count", gene_filtering, generated_bulk_gep_fp,
        ):
            return None
        if (
            gene_filtering.enabled
            and "quantile_range" in gene_filtering.filtering_type
            and not (
                summary.get("post_gep_quantile_pca_plot_file")
                or summary.get("post_gep_quantile_pca_runs")
            )
        ):
            return None
        if (
            sample_counts is not None
            and gene_filtering.enabled
            and "quantile_range" in gene_filtering.filtering_type
            and not _comparison_pca_runs_match(
                summary.get("post_gep_quantile_pca_runs"), sample_counts,
                comparison_solver, "post_gep_quantile_all_tcga_pca_by_sample_count",
                gene_filtering, summary["filtered_bulk_gep_file"],
            )
        ):
            return None

    path_fields = (
        "generated_bulk_gep_file",
        "generated_cell_fraction_file",
        "filtered_bulk_gep_file",
        "gene_list_file",
        "fixed_gene_list_file",
        "full_gene_corr_with_cell_fraction_file",
        "pca_model_file",
        "pca_data_file",
        "pca_plot_file",
        "pca_gene_loadings_PC1_file",
        "post_gep_quantile_pca_model_file",
        "post_gep_quantile_pca_data_file",
        "post_gep_quantile_pca_plot_file",
        "gep_filtering_distance_plot_png",
        "gep_filtering_distance_plot_svg",
        "n_base_distribution_file",
    )
    recorded_paths = [
        summary.get(key)
        for key in path_fields
        if summary.get(key) not in (None, "")
    ]
    for collection_name in ("pca_runs", "post_gep_quantile_pca_runs"):
        for run in summary.get(collection_name, []):
            recorded_paths.extend(
                value
                for key, value in run.items()
                if key.endswith("_file") or key.endswith("_plot_file")
                if value not in (None, "")
            )
    quantile_filter = summary.get("post_gep_gene_quantile_filter") or {}
    recorded_paths.extend(
        value
        for key, value in quantile_filter.items()
        if key.endswith("_file") and value not in (None, "")
    )
    if any(not Path(path).is_file() for path in recorded_paths):
        return None
    return summary


def _calculate_full_gene_cell_prop_correlation(
    generated_bulk_gep_fp: str | Path,
    result_file_path: str | Path,
) -> Path:
    result_file_path = Path(result_file_path)
    if result_file_path.exists():
        return result_file_path
    check_dir(result_file_path.parent)

    bulk_obj = _wf().ReadH5AD(generated_bulk_gep_fp)
    gene_exp = bulk_obj.get_df(convert_to_tpm=True)
    cell_frac = bulk_obj.get_cell_fraction()
    if gene_exp.shape[0] < 2 or gene_exp.shape[1] == 0:
        raise ValueError("At least two Mixed samples and one gene are required to calculate correlations.")
    if cell_frac.shape[1] == 0:
        raise ValueError("At least one cell type is required to calculate gene/cell-fraction correlations.")
    if not gene_exp.index.isin(cell_frac.index).all():
        raise ValueError("Mixed expression samples and cell-fraction samples do not match.")
    cell_frac = cell_frac.loc[gene_exp.index]
    cal_corr_gene_exp_with_cell_frac(
        gene_exp=gene_exp,
        cell_frac=cell_frac,
        result_file_path=result_file_path,
    )
    return result_file_path


def _post_gep_rebuild_artifacts(
    dataset_name: str, output: Path, filtering_space: FixedGeneFilter,
) -> List[Path]:
    """Find only artifacts owned by the post-GEP quantile workflow."""
    return _wf()._collect_post_gep_rebuild_artifacts(
        dataset_name, output, filtering_space, safe_filename=_safe_filename,
        fixed_filter_type=_wf().FixedGeneFilter,
    )


def _prepare_post_gep_quantile_rebuild(
    dataset_name: str,
    generated_file: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
) -> Path | None:
    """Archive old derived outputs after explicit removal of the filtered H5AD."""
    return _wf()._prepare_post_gep_rebuild(
        dataset_name, generated_file, gene_params, filtering_space,
        collect_artifacts=_wf()._post_gep_rebuild_artifacts,
        marker_path=_post_gep_rebuild_marker_path,
        filtered_path=_build_filtered_h5ad_path,
        write_json=_write_json_atomically,
        hash_identity=identity_hash,
    )


def _post_gep_gene_quantile_filter(
    generated_file: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
    cached_refilter_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Filter accepted profiles by per-gene D1 quantiles and renormalize."""
    return _wf()._filter_post_gep_quantiles(
        generated_file, gene_params, filtering_space, cached_refilter_metadata,
        quantile_selector=_wf().get_gene_list_filtered_by_quantile_range,
        marker_path=_post_gep_rebuild_marker_path,
        read_gene_list=_wf()._read_gene_list_file,
        hash_identity=identity_hash,
        filtered_path=_build_filtered_h5ad_path,
        validate_artifact=validate_metadata,
        normalize_profiles=normalize_selected,
        transform_log=log2_transform,
        write_artifact_metadata=write_metadata,
    )


def _plot_post_gep_gene_quantile_pca(
    dataset_name: str,
    filtered_file: str | Path,
    genes: List[str],
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
    filtered_identity_hash: str,
) -> Dict[str, Any]:
    """Plot a fresh Mixed-versus-TCGA PCA on the post-filter gene universe."""
    import anndata as ad
    from scipy.sparse import issparse

    filtered_file = Path(filtered_file)
    bulk_backed = ad.read_h5ad(filtered_file, backed="r")
    try:
        if bulk_backed.var_names.tolist() != genes:
            raise ValueError("Post-GEP PCA input gene order differs from G2.")
        if bulk_backed.obs_names.has_duplicates:
            raise ValueError("Post-GEP PCA input contains duplicate Mixed sample IDs.")
        n_samples = bulk_backed.n_obs
    finally:
        bulk_backed.file.close()

    full_reference_log = _load_full_comparison_reference_log(filtering_space, genes)
    resolved_reference_ids = filtering_space.reference_log.index
    if not full_reference_log.index.is_unique:
        raise ValueError("TCGA comparison reference contains duplicate sample IDs.")
    missing_reference_ids = resolved_reference_ids.difference(full_reference_log.index)
    if len(missing_reference_ids):
        raise ValueError(
            "TCGA comparison reference is missing samples from the resolved "
            f"filtering cohort: {missing_reference_ids[:5].tolist()}."
        )
    reference_log = full_reference_log
    selected_types = (
        getattr(filtering_space.gep, "filtering_ref_types", None)
        if filtering_space.gep.enabled else None
    )
    if selected_types:
        selected_label = f"TCGA selected ({', '.join(selected_types)})"
        reference_colors = np.where(
            reference_log.index.isin(resolved_reference_ids), selected_label, "TCGA other"
        )
    else:
        reference_colors = np.full(len(reference_log), "TCGA")
    n_components = int(gene_params.pca_n_components)
    if len(genes) < n_components:
        raise ValueError(
            f"Post-GEP PCA needs at least {n_components} retained genes; "
            f"found {len(genes)}."
        )
    if n_samples + len(reference_log) < n_components:
        raise ValueError(
            "Post-GEP PCA has too few combined Mixed and TCGA samples for "
            f"{n_components} components."
        )

    sample_counts = _effective_pca_sample_counts(
        n_samples, gene_params.n_sample_for_pca,
        getattr(gene_params, "comparison_pca_solver", "auto"),
    )
    if sample_counts is not None:
        pca_runs = _run_sample_count_pca(
            filtered_file,
            reference_log,
            genes,
            dataset_name,
            filtering_space.result_dir,
            gene_params,
            simulated_is_normalized_log=True,
            sample_counts=sample_counts,
            artifact_subdir="post_gep_quantile_all_tcga_pca_by_sample_count",
            reference_color_code=reference_colors,
        )
        result: Dict[str, Any] = {
            "post_gep_quantile_pca_runs": pca_runs,
        }
        if len(pca_runs) == 1:
            result.update(
                post_gep_quantile_pca_model_file=pca_runs[0]["pca_model_file"],
                post_gep_quantile_pca_data_file=pca_runs[0]["pca_data_file"],
                post_gep_quantile_pca_plot_file=pca_runs[0]["pca_plot_file"],
            )
        return result

    bulk = ad.read_h5ad(filtered_file)
    values = bulk.X.toarray() if issparse(bulk.X) else np.asarray(bulk.X)
    bulk_log = pd.DataFrame(values, index=bulk.obs_names, columns=bulk.var_names)
    if not np.isfinite(values).all():
        raise ValueError("Post-GEP PCA input contains non-finite expression values.")

    result_dir = filtering_space.result_dir
    model = result_dir / f"comparison_pca_{n_components}_post_gep_quantile_range_all_tcga.joblib"
    coordinates = result_dir / f"comparison_pca_{n_components}_post_gep_quantile_range_all_tcga.csv"
    metadata_path = model.with_suffix(".metadata.json")
    postfix = f"{filtering_space.workflow_version}_post_gep_quantile_range_all_tcga"
    figure = result_dir / f"{dataset_name}_PCA_with_TCGA_{postfix}_PC0_PC1.png"

    reference_hash = identity_hash(
        pd.util.hash_pandas_object(reference_log, index=True).astype(str).tolist()
    )
    bulk_hash = identity_hash(
        pd.util.hash_pandas_object(bulk_log, index=True).tolist()
    )
    filtered_stat = filtered_file.stat()
    pca_identity = {
        "model_scope": "post-gep-quantile-full-reference-and-mixed",
        "filtering_identity": filtering_space.identity,
        "filtered_gene_quantile_identity": filtered_identity_hash,
        "filtered_bulk_file": str(filtered_file.resolve()),
        "filtered_bulk_size": filtered_stat.st_size,
        "filtered_bulk_mtime_ns": filtered_stat.st_mtime_ns,
        "filtered_bulk_hash": bulk_hash,
        "ordered_genes": genes,
        "gene_list_hash": identity_hash(genes),
        "reference_hash": reference_hash,
        "reference_color_hash": identity_hash(reference_colors.tolist()),
        "comparison_components": n_components,
        "normalization_version": "subset-row-sum-1e6-log2p1-v1",
    }
    artifacts = (model, coordinates, metadata_path, figure)
    if any(path.exists() for path in artifacts):
        validate_metadata(metadata_path, pca_identity)
        if not all(path.is_file() for path in artifacts):
            raise ValueError(
                f"Incomplete post-GEP PCA artifacts under {result_dir}; "
                "use a fresh dataset output directory."
            )
        cached_model = load(model)
        cached_coordinates = pd.read_csv(coordinates, index_col=0)
        expected_rows = len(bulk_log) + len(reference_log)
        if (
            cached_model.n_features_in_ != len(genes)
            or len(cached_coordinates) != expected_rows
        ):
            raise ValueError(
                f"Incompatible post-GEP PCA artifacts under {result_dir}; "
                "use a fresh dataset output directory."
            )

    _wf().filtering_by_gene_list_and_pca_plot(
        bulk_log,
        reference_log,
        genes,
        str(result_dir),
        dataset_name,
        n_components=n_components,
        pca_model_name_postfix=postfix,
        pca_model_file_path=str(model),
        pca_data_file_path=str(coordinates),
        figsize=gene_params.pca_figsize,
        if_plot_pca=True,
        normalized_log_inputs=True,
        reference_color_code=reference_colors,
    )
    if not all(path.is_file() for path in (model, coordinates, figure)):
        raise RuntimeError(
            f"Post-GEP PCA artifacts were not written under {result_dir}."
        )
    write_metadata(metadata_path, pca_identity)
    return {
        "post_gep_quantile_pca_model_file": str(model),
        "post_gep_quantile_pca_data_file": str(coordinates),
        "post_gep_quantile_pca_plot_file": str(figure),
        "post_gep_quantile_pca_runs": [],
    }


def _effective_pca_sample_counts(
    n_samples: int,
    configured_counts: Tuple[int, ...] | None,
    solver: str = "auto",
) -> Tuple[int, ...] | None:
    if configured_counts is not None:
        return configured_counts
    if solver in ("randomized", "incremental") or n_samples > _wf().AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD:
        return (n_samples,)
    return None


def _comparison_pca_solver(sample_count: int, requested: str) -> str:
    if requested == "auto":
        return (
            "randomized" if sample_count > _wf().AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD
            else "incremental"
        )
    return requested


def _iter_sampled_pca_batches(
    bulk,
    selected_rows: np.ndarray,
    reference_log: pd.DataFrame,
    gene_indices: np.ndarray,
    genes: List[str],
    batch_size: int,
    n_components: int,
    simulated_is_normalized_log: bool,
):
    n_simulated = len(selected_rows)
    n_reference = len(reference_log)
    for start, stop in _pca_batch_slices(
        n_simulated + n_reference, batch_size, n_components
    ):
        pieces = []
        if start < n_simulated:
            sim_stop = min(stop, n_simulated)
            rows = selected_rows[start:sim_stop]
            if len(rows) and rows[-1] - rows[0] + 1 == len(rows):
                values = bulk.X[int(rows[0]):int(rows[-1]) + 1, :]
            else:
                values = bulk.X[rows, :]
            values = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
            values = np.asarray(values[:, gene_indices], dtype=np.float32)
            if not simulated_is_normalized_log:
                linear = np.expm1(values * np.float32(np.log(2.0)))
                normalized = normalize_selected(
                    pd.DataFrame(linear, columns=genes),
                    genes,
                    "Sampled comparison bulk",
                )
                values = np.log2(normalized.to_numpy(dtype=np.float32) + 1.0)
            pieces.append(values)
        if stop > n_simulated:
            ref_start = max(start, n_simulated) - n_simulated
            ref_stop = stop - n_simulated
            pieces.append(
                reference_log.iloc[ref_start:ref_stop].to_numpy(dtype=np.float32)
            )
        batch = pieces[0] if len(pieces) == 1 else np.vstack(pieces)
        if batch.shape[1] != len(genes):
            raise ValueError("PCA batch gene count differs from the selected gene list.")
        if (
            batch.shape[0] + n_components + 1
        ) * batch.shape[1] > np.iinfo(np.int32).max:
            raise ValueError(
                "IncrementalPCA batch exceeds the installed LAPACK integer indexing "
                "limit. Reduce incremental_pca_batch_size."
            )
        if not np.isfinite(batch).all():
            raise ValueError("PCA input contains non-finite values.")
        yield start, stop, batch


def _run_sample_count_pca(
    generated_file: str | Path,
    reference_log: pd.DataFrame,
    genes: List[str],
    dataset_name: str,
    result_dir: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    *,
    simulated_is_normalized_log: bool,
    sample_counts: Tuple[int, ...] | None = None,
    artifact_subdir: str = "pca_by_sample_count",
    reference_color_code: np.ndarray | None = None,
) -> List[Dict[str, str | int]]:
    threads = getattr(gene_params, "comparison_pca_threads", 4)
    with threadpool_limits(limits=threads):
        return _run_sample_count_pca_impl(
            generated_file, reference_log, genes, dataset_name, result_dir, gene_params,
            simulated_is_normalized_log=simulated_is_normalized_log,
            sample_counts=sample_counts,
            artifact_subdir=artifact_subdir,
            reference_color_code=reference_color_code,
        )


def _run_sample_count_pca_impl(
    generated_file: str | Path,
    reference_log: pd.DataFrame,
    genes: List[str],
    dataset_name: str,
    result_dir: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    *,
    simulated_is_normalized_log: bool,
    sample_counts: Tuple[int, ...] | None = None,
    artifact_subdir: str = "pca_by_sample_count",
    reference_color_code: np.ndarray | None = None,
) -> List[Dict[str, str | int]]:
    import anndata as ad
    from sklearn.decomposition import IncrementalPCA

    sample_counts = (
        gene_params.n_sample_for_pca if sample_counts is None else sample_counts
    )
    if sample_counts is None:
        raise ValueError("IncrementalPCA requires at least one simulated sample count.")
    generated_file = Path(generated_file)
    generated_stat = generated_file.stat()
    bulk = ad.read_h5ad(generated_file, backed="r")
    try:
        if not bulk.obs_names.is_unique:
            raise ValueError("Generated PCA input contains duplicate sample IDs.")
        if not bulk.var_names.is_unique:
            raise ValueError("Generated PCA input contains duplicate gene names.")
        gene_positions = pd.Index(bulk.var_names).get_indexer(genes)
        if np.any(gene_positions < 0):
            missing = [gene for gene, pos in zip(genes, gene_positions) if pos < 0]
            raise ValueError(f"Generated PCA input is missing selected genes: {missing[:5]}.")
        if not reference_log.columns.equals(pd.Index(genes)):
            reference_log = reference_log.loc[:, genes]
        if len(reference_log) < gene_params.pca_n_components:
            raise ValueError("TCGA reference has too few samples for the requested PCA components.")
        oversized = [
            count for count in sample_counts
            if count > bulk.n_obs
        ]
        if oversized:
            raise ValueError(
                f'"n_sample_for_pca" values {oversized} exceed the generated dataset '
                f"sample count ({bulk.n_obs}) for {dataset_name!r}."
            )

        selections = _nested_pca_sample_indices(
            bulk.n_obs,
            sample_counts,
            gene_params.pca_sample_seed,
        )
        pca_runs = []
        reference_hash = identity_hash(
            pd.util.hash_pandas_object(reference_log, index=True).astype(str).tolist()
        )
        sample_names = pd.Index(bulk.obs_names)
        for sample_count in sample_counts:
            solver = _comparison_pca_solver(
                sample_count, getattr(gene_params, "comparison_pca_solver", "auto")
            )
            pca_dir = Path(result_dir) / (
                f"{artifact_subdir}_randomized" if solver == "randomized" else artifact_subdir
            )
            pca_dir.mkdir(parents=True, exist_ok=True)
            logging.info(
                "Comparison PCA for %s: solver=%s, samples=%d, reference=%d, threads=%d.",
                dataset_name, solver, sample_count, len(reference_log),
                getattr(gene_params, "comparison_pca_threads", 4),
            )
            selected_rows = selections[sample_count]
            selected_ids = sample_names.take(selected_rows).astype(str).tolist()
            model_path = pca_dir / (
                f"comparison_pca_{gene_params.pca_n_components}_n{sample_count}.joblib"
            )
            coordinates_path = pca_dir / (
                f"comparison_pca_{gene_params.pca_n_components}_n{sample_count}.csv"
            )
            metadata_path = model_path.with_suffix(".metadata.json")
            dataset_filename = _safe_filename(dataset_name)
            figure_path = pca_dir / (
                f"{dataset_filename}_PCA_with_TCGA_{_wf().FixedGeneFilter.workflow_version}_"
                f"n{sample_count}_PC0_PC1.png"
            )
            identity = {
                "workflow_version": _wf().FixedGeneFilter.workflow_version,
                "model_scope": "sampled-joint-reference-and-simulated-diagnostic",
                "ordered_genes": genes,
                "gene_list_hash": identity_hash(genes),
                "reference_hash": reference_hash,
                "generated_file": str(generated_file.resolve()),
                "generated_file_size": generated_stat.st_size,
                "generated_file_mtime_ns": generated_stat.st_mtime_ns,
                "sample_count": sample_count,
                "selected_sample_ids_hash": identity_hash(selected_ids),
                "pca_sample_seed": gene_params.pca_sample_seed,
                "incremental_pca_batch_size": gene_params.incremental_pca_batch_size,
                "comparison_components": gene_params.pca_n_components,
            }
            if solver == "randomized":
                identity["comparison_pca_solver"] = RANDOMIZED_PCA_VERSION
                identity["randomized_pca_oversamples"] = RANDOMIZED_PCA_OVERSAMPLES
                identity["randomized_pca_power_iterations"] = RANDOMIZED_PCA_POWER_ITERATIONS
            if reference_color_code is not None:
                identity["reference_color_hash"] = identity_hash(
                    np.asarray(reference_color_code).tolist()
                )
            if any(path.exists() for path in (model_path, coordinates_path, metadata_path)):
                validate_metadata(metadata_path, identity)
                if not model_path.is_file() or not coordinates_path.is_file():
                    raise ValueError(
                        f"Incomplete sampled PCA artifacts under {pca_dir}; "
                        "use a fresh dataset output directory."
                    )
                pca = load(model_path)
                coordinates = pd.read_csv(coordinates_path, index_col=0)
                if (
                    pca.n_features_in_ != len(genes)
                    or len(coordinates) != sample_count + len(reference_log)
                ):
                    raise ValueError(
                        f"Incompatible sampled PCA artifacts under {pca_dir}; "
                        "use a fresh dataset output directory."
                    )
            else:
                batch_args = (
                    bulk,
                    selected_rows,
                    reference_log,
                    gene_positions,
                    genes,
                    gene_params.incremental_pca_batch_size,
                    gene_params.pca_n_components,
                    simulated_is_normalized_log,
                )
                if solver == "randomized":
                    pca = _wf().fit_streaming_comparison_pca(
                        lambda: _iter_sampled_pca_batches(*batch_args),
                        n_samples=sample_count + len(reference_log),
                        n_features=len(genes),
                        n_components=gene_params.pca_n_components,
                        seed=gene_params.pca_sample_seed,
                    )
                elif solver == "incremental":
                    pca = IncrementalPCA(
                        n_components=gene_params.pca_n_components,
                        batch_size=gene_params.incremental_pca_batch_size,
                    )
                    total_rows = sample_count + len(reference_log)
                    for _, stop, batch in _iter_sampled_pca_batches(*batch_args):
                        pca.partial_fit(batch)
                        logging.info(
                            "Comparison PCA incremental fit: %d/%d samples.", stop, total_rows
                        )
                else:
                    raise ValueError(f"Unsupported comparison PCA solver: {solver!r}.")

                n_saved_components = min(3, gene_params.pca_n_components)
                simulated_scores = np.empty(
                    (sample_count, n_saved_components), dtype=np.float32
                )
                reference_scores = np.empty(
                    (len(reference_log), n_saved_components), dtype=np.float32
                )
                for start, stop, batch in _iter_sampled_pca_batches(*batch_args):
                    scores = pca.transform(batch)[:, :n_saved_components]
                    logging.info(
                        "Comparison PCA projection: %d/%d samples.",
                        stop, sample_count + len(reference_log),
                    )
                    sim_stop = min(stop, sample_count)
                    if start < sim_stop:
                        simulated_scores[start:sim_stop] = scores[:sim_stop - start]
                    if stop > sample_count:
                        ref_start = max(start, sample_count) - sample_count
                        ref_stop = stop - sample_count
                        score_start = max(0, sample_count - start)
                        reference_scores[ref_start:ref_stop] = scores[score_start:]

                columns = [f"PC{i + 1}" for i in range(n_saved_components)]
                coordinates = pd.concat(
                    [
                        pd.DataFrame(simulated_scores, index=selected_ids, columns=columns),
                        pd.DataFrame(
                            reference_scores, index=reference_log.index, columns=columns
                        ),
                    ]
                )
                coordinates.to_csv(coordinates_path)
                dump(pca, model_path)

            loading_paths = _export_pca_gene_loadings(pca, genes, model_path)
            plot_data, color_code = _comparison_plot_inputs(
                coordinates, sample_count, dataset_name, reference_color_code
            )
            _wf().plot_pca(
                data=plot_data,
                figsize=gene_params.pca_figsize,
                result_fp=str(
                    pca_dir / (
                        f"{dataset_filename}_PCA_with_TCGA_"
                        f"{_wf().FixedGeneFilter.workflow_version}_n{sample_count}.png"
                    )
                ),
                color_code=color_code,
                explained_variance_ratio=pca.explained_variance_ratio_,
            )
            if not figure_path.is_file():
                raise RuntimeError(f"Sample-count PCA figure was not written: {figure_path}")
            write_metadata(metadata_path, identity)
            pca_runs.append(
                {
                    "sample_count": sample_count,
                    "pca_model_file": str(model_path),
                    "pca_data_file": str(coordinates_path),
                    "pca_plot_file": str(figure_path),
                    "pca_gene_loadings_PC1_file": loading_paths["pca_gene_loadings_PC1_file"],
                }
            )
        return pca_runs
    finally:
        bulk.file.close()


def _load_full_comparison_reference_log(
    filtering_space: FixedGeneFilter, genes: List[str]
) -> pd.DataFrame:
    reference_type = (
        filtering_space.gep.ref_exp_type if filtering_space.gep.enabled else "TPM"
    )
    reference = _wf().ReadExp(
        str(filtering_space.reference_file), exp_type=reference_type or "TPM"
    ).exp
    if reference_type == "log_space":
        values = reference.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Reference contains negative or non-finite log expression.")
        reference = pd.DataFrame(
            np.expm1(values * np.log(2)),
            index=reference.index,
            columns=reference.columns,
        )
    missing = [gene for gene in genes if gene not in reference.columns]
    if missing:
        raise ValueError(f"Comparison reference is missing selected genes: {missing[:5]}.")
    normalized = normalize_selected(reference.loc[:, genes], genes, "Comparison reference")
    return pd.DataFrame(
        np.log2(normalized.to_numpy(dtype=np.float32) + 1.0),
        index=reference.index,
        columns=genes,
    )


def _prepare_fixed_gene_filter(dataset_name, sct_file, cell_types, gep, gene, config, result_dir):
    reference_file = gep.reference_file if gep.enabled else gene.reference_file
    reference_type = gep.ref_exp_type if gep.enabled else "TPM"
    reference = _wf().ReadExp(str(reference_file), exp_type=reference_type).exp
    if reference_type == "log_space":
        values = reference.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Reference contains negative or non-finite log expression.")
        reference = pd.DataFrame(np.expm1(values * np.log(2)), index=reference.index,
                                 columns=reference.columns)
    reference_subset = gep.filtering_ref_types if gep.enabled else None
    mapping = None
    if reference_subset:
        mapping = pd.read_csv(config.tcga2cancer_type_file_path, index_col=0)
        sample_ids = mapping.index[mapping["cancer_type"].isin(reference_subset)]
        reference = reference.loc[reference.index.isin(sample_ids)].copy()
        if reference.empty:
            raise ValueError(f'No reference samples match filtering_ref_types for "{dataset_name}".')
    if reference.empty:
        raise ValueError("Filtering reference has no samples.")
    reference_cancer_types = None
    if gep.n_subgroup is not None:
        if mapping is None:
            mapping = pd.read_csv(config.tcga2cancer_type_file_path, index_col=0)
        if "cancer_type" not in mapping.columns:
            raise ValueError(
                '"tcga2cancer_type_file_path" must contain a "cancer_type" column '
                f'for Mixed dataset "{dataset_name}".'
            )
        if mapping.index.has_duplicates:
            raise ValueError(
                '"tcga2cancer_type_file_path" contains duplicate sample IDs; '
                "cancer-type-specific subgroup sampling requires one type per sample."
            )
        reference_cancer_types = mapping["cancer_type"].reindex(reference.index)
        if reference_cancer_types.isna().any():
            missing = reference_cancer_types.index[
                reference_cancer_types.isna()
            ].tolist()
            raise ValueError(
                "Cancer-type mapping is missing eligible GEP reference samples: "
                f"{missing[:5]}."
            )
        reference_cancer_types = reference_cancer_types.astype(str)
    platform_blacklist_metadata = {}
    if getattr(gene, "exclude_platform_blacklist", False):
        kept_reference_genes = [
            gene_name
            for gene_name in reference.columns
            if not PLATFORM_BLACKLIST_PATTERN.search(str(gene_name))
        ]
        removed_blacklist_count = len(reference.columns) - len(kept_reference_genes)
        if not kept_reference_genes:
            raise ValueError(
                f'Filtering reference for Mixed dataset "{dataset_name}" has no genes '
                "remaining after excluding platform blacklist genes."
            )
        reference = normalize_selected(reference, kept_reference_genes, "Reference")
        platform_blacklist_metadata = {
            "exclude_platform_blacklist": True,
            "platform_blacklist_pattern": PLATFORM_BLACKLIST_PATTERN.pattern,
            "platform_blacklist_removed_n_genes": removed_blacklist_count,
        }
        logging.info(
            'Mixed dataset "%s": excluded %d platform-blacklist genes from the '
            "filtering reference and renormalized %d remaining genes to linear TPM.",
            dataset_name,
            removed_blacklist_count,
            len(kept_reference_genes),
        )
    variance_metadata = {}
    variance_table = None
    threshold = gene.reference_variance_threshold
    eligible_reference_genes = reference.columns.tolist()
    if threshold is not None:
        variances, keep = reference_variance_mask(reference, threshold)
        eligible_reference_genes = variances.index[keep].tolist()
        variance_metadata = {
            "reference_variance_threshold": threshold,
            "reference_variance_space": "linear-TPM",
            "reference_variance_ddof": 0,
            "reference_variance_scope": "reference",
            "reference_variance_n_samples": len(reference),
            "reference_variance_input_n_genes": len(variances),
            "reference_variance_removed_n_genes": int((~keep).sum()),
        }
        variance_table = pd.DataFrame({"variance_TPM2": variances, "variance_pass": keep})
        logging.info("Reference variance > %.3g TPM^2: kept %d/%d genes (%s).",
                     threshold, int(keep.sum()), len(keep), variance_metadata["reference_variance_scope"])
    sct_reader = _wf().ReadH5AD(sct_file, backed="r")
    try:
        sct_genes = sct_reader.get_h5ad().var_names.tolist()
    finally:
        sct_reader.get_h5ad().file.close()
    output_marker_genes = list(getattr(gene, "output_marker_genes", ()) or ())
    sct_gene_set = set(sct_genes)
    reference_gene_set = set(reference.columns)
    available_output_marker_genes = [
        marker
        for marker in output_marker_genes
        if marker in sct_gene_set and marker in reference_gene_set
    ]
    missing_output_marker_genes = [
        marker
        for marker in output_marker_genes
        if marker not in sct_gene_set or marker not in reference_gene_set
    ]
    if missing_output_marker_genes:
        logging.warning(
            'Mixed dataset "%s": %d output-retained marker genes are not shared '
            "by the SCT and filtering reference and will be omitted: %s",
            dataset_name,
            len(missing_output_marker_genes),
            missing_output_marker_genes,
        )
    if available_output_marker_genes:
        logging.info(
            'Mixed dataset "%s": adding %d available output-retained marker genes to the '
            "output gene set without changing the GEP-filtering feature set.",
            dataset_name,
            len(available_output_marker_genes),
        )
    supplied_genes = None
    correlations = None
    correlation_file = None
    if gene.enabled and gene.high_corr_gene_file:
        supplied_genes = _wf()._read_gene_list_file(gene.high_corr_gene_file)
    elif gene.enabled:
        source = config._generated_mixed_outputs.get(gene.correlation_reference_dataset)
        if source is None:
            raise ValueError(
                f'Gene-correlation source "{gene.correlation_reference_dataset}" '
                "has not been generated before its target."
            )
        correlation_file = source.get("full_gene_corr_with_cell_fraction_file")
        if correlation_file is None or not Path(correlation_file).exists():
            raise ValueError(
                f'Gene-correlation source "{gene.correlation_reference_dataset}" has no '
                'full_gene_corr_with_cell_fraction.csv. Set '
                'calculate_gene_cell_prop_correlation: true and run the source first.'
            )
        correlations = pd.read_csv(correlation_file, index_col=0)
    filtering_genes, shared_count = select_fixed_genes(
        sct_genes, eligible_reference_genes, cell_types, supplied_genes=supplied_genes,
        correlations=correlations, corr_threshold=gene.corr_threshold, n_gene_max=gene.n_gene_max,
    )
    genes = sorted(set(filtering_genes).union(available_output_marker_genes))
    space = _wf().FixedGeneFilter(
        genes, reference, reference_file, reference_subset, gep, result_dir,
        len(sct_genes), shared_count, correlation_file=correlation_file,
        reference_cancer_types=reference_cancer_types,
        dataset_name=dataset_name,
        filtering_genes=filtering_genes,
    )
    if gene.enabled and getattr(gene, "always_keep_core_marker_genes", False):
        space.identity["always_keep_output_marker_genes"] = {
            "requested": list(output_marker_genes),
            "available": available_output_marker_genes,
        }
    space.platform_blacklist_metadata = platform_blacklist_metadata
    if platform_blacklist_metadata:
        space.pca_identity.update(platform_blacklist_metadata)
        space.identity.update(platform_blacklist_metadata)
    space.reference_variance_metadata = variance_metadata
    if variance_metadata:
        space.pca_identity.update(variance_metadata)
        space.identity.update(variance_metadata)
        # Validate compatibility before writing any auxiliary audit output.
        space.validate_model()
        variance_table["selected_in_G"] = variance_table.index.isin(genes)
        variance_table.index.name = "gene_name"
        space.reference_variance_table = variance_table
    return space


def _postprocess_fixed_gene_filter(
    dataset_name,
    generated_file,
    gene_params,
    filtering_space,
    cached_refilter_metadata=None,
):
    """Export/plot the already fixed space without selecting genes again."""
    import anndata as ad
    from scipy.sparse import issparse

    filtering_type = getattr(gene_params, "filtering_type", "high_corr_gene")
    outputs = {
        "filtered_bulk_gep_file": None,
        "gene_list_file": str(filtering_space.gene_list_file),
        "fixed_gene_list_file": str(filtering_space.gene_list_file),
        "corr_result_file": None,
        "pca_model_file": None,
        "pca_data_file": None,
        "pca_plot_file": None,
        "pca_runs": [],
        "post_gep_quantile_pca_model_file": None,
        "post_gep_quantile_pca_data_file": None,
        "post_gep_quantile_pca_plot_file": None,
        "post_gep_quantile_pca_runs": [],
        "full_gene_corr_with_cell_fraction_file": filtering_space.correlation_file,
    }
    if (
        gene_params.enabled
        and filtering_type == "high_corr_gene_and_quantile_range"
    ):
        outputs.update(
            _post_gep_gene_quantile_filter(
                generated_file,
                gene_params,
                filtering_space,
                cached_refilter_metadata=cached_refilter_metadata,
            )
        )
        if gene_params.plot_pca:
            post_genes = _wf()._read_gene_list_file(outputs["gene_list_file"])
            outputs.update(
                _plot_post_gep_gene_quantile_pca(
                    dataset_name=dataset_name,
                    filtered_file=outputs["filtered_bulk_gep_file"],
                    genes=post_genes,
                    gene_params=gene_params,
                    filtering_space=filtering_space,
                    filtered_identity_hash=outputs[
                        "post_gep_gene_quantile_filter"
                    ]["artifact_identity_hash"],
                )
            )
    if gene_params.plot_pca:
        bulk = ad.read_h5ad(generated_file, backed="r")
        try:
            if bulk.var_names.tolist() != filtering_space.genes:
                raise ValueError("Accepted artifact gene order differs from the fixed gene list G.")
            sample_counts = _effective_pca_sample_counts(
                bulk.n_obs, gene_params.n_sample_for_pca,
                getattr(gene_params, "comparison_pca_solver", "auto"),
            )
            if sample_counts is not None:
                if (
                    gene_params.enabled
                    and gene_params.save_filtered_h5ad
                    and filtering_type == "high_corr_gene"
                ):
                    output = _build_filtered_h5ad_path(
                        generated_file, "high_corr_gene", gene_params.filtered_dataset_postfix
                    )
                    metadata_path = output.with_suffix(".metadata.json")
                    if not output.exists():
                        bulk.write_h5ad(output, compression="gzip")
                        write_metadata(metadata_path, filtering_space.identity)
                    else:
                        validate_metadata(metadata_path, filtering_space.identity)
                        existing = ad.read_h5ad(output, backed="r")
                        try:
                            if (
                                existing.var_names.tolist() != filtering_space.genes
                                or existing.obs_names.tolist() != bulk.obs_names.tolist()
                            ):
                                raise ValueError(
                                    "Selected-gene export differs from G or sample IDs. "
                                    "Use a new output location."
                                )
                        finally:
                            existing.file.close()
                    outputs["filtered_bulk_gep_file"] = str(output)
                reference_log = _load_full_comparison_reference_log(
                    filtering_space, filtering_space.genes
                )
                outputs["pca_runs"] = _run_sample_count_pca(
                    generated_file,
                    reference_log,
                    filtering_space.genes,
                    dataset_name,
                    filtering_space.result_dir,
                    gene_params,
                    simulated_is_normalized_log=True,
                    sample_counts=sample_counts,
                )
                return outputs
        finally:
            bulk.file.close()

    bulk = ad.read_h5ad(generated_file)
    if bulk.var_names.tolist() != filtering_space.genes:
        raise ValueError("Accepted artifact gene order differs from the fixed gene list G.")
    values = bulk.X.toarray() if issparse(bulk.X) else bulk.X
    bulk_log = pd.DataFrame(values, index=bulk.obs_names, columns=bulk.var_names)
    if (
        gene_params.enabled
        and gene_params.save_filtered_h5ad
        and filtering_type == "high_corr_gene"
    ):
        output = _build_filtered_h5ad_path(
            generated_file, "high_corr_gene", gene_params.filtered_dataset_postfix
        )
        metadata_path = output.with_suffix(".metadata.json")
        if not output.exists():
            bulk.write_h5ad(output, compression="gzip")
            write_metadata(metadata_path, filtering_space.identity)
        else:
            validate_metadata(metadata_path, filtering_space.identity)
            existing = ad.read_h5ad(output, backed="r")
            try:
                if (existing.var_names.tolist() != filtering_space.genes
                        or existing.obs_names.tolist() != bulk.obs_names.tolist()):
                    raise ValueError("Selected-gene export differs from G or sample IDs. Use a new output location.")
            finally:
                existing.file.close()
        outputs["filtered_bulk_gep_file"] = str(output)
    if gene_params.plot_pca:
        result_dir = filtering_space.result_dir
        postfix = filtering_space.workflow_version
        model = result_dir / f"comparison_pca_{gene_params.pca_n_components}.joblib"
        coordinates = result_dir / f"comparison_pca_{gene_params.pca_n_components}.csv"
        comparison_metadata = model.with_suffix(".metadata.json")
        comparison_identity = {
            **filtering_space.pca_identity,
            "comparison_components": gene_params.pca_n_components,
            "bulk_hash": identity_hash(pd.util.hash_pandas_object(bulk_log, index=True).tolist()),
            "model_scope": "joint-reference-and-simulated-diagnostic",
            "ordered_genes": filtering_space.genes,
        }
        if model.exists() or coordinates.exists() or comparison_metadata.exists():
            validate_metadata(comparison_metadata, comparison_identity)
            if not model.exists() or not coordinates.exists():
                raise ValueError("Comparison PCA artifacts are incomplete. Use a new output location.")
            cached_model = load(model)
            if cached_model.n_features_in_ != len(filtering_space.genes):
                raise ValueError("Comparison PCA gene order differs from G. Use a new output location.")
        _wf().filtering_by_gene_list_and_pca_plot(
            bulk_log, getattr(
                filtering_space, "all_reference_log", filtering_space.output_reference_log
            ),
            filtering_space.genes,
            str(result_dir), dataset_name, n_components=gene_params.pca_n_components,
            pca_model_name_postfix=postfix, pca_model_file_path=str(model),
            pca_data_file_path=str(coordinates), figsize=gene_params.pca_figsize,
            if_plot_pca=True, normalized_log_inputs=True,
        )
        write_metadata(comparison_metadata, comparison_identity)
        loading_paths = _export_pca_gene_loadings(load(model), filtering_space.genes, model)
        outputs.update(
            pca_model_file=str(model), pca_data_file=str(coordinates),
            pca_plot_file=str(result_dir / f"{dataset_name}_PCA_with_TCGA_{postfix}_PC0_PC1.png"),
            **loading_paths,
        )
    return outputs


def _run_gene_filtering_postprocess(
    dataset_name: str,
    generated_bulk_gep_fp: str | Path,
    params: Dict[str, Any],
    config: SimuConfig,
    resolved_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter | None = None,
    cached_refilter_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if filtering_space is not None:
        return _postprocess_fixed_gene_filter(
            dataset_name,
            generated_bulk_gep_fp,
            resolved_params,
            filtering_space,
            cached_refilter_metadata=cached_refilter_metadata,
        )
    outputs: Dict[str, Any] = {
        "filtered_bulk_gep_file": None,
        "gene_list_file": None,
        "corr_result_file": None,
        "pca_model_file": None,
        "pca_data_file": None,
        "pca_plot_file": None,
        "pca_runs": [],
        "full_gene_corr_with_cell_fraction_file": None,
    }
    current_result_dir = _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
    correlation_reference_file = None
    if resolved_params.correlation_reference_dataset:
        source_outputs = getattr(config, "_generated_mixed_outputs", {}).get(
            resolved_params.correlation_reference_dataset
        )
        if source_outputs is None:
            raise ValueError(
                f'Gene-correlation source dataset "{resolved_params.correlation_reference_dataset}" '
                "has not been generated before its target."
            )
        correlation_reference_file = source_outputs.get(
            "full_gene_corr_with_cell_fraction_file"
        )
        if correlation_reference_file is None or not Path(correlation_reference_file).exists():
            raise ValueError(
                f'Gene-correlation source dataset "{resolved_params.correlation_reference_dataset}" '
                'has no "full_gene_corr_with_cell_fraction.csv". Set '
                '"calculate_gene_cell_prop_correlation: true" on the source dataset and run it first.'
            )
        outputs["full_gene_corr_with_cell_fraction_file"] = str(correlation_reference_file)

    if not resolved_params.enabled:
        logging.info("   > Gene-level filtering disabled for %s.", dataset_name)
        if not resolved_params.plot_pca:
            return outputs

        check_dir(current_result_dir)
        import anndata as ad

        bulk = ad.read_h5ad(generated_bulk_gep_fp, backed="r")
        try:
            sample_counts = _effective_pca_sample_counts(
                bulk.n_obs, resolved_params.n_sample_for_pca,
                getattr(resolved_params, "comparison_pca_solver", "auto"),
            )
            if sample_counts is not None:
                tcga_exp = _wf().ReadExp(
                    resolved_params.reference_file, exp_type="TPM"
                ).get_exp()
                gene_list = [
                    gene for gene in bulk.var_names if gene in tcga_exp.columns
                ]
                if not gene_list:
                    raise ValueError(
                        f'No genes are shared between Mixed dataset "{dataset_name}" '
                        "and the PCA reference."
                    )
                gene_list_file_path = current_result_dir / "gene_list_all_genes_for_pca.csv"
                pd.DataFrame({"gene_name": gene_list}).to_csv(
                    gene_list_file_path, index=False
                )
                reference_linear = normalize_selected(
                    tcga_exp.loc[:, gene_list], gene_list, "Comparison reference"
                )
                reference_log = pd.DataFrame(
                    np.log2(reference_linear.to_numpy(dtype=np.float32) + 1.0),
                    index=reference_linear.index,
                    columns=gene_list,
                )
                outputs.update(
                    gene_list_file=str(gene_list_file_path),
                    pca_runs=_run_sample_count_pca(
                        generated_bulk_gep_fp,
                        reference_log,
                        gene_list,
                        dataset_name,
                        current_result_dir,
                        resolved_params,
                        simulated_is_normalized_log=False,
                        sample_counts=sample_counts,
                    ),
                )
                return outputs
        finally:
            bulk.file.close()

        bulk_exp = _wf().ReadH5AD(generated_bulk_gep_fp).get_df()
        tcga_exp = _wf().ReadExp(resolved_params.reference_file, exp_type="TPM").get_exp()
        gene_list = [gene for gene in bulk_exp.columns if gene in tcga_exp.columns]
        if not gene_list:
            raise ValueError(
                f'No genes are shared between Mixed dataset "{dataset_name}" and the PCA reference.'
            )

        gene_list_file_path = current_result_dir / "gene_list_all_genes_for_pca.csv"
        pca_model_fp = current_result_dir / f"both_TCGA_and_simu_{dataset_name}_PCA_all_genes_for_pca.joblib"
        pca_data_fp = current_result_dir / f"{dataset_name}_PCA_with_TCGA_all_genes_for_pca.csv"
        pca_plot_fp = current_result_dir / f"{dataset_name}_PCA_with_TCGA_all_genes_for_pca_PC0_PC1.png"
        pd.DataFrame({"gene_name": gene_list}).to_csv(gene_list_file_path, index=False)
        _wf().filtering_by_gene_list_and_pca_plot(
            bulk_exp=bulk_exp,
            tcga_exp=tcga_exp,
            gene_list=gene_list,
            result_dir=str(current_result_dir),
            simu_dataset_name=dataset_name,
            n_components=resolved_params.pca_n_components,
            pca_model_name_postfix="all_genes_for_pca",
            pca_model_file_path=str(pca_model_fp),
            pca_data_file_path=str(pca_data_fp),
            figsize=resolved_params.pca_figsize,
            if_plot_pca=True,
        )
        outputs.update(
            {
                "gene_list_file": str(gene_list_file_path),
                "pca_model_file": str(pca_model_fp),
                "pca_data_file": str(pca_data_fp),
                "pca_plot_file": str(pca_plot_fp),
            }
        )
        return outputs

    logging.info(
        "   > Running post-processing (gene filtering: %s) for %s...",
        resolved_params.filtering_type,
        dataset_name,
    )
    check_dir(current_result_dir)

    gene_list_file_path = current_result_dir / f"gene_list_filtered_by_{resolved_params.filtering_type}.csv"
    corr_result_fp = current_result_dir / "gene_corr_with_cell_fraction.csv"
    full_corr_result_fp = current_result_dir / "full_gene_corr_with_cell_fraction.csv"
    pca_model_fp = current_result_dir / f"both_TCGA_and_simu_{dataset_name}_PCA_{resolved_params.filtering_type}.joblib"
    pca_data_fp = current_result_dir / f"{dataset_name}_PCA_with_TCGA_{resolved_params.filtering_type}.csv"
    filtered_h5ad_file = None
    if resolved_params.save_filtered_h5ad:
        filtered_h5ad_file = _build_filtered_h5ad_path(
            generated_bulk_gep_fp=generated_bulk_gep_fp,
            filtering_type=resolved_params.filtering_type,
            filtered_dataset_postfix=resolved_params.filtered_dataset_postfix,
        )

    gene_list: List[str]
    high_corr_file = resolved_params.high_corr_gene_file
    full_corr_file_for_summary = None
    if high_corr_file is None and "high_corr_gene" in resolved_params.filtering_type:
        if correlation_reference_file is not None:
            full_corr_file_for_summary = str(correlation_reference_file)
        else:
            full_corr_file_for_summary = str(full_corr_result_fp)

    if high_corr_file and "high_corr_gene" in resolved_params.filtering_type:
        high_corr_gene_list = _wf()._read_gene_list_file(high_corr_file)
        if resolved_params.filtering_type == "high_corr_gene":
            gene_list = high_corr_gene_list
            pd.DataFrame({"gene_name": gene_list}).to_csv(gene_list_file_path, index=False)
        elif resolved_params.filtering_type == "high_corr_gene_and_quantile_range":
            quantile_gene_list = _wf().get_gene_list_for_filtering(
                bulk_exp_file=generated_bulk_gep_fp,
                tcga_file=resolved_params.reference_file,
                result_file_path=gene_list_file_path.with_name(
                    f"{gene_list_file_path.stem}_quantile_range.csv"
                ),
                q_col_name=resolved_params.q_col_name,
                filtering_type="quantile_range",
                corr_threshold=resolved_params.corr_threshold,
                n_gene_max=resolved_params.n_gene_max,
                corr_result_fp=str(corr_result_fp),
                quantile_range=resolved_params.quantile_range,
            )
            quantile_gene_set = set(quantile_gene_list)
            gene_list = [gene for gene in high_corr_gene_list if gene in quantile_gene_set]
            pd.DataFrame({"gene_name": gene_list}).to_csv(gene_list_file_path, index=False)
        else:
            gene_list = _wf().get_gene_list_for_filtering(
                bulk_exp_file=generated_bulk_gep_fp,
                tcga_file=resolved_params.reference_file,
                result_file_path=gene_list_file_path,
                q_col_name=resolved_params.q_col_name,
                filtering_type=resolved_params.filtering_type,
                corr_threshold=resolved_params.corr_threshold,
                n_gene_max=resolved_params.n_gene_max,
                corr_result_fp=str(corr_result_fp),
                quantile_range=resolved_params.quantile_range,
            )
    else:
        gene_list = _wf().get_gene_list_for_filtering(
            bulk_exp_file=generated_bulk_gep_fp,
            tcga_file=resolved_params.reference_file,
            result_file_path=gene_list_file_path,
            q_col_name=resolved_params.q_col_name,
            filtering_type=resolved_params.filtering_type,
            corr_threshold=resolved_params.corr_threshold,
            n_gene_max=resolved_params.n_gene_max,
            corr_result_fp=str(corr_result_fp),
            quantile_range=resolved_params.quantile_range,
            correlation_reference_file=correlation_reference_file,
            full_corr_result_fp=(
                str(full_corr_result_fp) if correlation_reference_file is None else None
            ),
            force_recompute="high_corr_gene" in resolved_params.filtering_type,
        )

    bulk_exp_obj = _wf().ReadH5AD(generated_bulk_gep_fp)
    bulk_exp = bulk_exp_obj.get_df()
    bulk_exp_cell_frac = bulk_exp_obj.get_cell_fraction()
    tcga_exp = _wf().ReadExp(resolved_params.reference_file, exp_type="TPM").get_exp()
    _wf().filtering_by_gene_list_and_pca_plot(
        bulk_exp=bulk_exp,
        tcga_exp=tcga_exp,
        gene_list=gene_list,
        result_dir=str(current_result_dir),
        simu_dataset_name=dataset_name,
        n_components=resolved_params.pca_n_components,
        pca_model_name_postfix=resolved_params.filtering_type,
        pca_model_file_path=str(pca_model_fp),
        pca_data_file_path=str(pca_data_fp),
        h5ad_file_path=str(filtered_h5ad_file) if filtered_h5ad_file is not None else None,
        cell_frac_file=bulk_exp_cell_frac,
        figsize=resolved_params.pca_figsize,
        if_plot_pca=resolved_params.plot_pca,
    )
    outputs.update(
        {
            "filtered_bulk_gep_file": str(filtered_h5ad_file) if filtered_h5ad_file is not None else None,
            "gene_list_file": str(gene_list_file_path),
            "corr_result_file": str(corr_result_fp),
            "pca_model_file": str(pca_model_fp) if resolved_params.plot_pca else None,
            "pca_data_file": str(pca_data_fp) if resolved_params.plot_pca else None,
            "pca_plot_file": (
                str(current_result_dir / f"{dataset_name}_PCA_with_TCGA_{resolved_params.filtering_type}_PC0_PC1.png")
                if resolved_params.plot_pca
                else None
            ),
            "full_gene_corr_with_cell_fraction_file": full_corr_file_for_summary,
        }
    )
    return outputs


def _get_h5ad_shape(file_path: str | Path | None) -> tuple[int, int] | None:
    if file_path in (None, ""):
        return None
    file_path = Path(file_path)
    if not file_path.exists():
        return None
    h5ad_obj = _wf().ReadH5AD(str(file_path)).get_h5ad()
    return int(h5ad_obj.shape[0]), int(h5ad_obj.shape[1])


def _load_gep_filtering_pca_metadata(
    reference_file: str | Path | None,
    pca_target: int | float | None,
) -> tuple[int | float | None, int | None]:
    if reference_file in (None, "") or pca_target is None:
        return None, None
    pca_model_path = (
        Path(reference_file).parent.parent
        / f"pca_model_{pca_target}"
        / "tcga_pca_model_for_gep_filtering.pkl"
    )
    if not pca_model_path.exists():
        return None, None
    try:
        pca_model = _wf().load(pca_model_path)
        return pca_model.n_components, int(pca_model.n_components_)
    except Exception as exc:
        logging.warning("Could not read GEP-filtering PCA metadata from %s: %s", pca_model_path, exc)
        return None, None


def _build_mixed_dataset_summary(
    dataset_name: str,
    generated_bulk_gep_fp: str | Path,
    generated_cell_fraction_fp: str | Path,
    gep_filtering: ResolvedGEPFilteringParams,
    gene_filtering: ResolvedGeneFilteringParams,
    postprocess_outputs: Dict[str, Any],
    sampling_method_prop: str | None = None,
    dirichlet_alpha_source: str | None = None,
    dirichlet_alpha: Dict[str, float] | None = None,
    dirichlet_sampling_seed: int | None = None,
    gep_filtering_input_n_samples: int | None = None,
    gep_filtering_kept_n_samples: int | None = None,
    gep_filtering_kept_n_samples_by_cancer_type: Dict[str, int] | None = None,
    gep_filtering_input_n_samples_by_cancer_type: Dict[str, int] | None = None,
    gep_filtering_acceptance_rate_by_cancer_type: Dict[str, float | None] | None = None,
    gep_filtering_removed_n_samples: int | None = None,
    retention_summary: Dict[str, Any] | None = None,
    gep_filtering_pca_target: int | float | None = None,
    gep_filtering_n_pcs: int | None = None,
    gep_filtering_n_pcs_min: int | None = None,
    gep_filtering_n_pcs_max: int | None = None,
    gep_filtering_subgroup_pca_batches: int = 0,
    preserve_existing_gep_pca_metadata: bool = False,
    filtering_space: FixedGeneFilter | None = None,
    n_base_values: List[int] | None = None,
    n_base_assignment_file: str | Path | None = None,
    sampled_sct_cell_id_file: str | Path | None = None,
    serial_sampling_seed_metadata: Dict[str, Any] | None = None,
) -> Path:
    """Publish the Mixed summary using the workflow's current dependencies."""
    return _build_mixed_summary_impl(
        dataset_name=dataset_name,
        generated_bulk_gep_fp=generated_bulk_gep_fp,
        generated_cell_fraction_fp=generated_cell_fraction_fp,
        gep_filtering=gep_filtering,
        gene_filtering=gene_filtering,
        postprocess_outputs=postprocess_outputs,
        sampling_method_prop=sampling_method_prop,
        dirichlet_alpha_source=dirichlet_alpha_source,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_sampling_seed=dirichlet_sampling_seed,
        gep_filtering_input_n_samples=gep_filtering_input_n_samples,
        gep_filtering_kept_n_samples=gep_filtering_kept_n_samples,
        gep_filtering_kept_n_samples_by_cancer_type=gep_filtering_kept_n_samples_by_cancer_type,
        gep_filtering_input_n_samples_by_cancer_type=gep_filtering_input_n_samples_by_cancer_type,
        gep_filtering_acceptance_rate_by_cancer_type=gep_filtering_acceptance_rate_by_cancer_type,
        gep_filtering_removed_n_samples=gep_filtering_removed_n_samples,
        retention_summary=retention_summary,
        gep_filtering_pca_target=gep_filtering_pca_target,
        gep_filtering_n_pcs=gep_filtering_n_pcs,
        gep_filtering_n_pcs_min=gep_filtering_n_pcs_min,
        gep_filtering_n_pcs_max=gep_filtering_n_pcs_max,
        gep_filtering_subgroup_pca_batches=gep_filtering_subgroup_pca_batches,
        preserve_existing_gep_pca_metadata=preserve_existing_gep_pca_metadata,
        filtering_space=filtering_space,
        n_base_values=n_base_values,
        n_base_assignment_file=n_base_assignment_file,
        sampled_sct_cell_id_file=sampled_sct_cell_id_file,
        serial_sampling_seed_metadata=serial_sampling_seed_metadata,
        result_dir_for_dataset=_resolve_mixed_dataset_result_dir,
        ensure_directory=check_dir,
        load_pca_metadata=_load_gep_filtering_pca_metadata,
        read_h5ad_shape=_wf()._get_h5ad_shape,
        read_gene_list=_wf()._read_gene_list_file,
        write_n_base_distribution=_write_mixed_n_base_distribution,
        hash_identity=identity_hash,
        write_json=_write_json_atomically,
        normalization_version=NORMALIZATION_VERSION,
    )
