"""Configuration dataclasses and parameter/path resolution for SimuTME workflows."""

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
from typing import List, Dict, Tuple, Any, Literal, Optional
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
from ..simulation.gene_list_selection import (
    PRESETS as SCT_GENE_LIST_SELECTION_PRESETS,
    gene_list_selection_version,
    resolve_gene_list_selection,
    selected_sct_imputed_version,
    selected_sct_path,
)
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
from .post_gep import (
    _post_gep_gene_quantile_filter as _filter_post_gep_quantiles,
    _post_gep_rebuild_artifacts as _collect_post_gep_rebuild_artifacts,
    _prepare_post_gep_quantile_rebuild as _prepare_post_gep_rebuild,
    _run_cached_post_gep_refilter as _cached_post_gep_refilter_impl,
)


def _wf():
    return sys.modules["simutme.workflow"]

AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD = 50_000


def _build_sorted_bulk_imputed_sct_path(
    sct_dataset_file_path: str | Path,
    output_suffix: str,
) -> Path:
    sct_dataset_file_path = Path(sct_dataset_file_path)
    return sct_dataset_file_path.with_name(
        f"{sct_dataset_file_path.stem}{output_suffix}{sct_dataset_file_path.suffix}"
    )


def _build_sct_n_base_assignment_path(sct_dataset_file_path: str | Path) -> Path:
    sct_dataset_file_path = Path(sct_dataset_file_path)
    return sct_dataset_file_path.with_name(
        f"{sct_dataset_file_path.stem}_n_base_assignment.csv"
    )


def _resolve_sct_aux_output_dir(
    sct_dataset_file_path: str | Path,
    dataset_name: str,
) -> Path:
    """Store SCT auxiliary outputs beside the SCT dataset under `<parent>/<dataset_name>/`."""
    sct_dataset_file_path = Path(sct_dataset_file_path)
    return sct_dataset_file_path.parent / dataset_name


def _resolve_mixed_sct_reference_version(version_value: Any, context: str) -> str:
    if not isinstance(version_value, str):
        raise ValueError(
            f'Invalid "sct_reference.version" for {context}: '
            f'{version_value!r}. Expected "original", "sorted_bulk_imputed", '
            "or an available gene-list-selected version."
        )
    version = str(version_value).strip()
    allowed_versions = {"original", "sorted_bulk_imputed"}
    selected_versions = {
        gene_list_selection_version(preset)
        for preset in SCT_GENE_LIST_SELECTION_PRESETS
    } | {
        selected_sct_imputed_version(preset)
        for preset in SCT_GENE_LIST_SELECTION_PRESETS
    }
    if version not in allowed_versions | selected_versions:
        raise ValueError(
            f'Invalid "sct_reference.version" for {context}: '
            f'{version_value!r}. Expected one of '
            f'{sorted(allowed_versions | selected_versions)}.'
        )
    return version


def _register_statistics_inputs(dataset_name, params, config):
    """Register existing upstream outputs without regenerating them."""
    reference = params.get("sct_reference", {})
    if isinstance(reference, dict) and reference.get("source_type") == "generated_dataset":
        name = str(reference.get("dataset_name", "")).strip()
        source = config._dataset_definitions.get(name)
        if source is not None and name not in config._generated_sct_outputs:
            count, n_base = _resolve_output_dir_naming_metadata(
                source, config, "sct", dataset_name=name,
            )
            directory = Path(config.simu_bulk_dir) / (
                f"generated_sct_dataset_{count}ds_{_n_base_output_tag(n_base)}_all_subtypes"
            )
            method = source.get("sampling_method_gep", "random")
            original = directory / f"simu_gep_{name}_gepsamp-{method}_log2cpm1p.h5ad"
            imputed = _build_sorted_bulk_imputed_sct_path(
                original, source.get("sorted_bulk_imputation_output_suffix",
                                     config.sorted_bulk_imputation_output_suffix),
            )
            config._generated_sct_outputs[name] = {
                "original": original,
                "sorted_bulk_imputed": imputed if source.get("apply_sorted_bulk_imputation") else None,
            }
            preset = resolve_gene_list_selection(
                source.get("gene_list_selection"),
                f'SCT dataset "{name}"',
            )
            if preset is not None:
                selected = selected_sct_path(original, preset)
                config._generated_sct_outputs[name][
                    gene_list_selection_version(preset)
                ] = selected
                if source.get("apply_sorted_bulk_imputation"):
                    config._generated_sct_outputs[name][
                        selected_sct_imputed_version(preset)
                    ] = _build_sorted_bulk_imputed_sct_path(
                        selected,
                        source.get(
                            "sorted_bulk_imputation_output_suffix",
                            config.sorted_bulk_imputation_output_suffix,
                        ),
                    )
    source_name = params.get(
        "gene_filtering_correlation_reference_dataset",
        getattr(config, "gene_filtering_correlation_reference_dataset", None),
    )
    if source_name and source_name not in config._generated_mixed_outputs:
        source = config._dataset_definitions.get(source_name)
        if source is not None:
            count, n_base = _resolve_output_dir_naming_metadata(
                source, config, "mixed", dataset_name=source_name,
            )
            method = source.get("sampling_method_prop", "segment")
            correlation = Path(config.simu_bulk_dir) / (
                f"{method}_{count}ds_{_n_base_output_tag(n_base)}_no_filtering"
            ) / source_name / "full_gene_corr_with_cell_fraction.csv"
            config._generated_mixed_outputs[source_name] = {
                "full_gene_corr_with_cell_fraction_file": correlation,
            }


def _resolve_mixed_sct_dataset_path(
    dataset_name: str,
    params: Dict[str, Any],
    config: "SimuConfig",
) -> Path:
    if "sct_dataset_version" in params:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" uses deprecated "sct_dataset_version". '
            f'Please replace it with the explicit "sct_reference" block.'
        )
    sct_reference = params.get("sct_reference")
    if not isinstance(sct_reference, dict):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" must define an "sct_reference" mapping.'
        )

    source_type = str(sct_reference.get("source_type", "")).strip()
    requested_version: str | None = None

    if source_type == "path":
        file_path_value = sct_reference.get("file_path", None)
        if file_path_value in (None, ""):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" with `sct_reference.source_type: "path"` '
                f'must provide "sct_reference.file_path".'
            )
        if sct_reference.get("dataset_name", None) not in (None, ""):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" with `sct_reference.source_type: "path"` '
                f'must not provide "sct_reference.dataset_name".'
            )
        if sct_reference.get("version", None) not in (None, ""):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" with `sct_reference.source_type: "path"` '
                f'must not provide "sct_reference.version". The given "file_path" is used directly.'
            )
        resolved_sct_path = Path(file_path_value)
    elif source_type == "generated_dataset":
        requested_version = _resolve_mixed_sct_reference_version(
            sct_reference.get("version", None),
            f'Mixed dataset "{dataset_name}"',
        )
        referenced_dataset_name = str(sct_reference.get("dataset_name", "")).strip()
        if referenced_dataset_name == "":
            raise ValueError(
                f'Mixed dataset "{dataset_name}" with `sct_reference.source_type: "generated_dataset"` '
                f'must provide "sct_reference.dataset_name".'
            )
        if sct_reference.get("file_path", None) not in (None, ""):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" with `sct_reference.source_type: "generated_dataset"` '
                f'must not provide "sct_reference.file_path".'
            )
        referenced_params = config._dataset_definitions.get(referenced_dataset_name)
        if referenced_params is None:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" references unknown SCT dataset '
                f'"{referenced_dataset_name}" in "sct_reference.dataset_name".'
            )
        if str(referenced_params.get("dataset_type", "mixed")).lower() != "sct":
            raise ValueError(
                f'Mixed dataset "{dataset_name}" must reference an SCT dataset, but '
                f'"{referenced_dataset_name}" has dataset_type='
                f'{referenced_params.get("dataset_type")!r}.'
            )
        if dataset_name not in config._dataset_order or referenced_dataset_name not in config._dataset_order:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" cannot resolve `sct_reference.dataset_name` '
                f'without dataset-order metadata. Load the workflow via `SimuConfig.from_yaml(...)`.'
            )
        current_dataset_index = config._dataset_order.index(dataset_name)
        referenced_dataset_index = config._dataset_order.index(referenced_dataset_name)
        if referenced_dataset_index >= current_dataset_index:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" references SCT dataset "{referenced_dataset_name}" '
                f'that appears later in the YAML order. Please place the SCT dataset earlier.'
            )
        generated_outputs = config._generated_sct_outputs.get(referenced_dataset_name)
        if generated_outputs is None:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" references SCT dataset "{referenced_dataset_name}" '
                f'but no recorded outputs are available. Run the referenced SCT dataset first.'
            )
        resolved_sct_path = generated_outputs.get(requested_version)
        if resolved_sct_path in (None, ""):
            if requested_version == "sorted_bulk_imputed":
                raise ValueError(
                    f'Mixed dataset "{dataset_name}" requested the "sorted_bulk_imputed" version '
                    f'of SCT dataset "{referenced_dataset_name}", but that SCT dataset does not '
                    f'have an imputed output. Set `apply_sorted_bulk_imputation: true` for the '
                    f'referenced SCT dataset or use `version: "original"`.'
                )
            available = sorted(
                version for version, path in generated_outputs.items()
                if path not in (None, "")
            )
            raise ValueError(
                f'Mixed dataset "{dataset_name}" requested SCT reference version '
                f'"{requested_version}" from "{referenced_dataset_name}", but it was not '
                f'generated. Available versions: {available}. Set '
                f'"gene_list_selection" on the SCT dataset to generate a preset version.'
            )
    else:
        raise ValueError(
            f'Invalid "sct_reference.source_type" for Mixed dataset "{dataset_name}": '
            f'{source_type!r}. Expected "path" or "generated_dataset".'
        )

    if not resolved_sct_path.exists():
        if requested_version is None:
            raise FileNotFoundError(
                f'Mixed dataset "{dataset_name}" requested SCT reference file '
                f"{resolved_sct_path}, but it does not exist."
            )
        raise FileNotFoundError(
            f'Mixed dataset "{dataset_name}" requested SCT reference version '
            f'"{requested_version}", but the resolved file does not exist: '
            f"{resolved_sct_path}."
        )

    if requested_version is None:
        logging.info(
            "   > Mixed dataset %s will use sct_reference(source_type=%s): %s",
            dataset_name,
            source_type,
            resolved_sct_path,
        )
    else:
        logging.info(
            "   > Mixed dataset %s will use sct_reference(source_type=%s, version=%s): %s",
            dataset_name,
            source_type,
            requested_version,
            resolved_sct_path,
        )
    return resolved_sct_path


def _resolve_effective_sct_dataset_ids_for_naming(
    params: Dict[str, Any],
    config: "SimuConfig",
) -> List[str]:
    """Resolve dataset IDs used in output-directory naming.

    Naming follows the user's configured SCT subset lists only when both
    `cancer_cell_dataset_ids` and `non_cancer_cell_dataset_ids` are provided.
    In that case we use their unique union (preserving order). Otherwise we
    fall back to `sc_dataset_ids`.
    """
    cancer_ids = params.get("cancer_cell_dataset_ids", None)
    non_cancer_ids = params.get("non_cancer_cell_dataset_ids", None)
    if cancer_ids is not None and non_cancer_ids is not None:
        ordered_unique_ids: list[str] = []
        seen: set[str] = set()
        for dataset_id in list(cancer_ids) + list(non_cancer_ids):
            cleaned_id = str(dataset_id).strip()
            if cleaned_id == "" or cleaned_id in seen:
                continue
            seen.add(cleaned_id)
            ordered_unique_ids.append(cleaned_id)
        if ordered_unique_ids:
            return ordered_unique_ids

    return list(params.get("sc_dataset_ids", config.sc_dataset_ids))


@dataclass(frozen=True)
class ResolvedNBaseValues:
    values: Tuple[int, ...]
    seed: int


def _resolve_effective_sct_n_base(
    dataset_name: str,
    params: Dict[str, Any],
    config: "SimuConfig",
) -> int | ResolvedNBaseValues:
    """Resolve a fixed SCT base size or a per-profile value distribution."""
    if "n_base_values" in params:
        if "n_base" in params:
            raise ValueError(
                f'SCT dataset "{dataset_name}" must define only one of '
                '"n_base" and "n_base_values".'
            )
        values = normalize_n_base_values(
            params["n_base_values"],
            f'n_base_values for SCT dataset "{dataset_name}"',
        )
        seed = params.get("n_base_seed", config.n_base_seed)
        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError(
                f'Invalid "n_base_seed" for SCT dataset "{dataset_name}": '
                f"{seed!r}. Expected a nonnegative integer."
            )
        return ResolvedNBaseValues(values=values, seed=int(seed))

    if "n_base_seed" in params:
        raise ValueError(
            f'"n_base_seed" for SCT dataset "{dataset_name}" requires "n_base_values".'
        )

    value = params.get("n_base", config.n_base)
    try:
        if isinstance(value, bool):
            raise TypeError
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        resolved_n_base = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'Invalid "n_base" for SCT dataset "{dataset_name}": '
            f"{value!r}. Expected a positive integer."
        ) from exc
    if resolved_n_base <= 0:
        raise ValueError(
            f'Invalid "n_base" for SCT dataset "{dataset_name}": '
            f"{value!r}. Expected a positive integer."
        )
    return resolved_n_base


def _n_base_output_tag(n_base: int | ResolvedNBaseValues) -> str:
    if isinstance(n_base, ResolvedNBaseValues):
        values = "_".join(str(value) for value in n_base.values)
        return f"n_base_values_{values}_seed{n_base.seed}"
    return f"n_base{n_base}"


def _resolve_output_dir_naming_metadata(
    params: Dict[str, Any],
    config: "SimuConfig",
    dataset_type: str,
    dataset_name: str = "<dataset>",
) -> tuple[int, int | ResolvedNBaseValues]:
    """Return `(n_datasets, n_base)` for output directory naming."""
    if dataset_type == "sct":
        n_base = _resolve_effective_sct_n_base(dataset_name, params, config)
        dataset_ids = _resolve_effective_sct_dataset_ids_for_naming(params, config)
        return len(dataset_ids), n_base

    n_base = int(config.n_base)
    dataset_ids: Optional[List[str]] = None
    sct_reference = params.get("sct_reference")
    if isinstance(sct_reference, dict) and str(sct_reference.get("source_type", "")).strip() == "generated_dataset":
        referenced_dataset_name = str(sct_reference.get("dataset_name", "")).strip()
        referenced_params = config._dataset_definitions.get(referenced_dataset_name)
        if isinstance(referenced_params, dict):
            dataset_ids = _resolve_effective_sct_dataset_ids_for_naming(referenced_params, config)
            n_base = _resolve_effective_sct_n_base(
                referenced_dataset_name,
                referenced_params,
                config,
            )

    if dataset_ids is None:
        dataset_ids = list(params.get("sc_dataset_ids", config.sc_dataset_ids))

    return len(dataset_ids), n_base


def _resolve_sorted_bulk_imputation_bulk_weight(
    bulk_weight_value: Any,
    context: str,
) -> float:
    try:
        bulk_weight = float(bulk_weight_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'Invalid "sorted_bulk_imputation_bulk_weight" for {context}: '
            f"{bulk_weight_value!r}. Expected a numeric value in [0, 1]."
        ) from exc
    if not 0.0 <= bulk_weight <= 1.0:
        raise ValueError(
            f'Invalid "sorted_bulk_imputation_bulk_weight" for {context}: '
            f"{bulk_weight}. Expected a value in [0, 1]."
        )
    return bulk_weight


def _resolve_sample_diversity_gene_mode(gene_mode_value: Any, context: str) -> str:
    gene_mode = str(gene_mode_value).strip().lower()
    allowed = {"all", "hvg", "provided_gene_list"}
    if gene_mode not in allowed:
        raise ValueError(
            f'Invalid "sample_diversity_gene_mode" for {context}: '
            f"{gene_mode_value!r}. Expected one of {sorted(allowed)}."
        )
    return gene_mode


def _resolve_sample_diversity_distance_metric(metric_value: Any, context: str) -> str:
    metric = str(metric_value).strip().lower()
    allowed = {"cosine", "l2"}
    if metric not in allowed:
        raise ValueError(
            f'Invalid "sample_diversity_distance_metric" for {context}: '
            f"{metric_value!r}. Expected one of {sorted(allowed)}."
        )
    return metric


@dataclass
class SimuConfig:
    """Stores all simulation-related paths and global parameters."""
    # Path configuration
    simu_bulk_dir: Path
    tcga2cancer_type_file_path: Path
    tcga_merged_tpm_file_path: Path
    high_corr_gene_file_path: Path | None
    merged_sc_dataset_file_path: Path

    # Core constants
    sc_dataset_ids: List[str]
    cell_type2subtypes: Dict[str, List[str]]
    total_rna_coefficient: Dict[str, float]
    n_base: int
    output_types: List[str]

    # Filtering parameters
    gep_filtering_quantile: Tuple[float, float]
    public_gene_set_files: Dict[str, Path] = field(default_factory=dict)
    n_base_seed: int = 42
    sct_sampling_seed: int | None = None
    mixed_serial_seed: int | None = None
    gene_quantile_range: List[float] = field(default_factory=lambda: [0.005, 0.5, 0.995])
    pca_n_components: float = 0.9
    gene_list_type: str = "high_corr_gene"
    gep_filtering_enabled_default: bool = False
    gep_filtering_reference_file: Path | None = None
    gep_filtering_ref_exp_type: str | None = None
    gep_filtering_method: str = "median_gep"
    gep_n_top: int = 20
    gep_show_filtering_info: bool = False
    gep_filtering_by_gene_range: bool = False
    gep_min_percentage_within_gene_range: float = 0.95
    gep_gene_quantile_range: List[float] | None = None
    gep_filtering_in_pca_space: bool = True
    gep_pca_n_components: int | float | None = None
    gep_norm_ord: int = 1
    n_subgroup: int | None = None
    gene_filtering_enabled_default: bool = False
    always_keep_core_marker_genes: bool = False
    exclude_platform_blacklist: bool = False
    gene_filtering_reference_file: Path | None = None
    gene_filtering_type: str | None = None
    gene_filtering_quantile_range: List[float] | None = None
    gene_filtering_q_col_name: List[str] | None = None
    gene_filtering_corr_threshold: float = 0.3
    gene_filtering_reference_variance_threshold: float | None = None
    gene_filtering_n_gene_max: int = 1000
    gene_filtering_save_filtered_h5ad: bool = True
    gene_filtering_filtered_dataset_postfix: str | None = None
    calculate_gene_cell_prop_correlation: bool = False
    gene_filtering_correlation_reference_dataset: str | None = None
    plot_pca_for_comparison: bool | None = None
    gene_filtering_plot_pca: bool | None = None  # Deprecated alias for plot_pca_for_comparison
    gene_filtering_pca_n_components: int = 2
    gene_filtering_pca_figsize: Tuple[float, float] = (5.0, 5.0)
    n_sample_for_pca: int | List[int] | None = None
    pca_sample_seed: int = 42
    incremental_pca_batch_size: int = 5000
    comparison_pca_solver: Literal["auto", "incremental", "randomized"] = "auto"
    comparison_pca_threads: int = 4
    pred_cell_prop_file_path: Path | None = None
    sorted_bulk_expr_file_path: Path | None = None
    sorted_bulk_annot_file_path: Path | None = None
    sorted_bulk_cell_type_mapping_file_path: Path | None = None
    sorted_bulk_cell_type_col: str = "Tumor_model_annot"
    sorted_bulk_imputation_eps: float = 1e-8
    sorted_bulk_imputation_seed: int = 123
    dirichlet_sampling_seed: int | None = None
    sorted_bulk_imputation_batch_size: int = 128
    sorted_bulk_imputation_boxplot_sample_size: int = 1000
    sorted_bulk_imputation_y_frac_threshold: float = 0.15
    sorted_bulk_imputation_bulk_weight: float = 0.5
    sorted_bulk_imputation_output_suffix: str = "_sorted_bulk_imputed"
    run_sample_diversity_analysis: bool = True
    sample_diversity_gene_mode: Literal["all", "hvg", "provided_gene_list"] = "all"
    sample_diversity_n_top_genes: int = 2000
    sample_diversity_gene_list_path: Path | None = None
    gene_list_selection_protected_gene_file_path: Path | None = None
    gene_list_selection_audit_top_n: int = 50
    mixed_qc_warning_thresholds: Dict[str, float] = field(default_factory=dict)
    keep_intermediates: bool = False
    sample_diversity_distance_metric: Literal["cosine", "l2"] = "cosine"
    sample_diversity_min_samples_per_cell_type: int = 5
    stratify_by_dataset: Literal["none", "balanced_quota", "balanced_quota_subsampled"] = "none"
    mixed_sct_loading_mode: Literal["auto", "eager", "lazy"] = "auto"
    mixed_sct_auto_eager_max_gb: float = 4.0
    mixed_candidate_workers: int = 0
    mixed_candidate_seed: int | None = None
    simu_mode: Literal["full_simulation", "simulation_for_stat"] = "full_simulation"

    # Cached attributes
    _high_corr_gene_list: List[str] = field(init=False, default=None)
    _dataset_definitions: Dict[str, Dict[str, Any]] = field(init=False, default_factory=dict)
    _dataset_order: List[str] = field(init=False, default_factory=list)
    _generated_sct_outputs: Dict[str, Dict[str, Path | None]] = field(init=False, default_factory=dict)
    _generated_mixed_outputs: Dict[str, Dict[str, Path | None]] = field(init=False, default_factory=dict)

    @classmethod
    def from_yaml(cls, yaml_path: str):
        """Load configuration from a YAML file."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        if "sct_dataset_file_path" in data.get("paths", {}):
            raise ValueError(
                'Top-level "paths.sct_dataset_file_path" is no longer supported. '
                'Please define Mixed dataset inputs with the explicit "sct_reference" block.'
            )

        # Flatten the YAML structure to match the Dataclass fields
        # Combining paths, constants, and parameters into one dictionary
        config_data = {
            **data['paths'],
            **data['constants'],
            **data['parameters']
        }
        if "sorted_bulk_imputation_out_dir" in config_data:
            logging.warning(
                'Ignoring deprecated "sorted_bulk_imputation_out_dir"; '
                "auxiliary SCT outputs are now stored automatically beside the SCT dataset."
            )
            config_data.pop("sorted_bulk_imputation_out_dir", None)

        # Convert list to tuple for gep_filtering_quantile if necessary
        if 'gep_filtering_quantile' in config_data:
            config_data['gep_filtering_quantile'] = tuple(config_data['gep_filtering_quantile'])

        config = cls(**config_data)
        config._dataset_definitions = data.get("datasets", {})
        config._dataset_order = list(config._dataset_definitions.keys())
        return config

    def __post_init__(self):
        if self.simu_mode not in ("full_simulation", "simulation_for_stat"):
            raise ValueError('simu_mode must be "full_simulation" or "simulation_for_stat".')
        if not isinstance(self.always_keep_core_marker_genes, bool):
            raise ValueError(
                '"parameters.always_keep_core_marker_genes" must be a boolean.'
            )
        if not isinstance(self.exclude_platform_blacklist, bool):
            raise ValueError(
                '"parameters.exclude_platform_blacklist" must be a boolean.'
            )
        if self.n_subgroup is not None and (
            isinstance(self.n_subgroup, bool)
            or not isinstance(self.n_subgroup, (int, np.integer))
            or self.n_subgroup <= 0
        ):
            raise ValueError('"parameters.n_subgroup" must be a positive integer or null.')
        if (
            isinstance(self.n_base_seed, bool)
            or not isinstance(self.n_base_seed, int)
            or self.n_base_seed < 0
        ):
            raise ValueError('"parameters.n_base_seed" must be a nonnegative integer.')
        validate_seed(self.sct_sampling_seed, "parameters.sct_sampling_seed")
        validate_seed(self.mixed_serial_seed, "parameters.mixed_serial_seed")

        required_path_fields = (
            "simu_bulk_dir",
            "tcga2cancer_type_file_path",
            "tcga_merged_tpm_file_path",
            "merged_sc_dataset_file_path",
        )
        optional_path_fields = (
            "high_corr_gene_file_path",
            "gep_filtering_reference_file",
            "gene_filtering_reference_file",
            "pred_cell_prop_file_path",
            "sorted_bulk_expr_file_path",
            "sorted_bulk_annot_file_path",
            "sorted_bulk_cell_type_mapping_file_path",
            "sample_diversity_gene_list_path",
            "gene_list_selection_protected_gene_file_path",
        )
        for name in required_path_fields:
            setattr(self, name, Path(getattr(self, name)))
        for name in optional_path_fields:
            value = getattr(self, name)
            setattr(self, name, Path(value) if value not in (None, "") else None)
        if not isinstance(self.public_gene_set_files, dict):
            raise ValueError('"paths.public_gene_set_files" must be a name-to-GMT-path mapping.')
        normalized_gene_set_files = {}
        for name, value in self.public_gene_set_files.items():
            clean_name = str(name).strip()
            if (
                not clean_name
                or clean_name in {".", ".."}
                or Path(clean_name).name != clean_name
                or "\\" in clean_name
                or value in (None, "")
            ):
                raise ValueError(
                    "Public gene-set names must be nonempty safe directory names, "
                    "and GMT paths must be nonempty."
                )
            if clean_name in normalized_gene_set_files:
                raise ValueError(f'Duplicate public gene-set name after trimming: "{clean_name}".')
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(
                    f'Public gene-set GMT file for "{clean_name}" does not exist: {path}'
                )
            normalized_gene_set_files[clean_name] = path
        self.public_gene_set_files = normalized_gene_set_files
        if self.gene_list_selection_protected_gene_file_path is not None:
            path = self.gene_list_selection_protected_gene_file_path
            if not path.is_file():
                raise FileNotFoundError(f"Protected gene list does not exist: {path}")
        if (
            isinstance(self.gene_list_selection_audit_top_n, bool)
            or not isinstance(self.gene_list_selection_audit_top_n, int)
            or self.gene_list_selection_audit_top_n < 1
        ):
            raise ValueError('"gene_list_selection_audit_top_n" must be a positive integer.')
        if not isinstance(self.keep_intermediates, bool):
            raise ValueError('"parameters.keep_intermediates" must be a boolean.')
        if not isinstance(self.mixed_qc_warning_thresholds, dict):
            raise ValueError('"parameters.mixed_qc_warning_thresholds" must be a mapping.')
        qc_threshold_bounds = {
            "gene_mean_pearson_min": (-1.0, 1.0),
            "gene_mean_mae_max": (0.0, float("inf")),
            "fraction_abs_delta_gt_1_max": (0.0, 1.0),
            "balanced_pca_auc_max": (0.5, 1.0),
            "cancer_cells_below_0p01_max": (0.0, 1.0),
            "cancer_cells_below_0p05_max": (0.0, 1.0),
            "cancer_cells_below_0p10_max": (0.0, 1.0),
        }
        unknown_qc_thresholds = set(self.mixed_qc_warning_thresholds) - set(
            qc_threshold_bounds
        )
        if unknown_qc_thresholds:
            raise ValueError(
                '"parameters.mixed_qc_warning_thresholds" contains unsupported '
                f"metrics: {sorted(unknown_qc_thresholds)}."
            )
        for name, value in self.mixed_qc_warning_thresholds.items():
            lower, upper = qc_threshold_bounds[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value < lower
                or value > upper
            ):
                raise ValueError(
                    f'"parameters.mixed_qc_warning_thresholds.{name}" must be '
                    f"finite and within [{lower}, {upper}]."
                )

        if self.gep_pca_n_components in (None, ""):
            self.gep_pca_n_components = self.pca_n_components
        if self.plot_pca_for_comparison is None:
            self.plot_pca_for_comparison = (
                True if self.gene_filtering_plot_pca is None else bool(self.gene_filtering_plot_pca)
            )
        if self.gene_filtering_plot_pca is None:
            self.gene_filtering_plot_pca = bool(self.plot_pca_for_comparison)
        if self.gene_filtering_type in (None, ""):
            self.gene_filtering_type = self.gene_list_type
        if self.gene_filtering_quantile_range in (None, []):
            self.gene_filtering_quantile_range = self.gene_quantile_range
        self.sorted_bulk_imputation_bulk_weight = _resolve_sorted_bulk_imputation_bulk_weight(
            self.sorted_bulk_imputation_bulk_weight,
            "global parameters",
        )
        if isinstance(self.gene_filtering_pca_figsize, list):
            self.gene_filtering_pca_figsize = tuple(float(v) for v in self.gene_filtering_pca_figsize)
        if len(self.gene_filtering_pca_figsize) != 2:
            raise ValueError('"gene_filtering_pca_figsize" must contain exactly two values.')
        self.sample_diversity_gene_mode = _resolve_sample_diversity_gene_mode(
            self.sample_diversity_gene_mode,
            "global parameters",
        )
        self.sample_diversity_distance_metric = _resolve_sample_diversity_distance_metric(
            self.sample_diversity_distance_metric,
            "global parameters",
        )
        self.mixed_sct_loading_mode = _resolve_mixed_sct_loading_mode(
            self.mixed_sct_loading_mode,
            "global parameters",
        )
        self.mixed_sct_auto_eager_max_gb = _resolve_positive_float(
            self.mixed_sct_auto_eager_max_gb,
            "mixed_sct_auto_eager_max_gb",
            "global parameters",
        )
        self.sample_diversity_n_top_genes = int(self.sample_diversity_n_top_genes)
        if self.sample_diversity_n_top_genes <= 0:
            raise ValueError('"sample_diversity_n_top_genes" must be positive.')
        self.sample_diversity_min_samples_per_cell_type = int(self.sample_diversity_min_samples_per_cell_type)
        if self.sample_diversity_min_samples_per_cell_type < 2:
            raise ValueError('"sample_diversity_min_samples_per_cell_type" must be at least 2.')
        if self.sample_diversity_gene_list_path not in (None, ""):
            if not self.sample_diversity_gene_list_path.exists():
                raise FileNotFoundError(
                    f'"sample_diversity_gene_list_path" does not exist: {self.sample_diversity_gene_list_path}'
                )
        else:
            self.sample_diversity_gene_list_path = None

    @property
    def high_corr_genes(self) -> List[str]:
        """Lazy load high correlation genes"""
        if self._high_corr_gene_list is None:
            if self.high_corr_gene_file_path and os.path.exists(self.high_corr_gene_file_path):
                df = pd.read_csv(self.high_corr_gene_file_path)
                self._high_corr_gene_list = df['gene_name'].to_list()
            else:
                logging.warning(f"Warning: High corr gene file not found: {self.high_corr_gene_file_path}")
                self._high_corr_gene_list = []
        return self._high_corr_gene_list


@dataclass(frozen=True)
class ResolvedGEPFilteringParams:
    enabled: bool
    reference_file: str | None
    ref_exp_type: str | None
    filtering_method: str
    filtering_ref_types: List[str] | None
    gep_filtering_quantile: Tuple[float | None, float | None]
    n_top: int
    show_filtering_info: bool
    filtering_by_gene_range: bool
    min_percentage_within_gene_range: float
    gene_quantile_range: List[float] | None
    filtering_in_pca_space: bool
    pca_n_components: int | float
    norm_ord: int
    high_corr_gene_list_file: str | None
    high_corr_gene_list: List[str] | None
    n_subgroup: int | None = None
    gep_filtering_by_cancer_type: Dict[str, Dict[str, int | float]] | None = None


@dataclass(frozen=True)
class ResolvedGeneFilteringParams:
    enabled: bool
    reference_file: str | None
    filtering_type: str
    quantile_range: List[float] | None
    q_col_name: List[str] | None
    corr_threshold: float
    n_gene_max: int
    high_corr_gene_file: str | None
    save_filtered_h5ad: bool
    filtered_dataset_postfix: str | None
    plot_pca: bool
    pca_n_components: int
    pca_figsize: Tuple[float, float]
    correlation_reference_dataset: str | None = None
    reference_variance_threshold: float | None = None
    n_sample_for_pca: Tuple[int, ...] | None = None
    pca_sample_seed: int = 42
    incremental_pca_batch_size: int = 5000
    comparison_pca_solver: str = "auto"
    comparison_pca_threads: int = 4
    always_keep_core_marker_genes: bool = False
    output_marker_genes: Tuple[str, ...] = ()
    exclude_platform_blacklist: bool = False


def _resolve_optional_path_value(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value)


def _resolve_dataset_override(
    params: Dict[str, Any],
    config: SimuConfig,
    field_name: str,
    default: Any = None,
) -> Any:
    if field_name in params:
        return params[field_name]
    if hasattr(config, field_name):
        return getattr(config, field_name)
    return default


def _resolve_reusable_high_corr_gene_file(
    file_path: str | Path | None,
    context: str,
) -> str | None:
    normalized = _resolve_optional_path_value(file_path)
    if normalized is None:
        return None
    if os.path.exists(normalized):
        return normalized
    logging.warning(
        'High-correlation gene file not found for %s: %s. '
        'Falling back to on-the-fly generation when a filtering step needs it.',
        context,
        normalized,
    )
    return None


def _resolve_filtering_ref_types(
    ref_types_value: Any,
    config: SimuConfig,
    context: str,
) -> List[str] | None:
    if ref_types_value in (None, ""):
        return None
    if isinstance(ref_types_value, str):
        resolved_input = [ref_types_value]
    else:
        resolved_input = list(ref_types_value)
    resolved = [str(value).strip() for value in resolved_input if str(value).strip()]
    if not resolved:
        return None
    if len(resolved) == 1 and resolved[0].lower() == "all":
        if not config.tcga2cancer_type_file_path:
            raise ValueError(
                f'"filtering_ref_types" requires "tcga2cancer_type_file_path" for {context}.'
            )
        tcga_df = pd.read_csv(config.tcga2cancer_type_file_path, index_col=0)
        if "cancer_type" not in tcga_df.columns:
            raise ValueError(
                f'"tcga2cancer_type_file_path" must contain a "cancer_type" column for {context}.'
            )
        return sorted(tcga_df["cancer_type"].dropna().astype(str).unique().tolist())
    return resolved


def _resolve_gep_filtering_params(
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
) -> ResolvedGEPFilteringParams:
    filtering_method = str(_resolve_dataset_override(
        params, config, "gep_filtering_method", config.gep_filtering_method))
    validate_gep_filtering_method(filtering_method)
    enabled = bool(_resolve_dataset_override(params, config, "gep_filtering", config.gep_filtering_enabled_default))
    reference_file = _resolve_optional_path_value(
        _resolve_dataset_override(params, config, "gep_filtering_reference_file", config.gep_filtering_reference_file)
    ) or str(config.tcga_merged_tpm_file_path)
    ref_exp_type = _resolve_dataset_override(params, config, "gep_filtering_ref_exp_type", config.gep_filtering_ref_exp_type) or "TPM"
    filtering_ref_types = _resolve_filtering_ref_types(
        params.get("filtering_ref_types", None),
        config=config,
        context=f'Mixed dataset "{dataset_name}"',
    )
    quantile = _resolve_dataset_override(params, config, "gep_filtering_quantile", config.gep_filtering_quantile)
    if quantile in (None, ""):
        quantile = (None, 0.95)
    quantile = tuple(
        None if value in (None, "", "null") else float(value)
        for value in list(quantile)
    )
    if len(quantile) != 2:
        raise ValueError('"gep_filtering_quantile" must contain exactly two values.')
    gene_quantile_range = _resolve_quantile_triplet(
        params.get(
            "gep_gene_quantile_range",
            params.get(
                "gene_quantile_range",
                config.gep_gene_quantile_range if config.gep_gene_quantile_range is not None else config.gene_quantile_range,
            ),
        ),
        "gep_gene_quantile_range",
    )
    high_corr_gene_list_file = _resolve_reusable_high_corr_gene_file(
        params.get("gep_high_corr_gene_list_file"),
        f'Mixed dataset "{dataset_name}" GEP filtering override',
    )
    if high_corr_gene_list_file is None and config.high_corr_gene_file_path not in (None, ""):
        high_corr_gene_list_file = _resolve_reusable_high_corr_gene_file(
            config.high_corr_gene_file_path,
            f'Mixed dataset "{dataset_name}" shared GEP filtering fallback',
        )
    high_corr_gene_list = None
    if high_corr_gene_list_file:
        high_corr_gene_list = _wf()._read_gene_list_file(high_corr_gene_list_file)
    norm_ord = _resolve_dataset_override(params, config, "gep_norm_ord", config.gep_norm_ord)
    filtering_in_pca_space = _resolve_dataset_override(
        params, config, "gep_filtering_in_pca_space", config.gep_filtering_in_pca_space
    )
    if "gep_filtering_in_pca_space" not in params:
        filtering_in_pca_space = params.get(
            "filtering_in_pca_space", filtering_in_pca_space
        )
    n_subgroup_value = _resolve_dataset_override(
        params, config, "n_subgroup", getattr(config, "n_subgroup", None)
    )
    if n_subgroup_value is None:
        n_subgroup = None
    elif (
        isinstance(n_subgroup_value, bool)
        or not isinstance(n_subgroup_value, (int, np.integer))
        or n_subgroup_value <= 0
    ):
        raise ValueError('"n_subgroup" must be a positive integer or null.')
    else:
        n_subgroup = int(n_subgroup_value)
    cancer_type_overrides = normalize_cancer_type_overrides(
        params.get("gep_filtering_by_cancer_type"), f'Mixed dataset "{dataset_name}"'
    )
    if cancer_type_overrides and n_subgroup is None:
        raise ValueError(
            f'Mixed dataset "{dataset_name}": "gep_filtering_by_cancer_type" '
            'requires a positive default "n_subgroup".'
        )
    if n_subgroup is not None and (
        not enabled or filtering_method != "median_gep" or not filtering_in_pca_space
    ):
        raise ValueError(
            '"n_subgroup" requires enabled PCA-space "median_gep" filtering.'
        )
    if n_subgroup is not None and not config.tcga2cancer_type_file_path:
        raise ValueError(
            '"n_subgroup" requires "tcga2cancer_type_file_path" to select '
            "cancer-type-specific reference samples."
        )
    raw_pca_target = _resolve_dataset_override(
        params, config, "gep_pca_n_components", config.gep_pca_n_components
    )
    try:
        pca_target = _parse_pca_component_value(raw_pca_target)
    except (TypeError, ValueError) as exc:
        if cancer_type_overrides:
            raise ValueError(f'Mixed dataset "{dataset_name}": invalid default GEP PCA target.') from exc
        raise
    if cancer_type_overrides:
        pca_target = validate_cancer_type_pca_target(
            pca_target, f'Mixed dataset "{dataset_name}", default GEP PCA'
        )
    resolved = ResolvedGEPFilteringParams(
        enabled=enabled,
        reference_file=reference_file,
        ref_exp_type=str(ref_exp_type) if ref_exp_type is not None else None,
        filtering_method=filtering_method,
        filtering_ref_types=filtering_ref_types,
        gep_filtering_quantile=quantile,
        n_top=int(_resolve_dataset_override(params, config, "gep_n_top", config.gep_n_top if hasattr(config, "gep_n_top") else 20)),
        show_filtering_info=bool(_resolve_dataset_override(params, config, "gep_show_filtering_info", config.gep_show_filtering_info)),
        filtering_by_gene_range=bool(
            _resolve_dataset_override(params, config, "gep_filtering_by_gene_range", config.gep_filtering_by_gene_range)
        ),
        min_percentage_within_gene_range=float(
            _resolve_dataset_override(
                params,
                config,
                "gep_min_percentage_within_gene_range",
                config.gep_min_percentage_within_gene_range,
            )
        ),
        gene_quantile_range=gene_quantile_range,
        filtering_in_pca_space=bool(filtering_in_pca_space),
        pca_n_components=pca_target,
        norm_ord=int(norm_ord),
        high_corr_gene_list_file=high_corr_gene_list_file,
        high_corr_gene_list=high_corr_gene_list,
        n_subgroup=n_subgroup,
        gep_filtering_by_cancer_type=cancer_type_overrides or None,
    )
    if resolved.enabled:
        if not resolved.reference_file:
            raise ValueError(
                f'"gep_filtering_reference_file" must be set when gep_filtering is enabled for Mixed dataset "{dataset_name}".'
            )
        if not resolved.ref_exp_type:
            raise ValueError(
                f'"gep_filtering_ref_exp_type" must be set when gep_filtering is enabled for Mixed dataset "{dataset_name}".'
            )
        if resolved.filtering_ref_types and not config.tcga2cancer_type_file_path:
            raise ValueError(
                f'"filtering_ref_types" requires "tcga2cancer_type_file_path" for Mixed dataset "{dataset_name}".'
            )
    return resolved


def _resolve_gene_filtering_params(
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
) -> ResolvedGeneFilteringParams:
    enabled = bool(_resolve_dataset_override(params, config, "gene_filtering", config.gene_filtering_enabled_default))
    quantile_range = _resolve_quantile_triplet(
        _resolve_dataset_override(params, config, "gene_filtering_quantile_range", config.gene_filtering_quantile_range),
        "gene_filtering_quantile_range",
    )
    filtering_type = str(
        _resolve_dataset_override(params, config, "gene_filtering_type")
        or config.gene_list_type
    )
    if quantile_range is None and "quantile_range" in filtering_type:
        quantile_range = _resolve_quantile_triplet(config.gene_quantile_range, "gene_quantile_range")
    q_col_name = _resolve_quantile_col_names(
        _resolve_dataset_override(params, config, "gene_filtering_q_col_name", config.gene_filtering_q_col_name),
        quantile_range,
        "gene_filtering_q_col_name",
    )
    high_corr_gene_file = _resolve_reusable_high_corr_gene_file(
        params.get("gene_filtering_high_corr_gene_file"),
        f'Mixed dataset "{dataset_name}" gene filtering override',
    )
    if high_corr_gene_file is None and config.high_corr_gene_file_path not in (None, ""):
        high_corr_gene_file = _resolve_reusable_high_corr_gene_file(
            config.high_corr_gene_file_path,
            f'Mixed dataset "{dataset_name}" shared gene filtering fallback',
        )
    supported_gene_filtering_types = {
        "high_corr_gene",
        "high_corr_gene_and_quantile_range",
    }
    if (
        enabled
        and high_corr_gene_file is None
        and filtering_type not in supported_gene_filtering_types
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" uses legacy gene_filtering_type={filtering_type!r}. '
            "Migrate to gene_filtering_type: high_corr_gene or "
            "high_corr_gene_and_quantile_range."
        )
    correlation_reference_dataset = None
    if enabled and high_corr_gene_file is None and "high_corr_gene" in filtering_type:
        if "gene_filtering_correlation_reference_dataset" in params:
            correlation_reference_dataset = params["gene_filtering_correlation_reference_dataset"]
        else:
            correlation_reference_dataset = getattr(
                config,
                "gene_filtering_correlation_reference_dataset",
                None,
            )
    if correlation_reference_dataset not in (None, ""):
        correlation_reference_dataset = str(correlation_reference_dataset).strip() or None
    if correlation_reference_dataset == dataset_name:
        if enabled:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" cannot use itself as a gene-correlation reference.'
            )
        correlation_reference_dataset = None
    if enabled and high_corr_gene_file is None and not correlation_reference_dataset:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" requires '
            '"gene_filtering_correlation_reference_dataset" or a supplied gene list '
            'before generation. No implicit pilot or target-derived correlations are allowed.'
        )
    if correlation_reference_dataset:
        dataset_definitions = getattr(config, "_dataset_definitions", {})
        dataset_order = getattr(config, "_dataset_order", [])
        source_params = dataset_definitions.get(correlation_reference_dataset)
        if source_params is None:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" references unknown '
                f'gene-correlation source dataset "{correlation_reference_dataset}".'
            )
        if dataset_name not in dataset_order or correlation_reference_dataset not in dataset_order:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" and its gene-correlation source must be loaded '
                'through SimuConfig.from_yaml so their YAML order is available.'
            )
        if dataset_order.index(correlation_reference_dataset) >= dataset_order.index(dataset_name):
            raise ValueError(
                f'Gene-correlation source dataset "{correlation_reference_dataset}" must appear '
                f'before Mixed dataset "{dataset_name}" in the configuration.'
            )
        source_type = str(source_params.get("dataset_type", "")).strip().lower()
        if source_type != "mixed":
            raise ValueError(
                f'Gene-correlation source dataset "{correlation_reference_dataset}" must have '
                '"dataset_type: Mixed".'
            )
        source_sampling_method = str(source_params.get("sampling_method_prop", "segment")).strip().lower()
        if source_sampling_method != "segment":
            raise ValueError(
                f'Gene-correlation source dataset "{correlation_reference_dataset}" must use '
                '"sampling_method_prop: segment".'
            )
        source_gep_filtering = bool(
            source_params.get("gep_filtering", config.gep_filtering_enabled_default)
        )
        if source_gep_filtering:
            raise ValueError(
                f'Gene-correlation source dataset "{correlation_reference_dataset}" must set '
                '"gep_filtering: false".'
            )
        source_gene_filtering = bool(
            source_params.get("gene_filtering", config.gene_filtering_enabled_default)
        )
        if source_gene_filtering:
            raise ValueError(
                f'Gene-correlation source dataset "{correlation_reference_dataset}" must set '
                '"gene_filtering: false".'
            )

    plot_pca = params.get("plot_pca_for_comparison")
    if plot_pca is None:
        plot_pca = params.get("gene_filtering_plot_pca")
    if plot_pca is None:
        plot_pca = getattr(config, "plot_pca_for_comparison", None)
    if plot_pca is None:
        plot_pca = getattr(config, "gene_filtering_plot_pca", True)

    variance_threshold = _resolve_dataset_override(
        params, config, "gene_filtering_reference_variance_threshold", None)
    if variance_threshold is not None:
        if (isinstance(variance_threshold, bool)
                or not isinstance(variance_threshold, (int, float))
                or not np.isfinite(variance_threshold) or variance_threshold < 0):
            raise ValueError("gene_filtering_reference_variance_threshold must be finite and >= 0, or null.")
        variance_threshold = float(variance_threshold)
    n_sample_for_pca = (
        _resolve_pca_sample_counts(
            _resolve_dataset_override(params, config, "n_sample_for_pca", None),
            dataset_name,
            params.get("n_samples"),
        )
        if plot_pca
        else None
    )
    pca_sample_seed = _resolve_dataset_override(params, config, "pca_sample_seed", 42)
    if isinstance(pca_sample_seed, bool) or not isinstance(pca_sample_seed, int) or pca_sample_seed < 0:
        raise ValueError(f'"pca_sample_seed" must be a nonnegative integer for Mixed dataset "{dataset_name}".')
    incremental_pca_batch_size = _resolve_dataset_override(
        params, config, "incremental_pca_batch_size", 5000)
    if (isinstance(incremental_pca_batch_size, bool)
            or not isinstance(incremental_pca_batch_size, int)
            or incremental_pca_batch_size < 2):
        raise ValueError(
            f'"incremental_pca_batch_size" must be an integer >= 2 for Mixed dataset "{dataset_name}".'
        )
    comparison_pca_solver = _resolve_dataset_override(
        params, config, "comparison_pca_solver", "auto"
    )
    if comparison_pca_solver not in ("auto", "incremental", "randomized"):
        raise ValueError(
            '"comparison_pca_solver" must be "auto", "incremental", or "randomized".'
        )
    comparison_pca_threads = _resolve_dataset_override(
        params, config, "comparison_pca_threads", 4
    )
    if (
        isinstance(comparison_pca_threads, bool)
        or not isinstance(comparison_pca_threads, int)
        or comparison_pca_threads < 1
    ):
        raise ValueError('"comparison_pca_threads" must be a positive integer.')
    always_keep_core_marker_genes = _resolve_dataset_override(
        params,
        config,
        "always_keep_core_marker_genes",
        getattr(config, "always_keep_core_marker_genes", False),
    )
    if not isinstance(always_keep_core_marker_genes, bool):
        raise ValueError('"always_keep_core_marker_genes" must be a boolean.')
    exclude_platform_blacklist = _resolve_dataset_override(
        params,
        config,
        "exclude_platform_blacklist",
        getattr(config, "exclude_platform_blacklist", False),
    )
    if not isinstance(exclude_platform_blacklist, bool):
        raise ValueError('"exclude_platform_blacklist" must be a boolean.')
    output_marker_genes = (
        _wf().DEFAULT_OUTPUT_MARKER_GENE_LIST
        if enabled and always_keep_core_marker_genes
        else ()
    )
    resolved = ResolvedGeneFilteringParams(
        enabled=enabled,
        reference_file=_resolve_optional_path_value(
            _resolve_dataset_override(params, config, "gene_filtering_reference_file", config.gene_filtering_reference_file)
        ) or str(config.tcga_merged_tpm_file_path),
        filtering_type=filtering_type,
        quantile_range=quantile_range,
        q_col_name=q_col_name,
        corr_threshold=float(_resolve_dataset_override(params, config, "gene_filtering_corr_threshold", config.gene_filtering_corr_threshold)),
        n_gene_max=int(_resolve_dataset_override(params, config, "gene_filtering_n_gene_max", config.gene_filtering_n_gene_max)),
        high_corr_gene_file=high_corr_gene_file,
        save_filtered_h5ad=bool(
            _resolve_dataset_override(params, config, "gene_filtering_save_filtered_h5ad", config.gene_filtering_save_filtered_h5ad)
        ),
        filtered_dataset_postfix=_resolve_dataset_override(
            params,
            config,
            "gene_filtering_filtered_dataset_postfix",
            config.gene_filtering_filtered_dataset_postfix,
        ),
        plot_pca=bool(plot_pca),
        pca_n_components=int(
            _resolve_dataset_override(params, config, "gene_filtering_pca_n_components", config.gene_filtering_pca_n_components)
        ),
        pca_figsize=tuple(
            float(v)
            for v in _resolve_dataset_override(params, config, "gene_filtering_pca_figsize", config.gene_filtering_pca_figsize)
        ),
        n_sample_for_pca=n_sample_for_pca,
        pca_sample_seed=pca_sample_seed,
        incremental_pca_batch_size=incremental_pca_batch_size,
        comparison_pca_solver=comparison_pca_solver,
        comparison_pca_threads=comparison_pca_threads,
        correlation_reference_dataset=correlation_reference_dataset or None,
        reference_variance_threshold=variance_threshold,
        always_keep_core_marker_genes=always_keep_core_marker_genes,
        output_marker_genes=output_marker_genes,
        exclude_platform_blacklist=exclude_platform_blacklist,
    )
    if len(resolved.pca_figsize) != 2:
        raise ValueError('"gene_filtering_pca_figsize" must contain exactly two values.')
    if resolved.enabled and not resolved.reference_file:
        raise ValueError(
            f'"gene_filtering_reference_file" must be set when gene filtering is enabled for Mixed dataset "{dataset_name}".'
        )
    if (
        resolved.enabled
        and resolved.filtering_type == "high_corr_gene_and_quantile_range"
        and not resolved.save_filtered_h5ad
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" uses '
            '"high_corr_gene_and_quantile_range", which requires '
            '"gene_filtering_save_filtered_h5ad: true".'
        )
    if resolved.plot_pca and not resolved.reference_file:
        raise ValueError(
            f'"gene_filtering_reference_file" must be set when PCA comparison is enabled for Mixed dataset "{dataset_name}".'
        )
    if resolved.enabled:
        if "quantile_range" in resolved.filtering_type and resolved.quantile_range is None:
            raise ValueError(
                f'"gene_filtering_quantile_range" must be set when the filtering type uses quantile_range for Mixed dataset "{dataset_name}".'
            )
        if resolved.q_col_name is not None and resolved.quantile_range is not None:
            if len(resolved.q_col_name) != len(resolved.quantile_range):
                raise ValueError(
                    f'"gene_filtering_q_col_name" must match the length of the quantile range for Mixed dataset "{dataset_name}".'
                )
    if resolved.plot_pca and resolved.pca_n_components < 2:
        raise ValueError(
            f'"gene_filtering_pca_n_components" must be >= 2 when plot_pca_for_comparison is enabled for Mixed dataset "{dataset_name}".'
        )
    if (
        resolved.plot_pca
        and (
            resolved.n_sample_for_pca is not None
            or resolved.comparison_pca_solver != "auto"
            or (
                isinstance(params.get("n_samples"), int)
                and params["n_samples"] > _wf().AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD
            )
        )
        and resolved.incremental_pca_batch_size < 2 * resolved.pca_n_components
    ):
        raise ValueError(
            f'"incremental_pca_batch_size" must be at least twice the number of '
            f"PCA components for Mixed dataset {dataset_name!r}."
        )
    return resolved


def _resolve_stratify_by_dataset(
    params: Dict[str, Any],
    config: SimuConfig,
) -> str:
    allowed = {"none", "balanced_quota", "balanced_quota_subsampled"}
    override = params.get("stratify_by_dataset", None)
    if override is not None:
        value = str(override).strip()
        if value not in allowed:
            raise ValueError(
                f'Invalid params.stratify_by_dataset override: {override!r}. '
                f'Expected one of {sorted(allowed)}.'
            )
        return value
    value = str(getattr(config, "stratify_by_dataset", "none")).strip()
    if value not in allowed:
        raise ValueError(
            f'Invalid parameters.stratify_by_dataset: {value!r}. '
            f'Expected one of {sorted(allowed)}.'
        )
    return value


def _resolve_neighbor_sampling_scheme(params: Dict[str, Any]) -> str:
    allowed = {"single_anchor", "two_half_anchor"}
    value = str(params.get("neighbor_sampling_scheme", "single_anchor")).strip()
    if value not in allowed:
        raise ValueError(
            f'Invalid SCT "neighbor_sampling_scheme": {value!r}. '
            f'Expected one of {sorted(allowed)}.'
        )
    return value


def _resolve_selected_subtypes_by_cell_type(
    params: Dict[str, Any],
    config: SimuConfig,
) -> Dict[str, List[str] | str] | None:
    value = params.get("selected_subtypes_by_cell_type", None)
    if value in (None, ""):
        return None
    if not isinstance(value, dict):
        raise ValueError('"selected_subtypes_by_cell_type" must be a mapping from parent cell type to subtype list.')

    normalized: Dict[str, List[str]] = {}
    for parent_cell_type, subtypes in value.items():
        parent_name = str(parent_cell_type).strip()
        if parent_name == "":
            raise ValueError('Invalid empty parent cell type in "selected_subtypes_by_cell_type".')
        if parent_name not in config.cell_type2subtypes:
            raise ValueError(
                f'Unknown parent cell type in "selected_subtypes_by_cell_type": {parent_name!r}. '
                f'Available parent cell types: {sorted(config.cell_type2subtypes)}'
            )
        if isinstance(subtypes, str) and subtypes.strip().lower() == "auto":
            normalized[parent_name] = "auto"
            continue
        if isinstance(subtypes, str) or subtypes in (None, ""):
            raise ValueError(
                f'"selected_subtypes_by_cell_type[{parent_name}]" must be a non-empty list of subtype names.'
            )
        cleaned_subtypes = [str(subtype).strip() for subtype in list(subtypes)]
        if any(subtype == "" for subtype in cleaned_subtypes):
            raise ValueError(
                f'Invalid empty subtype name found in "selected_subtypes_by_cell_type[{parent_name}]".'
            )
        deduped_subtypes = list(dict.fromkeys(cleaned_subtypes))
        if not deduped_subtypes:
            raise ValueError(
                f'"selected_subtypes_by_cell_type[{parent_name}]" must contain at least one subtype.'
            )
        allowed_subtypes = set(config.cell_type2subtypes[parent_name])
        invalid_subtypes = [subtype for subtype in deduped_subtypes if subtype not in allowed_subtypes]
        if invalid_subtypes:
            raise ValueError(
                f'Invalid subtype(s) for parent cell type {parent_name!r}: {invalid_subtypes}. '
                f'Allowed subtypes: {config.cell_type2subtypes[parent_name]}'
            )
        normalized[parent_name] = deduped_subtypes
    return normalized


def _resolve_configured_segment_prior(
    dataset_name: str, params: Dict[str, Any], config: SimuConfig,
):
    """Validate and resolve explicitly configured filtered-segment priors."""
    prior = params.get("cell_prop_prior")
    enlargement = params.get("enlarge_cell_prop_prior")
    if prior is None and enlargement is None:
        return None
    dataset_type = str(params.get("dataset_type", "mixed")).lower()
    sampling_method = params.get("sampling_method_prop", "segment")
    filtering = bool(_resolve_dataset_override(
        params, config, "gep_filtering", getattr(config, "gep_filtering_enabled_default", False),
    ))
    supported = dataset_type == "mixed" and sampling_method == "segment" and filtering
    if (isinstance(prior, str) or enlargement is not None) and not supported:
        raise ValueError(
            f'Mixed dataset "{dataset_name}": the cell_prop_prior preset and '
            '"enlarge_cell_prop_prior" require segment sampling with gep_filtering: true.'
        )
    if enlargement is not None and prior is None:
        raise ValueError('"enlarge_cell_prop_prior" requires an explicit cell_prop_prior.')
    if prior is None or not supported:
        return prior
    mapping = _resolve_dataset_override(
        params, config, "cell_type2subtypes", config.cell_type2subtypes,
    )
    output_mapping = restrict_cell_type2subtype_to_output_types(mapping, config.output_types)
    cell_types = flatten_cell_type2subtype(output_mapping)
    return resolve_segment_cell_prop_prior(
        cell_types, prior, 0.0 if enlargement is None else enlargement,
    )


def preflight_segment_cell_prop_priors(config: SimuConfig, datasets: Dict[str, Dict[str, Any]]) -> None:
    """Validate segment prior settings for all datasets before simulation."""
    for dataset_name, params in datasets.items():
        for seed_name in ("sct_sampling_seed", "mixed_serial_seed"):
            validate_seed(
                _resolve_dataset_override(params, config, seed_name, getattr(config, seed_name, None)),
                f'{seed_name} for dataset "{dataset_name}"',
            )
        _resolve_configured_segment_prior(dataset_name, params, config)
        _resolve_parallel_candidate_settings(dataset_name, params, config)


def _resolve_parallel_candidate_settings(dataset_name, params, config):
    if str(params.get("dataset_type", "mixed")).lower() == "sct":
        return 0, None
    workers = _resolve_dataset_override(params, config, "mixed_candidate_workers", 0)
    seed = _resolve_dataset_override(params, config, "mixed_candidate_seed", None)
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 0:
        raise ValueError('"mixed_candidate_workers" must be a non-negative integer.')
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
    ):
        raise ValueError('"mixed_candidate_seed" must be a non-negative integer or null.')
    if workers:
        if seed is None:
            raise ValueError(f'Mixed dataset "{dataset_name}" requires "mixed_candidate_seed".')
        enabled = _resolve_dataset_override(
            params, config, "gep_filtering", getattr(config, "gep_filtering_enabled_default", False)
        )
        method = _resolve_dataset_override(
            params, config, "gep_filtering_method", getattr(config, "gep_filtering_method", "median_gep")
        )
        sampling_method = params.get("sampling_method_prop", "segment")
        if (sampling_method not in ("segment", "dirichlet")
                or not enabled or method not in ("mgep", "median_gep")):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" requires segment or Dirichlet sampling '
                "and mgep or PCA-space L1 median_gep filtering for parallel candidates."
            )
        if method == "median_gep":
            in_pca = _resolve_dataset_override(
                params, config, "gep_filtering_in_pca_space",
                getattr(config, "gep_filtering_in_pca_space", True),
            )
            if "gep_filtering_in_pca_space" not in params:
                in_pca = params.get("filtering_in_pca_space", in_pca)
            norm = _resolve_dataset_override(
                params, config, "gep_norm_ord", getattr(config, "gep_norm_ord", 1),
            )
            if not in_pca or norm != 1:
                raise ValueError(
                    f'Mixed dataset "{dataset_name}" requires PCA-space L1 median_gep '
                    'filtering for parallel candidates: set "gep_filtering_in_pca_space: true" '
                    'and "gep_norm_ord: 1".'
                )
        if getattr(config, "mixed_sct_loading_mode", "auto") == "lazy":
            raise ValueError("Parallel candidates require an eager SCT reference, not lazy loading.")
    return int(workers), None if seed is None else int(seed)


def _register_cached_mixed_outputs(
    config, dataset_name, generated_file, fraction_file, result_dir, summary,
):
    if not hasattr(config, "_generated_mixed_outputs"):
        config._generated_mixed_outputs = {}
    correlation_file = summary.get("full_gene_corr_with_cell_fraction_file")
    config._generated_mixed_outputs[dataset_name] = {
        "generated_bulk_gep_file": Path(generated_file),
        "generated_cell_fraction_file": Path(fraction_file),
        "result_dir": result_dir,
        "full_gene_corr_with_cell_fraction_file": (
            Path(correlation_file)
            if correlation_file and Path(correlation_file).exists()
            else None
        ),
    }
