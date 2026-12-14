import json
import os
import re
import shutil
import uuid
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

from .config import DEFAULT_OUTPUT_MARKER_GENE_LIST
from .utility import do_pca_analysis, plot_pca, safe_pca_transform
from .utility import cal_corr_gene_exp_with_cell_frac
# Assuming these are existing imports in your project
from .utility import ReadH5AD, ReadExp, create_h5ad_dataset
from .utility import check_dir, non_log2cpm, log2_transform, get_gene_list_filtered_by_quantile_range
from .simulation import BulkGEPGenerator, SingleCellTypeGEPGenerator, GEPGenerationConfig
from .simulation.all_cell_neighbors import validate_cell_cap
from .simulation.comparison_pca import (
    RANDOMIZED_PCA_OVERSAMPLES,
    RANDOMIZED_PCA_POWER_ITERATIONS,
    RANDOMIZED_PCA_VERSION,
    fit_streaming_comparison_pca,
)
from .simulation.sampling import (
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
from .sct_imputation import run_sorted_bulk_guided_sct_imputation
from .simulation.sample_diversity import run_sct_sample_diversity_analysis
from .simulation.simu_helper import normalize_n_base_values
from .simulation.sampling_seeds import validate_seed
from .simulation.filtering import (
    FixedGeneFilter, NORMALIZATION_VERSION, identity_hash,
    identity_differs_only_by_output_marker_retention, normalize_selected,
    select_fixed_genes, reference_variance_mask, validate_metadata,
    normalize_cancer_type_overrides, validate_cancer_type_pca_target,
    validate_gep_filtering_method, write_metadata,
)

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
    version = str(version_value).strip()
    allowed_versions = {"original", "sorted_bulk_imputed"}
    if version not in allowed_versions:
        raise ValueError(
            f'Invalid "sct_reference.version" for {context}: '
            f'{version_value!r}. Expected one of {sorted(allowed_versions)}.'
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
        if requested_version == "original":
            resolved_sct_path = generated_outputs["original"]
        else:
            resolved_sct_path = generated_outputs["sorted_bulk_imputed"]
            if resolved_sct_path in (None, ""):
                raise ValueError(
                    f'Mixed dataset "{dataset_name}" requested the "sorted_bulk_imputed" version '
                    f'of SCT dataset "{referenced_dataset_name}", but that SCT dataset does not '
                    f'have an imputed output. Set `apply_sorted_bulk_imputation: true` for the '
                    f'referenced SCT dataset or use `version: "original"`.'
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


# --- 1. Configuration Management ---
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
    sample_diversity_distance_metric: Literal["cosine", "l2"] = "cosine"
    sample_diversity_min_samples_per_cell_type: int = 5
    stratify_by_dataset: Literal["none", "balanced_quota"] = "none"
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
        )
        for name in required_path_fields:
            setattr(self, name, Path(getattr(self, name)))
        for name in optional_path_fields:
            value = getattr(self, name)
            setattr(self, name, Path(value) if value not in (None, "") else None)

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
        high_corr_gene_list = _read_gene_list_file(high_corr_gene_list_file)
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
    output_marker_genes = (
        DEFAULT_OUTPUT_MARKER_GENE_LIST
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
                and params["n_samples"] > AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD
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
    allowed = {"none", "balanced_quota"}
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


# --- 2. Main Workflow Function ---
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


def _run_marker_only_cached_refilter(
    dataset_name,
    generated_file,
    fraction_file,
    n_samples,
    config,
    gene_params,
    filtering_space,
    bulk_generator,
):
    """Refresh post-GEP outputs when only output-marker retention changed."""
    if not getattr(bulk_generator, "_marker_only_filtering_identity_reuse", False):
        return None
    if gene_params.filtering_type != "high_corr_gene_and_quantile_range":
        raise ValueError(
            f'Mixed dataset "{dataset_name}" has a marker-only cache identity change, '
            "but its gene-filtering mode is not high_corr_gene_and_quantile_range."
        )

    result_dir = Path(filtering_space.result_dir)
    summary_path = result_dir / "mixed_dataset_summary.json"
    metadata_path = result_dir / "filtering_metadata.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        source_filtering_identity = bulk_generator._marker_only_source_filtering_identity
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" cannot reuse its accepted H5AD without '
            "readable filtering metadata and a completed summary."
        ) from exc

    if not isinstance(source_filtering_identity, dict) or (
        metadata.get("identity") != source_filtering_identity
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" has inconsistent source filtering metadata.'
        )
    source_identity_hash = identity_hash(source_filtering_identity)
    current_identity_hash = identity_hash(filtering_space.identity)
    requested_markers = list(gene_params.output_marker_genes or ())
    marker_identity = filtering_space.identity.get(
        "always_keep_output_marker_genes", {}
    )
    available_markers = list(marker_identity.get("available", ()))
    missing_from_fixed = sorted(set(requested_markers) - set(filtering_space.genes))
    missing_from_reference = sorted(set(requested_markers) - set(available_markers))
    if missing_from_fixed or missing_from_reference:
        missing = sorted(set(missing_from_fixed) | set(missing_from_reference))
        raise ValueError(
            f'Mixed dataset "{dataset_name}" cannot retain all requested output markers; '
            f"markers absent from the fixed gene set or shared references: {missing}."
        )

    expected_output = _build_filtered_h5ad_path(
        generated_file, gene_params.filtering_type, gene_params.filtered_dataset_postfix
    )
    recorded_output = summary.get("filtered_bulk_gep_file")
    if (
        summary.get("dataset_type") != "Mixed"
        or summary.get("generated_bulk_gep_file") != str(generated_file)
        or summary.get("generated_cell_fraction_file") != str(fraction_file)
        or summary.get("generated_n_samples") != n_samples
        or summary.get("gene_filtering_enabled") is not True
        or summary.get("gene_filtering_type") != gene_params.filtering_type
        or not recorded_output
        or Path(recorded_output).resolve() != expected_output.resolve()
        or summary.get("fixed_gene_list_hash") != filtering_space.gene_hash
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" summary does not match the accepted '
            "H5AD and current post-GEP filter configuration."
        )

    quantile_summary = summary.get("post_gep_gene_quantile_filter") or {}
    if quantile_summary.get("quantile_range") != list(gene_params.quantile_range):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" gene quantile range changed along with '
            "the marker identity. Refilter marker retention and quantile settings "
            "in separate runs."
        )

    previous_refilter = summary.get("post_gep_marker_refilter") or {}
    summary_identity_hash = summary.get("filtering_cache_identity")
    if summary_identity_hash not in (source_identity_hash, current_identity_hash):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" summary filtering identity is incompatible '
            "with the accepted H5AD."
        )
    if summary_identity_hash == current_identity_hash and (
        previous_refilter.get("source_filtering_identity_hash") != source_identity_hash
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" summary does not record the source '
            "filtering identity for this marker-only refilter."
        )

    rebuild_marker = _post_gep_rebuild_marker_path(result_dir)
    if expected_output.is_file() and not rebuild_marker.exists():
        logging.info(
            'Mixed dataset "%s": post-quantile H5AD already exists; skipping '
            "marker-only refilter. Remove that filtered H5AD to rebuild it.",
            dataset_name,
        )
        _register_cached_mixed_outputs(
            config, dataset_name, generated_file, fraction_file, result_dir, summary
        )
        return str(generated_file)

    filtered_metadata_path = expected_output.with_suffix(".metadata.json")
    expected_accepted_hash = previous_refilter.get("accepted_bulk_hash")
    if filtered_metadata_path.is_file():
        try:
            previous_artifact = json.loads(
                filtered_metadata_path.read_text(encoding="utf-8")
            )["identity"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" previous post-filter metadata is '
                "unreadable; refusing to reuse the accepted H5AD."
            ) from exc
        previous_filtering_identity = previous_artifact.get("filtering_identity")
        source_identity_matches = previous_filtering_identity == source_filtering_identity
        current_identity_matches = previous_filtering_identity == filtering_space.identity
        previous_refilter_identity = previous_artifact.get("marker_only_refilter") or {}
        if current_identity_matches and (
            previous_refilter_identity.get("source_filtering_identity_hash")
            != source_identity_hash
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" post-filter metadata has an '
                "incompatible marker-refilter source identity."
            )
        if not (
            source_identity_matches
            or current_identity_matches
            or identity_differs_only_by_output_marker_retention(
                previous_filtering_identity,
                filtering_space.identity,
            )
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" previous post-filter metadata has an '
                "incompatible filtering identity."
            )
        if (
            previous_artifact.get("gene_filtering_type") != gene_params.filtering_type
            or previous_artifact.get("gene_filtering_quantile_range")
            != list(gene_params.quantile_range)
            or previous_artifact.get("gene_filtering_quantile_columns")
            != list(gene_params.q_col_name)
            or previous_artifact.get("fixed_gene_list_hash") != filtering_space.gene_hash
            or Path(previous_artifact.get("accepted_bulk_file", "")).resolve()
            != Path(generated_file).resolve()
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" previous post-filter metadata does not '
                "match the current quantile settings and accepted H5AD."
            )
        expected_accepted_hash = previous_artifact.get("accepted_bulk_hash")
    elif not rebuild_marker.exists():
        raise ValueError(
            f'Mixed dataset "{dataset_name}" is missing post-filter metadata needed to '
            "validate a marker-only rebuild. Restore it or use a fresh dataset name."
        )

    marker_refilter_metadata = {
        "source_filtering_identity_hash": source_identity_hash,
        "protected_output_marker_genes": requested_markers,
        "expected_accepted_bulk_hash": expected_accepted_hash,
    }
    rebuild_marker = _prepare_post_gep_quantile_rebuild(
        dataset_name, generated_file, gene_params, filtering_space
    )
    if rebuild_marker is None and expected_output.is_file():
        logging.info(
            'Mixed dataset "%s": post-quantile H5AD already exists; skipping '
            "marker-only refilter.",
            dataset_name,
        )
        _register_cached_mixed_outputs(
            config, dataset_name, generated_file, fraction_file, result_dir, summary
        )
        return str(generated_file)

    outputs = _run_gene_filtering_postprocess(
        dataset_name=dataset_name,
        generated_bulk_gep_fp=generated_file,
        params=config._dataset_definitions.get(dataset_name, {}),
        config=config,
        resolved_params=gene_params,
        filtering_space=filtering_space,
        marker_refilter_metadata=marker_refilter_metadata,
    )
    filtered_artifact_identity = json.loads(
        Path(outputs["filtered_bulk_gep_file"])
        .with_suffix(".metadata.json")
        .read_text(encoding="utf-8")
    )["identity"]
    final_genes = _read_gene_list_file(outputs["gene_list_file"])
    refreshed_summary = dict(summary)
    summary_identity = json.loads(json.dumps(filtering_space.identity, default=str))
    summary_generation = summary_identity.get("generation", {})
    if summary_generation.get("simu_method") == "mul":
        configured_total = summary_generation.get("total_cell_number")
        summary_generation["configured_total_cell_number"] = configured_total
        summary_generation["total_cell_number"] = 1
    refreshed_summary.update({
        "filtering_identity": summary_identity,
        "filtering_cache_identity": current_identity_hash,
        "fixed_gene_list_hash": filtering_space.gene_hash,
        "fixed_gene_list_file": str(filtering_space.gene_list_file),
        "filtered_bulk_gep_file": outputs["filtered_bulk_gep_file"],
        "filtered_n_samples": n_samples,
        "filtered_n_genes": len(final_genes),
        "removed_n_genes": len(filtering_space.genes) - len(final_genes),
        "filtered_gene_count": len(final_genes),
        "gene_list_file": outputs["gene_list_file"],
        "post_gep_gene_quantile_filter": outputs["post_gep_gene_quantile_filter"],
        "post_gep_marker_refilter": {
            "source_filtering_identity_hash": source_identity_hash,
            "accepted_bulk_hash": filtered_artifact_identity["accepted_bulk_hash"],
            "protected_output_marker_genes": requested_markers,
            "available_output_marker_genes": available_markers,
        },
    })
    refreshed_summary.pop("status", None)
    for field_name in (
        "post_gep_quantile_pca_model_file",
        "post_gep_quantile_pca_data_file",
        "post_gep_quantile_pca_plot_file",
        "post_gep_quantile_pca_runs",
    ):
        if field_name in outputs:
            refreshed_summary[field_name] = outputs[field_name]
    _write_json_atomically(summary_path, refreshed_summary)
    if rebuild_marker is not None:
        rebuild_marker.unlink()

    _register_cached_mixed_outputs(
        config, dataset_name, generated_file, fraction_file, result_dir, refreshed_summary
    )
    logging.info(
        'Mixed dataset "%s": rebuilt post-quantile output from the accepted H5AD; '
        "no Mixed profiles were regenerated.",
        dataset_name,
    )
    return str(generated_file)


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
    else:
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

    # 1. Initialize generator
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
    if dataset_type == 'sct':  # single-cell-type dataset
        logging.info(f"   > Using Single-Cell-Type GEP Generation for {dataset_name}")
        resolved_selected_subtypes = _resolve_selected_subtypes_by_cell_type(
            params=params,
            config=config,
        )
        if resolved_selected_subtypes:
            logging.info(f"   > selected_subtypes_by_cell_type: {resolved_selected_subtypes}")
        if 'sampling_method_gep' not in params:
            raise ValueError(
                f'Missing "sampling_method_gep" for SCT dataset "{dataset_name}". '
                'Please set params["sampling_method_gep"] explicitly to "random" or "n_neighbors".'
            )
        sampling_method_gep = params.get('sampling_method_gep')
        neighbor_sampling_scheme = _resolve_neighbor_sampling_scheme(params)
        max_cells_per_cell_type = validate_cell_cap(
            params.get("max_cells_per_cell_type", 15000),
            sampling_method_gep, neighbor_sampling_scheme,
        )
        logging.info(f"   > neighbor_sampling_scheme: {neighbor_sampling_scheme}")

        sc_dataset_dir = simu_bulk_dir / (
            f'generated_sct_dataset_{n_sc_datasets}ds_{_n_base_output_tag(n_base)}_all_subtypes'
        )
        sct_generator = SingleCellTypeGEPGenerator(
            simu_bulk_dir=sc_dataset_dir,
            cell_type2subtype=config.cell_type2subtypes,
            sc_dataset_ids=config.sc_dataset_ids,
            cancer_cell_dataset_ids=params.get('cancer_cell_dataset_ids', None),
            non_cancer_cell_dataset_ids=params.get('non_cancer_cell_dataset_ids', None),
            stratify_by_dataset=resolved_stratify,
            selected_subtypes_by_cell_type=resolved_selected_subtypes,
            stratify_seed=config.sorted_bulk_imputation_seed,
            bulk_dataset_name=dataset_name,
            merged_sc_dataset_file_path=config.merged_sc_dataset_file_path,
            zero_ratio_threshold=params.get('zero_ratio_threshold', 0.97),
            cell_type_col_name=params.get('cell_type_col', 'cell_type'),
            subtype_col_name=params.get('cell_subtype_col', 'cell_subtype'),
            output_types=config.output_types,
            sampling_method_gep=sampling_method_gep,
        )
        generated_sct_fp = sct_generator.generated_bulk_gep_fp
        if not generated_sct_fp.exists():
            if isinstance(n_base, ResolvedNBaseValues):
                n_base_for_sampling = list(n_base.values)
                n_base_seed = n_base.seed
            else:
                n_base_for_sampling = n_base
                n_base_seed = config.n_base_seed
            sct_sampling_seed = validate_seed(
                _resolve_dataset_override(
                    params, config, "sct_sampling_seed",
                    getattr(config, "sct_sampling_seed", None),
                ),
                "sct_sampling_seed",
            )
            seed_options = (
                {} if sct_sampling_seed is None else {"sct_sampling_seed": sct_sampling_seed}
            )
            sct_generator.generate_samples(n_sample_each_cell_type=params['n_samples'],
                                           sample_type='positive',
                                           simu_method='ave',  # average multiple cells to get one sct GEP
                                           sep_by_patient=False,
                                           n_base_for_positive_samples=n_base_for_sampling,
                                           n_base_seed=n_base_seed,
                                           sampling_method=sampling_method_gep, # sampling method for finding single cells
                                           neighbor_sampling_scheme=neighbor_sampling_scheme,
                                           max_cells_per_cell_type=max_cells_per_cell_type,
                                           **seed_options,
                                           )
            logging.info(f"   > Single-Cell-Type Dataset Generation Completed for {dataset_name}")
        else:
            logging.info(f"   > Single-Cell-Type GEP file exists: {generated_sct_fp}")
        current_sct_output_path = generated_sct_fp
        imputed_sct_fp = None
        if params.get('apply_sorted_bulk_imputation', False):
            imputed_sct_fp = _run_sorted_bulk_imputation_for_sct_dataset(
                dataset_name=dataset_name,
                generated_sct_fp=generated_sct_fp,
                params=params,
                config=config,
            )
            current_sct_output_path = imputed_sct_fp
            logging.info("   > Recorded imputed SCT dataset for %s: %s", dataset_name, imputed_sct_fp)
        config._generated_sct_outputs[dataset_name] = {
            "original": generated_sct_fp,
            "sorted_bulk_imputed": imputed_sct_fp,
        }
        _run_sample_diversity_for_sct_dataset(
            dataset_name=dataset_name,
            params=params,
            config=config,
            sct_dataset_file_path=current_sct_output_path,
        )
        return str(current_sct_output_path)
    else:  # mixed bulk GEPs
        logging.info(f"   > Using Bulk GEP (with Mixed Cell Type) Generation for Dataset {dataset_name}")
        if simu_mode == "simulation_for_stat":
            _register_statistics_inputs(dataset_name, params, config)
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
                    estimate_cell_prop_maxima_from_pred_cell_props(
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
        bulk_generator = BulkGEPGenerator(
            simu_bulk_dir=simu_bulk_dir,
            merged_sc_dataset_file_path=config.merged_sc_dataset_file_path,
            cell_type2subtype=resolved_cell_type2subtypes,
            sc_dataset_ids=config.sc_dataset_ids,
            stratify_by_dataset=resolved_stratify,
            stratify_seed=config.sorted_bulk_imputation_seed,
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
            probe = ReadH5AD(resolved_sct_dataset_file_path, backed="r")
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
            filtering_space = _prepare_fixed_gene_filter(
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
        marker_refilter_result = _run_marker_only_cached_refilter(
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
                logging.info(
                    "   > Completed Mixed dataset cache is valid for %s; "
                    "skipping post-processing.",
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
            distance_plot_paths = _save_gep_distance_distribution(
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

        _save_cancer_cell_fraction_distribution(
            dataset_name=dataset_name,
            cell_fraction_file_path=bulk_generator.generated_cell_fraction_fp,
            output_dir=Path(simu_bulk_dir) / dataset_name,
            plot_all_cell_types=(
                sampling_method_prop == "dirichlet" or resolved_gep_filtering.enabled
            ),
        )
        estimated_alpha_path = None
        if sampling_method_prop == "dirichlet" and pred_cell_prop_file_path not in (None, ""):
            estimated_alpha_path = _save_estimated_dirichlet_alpha_from_pred_cell_props(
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
            postprocess_outputs = _run_gene_filtering_postprocess(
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
        _build_mixed_dataset_summary(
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

        return str(generated_bulk_gep_fp)


# --- 3. Internal Helper Functions ---
def _write_statistics_summary(path, dataset_name, generation, generator,
                              max_batches, gene_filtering):
    """Publish a completed statistics report without overwriting a previous run."""
    space = generator.filtering_space
    total = generator.gep_filtering_input_n_samples
    kept = generator.gep_filtering_kept_n_samples
    generation_settings = {
        key: value for key, value in vars(generation).items()
        if key not in ("filtering_space", "log_file_path")
    }
    generation_settings["dirichlet_alpha_resolved"] = generator.resolved_dirichlet_alpha
    summary = {
        "dataset_name": dataset_name,
        "dataset_type": "Mixed",
        "simu_mode": "simulation_for_stat",
        "sampling_method_prop": generation.sampling_method_prop,
        "gep_filtering_enabled": generation.filtering,
        "gep_filtering_method": generation.filtering_method,
        "gep_filtering_n_subgroup": generation.n_subgroup,
        "gep_pca_n_components": generation.pca_n_components,
        "n_samples_target": generation.n_samples,
        "max_batches": max_batches,
        "processed_batches": generator.n_round,
        "candidate_batch_size": generator.statistics_batch_size,
        "stop_reason": (
            "n_samples_reached" if kept >= generation.n_samples else "max_batches_reached"
        ),
        "gep_filtering_input_n_samples": total,
        "gep_filtering_kept_n_samples": kept,
        "gep_filtering_removed_n_samples": total - kept,
        "gep_filtering_acceptance_rate": kept / total if total else None,
        "gep_filtering_input_n_samples_by_cancer_type":
            generator.gep_filtering_input_n_samples_by_cancer_type,
        "gep_filtering_kept_n_samples_by_cancer_type":
            generator.gep_filtering_kept_n_samples_by_cancer_type,
        "gep_filtering_acceptance_rate_by_cancer_type":
            generator.gep_filtering_acceptance_rate_by_cancer_type,
        "gep_filtering_n_pcs_min": generator.gep_filtering_n_pcs_min,
        "gep_filtering_n_pcs_max": generator.gep_filtering_n_pcs_max,
        "gep_filtering_subgroup_pca_batches": generator.gep_filtering_subgroup_pca_batches,
        "gep_filtering_reference_n_samples": space.reference_sample_count,
        "selected_n_genes": len(space.genes),
        "filtering_identity": space.identity,
        "generation": generation_settings,
        "gene_filtering": vars(gene_filtering),
        **getattr(space, "reference_variance_metadata", {}),
        **space.stats(),
    }
    if space.gep_filtering_parameters_by_cancer_type is not None:
        summary["gep_filtering_parameters_by_cancer_type"] = (
            space.gep_filtering_parameters_by_cancer_type
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, default=str, allow_nan=False)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _safe_filename(text: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized.strip("_") or "unknown"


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

    bulk_obj = ReadH5AD(generated_bulk_gep_fp)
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


def _build_filtered_h5ad_path(
    generated_bulk_gep_fp: str | Path,
    filtering_type: str,
    filtered_dataset_postfix: str | None,
) -> Path:
    generated_bulk_gep_fp = Path(generated_bulk_gep_fp)
    postfix = filtered_dataset_postfix
    if postfix in (None, ""):
        postfix = f"filtered_by_{filtering_type}"
    postfix = str(postfix).strip("_")
    return generated_bulk_gep_fp.with_name(f"{generated_bulk_gep_fp.stem}_{postfix}{generated_bulk_gep_fp.suffix}")


def _post_gep_rebuild_marker_path(result_dir: str | Path) -> Path:
    return Path(result_dir) / ".post_gep_quantile_rebuild.json"


def _write_json_atomically(path: Path, value: Dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _post_gep_rebuild_artifacts(
    dataset_name: str, output: Path, filtering_space: FixedGeneFilter,
) -> List[Path]:
    """Find only artifacts owned by the post-GEP quantile workflow."""
    result_dir = Path(filtering_space.result_dir)
    artifacts = [
        output, output.with_suffix(".metadata.json"),
        output.with_name(output.name + ".tmp"),
        result_dir / "gene_list_post_gep_quantile_range.csv",
    ]
    standard_model = re.compile(
        r"comparison_pca_\d+_post_gep_quantile_range(?:_all_tcga)?"
        r"(?:\.joblib|\.csv|\.metadata\.json|_gene_loadings_sorted_PC1\.csv)"
    )
    standard_plot = re.compile(
        re.escape(f"{dataset_name}_PCA_with_TCGA_{filtering_space.workflow_version}"
                  "_post_gep_quantile_range")
        + r"(?:_all_tcga)?_PC\d+_PC\d+\.png"
    )
    if result_dir.exists():
        artifacts.extend(
            path for path in result_dir.iterdir()
            if standard_model.fullmatch(path.name) or standard_plot.fullmatch(path.name)
        )
    for sampled_dir in (
        result_dir / "post_gep_quantile_pca_by_sample_count",
        result_dir / "post_gep_quantile_all_tcga_pca_by_sample_count",
        result_dir / "post_gep_quantile_all_tcga_pca_by_sample_count_randomized",
    ):
        if sampled_dir.is_symlink():
            raise ValueError(f"Post-GEP PCA directory must not be a symlink: {sampled_dir}")
        if not sampled_dir.is_dir():
            continue
        sampled_model = re.compile(
            r"comparison_pca_\d+_n\d+"
            r"(?:\.joblib|\.csv|\.metadata\.json|_gene_loadings_sorted_PC1\.csv)"
        )
        sampled_plot = re.compile(
            re.escape(f"{_safe_filename(dataset_name)}_PCA_with_TCGA_"
                      f"{FixedGeneFilter.workflow_version}")
            + r"_n\d+_PC\d+_PC\d+\.png"
        )
        artifacts.extend(
            path for path in sampled_dir.iterdir()
            if sampled_model.fullmatch(path.name) or sampled_plot.fullmatch(path.name)
        )
    for path in artifacts:
        if path.is_symlink():
            raise ValueError(f"Post-GEP artifact must not be a symlink: {path}")
        if path.exists() and not path.is_file():
            raise ValueError(f"Post-GEP artifact must be a regular file: {path}")
    return sorted({path.absolute() for path in artifacts if path.exists()})


def _prepare_post_gep_quantile_rebuild(
    dataset_name: str,
    generated_file: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
) -> Path | None:
    """Archive old derived outputs after explicit removal of the filtered H5AD."""
    generated_file = Path(generated_file).absolute()
    result_dir = Path(filtering_space.result_dir).absolute()
    marker = _post_gep_rebuild_marker_path(result_dir)
    enabled = (
        gene_params.enabled
        and gene_params.filtering_type == "high_corr_gene_and_quantile_range"
    )
    if not enabled:
        if marker.exists():
            raise ValueError(
                f"An unfinished post-GEP rebuild exists at {marker}; "
                "resume it with the original filtering configuration."
            )
        return None
    output = _build_filtered_h5ad_path(
        generated_file, gene_params.filtering_type, gene_params.filtered_dataset_postfix
    )
    if not marker.exists():
        summary_path = result_dir / "mixed_dataset_summary.json"
        if summary_path.exists():
            try:
                previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Unreadable Mixed dataset summary: {summary_path}") from exc
            recorded_filtered = previous_summary.get("filtered_bulk_gep_file")
            if recorded_filtered and Path(recorded_filtered).resolve() != output.resolve():
                raise ValueError(
                    "The filtered output path differs from the previous Mixed summary. "
                    "Keep the original filtered dataset postfix or use a new dataset name."
                )
        if output.exists():
            return None

    identity = json.loads(json.dumps({
        "dataset_name": dataset_name,
        "generated_file": str(generated_file),
        "filtered_file": str(output),
        "filtering_identity_hash": identity_hash(filtering_space.identity),
        "quantile_range": gene_params.quantile_range,
        "quantile_columns": gene_params.q_col_name,
        "plot_pca": gene_params.plot_pca,
        "pca_n_components": gene_params.pca_n_components,
        "pca_figsize": gene_params.pca_figsize,
        "n_sample_for_pca": gene_params.n_sample_for_pca,
        "pca_sample_seed": getattr(gene_params, "pca_sample_seed", None),
        "incremental_pca_batch_size": getattr(gene_params, "incremental_pca_batch_size", None),
    }, default=str))
    if marker.exists():
        try:
            state = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable post-GEP rebuild journal: {marker}") from exc
        if state.get("identity") != identity:
            raise ValueError(
                f"Post-GEP rebuild configuration differs from unfinished journal {marker}; "
                "resume with the original configuration."
            )
    else:
        state = {"identity": identity, "phase": "new"}

    if state.get("phase") in ("new", "processing"):
        backup = result_dir / "post_gep_quantile_backups" / uuid.uuid4().hex
        artifacts = _post_gep_rebuild_artifacts(
            dataset_name, output, filtering_space
        )
        state.update(
            phase="archiving",
            backup_dir=str(backup),
            artifacts=[str(path) for path in artifacts],
        )
        _write_json_atomically(marker, state)
    elif state.get("phase") != "archiving":
        raise ValueError(f"Invalid post-GEP rebuild journal state: {marker}")

    backup = Path(state["backup_dir"])
    backup_root = result_dir / "post_gep_quantile_backups"
    if backup.parent != backup_root or not re.fullmatch(r"[0-9a-f]{32}", backup.name):
        raise ValueError(f"Invalid post-GEP backup location in {marker}.")
    if backup_root.is_symlink() or backup.is_symlink():
        raise ValueError(f"Post-GEP backup directory must not be a symlink: {backup}")
    backup.mkdir(parents=True, exist_ok=True)
    summary_path = result_dir / "mixed_dataset_summary.json"
    summary_backup = backup / "mixed_dataset_summary.json"
    if summary_path.is_file() and not summary_backup.exists():
        shutil.copy2(summary_path, summary_backup)

    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable Mixed dataset summary: {summary_path}") from exc
        summary["status"] = "post_gep_quantile_rebuild_in_progress"
        _write_json_atomically(summary_path, summary)

    owned = set(_post_gep_rebuild_artifacts(
        dataset_name, output, filtering_space
    ))
    for source_str in state["artifacts"]:
        source = Path(source_str)
        try:
            relative = source.relative_to(generated_file.parent)
        except ValueError as exc:
            raise ValueError(f"Invalid post-GEP artifact path in {marker}: {source}") from exc
        if ".." in relative.parts:
            raise ValueError(f"Invalid post-GEP artifact path in {marker}: {source}")
        target = backup / "artifacts" / relative
        if source.exists():
            if source not in owned or target.exists():
                raise ValueError(f"Invalid or conflicting post-GEP artifact in {marker}: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
        elif not target.exists():
            raise ValueError(f"Post-GEP rebuild artifact is missing from source and backup: {source}")

    state["phase"] = "processing"
    _write_json_atomically(marker, state)
    logging.info("Archived post-GEP quantile artifacts in %s", backup)
    return marker


def _post_gep_gene_quantile_filter(
    generated_file: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
    marker_refilter_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Filter accepted profiles by per-gene D1 quantiles and renormalize."""
    import anndata as ad
    from scipy.sparse import issparse

    bulk = ad.read_h5ad(generated_file)
    if bulk.var_names.tolist() != filtering_space.genes:
        raise ValueError("Accepted artifact gene order differs from the fixed gene list G.")
    if bulk.n_obs == 0:
        raise ValueError("Post-GEP gene quantile filtering requires accepted samples.")
    if bulk.obs_names.has_duplicates:
        raise ValueError("Accepted Mixed artifact contains duplicate sample IDs.")
    if filtering_space.output_reference_log.columns.tolist() != filtering_space.genes:
        raise ValueError("TCGA reference gene order differs from the output gene list.")

    bulk_values = bulk.X.toarray() if issparse(bulk.X) else np.asarray(bulk.X)
    bulk_log = pd.DataFrame(
        bulk_values,
        index=bulk.obs_names,
        columns=bulk.var_names,
    )
    if not np.isfinite(bulk_values).all() or (bulk_values < 0).any():
        raise ValueError("Accepted Mixed artifact contains negative or non-finite log expression.")

    bulk_for_quantiles = bulk_log if len(bulk_log) > 1 else bulk_log.iloc[0]
    passing_genes = get_gene_list_filtered_by_quantile_range(
        bulk_exp=bulk_for_quantiles,
        tcga_exp=filtering_space.output_reference_log,
        quantile_range=gene_params.quantile_range,
        q_col_name=gene_params.q_col_name,
    )
    passing = set(passing_genes)
    protected_output_markers = set(
        getattr(gene_params, "output_marker_genes", ()) or ()
    ).intersection(filtering_space.genes)
    final_genes = [
        gene for gene in filtering_space.genes
        if gene in passing or gene in protected_output_markers
    ]
    if not final_genes:
        if _post_gep_rebuild_marker_path(filtering_space.result_dir).exists():
            raise ValueError(
                "Post-GEP gene quantile filtering retained no genes. The unfinished "
                "rebuild is bound to its current configuration; use a new dataset "
                "name/output location to try a different quantile range."
            )
        raise ValueError(
            "Post-GEP gene quantile filtering retained no genes. "
            "Relax gene_filtering_quantile_range or use another dataset."
        )

    gene_list_file = filtering_space.result_dir / "gene_list_post_gep_quantile_range.csv"
    if gene_list_file.exists():
        existing_genes = _read_gene_list_file(gene_list_file)
        if existing_genes != final_genes:
            raise ValueError(
                f"Stored post-GEP gene list differs from the current result: {gene_list_file}. "
                "Use a new dataset name/output location."
            )

    bulk_hash = identity_hash(
        pd.util.hash_pandas_object(bulk_log, index=True).tolist()
    )
    if (
        marker_refilter_metadata is not None
        and marker_refilter_metadata.get("expected_accepted_bulk_hash")
        and marker_refilter_metadata["expected_accepted_bulk_hash"] != bulk_hash
    ):
        raise ValueError(
            "Accepted Mixed H5AD expression changed since the previous filtered output; "
            "refiltering was stopped."
        )
    artifact_identity = {
        "filtering_identity": filtering_space.identity,
        "gene_filtering_type": gene_params.filtering_type,
        "gene_filtering_quantile_range": list(gene_params.quantile_range),
        "gene_filtering_quantile_columns": list(gene_params.q_col_name),
        "always_keep_core_marker_genes": bool(
            getattr(gene_params, "always_keep_core_marker_genes", False)
        ),
        "protected_output_marker_genes": sorted(protected_output_markers),
        "accepted_bulk_file": str(Path(generated_file).resolve()),
        "accepted_bulk_hash": bulk_hash,
        "fixed_gene_list_hash": filtering_space.gene_hash,
        "final_gene_list_hash": identity_hash(final_genes),
        "output_definition": "post-gep-G2-row-sum-1e6-log2p1-v1",
    }
    if marker_refilter_metadata is not None:
        artifact_identity["marker_only_refilter"] = {
            "source_filtering_identity_hash":
                marker_refilter_metadata["source_filtering_identity_hash"],
            "protected_output_marker_genes": list(
                marker_refilter_metadata["protected_output_marker_genes"]
            ),
        }
    output = _build_filtered_h5ad_path(
        generated_file,
        gene_params.filtering_type,
        gene_params.filtered_dataset_postfix,
    )
    metadata_path = output.with_suffix(".metadata.json")
    if output.exists() or metadata_path.exists():
        validate_metadata(metadata_path, artifact_identity)
        if not output.exists():
            raise ValueError(
                f"Post-GEP filtered H5AD is missing: {output}. "
                "Use a new dataset name/output location."
            )
        existing = ad.read_h5ad(output, backed="r")
        try:
            if (
                existing.var_names.tolist() != final_genes
                or existing.obs_names.tolist() != bulk.obs_names.tolist()
            ):
                raise ValueError(
                    "Stored post-GEP filtered H5AD differs from the current genes or samples. "
                    "Use a new dataset name/output location."
                )
        finally:
            existing.file.close()
    else:
        gene_positions = pd.Index(filtering_space.genes).get_indexer(final_genes)
        filtered = bulk[:, final_genes].copy()
        filtered.X = np.empty((bulk.n_obs, len(final_genes)), dtype=np.float32)
        batch_size = 4096
        for start in range(0, bulk.n_obs, batch_size):
            stop = min(start + batch_size, bulk.n_obs)
            source_values = bulk.X[start:stop, gene_positions]
            if issparse(source_values):
                source_values = source_values.toarray()
            source_values = np.asarray(source_values, dtype=np.float64)
            if not np.isfinite(source_values).all() or (source_values < 0).any():
                raise ValueError(
                    f"Accepted Mixed samples {bulk.obs_names[start:stop].tolist()[:5]} "
                    "contain invalid expression values."
                )
            linear = np.expm1(source_values * np.log(2.0))
            row_sums = linear.sum(axis=1)
            invalid_rows = ~np.isfinite(row_sums) | (row_sums <= 0)
            if invalid_rows.any():
                sample_ids = bulk.obs_names[start:stop][invalid_rows].tolist()
                raise ValueError(
                    "Post-GEP gene filtering leaves nonpositive or non-finite "
                    f"expression totals for samples: {sample_ids[:10]}."
                )
            linear_frame = pd.DataFrame(
                linear,
                index=bulk.obs_names[start:stop],
                columns=final_genes,
            )
            normalized = normalize_selected(
                linear_frame,
                final_genes,
                "Post-GEP filtered profiles",
            )
            filtered.X[start:stop] = log2_transform(normalized).to_numpy(
                dtype=np.float32,
                copy=False,
            )
        temporary_output = output.with_name(output.name + ".tmp")
        filtered.write_h5ad(temporary_output, compression="gzip")
        temporary_output.replace(output)
        write_metadata(metadata_path, artifact_identity)

    if not gene_list_file.exists():
        gene_list_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gene_name": final_genes}).to_csv(gene_list_file, index=False)

    return {
        "filtered_bulk_gep_file": str(output),
        "gene_list_file": str(gene_list_file),
        "fixed_gene_list_file": str(filtering_space.gene_list_file),
        "post_gep_gene_quantile_filter": {
            "quantile_range": list(gene_params.quantile_range),
            "gene_count_before": len(filtering_space.genes),
            "gene_count_after": len(final_genes),
            "gene_count_removed": len(filtering_space.genes) - len(final_genes),
            "artifact_identity_hash": identity_hash(artifact_identity),
            "gene_list_file": str(gene_list_file),
            "filtered_bulk_gep_file": str(output),
            "expression_space": "normalized-log2-tpm-plus-1",
        },
    }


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

    filtering_by_gene_list_and_pca_plot(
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


def _effective_pca_sample_counts(
    n_samples: int,
    configured_counts: Tuple[int, ...] | None,
    solver: str = "auto",
) -> Tuple[int, ...] | None:
    if configured_counts is not None:
        return configured_counts
    if solver in ("randomized", "incremental") or n_samples > AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD:
        return (n_samples,)
    return None


def _comparison_pca_solver(sample_count: int, requested: str) -> str:
    if requested == "auto":
        return (
            "randomized" if sample_count > AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD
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
                f"{dataset_filename}_PCA_with_TCGA_{FixedGeneFilter.workflow_version}_"
                f"n{sample_count}_PC0_PC1.png"
            )
            identity = {
                "workflow_version": FixedGeneFilter.workflow_version,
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
                    pca = fit_streaming_comparison_pca(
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
            plot_pca(
                data=plot_data,
                figsize=gene_params.pca_figsize,
                result_fp=str(
                    pca_dir / (
                        f"{dataset_filename}_PCA_with_TCGA_"
                        f"{FixedGeneFilter.workflow_version}_n{sample_count}.png"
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
    reference = ReadExp(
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
    reference = ReadExp(str(reference_file), exp_type=reference_type).exp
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
    sct_reader = ReadH5AD(sct_file, backed="r")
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
        supplied_genes = _read_gene_list_file(gene.high_corr_gene_file)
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
    space = FixedGeneFilter(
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
    marker_refilter_metadata=None,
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
                marker_refilter_metadata=marker_refilter_metadata,
            )
        )
        if gene_params.plot_pca:
            post_genes = _read_gene_list_file(outputs["gene_list_file"])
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
        filtering_by_gene_list_and_pca_plot(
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
    marker_refilter_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if filtering_space is not None:
        return _postprocess_fixed_gene_filter(
            dataset_name,
            generated_bulk_gep_fp,
            resolved_params,
            filtering_space,
            marker_refilter_metadata=marker_refilter_metadata,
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
                tcga_exp = ReadExp(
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

        bulk_exp = ReadH5AD(generated_bulk_gep_fp).get_df()
        tcga_exp = ReadExp(resolved_params.reference_file, exp_type="TPM").get_exp()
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
        filtering_by_gene_list_and_pca_plot(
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
        high_corr_gene_list = _read_gene_list_file(high_corr_file)
        if resolved_params.filtering_type == "high_corr_gene":
            gene_list = high_corr_gene_list
            pd.DataFrame({"gene_name": gene_list}).to_csv(gene_list_file_path, index=False)
        elif resolved_params.filtering_type == "high_corr_gene_and_quantile_range":
            quantile_gene_list = get_gene_list_for_filtering(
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
            gene_list = get_gene_list_for_filtering(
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
        gene_list = get_gene_list_for_filtering(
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

    bulk_exp_obj = ReadH5AD(generated_bulk_gep_fp)
    bulk_exp = bulk_exp_obj.get_df()
    bulk_exp_cell_frac = bulk_exp_obj.get_cell_fraction()
    tcga_exp = ReadExp(resolved_params.reference_file, exp_type="TPM").get_exp()
    filtering_by_gene_list_and_pca_plot(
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
    h5ad_obj = ReadH5AD(str(file_path)).get_h5ad()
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
        pca_model = load(pca_model_path)
        return pca_model.n_components, int(pca_model.n_components_)
    except Exception as exc:
        logging.warning("Could not read GEP-filtering PCA metadata from %s: %s", pca_model_path, exc)
        return None, None


def _write_mixed_n_base_distribution(
    dataset_name: str,
    result_dir: Path,
    generated_n_samples: int | None,
    generated_cell_fraction_fp: str | Path,
    sampled_sct_cell_id_file: str | Path,
    n_base_assignment_file: str | Path,
    n_base_values: List[int],
) -> Dict[str, Any]:
    """Write the selected SCT n_base distribution grouped by Mixed fractions."""
    fraction_path = Path(generated_cell_fraction_fp)
    selected_path = Path(sampled_sct_cell_id_file)
    assignment_path = Path(n_base_assignment_file)
    for label, path in (
        ("Mixed cell fractions", fraction_path),
        ("selected SCT GEP metadata", selected_path),
        ("SCT n_base assignments", assignment_path),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f'Mixed dataset "{dataset_name}" cannot build its n_base distribution: '
                f"{label} file is missing: {path}."
            )

    try:
        fractions = pd.read_csv(fraction_path, index_col=0)
        selected = pd.read_csv(selected_path, index_col=0)
        assignments = pd.read_csv(assignment_path, index_col=0)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ValueError(
            f'Mixed dataset "{dataset_name}" cannot read the metadata required for '
            f"its n_base distribution: {exc}"
        ) from exc

    required_selected_columns = {"cell_type", "selected_cell_id"}
    missing_columns = required_selected_columns.difference(selected.columns)
    if missing_columns:
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} is missing columns: "
            f"{sorted(missing_columns)}."
        )
    if selected.index.hasnans or fractions.index.hasnans or assignments.index.hasnans:
        raise ValueError("n_base distribution metadata contains missing sample or profile IDs.")

    selected.index = selected.index.astype(str)
    fractions.index = fractions.index.astype(str)
    assignments.index = assignments.index.astype(str)
    fractions.columns = fractions.columns.astype(str)
    if not fractions.index.is_unique:
        raise ValueError(f"Mixed cell-fraction file {fraction_path} has duplicate sample IDs.")
    if not assignments.index.is_unique:
        raise ValueError(f"SCT n_base assignment file {assignment_path} has duplicate profile IDs.")
    if assignments.columns.tolist() != ["n_base"]:
        raise ValueError(
            f"SCT n_base assignment file {assignment_path} must contain only an n_base column."
        )
    if fractions.columns.has_duplicates:
        raise ValueError(f"Mixed cell-fraction file {fraction_path} has duplicate cell-type columns.")

    if selected["cell_type"].isna().any():
        raise ValueError(f"Selected SCT GEP metadata {selected_path} has missing cell types.")
    selected["cell_type"] = selected["cell_type"].astype(str)
    selected_ids = selected["selected_cell_id"].astype(str)
    invalid_selected_ids = (
        selected["selected_cell_id"].isna()
        | selected_ids.str.strip().eq("")
        | selected_ids.str.contains(";", regex=False)
    )
    if invalid_selected_ids.any():
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} must contain exactly one "
            "nonempty selected SCT GEP ID per sample and cell type."
        )

    if set(selected["cell_type"]) != set(fractions.columns):
        raise ValueError(
            f"Selected cell types in {selected_path} do not match fraction columns "
            f"in {fraction_path}."
        )
    missing_samples = fractions.index.difference(selected.index)
    extra_samples = selected.index.unique().difference(fractions.index)
    if len(missing_samples) or len(extra_samples):
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} does not align with Mixed "
            f"sample IDs in {fraction_path} (missing={missing_samples[:5].tolist()}, "
            f"extra={extra_samples[:5].tolist()})."
        )

    pair_index = pd.MultiIndex.from_arrays(
        [selected.index, selected["cell_type"]],
        names=["sample_id", "cell_type"],
    )
    if pair_index.has_duplicates:
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} has duplicate sample/cell-type rows."
        )
    expected_rows = len(fractions) * len(fractions.columns)
    if len(selected) != expected_rows:
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} has {len(selected)} rows; "
            f"expected one row for each of {expected_rows} Mixed sample/cell-type pairs."
        )

    try:
        fraction_matrix = fractions.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mixed cell-fraction file {fraction_path} contains nonnumeric values.") from exc
    if (
        not np.isfinite(fraction_matrix).all()
        or (fraction_matrix < 0).any()
        or (fraction_matrix > 1).any()
    ):
        raise ValueError(
            f"Mixed cell-fraction file {fraction_path} contains values outside finite [0, 1]."
        )
    fraction_rows = fractions.index.get_indexer(selected.index)
    fraction_columns = fractions.columns.get_indexer(selected["cell_type"])
    if (fraction_rows < 0).any() or (fraction_columns < 0).any():
        raise ValueError(
            f"Selected SCT GEP metadata {selected_path} cannot be aligned to "
            f"cell fractions in {fraction_path}."
        )
    selected_fractions = fraction_matrix[fraction_rows, fraction_columns]

    try:
        assignment_values = pd.to_numeric(
            assignments["n_base"], errors="raise"
        ).to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"SCT n_base assignment file {assignment_path} contains nonnumeric values."
        ) from exc
    if (
        not np.isfinite(assignment_values).all()
        or (assignment_values <= 0).any()
        or (assignment_values != np.floor(assignment_values)).any()
    ):
        raise ValueError(
            f"SCT n_base assignment file {assignment_path} must contain positive integers."
        )
    configured_values = [int(value) for value in n_base_values]
    if len(configured_values) < 2 or len(set(configured_values)) != len(configured_values):
        raise ValueError("n_base distribution requires at least two distinct configured values.")
    assignments["n_base"] = assignment_values.astype(np.int64)
    if not assignments["n_base"].isin(configured_values).all():
        raise ValueError(
            f"SCT n_base assignments in {assignment_path} do not match the configured "
            f"values {configured_values}."
        )

    assignment_positions = assignments.index.get_indexer(selected_ids)
    if (assignment_positions < 0).any():
        missing_profiles = selected_ids.iloc[np.flatnonzero(assignment_positions < 0)].unique()
        raise ValueError(
            f"Selected SCT GEP IDs in {selected_path} are missing from assignment "
            f"file {assignment_path}: {missing_profiles[:5].tolist()}."
        )

    observations = pd.DataFrame({
        "cell_type": selected["cell_type"].to_numpy(),
        "cell_fraction_group": np.where(selected_fractions >= 0.01, ">=0.01", "<0.01"),
        "n_base": assignments["n_base"].to_numpy()[assignment_positions],
    })
    group_sample_counts = observations.groupby(
        ["cell_type", "cell_fraction_group"], sort=False
    ).size()
    n_base_counts = observations.groupby(
        ["cell_type", "cell_fraction_group", "n_base"], sort=False
    ).size()

    records = []
    fraction_groups = [">=0.01", "<0.01"]
    for cell_type in fractions.columns:
        for fraction_group in fraction_groups:
            group_sample_count = int(group_sample_counts.get((cell_type, fraction_group), 0))
            for n_base in configured_values:
                count = int(n_base_counts.get((cell_type, fraction_group, n_base), 0))
                records.append({
                    "cell_type": cell_type,
                    "cell_fraction_group": fraction_group,
                    "n_base": n_base,
                    "count": count,
                    "proportion": (
                        count / group_sample_count if group_sample_count else np.nan
                    ),
                    "group_sample_count": group_sample_count,
                })

    if generated_n_samples is not None and len(fractions) != generated_n_samples:
        raise ValueError(
            f"Mixed cell-fraction file {fraction_path} has {len(fractions)} samples, "
            f"but the generated dataset has {generated_n_samples}."
        )
    result_dir.mkdir(parents=True, exist_ok=True)
    distribution_path = result_dir / "n_base_distribution_by_cell_type.csv"
    pd.DataFrame.from_records(records).to_csv(distribution_path, index=False)
    return {
        "n_base_distribution_file": str(distribution_path),
        "n_base_distribution": {
            "n_base_values": configured_values,
            "source_n_base_assignment_file": str(assignment_path),
            "cell_fraction_threshold": 0.01,
            "cell_fraction_groups": {
                ">=0.01": {"operator": ">=", "threshold": 0.01},
                "<0.01": {"operator": "<", "threshold": 0.01},
            },
            "counting_unit": (
                "one selected SCT GEP per accepted Mixed sample and cell type; "
                "repeated selections count each time"
            ),
            "sample_count": len(fractions),
        },
    }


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
    summary_dir = _resolve_mixed_dataset_result_dir(generated_bulk_gep_fp, dataset_name)
    check_dir(summary_dir)
    summary_path = summary_dir / "mixed_dataset_summary.json"
    if preserve_existing_gep_pca_metadata and summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            existing_summary = json.load(f)
        if existing_summary.get("generated_bulk_gep_file") == str(generated_bulk_gep_fp):
            if gep_filtering_pca_target is None:
                gep_filtering_pca_target = existing_summary.get("gep_pca_n_components")
            if gep_filtering_n_pcs is None:
                gep_filtering_n_pcs = existing_summary.get("gep_filtering_n_pcs")
    if (
        preserve_existing_gep_pca_metadata
        and filtering_space is None
        and gep_filtering.enabled
        and gep_filtering.filtering_in_pca_space
        and (gep_filtering_pca_target is None or gep_filtering_n_pcs is None)
    ):
        cache_target = (
            gep_filtering_pca_target
            if gep_filtering_pca_target is not None
            else gep_filtering.pca_n_components
        )
        cached_target, cached_n_pcs = _load_gep_filtering_pca_metadata(
            gep_filtering.reference_file,
            cache_target,
        )
        if gep_filtering_pca_target is None:
            gep_filtering_pca_target = cached_target
        if gep_filtering_n_pcs is None:
            gep_filtering_n_pcs = cached_n_pcs
    if (
        filtering_space is not None
        and getattr(filtering_space, "gep_filtering_parameters_by_cancer_type", None) is not None
    ):
        gep_filtering_pca_target = gep_filtering.pca_n_components
    if serial_sampling_seed_metadata is None and generated_bulk_gep_fp:
        seed_path = Path(generated_bulk_gep_fp).with_suffix(".sampling-seed.json")
        if seed_path.is_file():
            serial_sampling_seed_metadata = json.loads(seed_path.read_text(encoding="utf-8"))
    generated_shape = _get_h5ad_shape(generated_bulk_gep_fp)
    filtered_shape = _get_h5ad_shape(postprocess_outputs.get("filtered_bulk_gep_file"))
    gene_list_file = postprocess_outputs.get("gene_list_file")
    filtered_gene_count = None
    if gene_filtering.enabled and gene_list_file and Path(gene_list_file).exists():
        filtered_gene_count = len(_read_gene_list_file(gene_list_file))
    filtered_n_genes = filtered_shape[1] if filtered_shape else None
    removed_n_genes = None
    if gene_filtering.enabled and generated_shape:
        filtered_gene_count_for_summary = (
            filtered_n_genes if filtered_n_genes is not None else filtered_gene_count
        )
        if filtered_gene_count_for_summary is not None:
            removed_n_genes = generated_shape[1] - filtered_gene_count_for_summary
    n_base_distribution_metadata = {}
    if n_base_values is not None and len(n_base_values) >= 2:
        if n_base_assignment_file is None or sampled_sct_cell_id_file is None:
            raise ValueError(
                f'Mixed dataset "{dataset_name}" needs SCT assignment and selected-source '
                "metadata to report variable n_base usage."
            )
        n_base_distribution_metadata = _write_mixed_n_base_distribution(
            dataset_name=dataset_name,
            result_dir=summary_dir,
            generated_n_samples=generated_shape[0] if generated_shape else None,
            generated_cell_fraction_fp=generated_cell_fraction_fp,
            sampled_sct_cell_id_file=sampled_sct_cell_id_file,
            n_base_assignment_file=n_base_assignment_file,
            n_base_values=n_base_values,
        )
    summary = {
        "dataset_name": dataset_name,
        "dataset_type": "Mixed",
        "sampling_method_prop": sampling_method_prop,
        "dirichlet_alpha_source": dirichlet_alpha_source,
        "dirichlet_alpha": dirichlet_alpha,
        "dirichlet_sampling_seed": dirichlet_sampling_seed,
        "generated_bulk_gep_file": str(generated_bulk_gep_fp),
        "generated_cell_fraction_file": str(generated_cell_fraction_fp),
        "generated_n_samples": generated_shape[0] if generated_shape else None,
        "generated_n_genes": generated_shape[1] if generated_shape else None,
        "gep_filtering_enabled": gep_filtering.enabled,
        "gep_filtering_method": gep_filtering.filtering_method if gep_filtering.enabled else None,
        "gep_pca_n_components": gep_filtering_pca_target,
        "gep_filtering_n_pcs": gep_filtering_n_pcs,
        "gep_filtering_n_pcs_min": gep_filtering_n_pcs_min,
        "gep_filtering_n_pcs_max": gep_filtering_n_pcs_max,
        "gep_filtering_subgroup_pca_batches": gep_filtering_subgroup_pca_batches,
        "gep_filtering_input_n_samples": gep_filtering_input_n_samples,
        "gep_filtering_kept_n_samples": gep_filtering_kept_n_samples,
        "gep_filtering_kept_n_samples_by_cancer_type": (
            gep_filtering_kept_n_samples_by_cancer_type
        ),
        "gep_filtering_input_n_samples_by_cancer_type": (
            gep_filtering_input_n_samples_by_cancer_type
        ),
        "gep_filtering_acceptance_rate_by_cancer_type": (
            gep_filtering_acceptance_rate_by_cancer_type
        ),
        "gep_filtering_removed_n_samples": gep_filtering_removed_n_samples,
        "gene_filtering_enabled": gene_filtering.enabled,
        "gene_filtering_type": gene_filtering.filtering_type if gene_filtering.enabled else None,
        "always_keep_core_marker_genes": bool(
            getattr(gene_filtering, "always_keep_core_marker_genes", False)
        ) if gene_filtering.enabled else False,
        "gene_filtering_reference_variance_threshold": gene_filtering.reference_variance_threshold,
        "gene_filtering_correlation_reference_dataset": gene_filtering.correlation_reference_dataset,
        "filtered_bulk_gep_file": postprocess_outputs.get("filtered_bulk_gep_file"),
        "filtered_n_samples": filtered_shape[0] if filtered_shape else None,
        "filtered_n_genes": filtered_n_genes,
        "removed_n_genes": removed_n_genes,
        "filtered_gene_count": filtered_gene_count,
        "gene_list_file": gene_list_file,
        "full_gene_corr_with_cell_fraction_file": postprocess_outputs.get(
            "full_gene_corr_with_cell_fraction_file"
        ),
        "pca_model_file": postprocess_outputs.get("pca_model_file"),
        "pca_data_file": postprocess_outputs.get("pca_data_file"),
        "pca_plot_file": postprocess_outputs.get("pca_plot_file"),
        "pca_gene_loadings_PC1_file": postprocess_outputs.get("pca_gene_loadings_PC1_file"),
        "pca_runs": postprocess_outputs.get("pca_runs", []),
        "post_gep_quantile_pca_runs": postprocess_outputs.get(
            "post_gep_quantile_pca_runs", []
        ),
        "gep_filtering_distance_plot_png": postprocess_outputs.get("gep_filtering_distance_plot_png"),
        "gep_filtering_distance_plot_svg": postprocess_outputs.get("gep_filtering_distance_plot_svg"),
    }
    summary.update(n_base_distribution_metadata)
    if serial_sampling_seed_metadata is not None:
        summary["mixed_serial_seed"] = serial_sampling_seed_metadata["seed"]
        summary["mixed_serial_seed_source"] = serial_sampling_seed_metadata["source"]
        summary["mixed_serial_seed_version"] = serial_sampling_seed_metadata["version"]
    if retention_summary is not None:
        summary.update(retention_summary)
    for key in (
        "post_gep_quantile_pca_model_file",
        "post_gep_quantile_pca_data_file",
        "post_gep_quantile_pca_plot_file",
    ):
        if postprocess_outputs.get(key) is not None:
            summary[key] = postprocess_outputs[key]
    post_gep_gene_quantile_filter = postprocess_outputs.get(
        "post_gep_gene_quantile_filter"
    )
    if post_gep_gene_quantile_filter is not None:
        summary["fixed_gene_list_file"] = postprocess_outputs.get(
            "fixed_gene_list_file"
        )
        summary["post_gep_gene_quantile_filter"] = post_gep_gene_quantile_filter
    if filtering_space is not None:
        if getattr(filtering_space, "gep_filtering_parameters_by_cancer_type", None) is not None:
            summary["gep_filtering_parameters_by_cancer_type"] = (
                filtering_space.gep_filtering_parameters_by_cancer_type
            )
        summary["gep_filtering_n_subgroup"] = (
            getattr(filtering_space, "n_subgroup", None) if gep_filtering.enabled else None
        )
        summary["gep_filtering_reference_n_samples"] = (
            getattr(filtering_space, "reference_sample_count", None)
            if gep_filtering.enabled else None
        )
        summary.update(getattr(filtering_space, "reference_variance_metadata", {}))
        summary_filtering_identity = json.loads(
            json.dumps(filtering_space.identity, default=str)
        )
        summary_generation_identity = summary_filtering_identity.get("generation", {})
        if summary_generation_identity.get("simu_method") == "mul":
            configured_total_cell_number = summary_generation_identity.get(
                "total_cell_number"
            )
            summary_generation_identity["configured_total_cell_number"] = (
                configured_total_cell_number
            )
            summary_generation_identity["total_cell_number"] = 1
        generation_identity = filtering_space.identity.get("generation", {})
        segment_cap_metadata = generation_identity.get("segment_fraction_cap_metadata")
        if segment_cap_metadata:
            summary["segment_fraction_cap_metadata"] = segment_cap_metadata
        summary.update({
            "filtering_workflow_version": filtering_space.workflow_version,
            "normalization_version": NORMALIZATION_VERSION,
            "filtering_identity": summary_filtering_identity,
            "filtering_cache_identity": identity_hash(filtering_space.identity),
            "fixed_gene_list_hash": filtering_space.gene_hash,
            "pre_selection_n_genes": filtering_space.generation_n_genes,
            "shared_n_genes": filtering_space.shared_n_genes,
            "selected_n_genes": len(filtering_space.genes),
            "exported_n_genes": generated_shape[1] if generated_shape else None,
            "removed_n_genes": filtering_space.generation_n_genes - len(filtering_space.genes),
            "gep_filtering_pca_model_file": (
                str(filtering_space.model_path) if filtering_space.pca is not None else None
            ),
            **filtering_space.stats(),
        })
    _write_json_atomically(summary_path, summary)
    return summary_path


def _run_sample_diversity_for_sct_dataset(
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
    sct_dataset_file_path: str | Path,
) -> None:
    run_analysis = params.get("run_sample_diversity_analysis", config.run_sample_diversity_analysis)
    if not run_analysis:
        logging.info("   > Sample diversity analysis disabled for SCT dataset %s.", dataset_name)
        return

    gene_mode = _resolve_sample_diversity_gene_mode(
        params.get("sample_diversity_gene_mode", config.sample_diversity_gene_mode),
        f'SCT dataset "{dataset_name}"',
    )
    distance_metric = _resolve_sample_diversity_distance_metric(
        params.get("sample_diversity_distance_metric", config.sample_diversity_distance_metric),
        f'SCT dataset "{dataset_name}"',
    )
    n_top_genes = int(params.get("sample_diversity_n_top_genes", config.sample_diversity_n_top_genes))
    if n_top_genes <= 0:
        raise ValueError(
            f'"sample_diversity_n_top_genes" must be positive for SCT dataset "{dataset_name}".'
        )
    min_samples = int(
        params.get(
            "sample_diversity_min_samples_per_cell_type",
            config.sample_diversity_min_samples_per_cell_type,
        )
    )
    if min_samples < 2:
        raise ValueError(
            f'"sample_diversity_min_samples_per_cell_type" must be at least 2 for SCT dataset "{dataset_name}".'
        )

    gene_list_path_value = params.get("sample_diversity_gene_list_path", config.sample_diversity_gene_list_path)
    gene_list_path = None
    if gene_list_path_value not in (None, ""):
        gene_list_path = Path(gene_list_path_value)
        if not gene_list_path.exists():
            raise FileNotFoundError(
                f'"sample_diversity_gene_list_path" does not exist for SCT dataset "{dataset_name}": '
                f"{gene_list_path}"
            )

    merged_sc_dataset_file_path = None
    if gene_mode == "hvg":
        merged_sc_dataset_file_path = Path(config.merged_sc_dataset_file_path)
        if not merged_sc_dataset_file_path.exists():
            raise FileNotFoundError(f"merged_sc_dataset_file_path does not exist: {merged_sc_dataset_file_path}")

    dataset_result_dir = _resolve_sct_aux_output_dir(
        sct_dataset_file_path=sct_dataset_file_path,
        dataset_name=dataset_name,
    )

    logging.info("   > Running sample diversity analysis for SCT dataset %s...", dataset_name)
    run_sct_sample_diversity_analysis(
        sct_dataset_file_path=sct_dataset_file_path,
        dataset_name=dataset_name,
        output_dir=dataset_result_dir / "sample_diversity",
        gene_mode=gene_mode,
        n_top_genes=n_top_genes,
        gene_list_path=gene_list_path,
        merged_sc_dataset_file_path=merged_sc_dataset_file_path,
        distance_metric=distance_metric,
        min_samples_per_cell_type=min_samples,
    )


def get_gene_list_for_filtering(bulk_exp_file: str | Path, tcga_file: str | Path, result_file_path: str | Path, q_col_name: list = None,
                                filtering_type: str = 'quantile_range',
                                corr_threshold: float = 0.3, n_gene_max: int = 1000,
                                corr_result_fp: str = None, quantile_range: list = None,
                                correlation_reference_file: str | Path | None = None,
                                full_corr_result_fp: str | Path | None = None,
                                force_recompute: bool = False) -> list:
    """
    Perform gene-level filtering based on the specific filtering type.

    :param bulk_exp_file: str, Path to the simulated bulk expression file in log2(TPM + 1) format to be filtered.
    :param tcga_file: str, Path to the TCGA reference file in TPM format
    :param result_file_path: str, Path where the filtered gene list will be saved.
    :param q_col_name: list, Optional. Column names for quantile ranges.
    :param filtering_type: str, Specify the method of filtering. Options include: 'high_corr_gene', 'quantile_range', 'all_genes', 'high_corr_gene_and_quantile_range'
      - 'high_corr_gene': Select genes that their expression values have high correlation with the cell proportions of any cell type
      - 'quantile_range': Select genes with their median of expression values within the [q_5, q_95] quantile range of their counterparts in TCGA (default)
    :param corr_result_fp: str, path to the result file after 'high_corr_gene' filtering
    :param correlation_reference_file: optional full gene/cell-type correlation matrix to reuse
    :param full_corr_result_fp: optional path for the unfiltered correlation matrix
    :param force_recompute: recompute the selected gene list using current thresholds
    :param quantile_range: tuple,  (lower_quantile, median_quantile, upper_quantile). Genes are removed if their median expression in simulated bulk GEPs is outside this range in TCGA data
        of the corresponding gene in TCGA dataset will be removed


    :param corr_threshold: float, correlation threshold for gene filtering
    :param n_gene_max: int, maximum number of genes to select for each cell type during 'high_corr_gene' filtering
    :return: list, filtered gene list
    """

    assert filtering_type in ['high_corr_gene', 'quantile_range', 'all_genes', 'high_corr_gene_and_quantile_range'], \
        f'filtering_type: {filtering_type} is not supported, only support high_corr_gene, quantile_range, all_genes, ' \
        f'high_corr_gene_and_quantile_range'
    if force_recompute or not os.path.exists(result_file_path):
        bulk_exp = ReadH5AD(bulk_exp_file).get_df(convert_to_tpm=True)
        tcga_obj = ReadExp(tcga_file, exp_type='TPM')
        tcga_obj.align_with_gene_list(gene_list=bulk_exp.columns.to_list())  # common genes will be kept
        tcga_obj.to_log2cpm1p()
        tcga = tcga_obj.get_exp()
        bulk_exp = bulk_exp.loc[:, tcga.columns].copy()
        bulk_exp = non_log2cpm(bulk_exp)
        bulk_exp = log2_transform(bulk_exp)
        assert (len(tcga.columns) == len(bulk_exp.columns)) and np.all(tcga.columns == bulk_exp.columns), \
            f'Columns of bulk_exp and tcga are not the same'
        gene_list = []
        if 'high_corr_gene' in filtering_type:
            h5_obj = ReadH5AD(bulk_exp_file)
            gene_exp = h5_obj.get_df(convert_to_tpm=True)
            cell_frac = h5_obj.get_cell_fraction()
            correlation_df = None
            if correlation_reference_file:
                correlation_df = pd.read_csv(correlation_reference_file, index_col=0)
                missing_cell_types = [
                    cell_type
                    for cell_type in cell_frac.columns
                    if cell_type not in correlation_df.columns
                ]
                if missing_cell_types:
                    raise ValueError(
                        f'Correlation reference "{correlation_reference_file}" is missing target cell types: '
                        f'{missing_cell_types}.'
                    )
                correlation_df = correlation_df.loc[
                    correlation_df.index.isin(bulk_exp.columns),
                    cell_frac.columns,
                ]
                if correlation_df.empty:
                    raise ValueError(
                        f'Correlation reference "{correlation_reference_file}" has no genes shared '
                        "with the target Mixed dataset and TCGA reference."
                    )
            corr_df = cal_corr_gene_exp_with_cell_frac(gene_exp=gene_exp, cell_frac=cell_frac,
                                                       result_file_path=corr_result_fp, filtered_by_corr=corr_threshold,
                                                       filter_by_num=n_gene_max,
                                                       full_correlation_file_path=(
                                                           full_corr_result_fp
                                                           if correlation_df is None
                                                           else None
                                                       ),
                                                       correlation_df=correlation_df)
            del gene_exp
            gene_list = corr_df.index.to_list()
            logging.info(f'{len(gene_list)} genes are selected by high correlation')
        if 'quantile_range' in filtering_type:
            # both bulk_exp and tcga are in log-space
            gene_list_qr = get_gene_list_filtered_by_quantile_range(bulk_exp=bulk_exp, tcga_exp=tcga,
                                                                    quantile_range=quantile_range,
                                                                    q_col_name=q_col_name)
            logging.info(f'{len(gene_list_qr)} genes are selected by quantile range')
            if len(gene_list) > 0:  # if high-correlation genes exist, then filter by high-correlation genes
                gene_list = [gene for gene in gene_list if gene in gene_list_qr]
                logging.info(f'{len(gene_list)} genes are selected by both high correlation and quantile range')
            else:
                gene_list = gene_list_qr
        if filtering_type == 'all_genes':
            gene_list = bulk_exp.columns.to_list()
            logging.info(f'All {len(gene_list)} genes will be used')

        gene_list_df = pd.DataFrame(columns=['gene_name'])
        gene_list_df['gene_name'] = gene_list
        gene_list_df.to_csv(result_file_path, index=False)
    else:
        logging.info(f'Loading the gene list from file: {result_file_path}')
        gene_list_df = pd.read_csv(result_file_path)
        gene_list = gene_list_df['gene_name'].to_list()
    return gene_list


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


def filtering_by_gene_list_and_pca_plot(bulk_exp: pd.DataFrame, tcga_exp: pd.DataFrame, gene_list: list,
                                        result_dir: str, simu_dataset_name: str,
                                        n_components=5, pca_model_name_postfix='', bulk_exp_type='log_space',
                                        tcga_exp_type='TPM', pca_model_file_path=None, pca_data_file_path=None,
                                        h5ad_file_path=None, cell_frac_file: pd.DataFrame = None, figsize=(5, 5),
                                        if_plot_pca: bool = False, normalized_log_inputs: bool = False,
                                        reference_color_code: np.ndarray | None = None):
    """
    Applying gene-level filtering based on a specific gene list to simulated bulk GEPs.
    After filtering, the bulk GEPs are rescaled to log2(TPM+1).
    And perform PCA and plot the results for both filtered bulk GEPs and TCGA samples.

    :param bulk_exp: pd.DataFrame, Simulated bulk expression data in log2cpm1p format.
    :param tcga_exp: pd.DataFrame, TCGA expression data in TPM format.
    :param gene_list: list, List of gene names used to filter the bulk GEPs.
    :param result_dir: str, Directory where results will be saved.
    :param simu_dataset_name: str, Name of the simulated dataset
    :param n_components: int, Number of PCA components to compute. Must be >= 2.
    :param pca_model_name_postfix: str, Postfix for naming the PCA model file.
    :param bulk_exp_type: str, Type of bulk GEPs, either 'TPM' or 'log_space'.
    :param tcga_exp_type: str, Type of TCGA samples, either 'TPM' or 'log_space'.
    :param pca_model_file_path: str, Path to save the fitted PCA model.
    :param pca_data_file_path: str, Path to save the PCA-transformed data.
    :param h5ad_file_path: str, Path to save the filtered bulk GEPs as a .h5ad file, if not None.
    :param cell_frac_file: pd.DataFrame, Cell proportion matrix used to generate simulated bulk GEPs. Required if h5ad_file_path is specified.
    :param figsize: tuple, Size of the figure for PCA plotting (width, height).
    :param if_plot_pca: boolean, if True plot PCA components using both simulated bulk GEPs and TCGA samples.
    :param reference_color_code: optional plot labels for TCGA samples in reference order.
    :return: None
    """
    if normalized_log_inputs:
        bulk_exp = bulk_exp.loc[:, gene_list].copy()
        tcga_exp = tcga_exp.loc[:, gene_list].copy()
    else:
        bulk_obj = ReadExp(bulk_exp, exp_type=bulk_exp_type)
        bulk_obj.align_with_gene_list(gene_list=gene_list)
        bulk_exp = bulk_obj.get_exp()

    # PCA and plot
    if if_plot_pca:
        if not normalized_log_inputs:
            bulk_linear = np.expm1(bulk_exp * np.log(2)) if bulk_exp_type == "log_space" else bulk_exp
            bulk_exp = np.log2(normalize_selected(bulk_linear, gene_list, "Comparison bulk") + 1)
            tcga_linear = np.expm1(tcga_exp * np.log(2)) if tcga_exp_type == "log_space" else tcga_exp
            tcga_exp = np.log2(normalize_selected(tcga_linear, gene_list, "Comparison reference") + 1)

        check_dir(result_dir)
        assert n_components >= 2, 'n_components must be >= 2'
        reuse_existing_pca = (
            pca_data_file_path is not None and
            pca_model_file_path is not None and
            os.path.exists(pca_data_file_path) and
            os.path.exists(pca_model_file_path)
        )
        if not reuse_existing_pca:
            if pca_data_file_path is not None and os.path.exists(pca_data_file_path):
                logging.info(
                    'PCA data exists without a reusable PCA model; recomputing PCA artifacts for %s.',
                    simu_dataset_name,
                )
            # combine both simulated bulk cell GEPs and TCGA dataset together
            simu_bulk_with_tcga = pd.concat([bulk_exp, tcga_exp])
            pca_model = do_pca_analysis(exp_df=simu_bulk_with_tcga, n_components=n_components,
                                        pca_result_fp=pca_model_file_path,
                                        save_model=pca_model_file_path is not None)
            pcs = safe_pca_transform(
                pca_model,
                simu_bulk_with_tcga,
                label='Combined simulated bulk and TCGA expression',
            )
            if n_components >= 3:
                pca_df = pd.DataFrame(pcs[:, range(3)], index=simu_bulk_with_tcga.index, columns=['PC1', 'PC2', 'PC3'])
            else:
                pca_df = pd.DataFrame(pcs[:, range(2)], index=simu_bulk_with_tcga.index, columns=['PC1', 'PC2'])
            if pca_data_file_path is not None:
                pca_df.to_csv(pca_data_file_path)
        else:
            logging.info(f'{pca_data_file_path} already exists, skip PCA analysis')
            pca_df = pd.read_csv(pca_data_file_path, index_col=0)
            pca_model = load(pca_model_file_path)

        if pca_model_file_path is not None:
            _export_pca_gene_loadings(pca_model, gene_list, pca_model_file_path)
        # plot
        title = f'{simu_dataset_name}_PCA_with_TCGA_{pca_model_name_postfix}'
        plot_data, color_code = _comparison_plot_inputs(
            pca_df, bulk_exp.shape[0], simu_dataset_name, reference_color_code
        )
        plot_pca(data=plot_data, figsize=figsize,
                 result_fp=os.path.join(result_dir, title + '.png'),
                 color_code=color_code, explained_variance_ratio=pca_model.explained_variance_ratio_)

    if h5ad_file_path is not None:
        assert cell_frac_file is not None, 'cell_frac_file should be provided if h5ad_file_path is not None'
        logging.info(f'Saving filtered bulk exp to file: {h5ad_file_path}')
        if not os.path.exists(h5ad_file_path):
            logging.info('Saving as .h5ad file...')
            dataset_info = f'Some genes were removed from this dataset for increasing the similarity ' \
                           f'between TCGA and simulated bulk cell GEPs. This similarity was evaluated by PCA analysis.'
            create_h5ad_dataset(simulated_bulk_exp_file_path=bulk_exp,
                                cell_fraction_file_path=cell_frac_file, dataset_info=dataset_info,
                                result_file_path=h5ad_file_path)


def _run_sorted_bulk_imputation_for_sct_dataset(
    dataset_name: str,
    generated_sct_fp: str | Path,
    params: Dict[str, Any],
    config: SimuConfig,
) -> Path:
    bulk_expr_value = params.get("sorted_bulk_expr_file_path", config.sorted_bulk_expr_file_path)
    bulk_annot_value = params.get("sorted_bulk_annot_file_path", config.sorted_bulk_annot_file_path)
    mapping_value = params.get(
        "sorted_bulk_cell_type_mapping_file_path",
        config.sorted_bulk_cell_type_mapping_file_path,
    )
    missing_inputs = [
        name
        for name, value in [
            ("sorted_bulk_expr_file_path", bulk_expr_value),
            ("sorted_bulk_annot_file_path", bulk_annot_value),
            ("sorted_bulk_cell_type_mapping_file_path", mapping_value),
        ]
        if value in (None, "")
    ]
    if missing_inputs:
        raise ValueError(
            f"Missing required sorted-bulk imputation config for {dataset_name}: {missing_inputs}"
        )

    generated_sct_fp = Path(generated_sct_fp)
    output_suffix = params.get("sorted_bulk_imputation_output_suffix", config.sorted_bulk_imputation_output_suffix)
    output_h5ad = _build_sorted_bulk_imputed_sct_path(generated_sct_fp, output_suffix)
    if output_h5ad.exists():
        logging.info(
            "   > Skipping optional sorted-bulk-guided SCT imputation for %s because output already exists: %s",
            dataset_name,
            output_h5ad,
        )
        return output_h5ad
    out_dir = _resolve_sct_aux_output_dir(
        sct_dataset_file_path=generated_sct_fp,
        dataset_name=dataset_name,
    )
    bulk_weight = _resolve_sorted_bulk_imputation_bulk_weight(
        params.get(
            "sorted_bulk_imputation_bulk_weight",
            config.sorted_bulk_imputation_bulk_weight,
        ),
        f'SCT dataset "{dataset_name}"',
    )

    logging.info("   > Running optional sorted-bulk-guided SCT imputation for %s", dataset_name)
    return run_sorted_bulk_guided_sct_imputation(
        input_h5ad=generated_sct_fp,
        output_h5ad=output_h5ad,
        bulk_expr=Path(bulk_expr_value),
        bulk_annot=Path(bulk_annot_value),
        cell_type_mapping=Path(mapping_value),
        out_dir=out_dir,
        output_prefix=dataset_name,
        bulk_cell_type_col=params.get("sorted_bulk_cell_type_col", config.sorted_bulk_cell_type_col),
        eps=float(params.get("sorted_bulk_imputation_eps", config.sorted_bulk_imputation_eps)),
        seed=int(params.get("sorted_bulk_imputation_seed", config.sorted_bulk_imputation_seed)),
        batch_size=int(params.get("sorted_bulk_imputation_batch_size", config.sorted_bulk_imputation_batch_size)),
        sct_boxplot_sample_size=int(
            params.get(
                "sorted_bulk_imputation_boxplot_sample_size",
                config.sorted_bulk_imputation_boxplot_sample_size,
            )
        ),
        bulk_weight=bulk_weight,
        y_frac_threshold=float(
            params.get(
                "sorted_bulk_imputation_y_frac_threshold",
                config.sorted_bulk_imputation_y_frac_threshold,
            )
        ),
    )
