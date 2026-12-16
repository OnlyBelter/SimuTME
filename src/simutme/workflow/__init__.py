"""SimuTME simulation workflow package with backward-compatible re-exports."""

from joblib import dump, load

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

from . import artifacts, config_helpers, pca_helpers, post_gep, reporting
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
from .workflow_sct import (
    _run_sct_simulation,
    _run_sample_diversity_for_sct_dataset,
    _run_sorted_bulk_imputation_for_sct_dataset,
)
from .workflow_legacy import (
    get_gene_list_for_filtering,
    filtering_by_gene_list_and_pca_plot,
)
from .workflow_mixed import (
    _run_cached_post_gep_refilter,
    run_bulk_simulation,
    _run_mixed_simulation,
    _save_gep_distance_distribution,
    _distance_plot_batch_size,
    _save_estimated_dirichlet_alpha_from_pred_cell_props,
    _save_cancer_cell_fraction_distribution,
    _resolve_mixed_dataset_result_dir,
    _comparison_pca_runs_match,
    _load_completed_mixed_summary,
    _calculate_full_gene_cell_prop_correlation,
    _post_gep_rebuild_artifacts,
    _prepare_post_gep_quantile_rebuild,
    _post_gep_gene_quantile_filter,
    _plot_post_gep_gene_quantile_pca,
    _effective_pca_sample_counts,
    _comparison_pca_solver,
    _iter_sampled_pca_batches,
    _run_sample_count_pca,
    _run_sample_count_pca_impl,
    _load_full_comparison_reference_log,
    _prepare_fixed_gene_filter,
    _postprocess_fixed_gene_filter,
    _run_gene_filtering_postprocess,
    _get_h5ad_shape,
    _load_gep_filtering_pca_metadata,
    _build_mixed_dataset_summary,
)
