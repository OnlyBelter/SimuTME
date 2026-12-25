"""Single-cell-type (SCT) simulation orchestration and SCT post-steps."""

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
    gene_list_selection_version,
    resolve_gene_list_selection,
    select_and_renormalize_sct,
    selected_sct_imputed_version,
    selected_sct_path,
    validate_gene_selection_inputs,
    validate_gene_selection_references,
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

from .workflow_config import (
    ResolvedNBaseValues,
    SimuConfig,
    _build_sorted_bulk_imputed_sct_path,
    _n_base_output_tag,
    _resolve_dataset_override,
    _resolve_effective_sct_n_base,
    _resolve_neighbor_sampling_scheme,
    _resolve_output_dir_naming_metadata,
    _resolve_sample_diversity_distance_metric,
    _resolve_sample_diversity_gene_mode,
    _resolve_sct_aux_output_dir,
    _resolve_selected_subtypes_by_cell_type,
    _resolve_sorted_bulk_imputation_bulk_weight,
    _resolve_stratify_by_dataset,
)


def _run_sct_simulation(
    dataset_name, params, config, n_base, n_sc_datasets,
    simu_bulk_dir, resolved_stratify,
):
    """Generate and register an SCT dataset and its optional outputs."""
    gene_list_preset = resolve_gene_list_selection(
        params.get("gene_list_selection"),
        f'SCT dataset "{dataset_name}"',
    )
    gene_selection_tcga_reference = None
    if gene_list_preset is not None:
        reference_value = _resolve_dataset_override(
            params,
            config,
            "gep_filtering_reference_file",
            getattr(config, "gep_filtering_reference_file", None),
        )
        gene_selection_tcga_reference = Path(
            reference_value or config.tcga_merged_tpm_file_path
        )
        validate_gene_selection_references(
            tcga_reference_path=gene_selection_tcga_reference,
            cancer_type_path=config.tcga2cancer_type_file_path,
            context=dataset_name,
        )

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
    stratify_min_quota = (
        max(n_base.values) if isinstance(n_base, ResolvedNBaseValues) else int(n_base)
    )
    sct_generator = _wf().SingleCellTypeGEPGenerator(
        simu_bulk_dir=sc_dataset_dir,
        cell_type2subtype=config.cell_type2subtypes,
        sc_dataset_ids=config.sc_dataset_ids,
        cancer_cell_dataset_ids=params.get('cancer_cell_dataset_ids', None),
        non_cancer_cell_dataset_ids=params.get('non_cancer_cell_dataset_ids', None),
        stratify_by_dataset=resolved_stratify,
        selected_subtypes_by_cell_type=resolved_selected_subtypes,
        stratify_seed=config.sorted_bulk_imputation_seed,
        stratify_min_quota=stratify_min_quota,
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
    generated_outputs = {
        "original": generated_sct_fp,
        "sorted_bulk_imputed": None,
    }
    selected_fp = None
    if gene_list_preset is not None:
        selected_fp = selected_sct_path(generated_sct_fp, gene_list_preset)
        validate_gene_selection_inputs(
            sct_path=generated_sct_fp,
            tcga_reference_path=gene_selection_tcga_reference,
            cancer_type_path=config.tcga2cancer_type_file_path,
            context=dataset_name,
        )
        selected_fp, selection_metadata, reused = select_and_renormalize_sct(
            dataset_name=dataset_name,
            source_sct_path=generated_sct_fp,
            tcga_reference_path=gene_selection_tcga_reference,
            cancer_type_path=config.tcga2cancer_type_file_path,
            output_path=selected_fp,
            preset=gene_list_preset,
        )
        selected_version = gene_list_selection_version(gene_list_preset)
        generated_outputs[selected_version] = selected_fp
        logging.info(
            '   > SCT gene-list version "%s" %s: %s (%d genes)',
            selected_version,
            "reused" if reused else "created",
            selected_fp,
            selection_metadata["selected_gene_count"],
        )
        current_sct_output_path = selected_fp

    if params.get("apply_sorted_bulk_imputation", False):
        imputed_sct_fp = _wf()._run_sorted_bulk_imputation_for_sct_dataset(
            dataset_name=dataset_name,
            generated_sct_fp=generated_sct_fp,
            params=params,
            config=config,
        )
        generated_outputs["sorted_bulk_imputed"] = imputed_sct_fp
        current_sct_output_path = imputed_sct_fp
        logging.info(
            "   > Recorded imputed SCT dataset for %s: %s",
            dataset_name,
            imputed_sct_fp,
        )
        if selected_fp is not None:
            selected_version = gene_list_selection_version(gene_list_preset)
            imputed_selected_fp = _wf()._run_sorted_bulk_imputation_for_sct_dataset(
                dataset_name=f"{dataset_name}_{selected_version}",
                generated_sct_fp=selected_fp,
                params=params,
                config=config,
            )
            generated_outputs[selected_sct_imputed_version(gene_list_preset)] = (
                imputed_selected_fp
            )
            current_sct_output_path = imputed_selected_fp
    elif selected_fp is not None:
        current_sct_output_path = selected_fp

    config._generated_sct_outputs[dataset_name] = generated_outputs
    _wf()._run_sample_diversity_for_sct_dataset(
        dataset_name=dataset_name,
        params=params,
        config=config,
        sct_dataset_file_path=current_sct_output_path,
    )
    return str(current_sct_output_path)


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
    _wf().run_sct_sample_diversity_analysis(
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
    return _wf().run_sorted_bulk_guided_sct_imputation(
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
