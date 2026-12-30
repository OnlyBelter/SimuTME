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
from ..simulation.gene_sets import load_named_gmt_files, read_protected_gene_list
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
from .dataset_manifest import cleanup_successful_staging, publish_dataset_manifest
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
    if resolved_stratify == "balanced_quota_subsampled" and (
        sampling_method_gep != "n_neighbors"
        or max_cells_per_cell_type != "all"
        or neighbor_sampling_scheme != "single_anchor"
    ):
        raise ValueError(
            'stratify_by_dataset: "balanced_quota_subsampled" requires '
            'sampling_method_gep="n_neighbors", max_cells_per_cell_type="all", '
            'and neighbor_sampling_scheme="single_anchor".'
        )
    logging.info(f"   > neighbor_sampling_scheme: {neighbor_sampling_scheme}")

    sc_dataset_dir = simu_bulk_dir / (
        f'generated_sct_dataset_{n_sc_datasets}ds_{_n_base_output_tag(n_base)}_all_subtypes'
    )
    base_max = max(n_base.values) if isinstance(n_base, ResolvedNBaseValues) else int(n_base)
    stratify_min_quota = (
        5 * base_max
        if resolved_stratify == "balanced_quota_subsampled"
        else base_max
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
    current_sct_version = "original"
    if gene_list_preset is not None:
        selected_fp = selected_sct_path(generated_sct_fp, gene_list_preset)
        protected_gene_list_value = _resolve_dataset_override(
            params,
            config,
            "gene_list_selection_protected_gene_file_path",
            getattr(config, "gene_list_selection_protected_gene_file_path", None),
        )
        additional_protected_genes = (
            read_protected_gene_list(Path(protected_gene_list_value))
            if protected_gene_list_value not in (None, "")
            else None
        )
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
            additional_protected_genes=additional_protected_genes,
            public_gene_set_files=getattr(config, "public_gene_set_files", {}),
            audit_top_n=getattr(config, "gene_list_selection_audit_top_n", 50),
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
        current_sct_version = selected_version

    if params.get("apply_sorted_bulk_imputation", False):
        imputed_sct_fp = _wf()._run_sorted_bulk_imputation_for_sct_dataset(
            dataset_name=dataset_name,
            generated_sct_fp=generated_sct_fp,
            params=params,
            config=config,
        )
        generated_outputs["sorted_bulk_imputed"] = imputed_sct_fp
        current_sct_output_path = imputed_sct_fp
        current_sct_version = "sorted_bulk_imputed"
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
            current_sct_version = selected_sct_imputed_version(gene_list_preset)
    elif selected_fp is not None:
        current_sct_output_path = selected_fp
        current_sct_version = gene_list_selection_version(gene_list_preset)

    config._generated_sct_outputs[dataset_name] = generated_outputs
    _wf()._run_sample_diversity_for_sct_dataset(
        dataset_name=dataset_name,
        params=params,
        config=config,
        sct_dataset_file_path=current_sct_output_path,
        sct_artifact_version=current_sct_version,
    )
    _publish_sct_manifest(
        dataset_name=dataset_name,
        params=params,
        config=config,
        generator=sct_generator,
        generated_outputs=generated_outputs,
        active_version=current_sct_version,
        active_sct_path=current_sct_output_path,
    )
    return str(current_sct_output_path)


def _publish_sct_manifest(
    *,
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
    generator,
    generated_outputs: Dict[str, Path | None],
    active_version: str,
    active_sct_path: str | Path,
) -> Path:
    result_dir = _resolve_sct_aux_output_dir(active_sct_path, dataset_name)
    effective_n_base = _resolve_effective_sct_n_base(dataset_name, params, config)
    n_base_identity = (
        {
            "values": list(effective_n_base.values),
            "seed": effective_n_base.seed,
        }
        if isinstance(effective_n_base, ResolvedNBaseValues)
        else int(effective_n_base)
    )
    artifacts: dict[str, Path] = {}
    for version, path in generated_outputs.items():
        if path is not None and Path(path).is_file():
            artifacts[f"sct:{version}"] = Path(path)
    if not artifacts:
        raise ValueError(f'SCT dataset "{dataset_name}" has no finalized H5AD artifacts.')
    for role, value in (
        ("cell_fractions", getattr(generator, "generated_cell_fraction_fp", None)),
        ("sampled_sct_cell_mapping", getattr(generator, "sampled_sc_cell_id_file_path", None)),
    ):
        if value is not None and Path(value).is_file():
            artifacts[role] = Path(value)
    original_sct_path = Path(generated_outputs.get("original", active_sct_path))
    seed_metadata_path = original_sct_path.with_suffix(".sampling-seed.json")
    if seed_metadata_path.is_file():
        artifacts["sampling_seed_metadata"] = seed_metadata_path
    csv_output = getattr(generator, "generated_bulk_gep_csv_fp", None)
    if csv_output is not None:
        csv_output = Path(csv_output)
        assignment_path = csv_output.with_name(
            f"{csv_output.stem}_n_base_assignment.csv"
        )
        if assignment_path.is_file():
            artifacts["n_base_assignment"] = assignment_path
            assignment_metadata_path = assignment_path.with_suffix(".json")
            if assignment_metadata_path.is_file():
                artifacts["n_base_assignment_metadata"] = assignment_metadata_path

    selection_metadata = None
    selected_path = generated_outputs.get(
        next((key for key in generated_outputs if key.startswith("gene_list_")), "")
    )
    if selected_path is not None:
        metadata_path = Path(selected_path).with_name(
            f"{Path(selected_path).stem}.metadata.json"
        )
        genes_path = Path(selected_path).with_name(f"{Path(selected_path).stem}.genes.txt")
        audit_path = Path(selected_path).with_name(f"{Path(selected_path).stem}.audit.csv")
        for role, path in (
            ("selected_gene_list", genes_path),
            ("gene_selection_audit", audit_path),
            ("gene_selection_metadata", metadata_path),
        ):
            if path.is_file():
                artifacts[role] = path
        if metadata_path.is_file():
            selection_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if isinstance(selection_metadata, dict):
            for report_name, report_path in selection_metadata.get(
                "gene_audit_report_paths", {}
            ).items():
                if Path(report_path).is_file():
                    artifacts[f"gene_audit:{report_name}"] = Path(report_path)

    diversity_dir = result_dir / "sample_diversity"
    for role, filename in (
        ("sample_diversity_distances", "per_cell_type_distance.csv"),
        ("sample_diversity_summary", "per_cell_type_summary.csv"),
        ("sample_diversity_config", "config_used.yaml"),
        ("sample_diversity_centroids", "per_cell_type_mGEP_log.csv"),
    ):
        path = diversity_dir / filename
        if path.is_file():
            artifacts[role] = path
    public_diversity_dir = diversity_dir / "public_gene_sets"
    if public_diversity_dir.is_dir():
        for catalog_dir in sorted(path for path in public_diversity_dir.iterdir() if path.is_dir()):
            for role_suffix, filename in (
                ("distance", "per_cell_type_distance.csv"),
                ("summary", "per_cell_type_summary.csv"),
                ("config", "config_used.yaml"),
                ("genes", "gene_list.csv"),
            ):
                path = catalog_dir / filename
                if path.is_file():
                    artifacts[
                        f"sample_diversity_gene_set:{catalog_dir.name}:{role_suffix}"
                    ] = path

    keep_intermediates = _resolve_dataset_override(
        params,
        config,
        "keep_intermediates",
        getattr(config, "keep_intermediates", False),
    )
    if not isinstance(keep_intermediates, bool):
        raise ValueError(f'"keep_intermediates" must be a boolean for "{dataset_name}".')
    source_path_value = getattr(
        generator,
        "merged_sc_fp",
        getattr(config, "merged_sc_dataset_file_path", None),
    )
    source_identity = None
    if source_path_value is not None and Path(source_path_value).is_file():
        source_path = Path(source_path_value).resolve()
        source_stat = source_path.stat()
        source_identity = {
            "path": str(source_path),
            "size_bytes": int(source_stat.st_size),
            "mtime_ns": int(source_stat.st_mtime_ns),
        }
    configuration_identity_hash = identity_hash({
        "dataset_name": dataset_name,
        "dataset_type": "SCT",
        "dataset_parameters": params,
        "global_settings": {
            "sc_dataset_ids": getattr(config, "sc_dataset_ids", None),
            "cell_type2subtypes": getattr(config, "cell_type2subtypes", None),
            "output_types": getattr(config, "output_types", None),
            "total_rna_coefficient": getattr(config, "total_rna_coefficient", None),
            "n_base": n_base_identity,
            "n_base_seed": getattr(config, "n_base_seed", None),
            "sct_sampling_seed": getattr(config, "sct_sampling_seed", None),
            "stratify_by_dataset": getattr(generator, "stratify_by_dataset", None),
        },
        "source_identity": source_identity,
        "gene_selection_identity": (
            selection_metadata.get("identity")
            if isinstance(selection_metadata, dict) else None
        ),
    })
    manifest_path = publish_dataset_manifest(
        result_dir=result_dir,
        output_root=config.simu_bulk_dir,
        dataset_name=dataset_name,
        dataset_type="SCT",
        artifacts=artifacts,
        metadata={
            "configuration_identity_hash": configuration_identity_hash,
            "active_sct_version": active_version,
            "active_sct_path": str(Path(active_sct_path).resolve()),
            "gene_list_selection": selection_metadata,
            "normalization": "row-wise 1e6 CPM; log2(CPM+1)",
            "expression_space": "log2(CPM+1)",
            "n_base_values": n_base_identity,
            "sampling_method": params.get("sampling_method_gep"),
        },
    )
    cleanup_successful_staging(
        manifest_path=manifest_path,
        staging_paths=[generator.generated_bulk_gep_staging_fp],
        keep_intermediates=keep_intermediates,
    )
    return manifest_path


def _run_sample_diversity_for_sct_dataset(
    dataset_name: str,
    params: Dict[str, Any],
    config: SimuConfig,
    sct_dataset_file_path: str | Path,
    sct_artifact_version: str = "original",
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
        gene_set_name=f"primary_{gene_mode}",
        sct_artifact_version=sct_artifact_version,
    )
    public_gene_set_files = getattr(config, "public_gene_set_files", {})
    if public_gene_set_files:
        import anndata as ad

        named_gene_sets = load_named_gmt_files(public_gene_set_files)
        sct_reader = ad.read_h5ad(sct_dataset_file_path, backed="r")
        try:
            sct_genes = sct_reader.var_names.astype(str).tolist()
        finally:
            sct_reader.file.close()
        sample_diversity_dir = dataset_result_dir / "sample_diversity"
        for catalog_name, pathways in named_gene_sets.items():
            requested_genes = {
                gene for pathway_genes in pathways.values() for gene in pathway_genes
            }
            selected_genes = [gene for gene in sct_genes if gene in requested_genes]
            if not selected_genes:
                raise ValueError(
                    f'Public gene set "{catalog_name}" has no overlap with SCT genes '
                    f'for dataset "{dataset_name}".'
                )
            catalog_dir = sample_diversity_dir / "public_gene_sets" / catalog_name
            catalog_dir.mkdir(parents=True, exist_ok=True)
            gene_list_path = catalog_dir / "gene_list.csv"
            temporary_gene_list = gene_list_path.with_name(gene_list_path.name + ".tmp")
            pd.DataFrame({"gene_name": selected_genes}).to_csv(
                temporary_gene_list, index=False
            )
            temporary_gene_list.replace(gene_list_path)
            _wf().run_sct_sample_diversity_analysis(
                sct_dataset_file_path=sct_dataset_file_path,
                dataset_name=dataset_name,
                output_dir=catalog_dir,
                gene_mode="provided_gene_list",
                n_top_genes=n_top_genes,
                gene_list_path=gene_list_path,
                merged_sc_dataset_file_path=None,
                distance_metric=distance_metric,
                min_samples_per_cell_type=min_samples,
                gene_set_name=catalog_name,
                sct_artifact_version=sct_artifact_version,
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
