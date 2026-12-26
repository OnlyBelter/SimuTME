"""Reporting helpers for Mixed simulation outputs."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..simulation.filtering import FixedGeneFilter
    from .workflow_config import ResolvedGEPFilteringParams, ResolvedGeneFilteringParams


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
        **getattr(space, "platform_blacklist_metadata", {}),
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
    # Match each selected SCT profile to its Mixed sample and cell-type fraction.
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
    *,
    result_dir_for_dataset,
    ensure_directory,
    load_pca_metadata,
    read_h5ad_shape,
    read_gene_list,
    write_n_base_distribution,
    hash_identity,
    write_json,
    normalization_version,
) -> Path:
    summary_dir = result_dir_for_dataset(generated_bulk_gep_fp, dataset_name)
    ensure_directory(summary_dir)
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
        cached_target, cached_n_pcs = load_pca_metadata(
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
    generated_shape = read_h5ad_shape(generated_bulk_gep_fp)
    filtered_shape = read_h5ad_shape(postprocess_outputs.get("filtered_bulk_gep_file"))
    gene_list_file = postprocess_outputs.get("gene_list_file")
    filtered_gene_count = None
    if gene_filtering.enabled and gene_list_file and Path(gene_list_file).exists():
        filtered_gene_count = len(read_gene_list(gene_list_file))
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
        n_base_distribution_metadata = write_n_base_distribution(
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
        "exclude_platform_blacklist": bool(
            getattr(gene_filtering, "exclude_platform_blacklist", False)
        ) if (gep_filtering.enabled or gene_filtering.enabled) else False,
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
        summary.update(getattr(filtering_space, "platform_blacklist_metadata", {}))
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
            "normalization_version": normalization_version,
            "filtering_identity": summary_filtering_identity,
            "filtering_cache_identity": hash_identity(filtering_space.identity),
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
    write_json(summary_path, summary)
    return summary_path
