"""Post-generation quantile filtering of accepted Mixed profiles."""

from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, TYPE_CHECKING

import numpy as np
import pandas as pd

from ._workflow_artifacts import (
    _build_filtered_h5ad_path, _post_gep_rebuild_marker_path,
    _safe_filename, _write_json_atomically,
)
from ._workflow_config_helpers import _read_gene_list_file
from .simulation.filtering import (
    FixedGeneFilter, identity_differs_only_in_cached_refilter_fields, identity_hash,
    normalize_selected, validate_metadata, write_metadata,
)
from .utility import get_gene_list_filtered_by_quantile_range, log2_transform

if TYPE_CHECKING:
    from .workflow import ResolvedGeneFilteringParams


def _post_gep_gene_quantile_filter(
    generated_file: str | Path,
    gene_params: ResolvedGeneFilteringParams,
    filtering_space: FixedGeneFilter,
    cached_refilter_metadata: Dict[str, Any] | None = None,
    *,
    quantile_selector=get_gene_list_filtered_by_quantile_range,
    marker_path=_post_gep_rebuild_marker_path,
    read_gene_list=_read_gene_list_file,
    hash_identity=identity_hash,
    filtered_path=_build_filtered_h5ad_path,
    validate_artifact=validate_metadata,
    normalize_profiles=normalize_selected,
    transform_log=log2_transform,
    write_artifact_metadata=write_metadata,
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
    passing_genes = quantile_selector(
        bulk_exp=bulk_for_quantiles,
        tcga_exp=filtering_space.output_reference_log,
        quantile_range=gene_params.quantile_range,
        q_col_name=gene_params.q_col_name,
    )
    passing = set(passing_genes)
    protected_output_markers = set(
        getattr(gene_params, "output_marker_genes", ()) or ()
    ).intersection(filtering_space.genes)
    # Preserve the fixed-gene order when adding protected markers back.
    final_genes = [
        gene for gene in filtering_space.genes
        if gene in passing or gene in protected_output_markers
    ]
    if not final_genes:
        if marker_path(filtering_space.result_dir).exists():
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
        existing_genes = read_gene_list(gene_list_file)
        if existing_genes != final_genes:
            raise ValueError(
                f"Stored post-GEP gene list differs from the current result: {gene_list_file}. "
                "Use a new dataset name/output location."
            )

    bulk_hash = hash_identity(
        pd.util.hash_pandas_object(bulk_log, index=True).tolist()
    )
    if (
        cached_refilter_metadata is not None
        and cached_refilter_metadata.get("expected_accepted_bulk_hash")
        and cached_refilter_metadata["expected_accepted_bulk_hash"] != bulk_hash
    ):
        raise ValueError(
            "Accepted Mixed H5AD expression changed since the previous filtered output; "
            "refiltering was stopped."
        )
    artifact_filtering_identity = json.loads(
        json.dumps(filtering_space.identity, default=str)
    )
    if cached_refilter_metadata is not None:
        source_generation_identity = cached_refilter_metadata.get(
            "source_generation_identity"
        )
        if source_generation_identity is None:
            artifact_filtering_identity.pop("generation", None)
        else:
            artifact_filtering_identity["generation"] = source_generation_identity
    artifact_identity = {
        "filtering_identity": artifact_filtering_identity,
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
        "final_gene_list_hash": hash_identity(final_genes),
        "output_definition": "post-gep-G2-row-sum-1e6-log2p1-v1",
    }
    if cached_refilter_metadata is not None:
        artifact_identity["cached_post_gep_refilter"] = {
            "source_filtering_identity_hash":
                cached_refilter_metadata["source_filtering_identity_hash"],
            "protected_output_marker_genes": list(
                cached_refilter_metadata["protected_output_marker_genes"]
            ),
            "source_generation_identity_hash": hash_identity(
                source_generation_identity or {}
            ),
        }
    output = filtered_path(
        generated_file,
        gene_params.filtering_type,
        gene_params.filtered_dataset_postfix,
    )
    metadata_path = output.with_suffix(".metadata.json")
    if output.exists() or metadata_path.exists():
        validate_artifact(metadata_path, artifact_identity)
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
            normalized = normalize_profiles(
                linear_frame,
                final_genes,
                "Post-GEP filtered profiles",
            )
            filtered.X[start:stop] = transform_log(normalized).to_numpy(
                dtype=np.float32,
                copy=False,
            )
        temporary_output = output.with_name(output.name + ".tmp")
        filtered.write_h5ad(temporary_output, compression="gzip")
        temporary_output.replace(output)
        write_artifact_metadata(metadata_path, artifact_identity)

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
            "artifact_identity_hash": hash_identity(artifact_identity),
            "gene_list_file": str(gene_list_file),
            "filtered_bulk_gep_file": str(output),
            "expression_space": "normalized-log2-tpm-plus-1",
        },
    }


def _post_gep_rebuild_artifacts(
    dataset_name: str, output: Path, filtering_space: FixedGeneFilter,
    *, safe_filename=_safe_filename, fixed_filter_type=FixedGeneFilter,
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
            re.escape(f"{safe_filename(dataset_name)}_PCA_with_TCGA_"
                      f"{fixed_filter_type.workflow_version}")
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
    *,
    collect_artifacts=_post_gep_rebuild_artifacts,
    marker_path=_post_gep_rebuild_marker_path,
    filtered_path=_build_filtered_h5ad_path,
    write_json=_write_json_atomically,
    hash_identity=identity_hash,
) -> Path | None:
    """Archive old derived outputs after explicit removal of the filtered H5AD."""
    generated_file = Path(generated_file).absolute()
    result_dir = Path(filtering_space.result_dir).absolute()
    marker = marker_path(result_dir)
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
    output = filtered_path(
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
        "filtering_identity_hash": hash_identity(filtering_space.identity),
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
        artifacts = collect_artifacts(
            dataset_name, output, filtering_space
        )
        # Journal the full move before archiving so interrupted rebuilds can resume.
        state.update(
            phase="archiving",
            backup_dir=str(backup),
            artifacts=[str(path) for path in artifacts],
        )
        write_json(marker, state)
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
        write_json(summary_path, summary)

    owned = set(collect_artifacts(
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
    write_json(marker, state)
    logging.info("Archived post-GEP quantile artifacts in %s", backup)
    return marker


def _run_cached_post_gep_refilter(
    dataset_name,
    generated_file,
    fraction_file,
    n_samples,
    config,
    gene_params,
    filtering_space,
    bulk_generator,
    *,
    register_outputs,
    run_postprocess,
    hash_identity=identity_hash,
    filtered_path=_build_filtered_h5ad_path,
    marker_path=_post_gep_rebuild_marker_path,
    identity_is_compatible=identity_differs_only_in_cached_refilter_fields,
    prepare_rebuild=_prepare_post_gep_quantile_rebuild,
    read_gene_list=_read_gene_list_file,
    write_json=_write_json_atomically,
):
    """Refresh post-GEP outputs from an accepted Mixed H5AD without regeneration."""
    if not getattr(bulk_generator, "_cached_refilter_identity_reuse", False):
        return None
    if gene_params.filtering_type != "high_corr_gene_and_quantile_range":
        raise ValueError(
            f'Mixed dataset "{dataset_name}" has an incompatible cached identity change, '
            "but its gene-filtering mode is not high_corr_gene_and_quantile_range."
        )

    result_dir = Path(filtering_space.result_dir)
    summary_path = result_dir / "mixed_dataset_summary.json"
    metadata_path = result_dir / "filtering_metadata.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        source_filtering_identity = bulk_generator._cached_refilter_source_filtering_identity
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
    source_identity_hash = hash_identity(source_filtering_identity)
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

    expected_output = filtered_path(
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

    previous_refilter = summary.get("post_gep_marker_refilter") or {}
    summary_identity_hash = summary.get("filtering_cache_identity")
    if (
        summary_identity_hash != source_identity_hash
        and previous_refilter.get("source_filtering_identity_hash") != source_identity_hash
    ):
        raise ValueError(
            f'Mixed dataset "{dataset_name}" summary does not record the source '
            "filtering identity for this cached refilter."
        )

    rebuild_marker = marker_path(result_dir)
    if expected_output.is_file() and not rebuild_marker.exists():
        logging.info(
            'Mixed dataset "%s": post-quantile H5AD already exists; skipping '
            "cached refilter. Remove that filtered H5AD to rebuild it.",
            dataset_name,
        )
        register_outputs(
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
        previous_refilter_identity = (
            previous_artifact.get("cached_post_gep_refilter")
            or previous_artifact.get("marker_only_refilter")
            or {}
        )
        if (
            previous_refilter_identity
            and previous_refilter_identity.get("source_filtering_identity_hash")
            != source_identity_hash
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" post-filter metadata has an '
                "incompatible cached-refilter source identity."
            )
        if not (
            source_identity_matches
            or current_identity_matches
            or identity_is_compatible(
                previous_filtering_identity,
                filtering_space.identity,
                allow_generation_difference=True,
            )
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" previous post-filter metadata has an '
                "incompatible filtering identity."
            )
        if (
            previous_artifact.get("gene_filtering_type") != gene_params.filtering_type
            or previous_artifact.get("fixed_gene_list_hash") != filtering_space.gene_hash
            or Path(previous_artifact.get("accepted_bulk_file", "")).resolve()
            != Path(generated_file).resolve()
        ):
            raise ValueError(
                f'Mixed dataset "{dataset_name}" previous post-filter metadata does not '
                "match the accepted H5AD and fixed gene list."
            )
        expected_accepted_hash = previous_artifact.get("accepted_bulk_hash")
    elif not rebuild_marker.exists():
        raise ValueError(
            f'Mixed dataset "{dataset_name}" is missing post-filter metadata needed to '
            "validate a cached refilter. Restore it or use a fresh dataset name."
        )

    cached_refilter_metadata = {
        "source_filtering_identity_hash": source_identity_hash,
        # The source generation block is provenance, not a request to regenerate.
        "source_generation_identity": source_filtering_identity.get("generation"),
        "protected_output_marker_genes": requested_markers,
        "expected_accepted_bulk_hash": expected_accepted_hash,
    }
    rebuild_marker = prepare_rebuild(
        dataset_name, generated_file, gene_params, filtering_space
    )
    if rebuild_marker is None and expected_output.is_file():
        logging.info(
            'Mixed dataset "%s": post-quantile H5AD already exists; skipping '
            "cached refilter.",
            dataset_name,
        )
        register_outputs(
            config, dataset_name, generated_file, fraction_file, result_dir, summary
        )
        return str(generated_file)

    outputs = run_postprocess(
        dataset_name=dataset_name,
        generated_bulk_gep_fp=generated_file,
        params=config._dataset_definitions.get(dataset_name, {}),
        config=config,
        resolved_params=gene_params,
        filtering_space=filtering_space,
        cached_refilter_metadata=cached_refilter_metadata,
    )
    filtered_artifact_identity = json.loads(
        Path(outputs["filtered_bulk_gep_file"])
        .with_suffix(".metadata.json")
        .read_text(encoding="utf-8")
    )["identity"]
    final_genes = read_gene_list(outputs["gene_list_file"])
    refreshed_summary = dict(summary)
    refreshed_summary.update({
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
            "source_generation_identity_hash": hash_identity(
                source_filtering_identity.get("generation", {})
            ),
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
    write_json(summary_path, refreshed_summary)
    if rebuild_marker is not None:
        rebuild_marker.unlink()

    register_outputs(
        config, dataset_name, generated_file, fraction_file, result_dir, refreshed_summary
    )
    logging.info(
        'Mixed dataset "%s": rebuilt post-quantile output from the accepted H5AD; '
        "no Mixed profiles were regenerated.",
        dataset_name,
    )
    return str(generated_file)
