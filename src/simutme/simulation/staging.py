"""Expression staging, intermediate resume checks, and parallel checkpointing."""

from dataclasses import fields
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..utility import (
    ReadH5AD,
    append_expression_to_h5,
    read_expression_staging_genes,
    read_expression_staging_ids,
)
from .filtering import (
    validate_metadata,
    validate_metadata_for_cached_refilter,
    write_metadata,
)
from .simu_helper import append_to_csv

logger = logging.getLogger(__name__)


def resolve_expression_staging_path(csv_fp: str | Path) -> Path:
    """Return the HDF5 staging path paired with a legacy expression CSV path."""
    return Path(csv_fp).with_suffix(".staging.h5")


def resolve_active_expression_path(csv_fp: str | Path) -> Path:
    """Prefer HDF5 staging, falling back to an existing legacy CSV on resume."""
    staging_fp = resolve_expression_staging_path(csv_fp)
    if staging_fp.exists():
        return staging_fp
    legacy_csv = Path(csv_fp)
    if legacy_csv.exists():
        return legacy_csv
    return staging_fp


def save_simulated_bulk_gep(
    generator,
    gep: pd.DataFrame,
    cell_id: pd.DataFrame,
    cell_fraction: Optional[pd.DataFrame] = None,
) -> None:
    """Save generated GEPs and metadata to HDF5 staging (or legacy CSV on resume)."""
    expression_fp = generator._expression_intermediate_fp()
    if expression_fp == Path(generator.generated_bulk_gep_csv_fp):
        precision = "%.17g" if getattr(generator, "filtering_space", None) is not None else "%g"
        append_to_csv(gep, generator.generated_bulk_gep_csv_fp, float_format=precision)
    else:
        append_expression_to_h5(gep, expression_fp)
    append_to_csv(cell_id, generator.sampled_sc_cell_id_file_path)

    if cell_fraction is not None:
        append_to_csv(
            cell_fraction,
            generator.generated_cell_fraction_fp,
            index_label="sample_id",
        )

    if generator.ref_neighbor_counter:
        pd.DataFrame.from_dict(
            generator.ref_neighbor_counter, orient="index"
        ).to_csv(generator.ref_neighbor_counter_fp)


def check_intermediate_generated_gep(generator) -> None:
    """Recover serial generation progress from intermediate artifacts when valid."""
    expression_fp = generator._expression_intermediate_fp()
    if getattr(generator, "serial_sampling_seed_metadata", None) is not None:
        artifacts = [
            generator.generated_cell_fraction_fp,
            expression_fp,
            generator.sampled_sc_cell_id_file_path,
        ]
        if any(path.exists() for path in artifacts) and not all(path.exists() for path in artifacts):
            raise ValueError(
                "Incomplete serial simulation artifacts cannot be resumed; "
                "use a new dataset name or output location. Existing files were preserved."
            )
    if generator.generated_cell_fraction_fp.exists():
        gen_cell_frac = pd.read_csv(generator.generated_cell_fraction_fp, index_col=0)
        if (
            getattr(generator, "serial_sampling_seed_metadata", None) is not None
            and gen_cell_frac.index.has_duplicates
        ):
            raise ValueError(
                "Intermediate cell-fraction samples contain duplicate IDs. "
                "Use a new dataset name/output location; artifacts are preserved."
            )
        gen_cell_frac = gen_cell_frac[~gen_cell_frac.index.duplicated(keep="first")].copy()
        if expression_fp.exists():
            gen_bulk_gep_ids = read_expression_staging_ids(expression_fp)
            if (
                getattr(generator, "serial_sampling_seed_metadata", None) is not None
                and gen_bulk_gep_ids.has_duplicates
            ):
                raise ValueError(
                    "Intermediate expression samples contain duplicate IDs. "
                    "Use a new dataset name/output location; artifacts are preserved."
                )
            gen_bulk_gep_ids = gen_bulk_gep_ids[~gen_bulk_gep_ids.duplicated(keep="first")]
            common_inx = gen_cell_frac.index.intersection(gen_bulk_gep_ids, sort=False)
            if (
                len(common_inx)
                and (len(common_inx) == len(gen_bulk_gep_ids))
                and (len(common_inx) == gen_cell_frac.shape[0])
            ):
                if getattr(generator, "serial_sampling_seed_metadata", None) is not None:
                    selected_ids = pd.read_csv(
                        generator.sampled_sc_cell_id_file_path, index_col=0, usecols=[0]
                    ).index.unique()
                    if set(selected_ids) != set(common_inx):
                        raise ValueError(
                            "Intermediate expression and sampled-cell IDs differ. "
                            "Use a new dataset name/output location; existing files were preserved."
                        )
                generator.generated_bulk_gep_counter = len(common_inx)
                if "seg_random" in gen_cell_frac.iloc[-1].name:
                    n_round = int(gen_cell_frac.iloc[-1].name.split("_")[3])
                else:
                    n_round = int(gen_cell_frac.iloc[-1].name.split("_")[2])
                generator.n_round = n_round + 1
                logger.info(
                    "The following intermediate generated result will be reused: \n"
                    f"{generator.generated_cell_fraction_fp}, {expression_fp}.\n"
                    f"self.n_round will be reset to {generator.n_round}, "
                    f"self.generated_bulk_gep_counter will be reset to {generator.generated_bulk_gep_counter}"
                )
                if generator.ref_neighbor_counter_fp.exists():
                    ref2n_neighbors = pd.read_csv(
                        generator.ref_neighbor_counter_fp, index_col=0
                    ).to_dict()["0"]
                    generator.ref_neighbor_counter = ref2n_neighbors.copy()
            else:
                if (
                    getattr(generator, "filtering_space", None) is not None
                    or getattr(generator, "serial_sampling_seed_metadata", None) is not None
                ):
                    raise ValueError(
                        "Intermediate expression and cell-fraction samples do not match. "
                        "Use a new dataset name/output location; artifacts are not deleted."
                    )
                files_to_remove = [
                    generator.generated_cell_fraction_fp,
                    generator.generated_bulk_gep_staging_fp,
                    generator.generated_bulk_gep_csv_fp,
                    generator.sampled_sc_cell_id_file_path,
                ]
                for fp in files_to_remove:
                    try:
                        Path(fp).unlink(missing_ok=True)
                    except Exception as exc:
                        logger.warning(f"Failed to remove {fp}: {exc}")


def prepare_filtering_artifacts(
    generator,
    config,
    *,
    candidate_batch_size_fn: Callable,
    persist_filtering_metadata: bool = True,
) -> None:
    """Validate and initialize filtering metadata and intermediate/accepted artifacts."""
    space = generator.filtering_space
    cached_refilter_identity_reuse = False
    generator._cached_refilter_identity_reuse = False
    generator._cached_refilter_source_filtering_identity = None
    generation = {
        item.name: getattr(config, item.name)
        for item in fields(config)
        if item.name not in (
            "filtering_space",
            "log_file_path",
            "n_threads",
            "show_filtering_info",
            "mixed_candidate_workers",
            "mixed_candidate_seed",
            "mixed_serial_seed",
            "allow_cached_post_gep_refilter",
        )
    }
    if getattr(generator, "serial_sampling_seed_metadata", None) is not None:
        generation["serial_sampling"] = {
            "version": generator.serial_sampling_seed_metadata["version"],
            "seed": generator.serial_sampling_seed_metadata["seed"],
        }
    if config.max_samples_per_cancer_type is None:
        generation.pop("max_samples_per_cancer_type")
    else:
        generation["capped_scheduling"] = "cancer-type-waves-v1"
    if config.sampling_method_prop == "dirichlet":
        generation["dirichlet_alpha_filtering_ref_types"] = (
            list(config.filtering_ref_types)
            if config.filtering and config.filtering_ref_types
            else None
        )
        if config.pred_cell_prop_file_path is not None:
            prediction_hash = hashlib.sha256()
            with Path(config.pred_cell_prop_file_path).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    prediction_hash.update(chunk)
            generation["dirichlet_prediction_file_sha256"] = prediction_hash.hexdigest()
    if config.mixed_candidate_workers:
        generation["parallel_candidates"] = {
            "version": "parallel-candidates-v2",
            "seed": config.mixed_candidate_seed,
            "batch_size": candidate_batch_size_fn(config.n_samples, config.filtering),
        }
    sct_file = Path(generator.sct_dataset_file_path)
    generation.update(
        sct_file=str(sct_file.resolve()),
        sct_size=sct_file.stat().st_size,
        sct_mtime_ns=sct_file.stat().st_mtime_ns,
        cell_type2subtype=generator.cell_fraction_type2subtype,
        total_rna_coefficient=generator.total_rna_coefficient,
    )
    space.identity["generation"] = json.loads(json.dumps(generation, default=str))
    generator.filtering_metadata_path = space.result_dir / "filtering_metadata.json"
    artifacts = [
        generator.generated_bulk_gep_fp,
        generator.generated_bulk_gep_staging_fp,
        generator.generated_bulk_gep_csv_fp,
        generator.generated_cell_fraction_fp,
        generator.sampled_sc_cell_id_file_path,
        generator.ref_neighbor_counter_fp,
        *space.additional_artifacts,
    ]
    result_artifacts = (
        [
            path
            for path in space.result_dir.iterdir()
            if not (path.is_dir() and path.name.startswith("simutme-candidates-"))
        ]
        if space.result_dir.exists()
        else []
    )
    if any(path.exists() for path in artifacts) or result_artifacts:
        try:
            metadata = validate_metadata(generator.filtering_metadata_path, space.identity)
        except ValueError:
            if not generator.generated_bulk_gep_fp.is_file():
                raise
            metadata, cached_refilter_identity_reuse = validate_metadata_for_cached_refilter(
                generator.filtering_metadata_path,
                space.identity,
                allow_generation_difference=config.allow_cached_post_gep_refilter,
            )
            if not cached_refilter_identity_reuse:
                raise
            generator._cached_refilter_source_filtering_identity = json.loads(
                json.dumps(metadata["identity"])
            )
            logger.info(
                "Reusing accepted Mixed H5AD for post-GEP refilter; generation "
                "identity is provenance, while filtering and fixed-gene identities match."
            )
        space.restore_stats(metadata.get("stats", {}))
        for key, value in metadata.get("generator_stats", {}).items():
            setattr(generator, key, value)
        expression_fp = generator._expression_intermediate_fp()
        intermediate = [
            expression_fp,
            generator.generated_cell_fraction_fp,
            generator.sampled_sc_cell_id_file_path,
        ]
        if not generator.generated_bulk_gep_fp.exists() and any(p.exists() for p in intermediate):
            if not all(p.exists() for p in intermediate):
                raise ValueError(
                    "Intermediate generation files are incomplete. Use a new dataset name/output location."
                )
        if expression_fp.exists():
            columns = read_expression_staging_genes(expression_fp)
            if columns != space.genes:
                raise ValueError("Intermediate gene order differs from G. Use a new output location.")
        if generator.generated_bulk_gep_fp.exists():
            reader = ReadH5AD(generator.generated_bulk_gep_fp, backed="r")
            try:
                if reader.get_h5ad().var_names.tolist() != space.genes:
                    raise ValueError("Accepted artifact gene order differs from G. Use a new output location.")
                if not generator.generated_cell_fraction_fp.exists():
                    raise ValueError("Accepted artifact has no cell fractions. Use a new output location.")
                fractions = pd.read_csv(generator.generated_cell_fraction_fp, index_col=0)
                if len(fractions) != config.n_samples:
                    raise ValueError(
                        "Accepted artifact sample count differs from n_samples. "
                        "Use a new output location."
                    )
                accepted = reader.get_h5ad()
                if accepted.obs_names.tolist() != fractions.index.tolist():
                    raise ValueError("Accepted artifact and cell-fraction sample IDs differ. Use a new output location.")
                if not set(fractions.columns).issubset(accepted.obs.columns):
                    raise ValueError(
                        "Accepted artifact is missing cell-fraction columns. "
                        "Use a new output location."
                    )
                if not np.allclose(
                    accepted.obs.loc[:, fractions.columns].to_numpy(dtype=np.float64),
                    fractions.to_numpy(dtype=np.float64),
                    rtol=1e-6,
                    atol=1e-8,
                ):
                    raise ValueError(
                        "Accepted artifact cell fractions differ from the fraction file. "
                        "Use a new output location."
                    )
            finally:
                reader.get_h5ad().file.close()
        for artifact in space.additional_artifacts:
            if artifact.exists():
                validate_metadata(artifact.with_suffix(".metadata.json"), space.identity)
    space.validate_model()
    space.persist_genes()
    if space.pca is not None:
        generator.gep_filtering_pca_target = space.pca.n_components
        generator.gep_filtering_n_pcs = int(space.pca.n_components_)
    generator._cached_refilter_identity_reuse = cached_refilter_identity_reuse
    if cached_refilter_identity_reuse:
        logger.info("Preserving original filtering_metadata.json as generation provenance.")
    elif persist_filtering_metadata:
        generator._save_filtering_metadata()


def save_filtering_metadata(generator) -> None:
    """Persist filtering metadata and generator counters."""
    generator_stats = {
        key: getattr(generator, key)
        for key in (
            "gep_filtering_input_n_samples",
            "gep_filtering_kept_n_samples",
            "gep_filtering_input_n_samples_by_cancer_type",
            "gep_filtering_kept_n_samples_by_cancer_type",
            "gep_filtering_acceptance_rate_by_cancer_type",
            "gep_filtering_removed_n_samples",
            "gep_filtering_pca_target",
            "gep_filtering_n_pcs",
            "gep_filtering_n_pcs_min",
            "gep_filtering_n_pcs_max",
            "gep_filtering_subgroup_pca_batches",
        )
    }
    if generator.max_samples_per_cancer_type is not None:
        generator_stats.update(
            gep_retained_n_samples_by_cancer_type=generator.gep_retained_n_samples_by_cancer_type,
            gep_discarded_by_cancer_type_limit=generator.gep_discarded_by_cancer_type_limit,
            gep_discarded_by_total_target=generator.gep_discarded_by_total_target,
            capped_parallel_wave=generator.capped_parallel_wave,
            capped_serial_next_batch=generator.capped_serial_next_batch,
        )
    extra = {}
    if getattr(generator, "parallel_worker_count", 0):
        extra["parallel_execution"] = {"workers": generator.parallel_worker_count}
    write_metadata(
        generator.filtering_metadata_path,
        generator.filtering_space.identity,
        stats=generator.filtering_space.stats(),
        generator_stats=generator_stats,
        **extra,
    )


def parallel_output_sizes(generator) -> dict:
    """Return byte sizes of intermediate parallel output files."""
    paths = (
        generator._expression_intermediate_fp(),
        generator.generated_cell_fraction_fp,
        generator.sampled_sc_cell_id_file_path,
    )
    return {path.name: path.stat().st_size if path.exists() else None for path in paths}


def validate_parallel_checkpoint(generator) -> None:
    """Validate an existing parallel candidate checkpoint against intermediate files."""
    checkpoint_path = generator.filtering_space.result_dir / "parallel_candidate_checkpoint.json"
    generator._parallel_checkpoint = None
    if not checkpoint_path.exists():
        if any(value is not None for value in generator._parallel_output_sizes().values()):
            raise ValueError(
                "Parallel checkpoint is missing for existing intermediate files. "
                "Use a new dataset name/output location."
            )
        return
    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        metadata_path = generator.filtering_space.result_dir / "filtering_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            checkpoint["output_sizes"] != generator._parallel_output_sizes()
            or checkpoint["stats"] != metadata["stats"]
            or checkpoint["generator_stats"] != metadata["generator_stats"]
        ):
            raise ValueError("checkpoint and intermediate files differ")
        if (
            not isinstance(checkpoint["next_batch"], int)
            or checkpoint["next_batch"] < 0
            or not isinstance(checkpoint["accepted"], int)
            or checkpoint["accepted"] < 0
        ):
            raise ValueError("invalid checkpoint counters")
        if generator.max_samples_per_cancer_type is not None:
            stats = checkpoint["generator_stats"]
            counts = stats["gep_retained_n_samples_by_cancer_type"]
            if (
                not isinstance(counts, dict)
                or set(counts) != set(generator.filtering_space.reference_cancer_type_groups)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    or value > generator.max_samples_per_cancer_type
                    for value in counts.values()
                )
                or sum(counts.values()) != checkpoint["accepted"]
            ):
                raise ValueError("invalid retained cancer-type counts")
            wave = stats["capped_parallel_wave"]
            if wave is None and checkpoint["next_batch"]:
                raise ValueError("missing capped scheduling wave")
            if wave is not None and (
                not isinstance(wave, dict)
                or not isinstance(wave.get("start"), int)
                or not isinstance(wave.get("end"), int)
                or not wave["start"] <= checkpoint["next_batch"] <= wave["end"]
                or not isinstance(wave.get("types"), list)
                or not wave["types"]
                or not set(wave["types"]).issubset(counts)
            ):
                raise ValueError("invalid capped scheduling wave")
        if checkpoint["accepted"]:
            expression_ids = read_expression_staging_ids(generator._expression_intermediate_fp())
            fraction_ids = pd.read_csv(
                generator.generated_cell_fraction_fp, usecols=[0], index_col=0
            ).index
            selected_ids = pd.read_csv(
                generator.sampled_sc_cell_id_file_path, usecols=[0], index_col=0
            ).index.unique()
            if (
                len(fraction_ids) != checkpoint["accepted"]
                or not fraction_ids.is_unique
                or not expression_ids.equals(fraction_ids)
                or not selected_ids.equals(fraction_ids)
            ):
                raise ValueError("checkpoint sample IDs differ")
        elif any(value is not None for value in checkpoint["output_sizes"].values()):
            raise ValueError("empty checkpoint has intermediate files")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            "Parallel checkpoint or intermediate files are inconsistent. "
            "Preserve the files and use a new dataset name/output location."
        ) from exc
    generator._parallel_checkpoint = checkpoint


def save_parallel_checkpoint(generator) -> None:
    """Fsync intermediate outputs and atomically write the parallel checkpoint."""
    metadata = json.loads(generator.filtering_metadata_path.read_text(encoding="utf-8"))
    checkpoint = {
        "next_batch": generator.n_round,
        "accepted": generator.generated_bulk_gep_counter,
        "output_sizes": generator._parallel_output_sizes(),
        "stats": metadata["stats"],
        "generator_stats": metadata["generator_stats"],
    }
    for path in (
        generator._expression_intermediate_fp(),
        generator.generated_cell_fraction_fp,
        generator.sampled_sc_cell_id_file_path,
        generator.filtering_metadata_path,
    ):
        if path.exists():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
    checkpoint_path = generator.filtering_space.result_dir / "parallel_candidate_checkpoint.json"
    temporary = checkpoint_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(checkpoint, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(checkpoint_path)
