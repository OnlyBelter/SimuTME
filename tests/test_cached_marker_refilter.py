import copy
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from simutme.config import DEFAULT_CORE_MARKER_GENE_LIST, DEFAULT_OUTPUT_MARKER_GENE_LIST
import simutme.workflow as workflow
from simutme.simulation.filtering import (
    FixedGeneFilter,
    identity_hash,
    identity_differs_only_in_cached_refilter_fields,
    validate_metadata_for_cached_refilter,
    write_metadata,
)
from simutme.simulation.simulator import BulkGEPGenerator, GEPGenerationConfig


QUANTILES = [0.05, 0.5, 0.95]
FILTERING_TYPE = "high_corr_gene_and_quantile_range"
DATASET_NAME = "Mixed_marker_refilter_test"
PASSING_NON_MARKER = "NONMARKER_PASS"


def _make_marker_refilter_inputs(tmp_path):
    markers = list(DEFAULT_OUTPUT_MARKER_GENE_LIST)
    genes = markers + [PASSING_NON_MARKER]
    genes.extend(f"EXTRA_{index:05d}" for index in range(14_224 - len(genes)))
    samples = ["mixed_1", "mixed_2", "mixed_3"]
    fractions = pd.DataFrame(
        {"Cell A": [0.2, 0.4, 0.6], "Cell B": [0.8, 0.6, 0.4]},
        index=samples,
    )
    expression = np.full((len(samples), len(genes)), 50.0, dtype=np.float32)
    expression[:, genes.index(PASSING_NON_MARKER)] = [100.0, 200.0, 300.0]
    generated_file = tmp_path / "accepted_mixed.h5ad"
    ad.AnnData(
        X=np.log2(expression + 1.0),
        obs=fractions,
        var=pd.DataFrame(index=genes),
    ).write_h5ad(generated_file)
    fraction_file = tmp_path / "cell_fractions.csv"
    fractions.to_csv(fraction_file, index_label="sample_id")

    reference_file = tmp_path / "reference.csv"
    reference = pd.DataFrame(
        np.full((3, len(genes)), 50.0),
        index=["tcga_1", "tcga_2", "tcga_3"],
        columns=genes,
    )
    reference.to_csv(reference_file)
    gep = SimpleNamespace(
        enabled=False,
        reference_file=str(reference_file),
        ref_exp_type="TPM",
        filtering_method="median_gep",
        filtering_ref_types=None,
        gep_filtering_quantile=(None, 1.0),
        n_top=20,
        show_filtering_info=False,
        filtering_by_gene_range=False,
        min_percentage_within_gene_range=0.95,
        gene_quantile_range=None,
        filtering_in_pca_space=False,
        pca_n_components=1,
        norm_ord=1,
    )
    result_dir = tmp_path / DATASET_NAME
    space = FixedGeneFilter(
        genes,
        reference,
        reference_file,
        None,
        gep,
        result_dir,
        generation_n_genes=len(genes),
        shared_n_genes=len(genes),
        filtering_genes=genes,
    )
    space.persist_genes()
    space.identity["generation"] = {
        "simu_method": "mul",
        "seed": 123,
        "sct_file": "/reference/sct.h5ad",
    }
    space.identity["always_keep_output_marker_genes"] = {
        "requested": markers,
        "available": markers,
    }
    source_identity = copy.deepcopy(space.identity)
    source_identity["generation"]["seed"] = 99
    source_identity.pop("always_keep_output_marker_genes")
    source_identity["always_keep_core_marker_genes"] = {
        "requested": list(DEFAULT_CORE_MARKER_GENE_LIST),
        "available": list(DEFAULT_CORE_MARKER_GENE_LIST),
    }
    filtering_metadata = result_dir / "filtering_metadata.json"
    write_metadata(
        filtering_metadata,
        source_identity,
        stats={},
        generator_stats={},
    )

    gene_params = SimpleNamespace(
        enabled=True,
        reference_file=str(reference_file),
        filtering_type=FILTERING_TYPE,
        quantile_range=QUANTILES,
        q_col_name=workflow._resolve_quantile_col_names(
            None, QUANTILES, "gene_filtering_quantile_range"
        ),
        corr_threshold=0.3,
        n_gene_max=1000,
        high_corr_gene_file=None,
        save_filtered_h5ad=True,
        filtered_dataset_postfix=None,
        plot_pca=False,
        pca_n_components=2,
        pca_figsize=(5.0, 5.0),
        n_sample_for_pca=None,
        always_keep_core_marker_genes=True,
        output_marker_genes=tuple(markers),
    )
    output_file = workflow._build_filtered_h5ad_path(
        generated_file, FILTERING_TYPE, None
    )
    old_final_genes = [PASSING_NON_MARKER]
    pd.DataFrame({"gene_name": old_final_genes}).to_csv(
        result_dir / "gene_list_post_gep_quantile_range.csv",
        index=False,
    )
    loaded = ad.read_h5ad(generated_file)
    bulk_log = pd.DataFrame(
        np.asarray(loaded.X),
        index=loaded.obs_names,
        columns=loaded.var_names,
    )
    accepted_hash = identity_hash(
        pd.util.hash_pandas_object(bulk_log, index=True).tolist()
    )
    loaded.write_h5ad(output_file)
    output_file.unlink()
    write_metadata(
        output_file.with_suffix(".metadata.json"),
        {
            "filtering_identity": source_identity,
            "gene_filtering_type": FILTERING_TYPE,
            "gene_filtering_quantile_range": QUANTILES,
            "gene_filtering_quantile_columns": gene_params.q_col_name,
            "protected_output_marker_genes": list(DEFAULT_CORE_MARKER_GENE_LIST),
            "accepted_bulk_file": str(generated_file.resolve()),
            "accepted_bulk_hash": accepted_hash,
            "fixed_gene_list_hash": space.gene_hash,
            "final_gene_list_hash": identity_hash(old_final_genes),
            "output_definition": "post-gep-G2-row-sum-1e6-log2p1-v1",
        },
    )

    summary_path = result_dir / "mixed_dataset_summary.json"
    summary = {
        "dataset_name": DATASET_NAME,
        "dataset_type": "Mixed",
        "generated_bulk_gep_file": str(generated_file),
        "generated_cell_fraction_file": str(fraction_file),
        "generated_n_samples": len(samples),
        "generated_n_genes": len(genes),
        "gene_filtering_enabled": True,
        "gene_filtering_type": FILTERING_TYPE,
        "fixed_gene_list_hash": space.gene_hash,
        "fixed_gene_list_file": str(space.gene_list_file),
        "filtered_bulk_gep_file": str(output_file),
        "filtered_n_samples": len(samples),
        "filtered_n_genes": 1,
        "filtered_gene_count": 1,
        "gene_list_file": str(result_dir / "gene_list_post_gep_quantile_range.csv"),
        "filtering_cache_identity": identity_hash(source_identity),
        "post_gep_gene_quantile_filter": {
            "quantile_range": QUANTILES,
            "gene_count_before": len(genes),
            "gene_count_after": 1,
            "gene_count_removed": len(genes) - 1,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generator = SimpleNamespace(
        _cached_refilter_identity_reuse=True,
        _cached_refilter_source_filtering_identity=source_identity,
    )
    config = SimpleNamespace(
        _dataset_definitions={},
        _generated_mixed_outputs={},
    )
    return SimpleNamespace(
        markers=markers,
        genes=genes,
        fractions=fractions,
        generated_file=generated_file,
        fraction_file=fraction_file,
        output_file=output_file,
        summary_path=summary_path,
        filtering_metadata=filtering_metadata,
        source_identity=source_identity,
        accepted_hash=accepted_hash,
        gene_params=gene_params,
        filtering_space=space,
        generator=generator,
        config=config,
    )


@pytest.mark.parametrize(
    "saved_marker_key",
    ["always_keep_core_marker_genes", "always_keep_output_marker_genes"],
)
def test_cached_refilter_ignores_generation_and_output_marker_identity(
    tmp_path, caplog, saved_marker_key,
):
    source = {"generation": {"seed": 3}, saved_marker_key: ["A"]}
    expected = {"generation": {"seed": 4}, "always_keep_output_marker_genes": ["A", "B"]}
    path = tmp_path / "metadata.json"
    write_metadata(path, source, stats={})

    metadata, refilter_compatible = validate_metadata_for_cached_refilter(
        path,
        expected,
        allow_generation_difference=True,
    )
    assert metadata["identity"] == source
    assert refilter_compatible
    assert identity_differs_only_in_cached_refilter_fields(
        source,
        expected,
        allow_generation_difference=True,
    )
    with pytest.raises(ValueError, match=r"generation.seed"):
        validate_metadata_for_cached_refilter(path, expected)
    assert "generation.seed" in caplog.text
    assert not identity_differs_only_in_cached_refilter_fields(
        source,
        {
            "generation": {"seed": 4},
            "always_keep_output_marker_genes": ["A", "B"],
            "reference_hash": "changed",
        },
        allow_generation_difference=True,
    )
    with pytest.raises(ValueError, match="Incompatible filtering metadata"):
        validate_metadata_for_cached_refilter(
            path,
            {
                "generation": {"seed": 4},
                "always_keep_output_marker_genes": ["A"],
                "reference_hash": "changed",
            },
            allow_generation_difference=True,
        )


def test_incompatible_metadata_logs_nested_identity_differences(tmp_path, caplog):
    source = {
        "generation": {"seed": 11, "n_samples": 5},
        "reference_hash": "old-reference",
    }
    expected = {
        "generation": {"seed": 12, "n_samples": 5},
        "reference_hash": "new-reference",
    }
    path = tmp_path / "metadata.json"
    write_metadata(path, source)

    with pytest.raises(ValueError, match=r"reference_hash.*saved='old-reference'"):
        validate_metadata_for_cached_refilter(
            path,
            expected,
            allow_generation_difference=True,
        )

    assert "generation.seed" not in caplog.text
    assert "reference_hash" in caplog.text
    assert "saved='old-reference'" in caplog.text
    assert "current='new-reference'" in caplog.text


def test_legacy_marker_key_does_not_hide_unrelated_identity_differences(tmp_path, caplog):
    source = {
        "always_keep_core_marker_genes": {"requested": ["A"]},
        "reference": {"hash": "old", "always_keep_core_marker_genes": True},
    }
    expected = {
        "always_keep_output_marker_genes": {"requested": ["A", "B"]},
        "reference": {"hash": "new", "always_keep_core_marker_genes": False},
    }
    path = tmp_path / "metadata.json"
    write_metadata(path, source)

    with pytest.raises(ValueError, match="reference.hash"):
        validate_metadata_for_cached_refilter(
            path, expected, allow_generation_difference=True,
        )
    assert "reference.always_keep_core_marker_genes" in caplog.text
    assert "reference.hash" in caplog.text
    assert "Identity differences: always_keep_core_marker_genes" not in caplog.text
    assert "always_keep_output_marker_genes" not in caplog.text


def test_simulator_reuses_cached_refilter_without_rewriting_source_metadata(
    tmp_path, monkeypatch,
):
    inputs = _make_marker_refilter_inputs(tmp_path)
    space = inputs.filtering_space
    result_dir = tmp_path / "fresh_simulation_result"
    space.result_dir = result_dir
    space.gene_list_file = result_dir / "fixed_filtering_gene_list.csv"
    space.model_path = result_dir / "gep_filtering_pca.joblib"
    space.model_metadata_path = space.model_path.with_suffix(".metadata.json")
    space.identity.pop("generation", None)
    source_sct = tmp_path / "sct_reference.h5ad"
    source_sct.write_bytes(b"sct-reference")

    generator = BulkGEPGenerator.__new__(BulkGEPGenerator)
    generator.filtering_space = space
    generator.sct_dataset_file_path = source_sct
    generator.cell_fraction_type2subtype = {"Cell A": ["Cell A"], "Cell B": ["Cell B"]}
    generator.total_rna_coefficient = 1.0
    generator.max_samples_per_cancer_type = None
    generator.parallel_worker_count = 0
    generator.generated_bulk_gep_fp = tmp_path / "not_generated_yet.h5ad"
    generator.generated_bulk_gep_csv_fp = tmp_path / "not_generated_yet.csv"
    generator.generated_cell_fraction_fp = tmp_path / "not_generated_fractions.csv"
    generator.sampled_sc_cell_id_file_path = tmp_path / "not_sampled_yet.csv"
    generator.ref_neighbor_counter_fp = tmp_path / "not_sampled_neighbors.csv"
    generator.serial_sampling_seed_metadata = None
    config = GEPGenerationConfig(
        n_samples=3,
        sampling_method_prop="segment",
        filtering=True,
        reference_file=str(tmp_path / "reference.csv"),
        filtering_space=space,
    )
    generator._reset_gep_filtering_stats(config.filtering, space)
    generator._prepare_filtering_artifacts(config)

    generator.generated_bulk_gep_fp = inputs.generated_file
    generator.generated_cell_fraction_fp = inputs.fraction_file
    metadata_path = result_dir / "filtering_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    current_identity = metadata["identity"]
    source_identity = copy.deepcopy(current_identity)
    source_identity["generation"]["seed"] = 999
    source_identity.pop("always_keep_output_marker_genes")
    source_identity["always_keep_core_marker_genes"] = {
        "requested": list(DEFAULT_CORE_MARKER_GENE_LIST),
        "available": list(DEFAULT_CORE_MARKER_GENE_LIST),
    }
    metadata["identity"] = source_identity
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    original_metadata = metadata_path.read_bytes()
    with pytest.raises(ValueError, match=r"generation.seed"):
        generator._prepare_filtering_artifacts(config)
    config.allow_cached_post_gep_refilter = True
    monkeypatch.setattr(
        generator,
        "_save_filtering_metadata",
        lambda: pytest.fail("cached refilter must preserve source metadata"),
    )

    generator._prepare_filtering_artifacts(config)

    assert generator._cached_refilter_identity_reuse
    assert generator._cached_refilter_source_filtering_identity == source_identity
    assert metadata_path.read_bytes() == original_metadata

    changed_fractions = pd.read_csv(inputs.fraction_file, index_col=0)
    changed_fractions.iloc[0, 0] += 0.01
    changed_fractions.to_csv(inputs.fraction_file, index_label="sample_id")
    with pytest.raises(ValueError, match="cell fractions differ"):
        generator._prepare_filtering_artifacts(config)


def test_cached_refilter_reuses_accepted_h5ad_and_keeps_all_83_markers(
    tmp_path, monkeypatch,
):
    inputs = _make_marker_refilter_inputs(tmp_path)
    accepted_before = inputs.generated_file.read_bytes()
    fractions_before = inputs.fraction_file.read_bytes()
    artifact_path = inputs.output_file.with_suffix(".metadata.json")
    artifact = json.loads(artifact_path.read_text())
    artifact["identity"]["filtering_identity"]["generation"]["seed"] = 98
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    monkeypatch.setattr(
        workflow,
        "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: [PASSING_NON_MARKER],
    )

    result = workflow._run_cached_post_gep_refilter(
        dataset_name=DATASET_NAME,
        generated_file=inputs.generated_file,
        fraction_file=inputs.fraction_file,
        n_samples=3,
        config=inputs.config,
        gene_params=inputs.gene_params,
        filtering_space=inputs.filtering_space,
        bulk_generator=inputs.generator,
    )

    assert result == str(inputs.generated_file)
    assert inputs.generated_file.read_bytes() == accepted_before
    assert inputs.fraction_file.read_bytes() == fractions_before
    filtered = ad.read_h5ad(inputs.output_file)
    assert filtered.var_names.tolist() == inputs.markers + [PASSING_NON_MARKER]
    assert filtered.obs_names.tolist() == inputs.fractions.index.tolist()
    pd.testing.assert_frame_equal(filtered.obs, inputs.fractions)
    linear = np.expm1(np.asarray(filtered.X, dtype=np.float64) * np.log(2.0))
    np.testing.assert_allclose(linear.sum(axis=1), 1_000_000.0, rtol=1e-6)
    assert set(inputs.markers).issubset(filtered.var_names)

    artifact_metadata = json.loads(
        inputs.output_file.with_suffix(".metadata.json").read_text()
    )["identity"]
    assert artifact_metadata["cached_post_gep_refilter"]["source_filtering_identity_hash"] == (
        identity_hash(inputs.source_identity)
    )
    assert artifact_metadata["cached_post_gep_refilter"]["protected_output_marker_genes"] == (
        inputs.markers
    )
    assert artifact_metadata["filtering_identity"]["generation"] == (
        inputs.source_identity["generation"]
    )
    refreshed_summary = json.loads(inputs.summary_path.read_text())
    assert refreshed_summary["filtering_cache_identity"] == identity_hash(
        inputs.source_identity
    )
    assert refreshed_summary["post_gep_marker_refilter"]["source_filtering_identity_hash"] == (
        identity_hash(inputs.source_identity)
    )
    assert json.loads(inputs.filtering_metadata.read_text())["identity"] == (
        inputs.source_identity
    )
    assert not workflow._post_gep_rebuild_marker_path(
        inputs.filtering_space.result_dir
    ).exists()
    assert list(
        (inputs.filtering_space.result_dir / "post_gep_quantile_backups").rglob(
            "gene_list_post_gep_quantile_range.csv"
        )
    )


def test_cached_refilter_rejects_unrelated_previous_artifact_identity(tmp_path):
    inputs = _make_marker_refilter_inputs(tmp_path)
    artifact_path = inputs.output_file.with_suffix(".metadata.json")
    artifact = json.loads(artifact_path.read_text())
    artifact["identity"]["filtering_identity"]["reference_hash"] = "changed"
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="previous post-filter metadata has an incompatible"):
        workflow._run_cached_post_gep_refilter(
            DATASET_NAME,
            inputs.generated_file,
            inputs.fraction_file,
            3,
            inputs.config,
            inputs.gene_params,
            inputs.filtering_space,
            inputs.generator,
        )
    assert not workflow._post_gep_rebuild_marker_path(
        inputs.filtering_space.result_dir
    ).exists()


def test_existing_filtered_h5ad_skips_cached_refilter(tmp_path, monkeypatch):
    inputs = _make_marker_refilter_inputs(tmp_path)
    inputs.output_file.write_bytes(b"leave-existing-output-untouched")
    original = inputs.output_file.read_bytes()
    monkeypatch.setattr(
        workflow,
        "_run_gene_filtering_postprocess",
        lambda **kwargs: pytest.fail("existing filtered H5AD should skip filtering"),
    )

    result = workflow._run_cached_post_gep_refilter(
        DATASET_NAME,
        inputs.generated_file,
        inputs.fraction_file,
        3,
        inputs.config,
        inputs.gene_params,
        inputs.filtering_space,
        inputs.generator,
    )

    assert result == str(inputs.generated_file)
    assert inputs.output_file.read_bytes() == original
    assert DATASET_NAME in inputs.config._generated_mixed_outputs


def test_cached_refilter_can_apply_updated_gene_quantile_range(tmp_path, monkeypatch):
    inputs = _make_marker_refilter_inputs(tmp_path)
    accepted_before = inputs.generated_file.read_bytes()
    changed_range = [0.01, 0.5, 0.99]
    inputs.gene_params.quantile_range = changed_range
    inputs.gene_params.q_col_name = workflow._resolve_quantile_col_names(
        None, changed_range, "gene_filtering_quantile_range"
    )
    monkeypatch.setattr(
        workflow,
        "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: [PASSING_NON_MARKER],
    )

    result = workflow._run_cached_post_gep_refilter(
        DATASET_NAME,
        inputs.generated_file,
        inputs.fraction_file,
        3,
        inputs.config,
        inputs.gene_params,
        inputs.filtering_space,
        inputs.generator,
    )

    assert result == str(inputs.generated_file)
    assert inputs.generated_file.read_bytes() == accepted_before
    assert json.loads(inputs.summary_path.read_text())[
        "post_gep_gene_quantile_filter"
    ]["quantile_range"] == changed_range
    artifact_identity = json.loads(
        inputs.output_file.with_suffix(".metadata.json").read_text()
    )["identity"]
    assert artifact_identity["gene_filtering_quantile_range"] == changed_range


def test_marker_missing_from_fixed_gene_set_fails_closed(tmp_path):
    inputs = _make_marker_refilter_inputs(tmp_path)
    absent = inputs.markers[-1]
    inputs.filtering_space.genes.remove(absent)

    with pytest.raises(ValueError, match=absent):
        workflow._run_cached_post_gep_refilter(
            DATASET_NAME,
            inputs.generated_file,
            inputs.fraction_file,
            3,
            inputs.config,
            inputs.gene_params,
            inputs.filtering_space,
            inputs.generator,
        )
