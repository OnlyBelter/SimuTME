import json
from dataclasses import replace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import simutme.workflow as workflow
import simutme.simulation.filtering as filtering
from simutme.simulation.filtering import FixedGeneFilter, normalize_selected, select_fixed_genes
from simutme.simulation.simulator import BulkGEPGenerator
from simutme.workflow import SimuConfig, ResolvedGEPFilteringParams


def gep_params(**overrides):
    values = dict(
        enabled=True, reference_file="reference.csv", ref_exp_type="TPM",
        filtering_method="mean_gep", filtering_ref_types=None,
        gep_filtering_quantile=(None, 1.0), n_top=20, show_filtering_info=False,
        filtering_by_gene_range=False, min_percentage_within_gene_range=1.0,
        gene_quantile_range=[0.0, 0.5, 1.0], filtering_in_pca_space=True,
        pca_n_components=1, norm_ord=1, high_corr_gene_list_file=None,
        high_corr_gene_list=None,
    )
    values.update(overrides)
    return ResolvedGEPFilteringParams(**values)


def make_space(tmp_path, cancer_types=None, **overrides):
    reference = pd.DataFrame(
        {"b": [8.0, 6.0, 4.0], "a": [2.0, 4.0, 6.0], "unused": [100.0] * 3},
        index=["r1", "r2", "r3"],
    )
    if cancer_types is None and overrides.get("n_subgroup") is not None:
        cancer_types = ["A"] * len(reference)
    return FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(**overrides), tmp_path / "target", 3, 3,
        reference_cancer_types=(
            None if cancer_types is None
            else pd.Series(cancer_types, index=reference.index)
        ),
    )


def test_reduced_n_subgroup_samples_per_batch_and_discards_pca(tmp_path, caplog):
    caplog.set_level("INFO")
    space = make_space(
        tmp_path,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        gep_filtering_quantile=(0.0, 1.0),
        n_subgroup=2,
    )

    first = space._sample_subgroup_indices(seed=42)
    assert len(first) == len(set(first.tolist())) == 2
    np.testing.assert_array_equal(first, space._sample_subgroup_indices(seed=42))
    draws = {
        tuple(space._sample_subgroup_indices(seed=seed).tolist())
        for seed in range(10)
    }
    assert len(draws) > 1

    candidates = space.reference_linear.iloc[first].copy()
    accepted = space.filter(candidates, batch_id=3, subgroup_seed=42)
    assert len(accepted) == len(candidates)
    assert space.last_batch_pca_n_components == 1
    assert space.last_batch_cancer_type == "A"
    assert space.last_batch_reference_sample_count == 2
    assert "cancer type A, 2/3 reference samples" in caplog.text
    assert space.pca is None
    assert space.reference_coordinates is None
    assert space.reference_distances is None
    assert not space.model_path.exists()

    second_indices = space._sample_subgroup_indices(seed=43)
    second_candidates = space.reference_linear.iloc[second_indices].copy()
    assert len(space.filter(
        second_candidates, batch_id=4, subgroup_seed=43,
    )) == len(second_candidates)
    assert space.last_batch_id == 4
    assert space.last_batch_pca_n_components == 1
    assert space.pca is None


def test_n_subgroup_is_a_per_type_cap_and_must_fit_each_pca(tmp_path):
    full_reference = make_space(
        tmp_path / "larger-than-reference",
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=4,
    )
    assert full_reference.uses_subgroup_reference is False
    np.testing.assert_array_equal(
        np.sort(full_reference._sample_subgroup_indices(seed=42)), [0, 1, 2],
    )

    with pytest.raises(ValueError, match="too few for the configured"):
        make_space(
            tmp_path / "too-small",
            filtering_method="median_gep",
            filtering_in_pca_space=True,
            pca_n_components=1,
            n_subgroup=1,
        )


def test_subgroup_selects_one_cancer_type_then_samples_without_replacement(tmp_path):
    reference = pd.DataFrame(
        {"a": [1, 2, 3, 4, 5, 6], "b": [6, 5, 4, 3, 2, 1]},
        index=["a1", "a2", "a3", "b1", "b2", "b3"],
        dtype=float,
    )
    cancer_types = pd.Series(
        ["A", "A", "A", "B", "B", "B"], index=reference.index,
    )
    space = FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(
            filtering_method="median_gep",
            filtering_in_pca_space=True,
            pca_n_components=1,
            n_subgroup=2,
        ),
        tmp_path / "target", 2, 2, reference_cancer_types=cancer_types,
    )

    indices = space._sample_subgroup_indices(seed=17)
    assert len(indices) == len(set(indices.tolist())) == 2
    assert cancer_types.iloc[indices].nunique() == 1
    assert np.array_equal(indices, space._sample_subgroup_indices(seed=17))

    rng = np.random.default_rng(17)
    expected_type = rng.choice(["A", "B"])
    expected_group = np.flatnonzero(cancer_types.to_numpy() == expected_type)
    expected_indices = rng.choice(expected_group, size=2, replace=False)
    assert space.last_sampled_cancer_type == expected_type
    np.testing.assert_array_equal(indices, expected_indices)

    changed_types = cancer_types.copy()
    changed_types.iloc[0], changed_types.iloc[3] = "B", "A"
    changed_space = FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(
            filtering_method="median_gep",
            filtering_in_pca_space=True,
            pca_n_components=1,
            n_subgroup=2,
        ),
        tmp_path / "changed", 2, 2, reference_cancer_types=changed_types,
    )
    assert (
        changed_space.identity["reference_cancer_type_hash"]
        != space.identity["reference_cancer_type_hash"]
    )
    assert space.identity["cancer_type_kept_counts"] == "accepted-candidates-v2"


@pytest.mark.parametrize("n_subgroup", [4, 7])
def test_subgroup_larger_than_selected_type_uses_all_its_samples(
    tmp_path, n_subgroup,
):
    reference = pd.DataFrame(
        {"a": [1, 2, 3, 4, 5, 6], "b": [6, 5, 4, 3, 2, 1]},
        index=["a1", "a2", "a3", "b1", "b2", "b3"],
        dtype=float,
    )
    cancer_types = pd.Series(
        ["A", "A", "A", "B", "B", "B"], index=reference.index,
    )
    space = FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(
            filtering_method="median_gep",
            filtering_in_pca_space=True,
            pca_n_components=1,
            n_subgroup=n_subgroup,
        ),
        tmp_path / "target", 2, 2, reference_cancer_types=cancer_types,
    )

    assert space.uses_subgroup_reference is True
    indices = space._sample_subgroup_indices(seed=17)
    assert len(indices) == 3
    assert cancer_types.iloc[indices].nunique() == 1
    assert set(indices) == set(
        np.flatnonzero(cancer_types.to_numpy() == space.last_sampled_cancer_type)
    )


def test_subgroup_type_is_assigned_before_gene_range_rejection(tmp_path):
    space = make_space(
        tmp_path,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=2,
        filtering_by_gene_range=True,
        min_percentage_within_gene_range=1.0,
    )

    rejected = space.filter(
        pd.DataFrame({"a": [100.0], "b": [0.0]}, index=["rejected"]),
        batch_id=5,
        subgroup_seed=42,
    )

    assert rejected.empty
    assert space.last_batch_cancer_type == "A"
    assert space.pca is None


def test_too_small_cancer_type_fails_pca_validation(tmp_path):
    reference = pd.DataFrame(
        {"a": [1, 2, 3], "b": [3, 2, 1]},
        index=["a1", "a2", "b1"],
        dtype=float,
    )
    with pytest.raises(ValueError, match='Cancer type "B".*too few'):
        FixedGeneFilter(
            ["a", "b"], reference, tmp_path / "reference.csv", None,
            gep_params(
                filtering_method="median_gep",
                filtering_in_pca_space=True,
                pca_n_components=1,
                n_subgroup=2,
            ),
            tmp_path / "target", 2, 2,
            reference_cancer_types=pd.Series(
                ["A", "A", "B"], index=reference.index,
            ),
        )


def test_full_reference_n_subgroup_reuses_cached_pca(tmp_path):
    space = make_space(
        tmp_path,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=3,
    )

    assert space.uses_subgroup_reference is False
    first_distances = space.prepare_distance_reference()
    first_pca = space.pca
    second_distances = space.prepare_distance_reference()
    assert space.pca is first_pca
    np.testing.assert_array_equal(first_distances, second_distances)
    assert space.model_path.exists()


def test_subgroup_does_not_change_full_reference_gene_range_bounds(tmp_path):
    space = make_space(
        tmp_path,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=2,
        filtering_by_gene_range=True,
        gene_quantile_range=[0.0, 0.5, 1.0],
    )

    expected = space.reference_log.quantile([0.0, 1.0])
    pd.testing.assert_frame_equal(space.prepare_range_reference(), expected)


def test_reduced_subgroup_skips_pooled_distance_plot(tmp_path, caplog):
    caplog.set_level("INFO")
    space = make_space(
        tmp_path,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=2,
    )

    assert workflow._save_gep_distance_distribution(
        tmp_path / "not-read.h5ad", space,
    ) == {}
    assert "batch-specific PCA spaces" in caplog.text


def test_selection_uses_only_target_types_and_deterministic_ties():
    correlations = pd.DataFrame(
        {"CT1": [0.8, 0.8, np.nan, 0.1], "CT2": [0.0, 0.0, np.inf, 0.7],
         "not_output": [0.1, 0.1, 0.99, 0.1]}, index=["b", "a", "c", "d"],
    )
    original = correlations.copy(deep=True)
    genes, shared = select_fixed_genes(
        ["d", "c", "b", "a"], ["a", "b", "c", "d"], ["CT1", "CT2"],
        correlations=correlations, n_gene_max=1,
    )
    assert genes == ["a", "d"] and shared == 4
    other, _ = select_fixed_genes(
        ["a", "b", "c", "d"], ["d", "c", "b", "a"], ["CT1", "CT2"],
        correlations=correlations.iloc[::-1], n_gene_max=1, corr_threshold=0.75,
    )
    assert other == ["a"]
    pd.testing.assert_frame_equal(correlations, original)
    with pytest.raises(ValueError, match="missing target cell types"):
        select_fixed_genes(["a"], ["a"], ["missing"], correlations=correlations)


def test_supplied_list_precedence_and_shared_universe():
    genes, shared = select_fixed_genes(
        ["a", "b", "c"], ["b", "a", "d"], ["missing"],
        supplied_genes=["c", "b", "a"], correlations=pd.DataFrame(),
        corr_threshold=100, n_gene_max=0,
    )
    assert genes == ["a", "b"] and shared == 2
    assert select_fixed_genes(["b", "a", "c"], ["a", "b"], ["CT1"])[0] == genes


def test_output_only_marker_genes_do_not_change_gep_acceptance(tmp_path):
    reference = pd.DataFrame(
        {"a": [1.0, 1.0, 1.0], "marker": [1.0, 2.0, 3.0]},
        index=["r1", "r2", "r3"],
    )
    filtering_params = gep_params(
        filtering_method="mean_gep",
        filtering_in_pca_space=False,
        norm_ord=2,
        gep_filtering_quantile=(None, 0.5),
    )
    original_space = FixedGeneFilter(
        ["a"],
        reference,
        tmp_path / "reference.csv",
        None,
        filtering_params,
        tmp_path / "original",
        2,
        1,
    )
    marker_space = FixedGeneFilter(
        ["a", "marker"],
        reference,
        tmp_path / "reference.csv",
        None,
        gep_params(
            filtering_method="mean_gep",
            filtering_in_pca_space=False,
            norm_ord=2,
            gep_filtering_quantile=(None, 0.5),
        ),
        tmp_path / "with-marker",
        2,
        1,
        filtering_genes=["a"],
    )
    simulated = pd.DataFrame(
        {"a": [1.0, 1.0, 1.0], "marker": [1.0, 20.0, 1000.0]},
        index=["s1", "s2", "s3"],
    )

    original_output = original_space.filter(simulated)
    marker_output = marker_space.filter(simulated)

    all_genes_space = FixedGeneFilter(
        ["a", "marker"],
        reference,
        tmp_path / "reference.csv",
        None,
        gep_params(
            filtering_method="mean_gep",
            filtering_in_pca_space=False,
            norm_ord=2,
            gep_filtering_quantile=(None, 0.5),
        ),
        tmp_path / "all-genes",
        2,
        2,
    )
    all_genes_output = all_genes_space.filter(simulated)

    assert marker_output.index.tolist() == original_output.index.tolist()
    assert marker_space.filtering_genes == ["a"]
    assert marker_output.columns.tolist() == ["a", "marker"]
    np.testing.assert_allclose(marker_output.sum(axis=1), 1_000_000.0)
    assert all_genes_output.index.tolist() != original_output.index.tolist()


def test_normalization_aligns_orders_and_sums_to_one_million():
    expression = pd.DataFrame({"b": [30.0, 20.0], "a": [10.0, 20.0], "c": [999.0, 999.0]})
    result = normalize_selected(expression, ["a", "b"])
    np.testing.assert_allclose(result.sum(axis=1), 1e6)
    pd.testing.assert_frame_equal(
        result, normalize_selected(expression.loc[:, ["c", "a", "b"]], ["a", "b"])
    )
    np.testing.assert_allclose(result.iloc[0], [250000.0, 750000.0])


@pytest.mark.parametrize("expression,genes,message", [
    (pd.DataFrame([[1, 2]], columns=["a", "a"]), ["a"], "duplicate"),
    (pd.DataFrame({"a": [1]}), [], "empty"),
    (pd.DataFrame({"a": [1]}), ["a", "a"], "duplicate"),
    (pd.DataFrame({"a": [1]}), ["b"], "missing selected"),
    (pd.DataFrame({"a": [-1]}), ["a"], "negative"),
    (pd.DataFrame({"a": [np.inf]}), ["a"], "non-finite"),
    (pd.DataFrame({"a": [0], "b": [1]}), ["a"], "row sums"),
])
def test_invalid_normalization_fails_fast(expression, genes, message):
    with pytest.raises(ValueError, match=message):
        normalize_selected(expression, genes)


def test_fresh_and_cached_pca_use_same_reference_log_inputs(tmp_path, monkeypatch):
    fit_inputs, transforms = [], []
    original_fit = filtering.PCA.fit
    original_transform = filtering.safe_pca_transform

    def capture_fit(model, data, *args, **kwargs):
        fit_inputs.append(np.asarray(data).copy())
        return original_fit(model, data, *args, **kwargs)

    def capture_transform(model, data, label):
        transforms.append((label, np.asarray(data).copy()))
        return original_transform(model, data, label=label)

    monkeypatch.setattr(filtering.PCA, "fit", capture_fit)
    monkeypatch.setattr(filtering, "safe_pca_transform", capture_transform)
    space = make_space(tmp_path)
    simulated = pd.DataFrame({"unused": [999], "b": [6], "a": [4]}, index=["s1"])
    first = space.filter(simulated)
    cached = make_space(tmp_path)
    second = cached.filter(simulated.loc[:, ["a", "unused", "b"]])
    assert len(fit_inputs) == 1
    np.testing.assert_allclose(fit_inputs[0], space.reference_log)
    assert [label for label, _ in transforms] == [
        "Reference log2(TPM + 1)", "Simulated log2(TPM + 1)",
        "Reference log2(TPM + 1)", "Simulated log2(TPM + 1)",
    ]
    np.testing.assert_allclose(transforms[1][1], np.log2(normalize_selected(simulated, space.genes) + 1))
    np.testing.assert_allclose(transforms[0][1], transforms[2][1])
    pd.testing.assert_frame_equal(first, second)
    assert cached.pca.n_components_ == 1
    assert cached.pca.filtering_genes_ == space.genes


def test_range_denominator_and_survivor_order(tmp_path):
    space = make_space(tmp_path, filtering_by_gene_range=True)
    simulated = pd.DataFrame(
        {"a": [4, 10, 5], "b": [6, 0, 5], "unused": [1000] * 3},
        index=["s3", "s1", "s2"],
    )
    result = space.filter(simulated)
    assert result.index.tolist() == ["s3", "s2"]
    pd.testing.assert_frame_equal(result, normalize_selected(simulated, space.genes).loc[["s3", "s2"]])
    assert space.range_input == 3 and space.range_kept == 2


def test_gene_range_uses_normalized_log_space_when_decisions_differ(tmp_path):
    reference = pd.DataFrame(
        {"a": [1.0, 1000.0, 1e6], "b": [999999.0, 999000.0, 0.0]},
        index=["r1", "r2", "r3"],
    )
    space = FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(
            filtering_method="mgep",
            filtering_in_pca_space=False,
            filtering_by_gene_range=True,
            min_percentage_within_gene_range=0.5,
            gene_quantile_range=[0.25, 0.5, 0.75],
        ),
        tmp_path / "target", 2, 2,
    )
    simulated = pd.DataFrame({"a": [100.0], "b": [999900.0]}, index=["candidate"])
    normalized = normalize_selected(simulated, space.genes)
    expected_bounds = np.log2(space.reference_linear + 1).quantile([0.25, 0.75])
    pd.testing.assert_frame_equal(space.prepare_range_reference(), expected_bounds)

    linear_bounds = space.reference_linear.quantile([0.25, 0.75])
    linear_in_range = (
        normalized.ge(linear_bounds.iloc[0], axis=1)
        & normalized.le(linear_bounds.iloc[1], axis=1)
    ).mean(axis=1)
    assert linear_in_range.loc["candidate"] == 0

    result = space.filter(simulated)
    assert result.index.tolist() == ["candidate"]


def test_gene_range_bounds_are_inclusive_in_log_space(tmp_path):
    reference = pd.DataFrame(
        {"a": [1.0, 5.0, 9.0], "b": [9.0, 5.0, 1.0]},
        index=["r1", "r2", "r3"],
    )
    space = FixedGeneFilter(
        ["a", "b"], reference, tmp_path / "reference.csv", None,
        gep_params(
            filtering_method="mgep",
            filtering_in_pca_space=False,
            filtering_by_gene_range=True,
            min_percentage_within_gene_range=1.0,
            gene_quantile_range=[0.0, 0.5, 1.0],
        ),
        tmp_path / "target", 2, 2,
    )

    result = space.filter(reference.loc[["r1", "r3"]])
    assert result.index.tolist() == ["r1", "r3"]


def test_range_space_identity_marker_is_enabled_only_when_needed(tmp_path):
    disabled = make_space(tmp_path, filtering_by_gene_range=False)
    enabled = make_space(tmp_path, filtering_by_gene_range=True)

    assert "range_space" not in disabled.identity
    assert enabled.identity["range_space"] == "normalized-log2-tpm-plus-1-v1"


def test_empty_and_range_rejected_batches_skip_pca(tmp_path):
    space = make_space(tmp_path, filtering_by_gene_range=True)
    assert space.filter(pd.DataFrame(columns=["a", "b", "unused"], dtype=float)).empty
    assert space.filter(pd.DataFrame({"a": [10], "b": [0], "unused": [1000]})).empty
    assert not space.model_path.exists()


def test_disabled_gep_normalizes_without_rejection(tmp_path):
    space = make_space(tmp_path, enabled=False, filtering_by_gene_range=True)
    simulated = pd.DataFrame({"a": [10, 0], "b": [0, 10]}, index=["s1", "s2"])
    result = space.filter(simulated)
    assert result.index.tolist() == simulated.index.tolist()
    np.testing.assert_allclose(result.sum(axis=1), 1e6)
    assert not space.model_path.exists()


def test_model_cache_rejects_changed_genes_reference_and_target(tmp_path):
    space = make_space(tmp_path)
    space.filter(pd.DataFrame({"a": [4], "b": [6]}))
    for changed in [
        make_space(tmp_path, pca_n_components=0.9),
        FixedGeneFilter(["b", "a"], space.reference_linear, tmp_path / "reference.csv",
                        None, gep_params(), space.result_dir, 3, 3),
        FixedGeneFilter(["a", "b"], space.reference_linear * pd.Series([2, 1], index=["a", "b"]),
                        tmp_path / "reference.csv", None, gep_params(), space.result_dir, 3, 3),
    ]:
        with pytest.raises(ValueError, match="new dataset name/output location"):
            changed.validate_model()
    space.model_metadata_path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        make_space(tmp_path).validate_model()


@pytest.fixture
def workflow_case(tmp_path, monkeypatch):
    sct = tmp_path / "sct.h5ad"
    ad.AnnData(
        X=np.log2(np.array([[2.0, 8.0, 100], [6.0, 4.0, 100]]) + 1),
        obs=pd.DataFrame({"cell_type": ["CT1", "CT2"]}, index=["c1", "c2"]),
        var=pd.DataFrame(index=["a", "b", "unused"]),
    ).write_h5ad(sct)
    reference = tmp_path / "reference.csv"
    pd.DataFrame({"a": [2, 4, 6], "b": [8, 6, 4], "unused": [100] * 3},
                 index=["r1", "r2", "r3"]).to_csv(reference)
    correlations = tmp_path / "source_correlations.csv"
    pd.DataFrame({"CT1": [0.8, 0.1, 0.1], "CT2": [0.1, 0.8, 0.1],
                  "not_output": [0.1, 0.1, 0.99]}, index=["a", "b", "unused"]).to_csv(correlations)
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame({"cancer_type": ["A", "A", "B"]}, index=["r1", "r2", "r3"]).to_csv(mapping)
    config = SimuConfig(
        simu_bulk_dir=tmp_path / "outputs", tcga2cancer_type_file_path=mapping,
        tcga_merged_tpm_file_path=reference, high_corr_gene_file_path=None,
        merged_sc_dataset_file_path=tmp_path / "unused.h5ad",
        sc_dataset_ids=[], cell_type2subtypes={"CT1": ["CT1"], "CT2": ["CT2"]},
        total_rna_coefficient={"CT1": 1, "CT2": 1}, n_base=1,
        output_types=["CT1", "CT2"], gep_filtering_quantile=(None, 1.0),
        plot_pca_for_comparison=False, gep_pca_n_components=1,
    )
    config._dataset_order = ["source", "target"]
    config._dataset_definitions = {
        "source": {"dataset_type": "Mixed", "sampling_method_prop": "segment",
                   "gep_filtering": False, "gene_filtering": False},
        "target": {"dataset_type": "Mixed"},
    }
    config._generated_mixed_outputs["source"] = {
        "full_gene_corr_with_cell_fraction_file": correlations,
    }
    params = dict(
        dataset_type="Mixed", sampling_method_prop="segment", n_samples=3,
        sct_reference={"source_type": "path", "file_path": str(sct)},
        gene_filtering=True, gep_filtering=False,
        gene_filtering_correlation_reference_dataset="source",
    )
    monkeypatch.setattr(workflow, "_save_cancer_cell_fraction_distribution", lambda **kwargs: None)
    monkeypatch.setattr(BulkGEPGenerator, "_load_sc_data_for_generation",
                        lambda self, method: (pd.DataFrame(), ["a", "b", "unused"], "SCT"))
    monkeypatch.setattr(BulkGEPGenerator, "_sc_sampling",
                        lambda self, cell_frac, **kwargs: pd.DataFrame(
                            {"selected_cell_id": ["c1"] * len(cell_frac)}, index=cell_frac.index))
    generated_batches = []

    def generate_batch(self, cell_frac, **kwargs):
        assert self.filtering_space.gene_list_file.exists()
        generated_batches.append(True)
        return pd.DataFrame({"unused": [100] * len(cell_frac), "b": [6] * len(cell_frac),
                             "a": [4] * len(cell_frac)}, index=cell_frac.index)

    monkeypatch.setattr(BulkGEPGenerator, "_map_cell_id2exp", generate_batch)
    monkeypatch.setattr(workflow, "get_gene_list_for_filtering",
                        lambda *args, **kwargs: pytest.fail("Post-generation gene selection ran"))
    return config, params, correlations, generated_batches


def read_summary(output):
    return json.loads((workflow._resolve_mixed_dataset_result_dir(output, "target")
                       / "mixed_dataset_summary.json").read_text())


def test_workflow_selection_export_and_cache_reuse(workflow_case):
    config, params, source_file, batches = workflow_case
    source_before = source_file.read_bytes()
    output = workflow.run_bulk_simulation("target", params, config)
    accepted = ad.read_h5ad(output)
    assert accepted.var_names.tolist() == ["a", "b"]
    np.testing.assert_allclose(accepted.X, np.tile(np.log2([400001, 600001]), (3, 1)), rtol=1e-7)
    assert len(batches) == 1 and source_file.read_bytes() == source_before
    summary = read_summary(output)
    assert summary["generated_n_genes"] == summary["exported_n_genes"] == 2
    assert summary["pre_selection_n_genes"] == 3 and summary["removed_n_genes"] == 1
    assert summary["full_gene_corr_with_cell_fraction_file"] == str(source_file)
    fractions = pd.read_csv(summary["generated_cell_fraction_file"], index_col=0)
    assert fractions.index.tolist() == accepted.obs_names.tolist()
    assert ad.read_h5ad(summary["filtered_bulk_gep_file"]).var_names.tolist() == ["a", "b"]
    assert workflow.run_bulk_simulation("target", params, config) == output
    assert len(batches) == 1


def test_filtered_segment_prior_is_saved_in_cache_identity(workflow_case):
    config, params, _, _ = workflow_case
    params.update(
        gep_filtering=True,
        gep_filtering_method="mgep",
        filtering_in_pca_space=False,
        cell_prop_prior={"CT1": [0.1, 0.9]},
        enlarge_cell_prop_prior=0.05,
    )

    output = workflow.run_bulk_simulation("target", params, config)
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    metadata = json.loads((result_dir / "filtering_metadata.json").read_text())
    generation = metadata["identity"]["generation"]
    assert generation["cell_prop_prior"]["CT1"] == pytest.approx([0.05, 0.95])
    assert generation["pred_cell_prop_file_path"] is None
    assert generation["segment_fraction_cap_metadata"] is None
    assert workflow.run_bulk_simulation("target", params, config) == output

    params["enlarge_cell_prop_prior"] = 0.1
    with pytest.raises(ValueError, match="new dataset name/output location"):
        workflow.run_bulk_simulation("target", params, config)


@pytest.mark.parametrize("change", ["gene_list", "range", "distance", "missing_metadata"])
@pytest.mark.parametrize("resume", [False, True])
def test_workflow_rejects_incompatible_outputs(workflow_case, change, resume):
    config, params, source_file, _ = workflow_case
    output = workflow.run_bulk_simulation("target", params, config)
    artifact = Path(output).with_suffix(".staging.h5") if resume else Path(output)
    before = artifact.read_bytes()
    if resume:
        Path(output).unlink()
    if change == "gene_list":
        correlations = pd.read_csv(source_file, index_col=0)
        correlations.loc["b", "CT2"] = 0.1
        correlations.to_csv(source_file)
    elif change == "range":
        params["gep_min_percentage_within_gene_range"] = 0.5
    elif change == "distance":
        params["gep_norm_ord"] = 2
    else:
        (workflow._resolve_mixed_dataset_result_dir(output, "target") / "filtering_metadata.json").unlink()
    with pytest.raises(ValueError, match="new dataset name/output location"):
        workflow.run_bulk_simulation("target", params, config)
    assert artifact.read_bytes() == before


def test_legacy_modes_and_missing_sources_rejected(workflow_case):
    config, params, _, _ = workflow_case
    resolved = workflow._resolve_gene_filtering_params(
        "target",
        {
            **params,
            "gene_filtering_type": "high_corr_gene_and_quantile_range",
            "gene_filtering_quantile_range": [0.05, 0.5, 0.95],
        },
        config,
    )
    assert resolved.enabled
    assert resolved.filtering_type == "high_corr_gene_and_quantile_range"
    assert resolved.quantile_range == [0.05, 0.5, 0.95]

    with pytest.raises(ValueError, match="Migrate"):
        workflow._resolve_gene_filtering_params(
            "target", {**params, "gene_filtering_type": "quantile_range"}, config
        )
    with pytest.raises(ValueError, match="requires"):
        workflow._resolve_gene_filtering_params("target", {"gene_filtering": True}, config)
    with pytest.raises(ValueError, match="requires"):
        workflow._resolve_gene_filtering_params(
            "target",
            {
                **params,
                "gene_filtering_type": "high_corr_gene_and_quantile_range",
                "gene_filtering_save_filtered_h5ad": False,
            },
            config,
        )


def test_reference_subset_and_empty_subset(workflow_case):
    config, params, _, _ = workflow_case
    gep = workflow._resolve_gep_filtering_params(
        "target", {**params, "gep_filtering": True, "filtering_ref_types": ["A"]}, config
    )
    gene = workflow._resolve_gene_filtering_params("target", params, config)
    args = ("target", params["sct_reference"]["file_path"], config.output_types)
    space = workflow._prepare_fixed_gene_filter(*args, gep, gene, config, config.simu_bulk_dir / "target")
    assert space.reference_log.index.tolist() == ["r1", "r2"]
    assert len(space.prepare_distance_reference()) == 2

    subgroup_gep = replace(
        gep,
        enabled=True,
        filtering_method="median_gep",
        filtering_in_pca_space=True,
        pca_n_components=1,
        n_subgroup=2,
    )
    subgroup_space = workflow._prepare_fixed_gene_filter(
        *args, subgroup_gep, gene, config, config.simu_bulk_dir / "target-subgroup",
    )
    assert list(subgroup_space.reference_cancer_type_groups) == ["A"]
    np.testing.assert_array_equal(
        subgroup_space.reference_cancer_type_groups["A"], [0, 1],
    )
    assert subgroup_space.identity["reference_cancer_type_count"] == 1

    with pytest.raises(ValueError, match="No reference samples"):
        workflow._prepare_fixed_gene_filter(
            *args, replace(gep, filtering_ref_types=["missing"]), gene, config,
            config.simu_bulk_dir / "target",
        )


def test_workflow_pca_summary_and_cached_totals(workflow_case):
    config, params, _, batches = workflow_case
    params.update(
        gep_filtering=True,
        n_subgroup=2,
        filtering_ref_types=["A"],
    )
    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)
    assert summary["gep_pca_n_components"] == summary["gep_filtering_n_pcs"] == 1
    assert summary["gep_filtering_input_n_samples"] == 90
    assert summary["gep_filtering_input_n_samples_by_cancer_type"] == {"A": 90}
    assert summary["gep_filtering_kept_n_samples_by_cancer_type"] == {"A": 90}
    assert summary["gep_filtering_acceptance_rate_by_cancer_type"] == {"A": 1.0}
    assert ad.read_h5ad(output).n_obs == 3
    png = Path(summary["gep_filtering_distance_plot_png"])
    svg = Path(summary["gep_filtering_distance_plot_svg"])
    assert png.exists() and svg.exists()
    png.unlink()
    workflow.run_bulk_simulation("target", params, config)
    assert png.exists()
    assert read_summary(output)["gep_filtering_input_n_samples"] == 90
    assert ad.read_h5ad(output).n_obs == 3
    assert len(batches) == 1


def test_gene_filtering_disabled_uses_common_universe(workflow_case):
    config, params, _, _ = workflow_case
    params.update(gene_filtering=False, gep_filtering=True)
    output = workflow.run_bulk_simulation("target", params, config)
    assert ad.read_h5ad(output).var_names.tolist() == ["a", "b", "unused"]
    assert read_summary(output)["removed_n_genes"] == 0


def test_intermediate_metadata_and_mismatched_rows_fail_without_deletion(workflow_case):
    config, params, _, _ = workflow_case
    output = workflow.run_bulk_simulation("target", params, config)
    Path(output).unlink()
    summary = read_summary(output)
    fractions_file = Path(summary["generated_cell_fraction_file"])
    fractions = pd.read_csv(fractions_file, index_col=0).iloc[:1]
    fractions.to_csv(fractions_file)
    before = fractions_file.read_bytes()
    with pytest.raises(ValueError, match="not deleted"):
        workflow.run_bulk_simulation("target", params, config)
    assert fractions_file.read_bytes() == before


def test_diagnostic_pca_is_separate_and_uses_fixed_log_space(workflow_case, monkeypatch):
    config, params, _, _ = workflow_case
    params.update(gep_filtering=True, plot_pca_for_comparison=True)
    captured = []
    original = workflow.do_pca_analysis

    def capture(exp_df, **kwargs):
        captured.append(exp_df.copy())
        return original(exp_df=exp_df, **kwargs)

    monkeypatch.setattr(workflow, "do_pca_analysis", capture)
    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)
    assert len(captured) == 1
    assert captured[0].columns.tolist() == ["a", "b"]
    np.testing.assert_allclose(captured[0].iloc[-3:], np.log2(
        np.array([[200000, 800000], [400000, 600000], [600000, 400000]]) + 1))
    assert summary["pca_model_file"] != summary["gep_filtering_pca_model_file"]
    assert Path(summary["pca_plot_file"]).exists()
    workflow.run_bulk_simulation("target", params, config)
    assert len(captured) == 1


def test_compatible_intermediate_resume_keeps_normalization_and_stats(workflow_case):
    config, params, _, batches = workflow_case
    params["gep_filtering"] = True
    output = workflow.run_bulk_simulation("target", params, config)
    original = ad.read_h5ad(output)
    Path(output).unlink()
    assert workflow.run_bulk_simulation("target", params, config) == output
    restored = ad.read_h5ad(output)
    np.testing.assert_allclose(restored.X, original.X)
    assert restored.obs_names.tolist() == original.obs_names.tolist()
    assert len(batches) == 1
    assert read_summary(output)["gep_filtering_input_n_samples"] == 90
    assert restored.n_obs == 3


def test_supplied_list_skips_source_and_legacy_range_selection(workflow_case):
    config, params, source_file, _ = workflow_case
    supplied = source_file.with_name("supplied_genes.csv")
    pd.DataFrame({"gene_name": ["b", "a", "not_shared"]}).to_csv(supplied, index=False)
    params.update(
        gene_filtering_high_corr_gene_file=str(supplied),
        gene_filtering_correlation_reference_dataset="does_not_exist",
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_corr_threshold=100,
        gene_filtering_n_gene_max=0,
    )
    config._generated_mixed_outputs.clear()
    output = workflow.run_bulk_simulation("target", params, config)
    assert ad.read_h5ad(output).var_names.tolist() == ["a", "b"]
    assert read_summary(output)["full_gene_corr_with_cell_fraction_file"] is None


def test_missing_source_matrix_fails_before_first_batch(workflow_case):
    config, params, source_file, batches = workflow_case
    source_file.unlink()
    with pytest.raises(ValueError, match="calculate_gene_cell_prop_correlation"):
        workflow.run_bulk_simulation("target", params, config)
    assert batches == []


def test_mgep_filters_linear_tpm_by_reference_l1_quantile(tmp_path, monkeypatch):
    space = make_space(
        tmp_path,
        filtering_method="mgep",
        filtering_in_pca_space=False,
        gep_filtering_quantile=(0.0, 0.5),
    )
    reference = space.reference_linear.to_numpy()
    expected_center = np.median(reference, axis=0)
    expected_reference_distances = np.linalg.norm(
        reference - expected_center, ord=1, axis=1
    )
    expected_cutoff = np.quantile(expected_reference_distances, 0.5)
    captured_norm_inputs = []
    original_norm = np.linalg.norm

    def capture_norm(values, ord=None, axis=None):
        captured_norm_inputs.append((np.asarray(values).copy(), ord))
        return original_norm(values, ord=ord, axis=axis)

    monkeypatch.setattr(filtering.np.linalg, "norm", capture_norm)
    simulated = pd.DataFrame(
        {"a": [2.0, 6.0, 1.0, 9.0], "b": [8.0, 4.0, 9.0, 1.0]},
        index=["boundary_low", "boundary_high", "outside_low", "outside_high"],
    )

    result = space.filter(simulated)

    assert result.index.tolist() == ["boundary_low", "boundary_high"]
    np.testing.assert_allclose(space.mgep_center, expected_center)
    assert space.mgep_cutoff == expected_cutoff
    assert [ord_value for _, ord_value in captured_norm_inputs] == [1]
    np.testing.assert_allclose(
        captured_norm_inputs[0][0],
        normalize_selected(simulated, space.genes).to_numpy() - expected_center,
    )
    assert space.stats()["mgep_distance_input_n_samples"] == 4
    assert space.stats()["mgep_distance_kept_n_samples"] == 2
    assert not space.model_path.exists()


def test_mgep_requires_pca_space_filtering_to_be_disabled(tmp_path):
    with pytest.raises(ValueError, match='mgep.*filtering_in_pca_space: false'):
        make_space(tmp_path, filtering_method="mgep")


def test_mgep_uses_inclusive_lower_and_upper_distance_cutoffs(tmp_path):
    space = make_space(
        tmp_path, filtering_method="mgep", filtering_in_pca_space=False,
        gep_filtering_quantile=(0.25, 0.75),
    )
    simulated = pd.DataFrame(
        {"a": [4.0, 5.0, 6.0, 7.0], "b": [6.0, 5.0, 4.0, 3.0]},
        index=["below", "lower", "upper", "above"],
    )

    assert space.filter(simulated).index.tolist() == ["lower", "upper"]
    assert space.mgep_lower_cutoff == pytest.approx(200000)
    assert space.mgep_cutoff == pytest.approx(400000)
    assert space.stats()["mgep_distance_kept_n_samples"] == 2


@pytest.mark.parametrize("lower", [None, 0.0])
def test_mgep_zero_or_null_lower_quantile_keeps_center(tmp_path, lower):
    space = make_space(
        tmp_path, filtering_method="mgep", filtering_in_pca_space=False,
        gep_filtering_quantile=(lower, 0.5),
    )
    simulated = pd.DataFrame({"a": [4.0, 7.0], "b": [6.0, 3.0]},
                             index=["center", "outside"])
    assert space.filter(simulated).index.tolist() == ["center"]
    assert space.mgep_lower_cutoff is None


@pytest.mark.parametrize("quantiles", [
    (-0.1, 0.95), (0.96, 0.95), (0.1, 1.1), (0.1, None),
    (np.nan, 0.95), (0.1, np.nan), (np.inf, 1.0), (0.1, np.inf),
])
def test_mgep_rejects_invalid_distance_quantiles(tmp_path, quantiles):
    with pytest.raises(ValueError, match="gep_filtering_quantile must satisfy"):
        make_space(
            tmp_path,
            filtering_method="mgep",
            filtering_in_pca_space=False,
            gep_filtering_quantile=quantiles,
        )


@pytest.mark.parametrize(
    "method,in_pca,norm,lower",
    [
        ("median_gep", True, 2, 0.0),
        ("median_gep", False, 1, 0.0),
        ("mean_gep", True, 1, 0.0),
        ("linear_mmd", False, 1, 0.0),
        ("mgep", False, 2, None),
        ("mgep", False, 2, 0.0),
        ("mgep", False, 2, 0.25),
    ],
)
def test_distance_diagnostic_uses_filter_reference_and_saved_samples(
    tmp_path, monkeypatch, method, in_pca, norm, lower
):
    from matplotlib.axes import Axes
    from scipy.sparse import csr_matrix

    space = make_space(
        tmp_path, filtering_method=method, filtering_in_pca_space=in_pca,
        norm_ord=norm, gep_filtering_quantile=(lower, 1.0),
    )
    profiles = pd.DataFrame({"a": [2.0, 6.0], "b": [8.0, 4.0]}, index=["s1", "s2"])
    normalized = normalize_selected(profiles, space.genes)
    assert space.filter(profiles).index.tolist() == profiles.index.tolist()
    reference = (
        space.reference_linear.to_numpy() if method == "mgep"
        else space.reference_coordinates if in_pca
        else space.reference_log.to_numpy()
    )
    center = (
        np.median(reference, axis=0) if method in ("mgep", "median_gep")
        else np.mean(reference, axis=0)
    )
    expected_norm = 1 if method == "mgep" else 2 if method == "linear_mmd" else norm
    expected_reference = np.linalg.norm(reference - center, ord=expected_norm, axis=1)
    if method == "linear_mmd":
        expected_reference **= 2
    np.testing.assert_allclose(space.prepare_distance_reference(), expected_reference)

    saved = tmp_path / "accepted.h5ad"
    ad.AnnData(
        X=csr_matrix(np.log2(normalized.to_numpy() + 1).astype(np.float32)),
        obs=pd.DataFrame(index=profiles.index),
        var=pd.DataFrame(index=space.genes),
    ).write_h5ad(saved)
    lines, histograms, simulated_chunks = [], [], []
    original_line, original_stairs = Axes.axvline, Axes.stairs
    original_distance = space.distance_from_normalized

    def capture_distance(values):
        distances = original_distance(values)
        simulated_chunks.extend(distances.tolist())
        return distances

    def capture_line(ax, x, *args, **kwargs):
        lines.append((x, kwargs["label"]))
        return original_line(ax, x, *args, **kwargs)

    def capture_stairs(ax, values, edges, *args, **kwargs):
        histograms.append((np.asarray(values), kwargs["label"]))
        return original_stairs(ax, values, edges, *args, **kwargs)

    monkeypatch.setattr(Axes, "axvline", capture_line)
    monkeypatch.setattr(Axes, "stairs", capture_stairs)
    monkeypatch.setattr(space, "distance_from_normalized", capture_distance)
    paths = workflow._save_gep_distance_distribution(saved, space, batch_size=1)
    assert all(Path(path).is_file() for path in paths.values())
    assert [label for _, label in histograms] == [
        "Reference (n=3)", "Kept simulated (n=2)"
    ]
    assert lines[0][0] == pytest.approx(np.quantile(expected_reference, 1.0))
    has_lower = lower is not None and (method != "mgep" or lower > 0)
    assert len(lines) == 1 + has_lower
    if has_lower:
        assert lines[1][0] == pytest.approx(np.quantile(expected_reference, lower))
    saved_log = np.log2(normalized.to_numpy() + 1).astype(np.float32).astype(np.float64)
    saved_linear = np.expm1(saved_log * np.log(2))
    saved_linear *= 1e6 / saved_linear.sum(axis=1, keepdims=True)
    expected_profiles = (
        saved_linear if method == "mgep"
        else space.pca.transform(np.log2(saved_linear + 1)) if in_pca
        else np.log2(saved_linear + 1)
    )
    expected_simulated = np.linalg.norm(expected_profiles - center, ord=expected_norm, axis=1)
    if method == "linear_mmd":
        expected_simulated **= 2
    np.testing.assert_allclose(simulated_chunks, expected_simulated, rtol=1e-5, atol=1e-5)


def test_distance_plot_rejects_mismatched_saved_gene_order(tmp_path):
    space = make_space(tmp_path, filtering_in_pca_space=False)
    saved = tmp_path / "wrong.h5ad"
    ad.AnnData(
        X=np.array([[1.0, 2.0]]),
        var=pd.DataFrame(index=["b", "a"]),
    ).write_h5ad(saved)
    with pytest.raises(ValueError, match="gene order"):
        workflow._save_gep_distance_distribution(saved, space)


def test_workflow_mgep_uses_linear_filter_and_distinct_output_tag(workflow_case):
    config, params, _, _ = workflow_case
    params.update(
        gep_filtering=True,
        gep_filtering_method="mgep",
        filtering_in_pca_space=False,
    )

    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)

    assert "_mgep" in output
    assert summary["gep_filtering_method"] == "mgep"
    assert summary["gep_filtering_n_pcs"] is None
    first_input = summary["mgep_distance_input_n_samples"]
    first_kept = summary["mgep_distance_kept_n_samples"]
    assert first_input > 0 and first_kept > 0

    Path(output).unlink()
    assert workflow.run_bulk_simulation("target", params, config) == output
    resumed_summary = read_summary(output)
    assert resumed_summary["mgep_distance_input_n_samples"] == first_input
    assert resumed_summary["mgep_distance_kept_n_samples"] == first_kept


@pytest.mark.parametrize("lower", [None, 0.0])
def test_workflow_mgep_cache_preserves_upper_only_identity(workflow_case, lower):
    config, params, _, batches = workflow_case
    params.update(
        gep_filtering=True, gep_filtering_method="mgep",
        filtering_in_pca_space=False, gep_filtering_quantile=[lower, 1.0],
    )
    output = workflow.run_bulk_simulation("target", params, config)
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    metadata = json.loads((result_dir / "filtering_metadata.json").read_text())
    assert metadata["identity"]["distance_quantiles"] == [lower, 1.0]
    assert workflow.run_bulk_simulation("target", params, config) == output
    assert len(batches) == 1

    params["gep_filtering_quantile"] = [0.25, 1.0]
    with pytest.raises(ValueError, match="Incompatible filtering metadata"):
        workflow.run_bulk_simulation("target", params, config)
    assert len(batches) == 1


def test_workflow_without_gep_filtering_uses_method_independent_output_tag(workflow_case):
    config, params, _, _ = workflow_case
    params.update(
        gep_filtering=False,
        gep_filtering_method="mgep",
        filtering_in_pca_space=False,
    )

    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)

    assert "segment_0ds_n_base1_no_filtering" in output
    assert summary["gep_filtering_enabled"] is False
    assert summary["gep_filtering_method"] is None
    assert summary["mgep_distance_input_n_samples"] == 0
    assert summary["mgep_distance_kept_n_samples"] == 0


@pytest.mark.parametrize("changed", [False, True])
def test_missing_post_quantile_h5ad_rebuilds_without_simulation(
    workflow_case, monkeypatch, changed,
):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: ["a"] if kwargs["quantile_range"][0] == 0.05 else ["a", "b"],
    )
    output = Path(workflow.run_bulk_simulation("target", params, config))
    original = read_summary(output)
    filtered = Path(original["filtered_bulk_gep_file"])
    old_metadata = filtered.with_suffix(".metadata.json").read_bytes()
    old_gene_list = Path(original["gene_list_file"]).read_bytes()
    accepted_before = output.read_bytes()
    accepted_samples = ad.read_h5ad(output).obs_names.tolist()
    if changed:
        params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    filtered.unlink()

    assert Path(workflow.run_bulk_simulation("target", params, config)) == output
    assert len(batches) == 1
    assert output.read_bytes() == accepted_before
    rebuilt = read_summary(output)
    assert "status" not in rebuilt
    assert rebuilt["post_gep_gene_quantile_filter"]["quantile_range"] == (
        params["gene_filtering_quantile_range"]
    )
    result = ad.read_h5ad(filtered)
    assert result.obs_names.tolist() == accepted_samples
    assert result.var_names.tolist() == (["a"] if changed else ["a", "b"])
    np.testing.assert_allclose(
        np.expm1(result.X * np.log(2)).sum(axis=1), 1e6, rtol=1e-5
    )
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    assert not workflow._post_gep_rebuild_marker_path(result_dir).exists()
    backups = list((result_dir / "post_gep_quantile_backups").iterdir())
    assert len(backups) == 1
    assert list(backups[0].rglob(filtered.with_suffix(".metadata.json").name))[0].read_bytes() == old_metadata
    assert list(backups[0].rglob("gene_list_post_gep_quantile_range.csv"))[0].read_bytes() == old_gene_list
    assert workflow.run_bulk_simulation("target", params, config) == str(output)
    assert len(batches) == 1


def test_post_quantile_rebuild_recovers_after_summary_failure(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = Path(workflow.run_bulk_simulation("target", params, config))
    original = read_summary(output)
    filtered = Path(original["filtered_bulk_gep_file"])
    accepted_before = output.read_bytes()
    filtered.unlink()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    build_summary = workflow._build_mixed_dataset_summary
    monkeypatch.setattr(
        workflow, "_build_mixed_dataset_summary",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("injected failure")),
    )
    with pytest.raises(RuntimeError, match="injected failure"):
        workflow.run_bulk_simulation("target", params, config)
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    marker = workflow._post_gep_rebuild_marker_path(result_dir)
    assert marker.is_file()
    assert filtered.is_file()
    assert read_summary(output)["status"] == "post_gep_quantile_rebuild_in_progress"

    saved_output = output.with_name("temporarily_saved_accepted.h5ad")
    output.rename(saved_output)
    with pytest.raises(ValueError, match="accepted Mixed H5AD is missing"):
        workflow.run_bulk_simulation("target", params, config)
    saved_output.rename(output)
    assert len(batches) == 1

    params["gene_filtering_quantile_range"] = [0.1, 0.5, 0.9]
    with pytest.raises(ValueError, match="unfinished journal"):
        workflow.run_bulk_simulation("target", params, config)
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    monkeypatch.setattr(workflow, "_build_mixed_dataset_summary", build_summary)
    assert workflow.run_bulk_simulation("target", params, config) == str(output)
    assert not marker.exists()
    assert "status" not in read_summary(output)
    assert len(list((result_dir / "post_gep_quantile_backups").iterdir())) == 2
    assert len(batches) == 1
    assert output.read_bytes() == accepted_before


def test_post_quantile_rebuild_preserves_incompatible_existing_h5ad(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = workflow.run_bulk_simulation("target", params, config)
    filtered = Path(read_summary(output)["filtered_bulk_gep_file"])
    original = filtered.read_bytes()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    with pytest.raises(ValueError, match="Incompatible filtering metadata"):
        workflow.run_bulk_simulation("target", params, config)
    assert filtered.read_bytes() == original
    assert len(batches) == 1


def test_post_quantile_rebuild_rejects_generation_identity_change(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)
    filtered = Path(summary["filtered_bulk_gep_file"])
    metadata = filtered.with_suffix(".metadata.json")
    old_metadata = metadata.read_bytes()
    filtered.unlink()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    params["gep_norm_ord"] = 2
    with pytest.raises(ValueError, match="Incompatible filtering metadata"):
        workflow.run_bulk_simulation("target", params, config)
    assert metadata.read_bytes() == old_metadata
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    assert not workflow._post_gep_rebuild_marker_path(result_dir).exists()
    assert len(batches) == 1


def test_post_quantile_new_postfix_does_not_authorize_rebuild(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = workflow.run_bulk_simulation("target", params, config)
    summary = read_summary(output)
    filtered = Path(summary["filtered_bulk_gep_file"])
    original = filtered.read_bytes()
    params["gene_filtering_filtered_dataset_postfix"] = "another_postfix"
    with pytest.raises(ValueError, match="original filtered dataset postfix"):
        workflow.run_bulk_simulation("target", params, config)
    assert filtered.read_bytes() == original
    assert Path(summary["gene_list_file"]).exists()
    assert len(batches) == 1


def test_post_quantile_custom_postfix_reuses_and_rebuilds(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
        gene_filtering_filtered_dataset_postfix="custom_quantile",
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = workflow.run_bulk_simulation("target", params, config)
    filtered = Path(read_summary(output)["filtered_bulk_gep_file"])
    assert filtered.name.endswith("_custom_quantile.h5ad")
    assert workflow.run_bulk_simulation("target", params, config) == output
    filtered.unlink()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    assert workflow.run_bulk_simulation("target", params, config) == output
    assert filtered.is_file()
    assert len(batches) == 1


def test_post_quantile_rebuild_with_no_genes_remains_incomplete(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: ["a", "b"] if kwargs["quantile_range"][0] == 0 else [],
    )
    output = Path(workflow.run_bulk_simulation("target", params, config))
    filtered = Path(read_summary(output)["filtered_bulk_gep_file"])
    accepted_before = output.read_bytes()
    filtered.unlink()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]

    with pytest.raises(ValueError, match="retained no genes"):
        workflow.run_bulk_simulation("target", params, config)
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    assert workflow._post_gep_rebuild_marker_path(result_dir).is_file()
    assert read_summary(output)["status"] == "post_gep_quantile_rebuild_in_progress"
    assert not filtered.exists()
    assert output.read_bytes() == accepted_before
    assert len(batches) == 1


def test_post_quantile_rebuild_recovers_after_partial_h5ad_write(workflow_case, monkeypatch):
    config, params, _, batches = workflow_case
    params.update(
        gene_filtering_type="high_corr_gene_and_quantile_range",
        gene_filtering_quantile_range=[0.0, 0.5, 1.0],
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: ["a", "b"]
    )
    output = Path(workflow.run_bulk_simulation("target", params, config))
    filtered = Path(read_summary(output)["filtered_bulk_gep_file"])
    filtered.unlink()
    params["gene_filtering_quantile_range"] = [0.05, 0.5, 0.95]
    original_write = ad.AnnData.write_h5ad

    def interrupted_write(adata, filename, *args, **kwargs):
        Path(filename).write_bytes(b"incomplete")
        raise OSError("interrupted H5AD write")

    monkeypatch.setattr(ad.AnnData, "write_h5ad", interrupted_write)
    with pytest.raises(OSError, match="interrupted H5AD write"):
        workflow.run_bulk_simulation("target", params, config)
    temporary = filtered.with_name(filtered.name + ".tmp")
    assert temporary.read_bytes() == b"incomplete"
    assert not filtered.exists()
    assert read_summary(output)["status"] == "post_gep_quantile_rebuild_in_progress"

    monkeypatch.setattr(ad.AnnData, "write_h5ad", original_write)
    assert workflow.run_bulk_simulation("target", params, config) == str(output)
    result_dir = workflow._resolve_mixed_dataset_result_dir(output, "target")
    backups = list((result_dir / "post_gep_quantile_backups").rglob(temporary.name))
    assert len(backups) == 1 and backups[0].read_bytes() == b"incomplete"
    assert ad.read_h5ad(filtered).var_names.tolist() == ["a", "b"]
    assert not temporary.exists()
    assert len(batches) == 1
