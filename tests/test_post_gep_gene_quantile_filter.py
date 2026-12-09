import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import simutme.workflow as workflow
from simutme.simulation.filtering import FixedGeneFilter


QUANTILES = [0.05, 0.5, 0.95]
GENES = ["g1", "g2", "g3"]


def _make_filtering_space(tmp_path):
    reference = pd.DataFrame(
        {
            "g1": [100_000.0, 200_000.0, 300_000.0],
            "g2": [100_000.0, 200_000.0, 300_000.0],
            "g3": [800_000.0, 600_000.0, 400_000.0],
        },
        index=["tcga_1", "tcga_2", "tcga_3"],
    )
    reference.to_csv(tmp_path / "tcga.csv")
    gep = SimpleNamespace(
        enabled=True,
        reference_file=str(tmp_path / "tcga.csv"),
        ref_exp_type="TPM",
        filtering_method="median_gep",
        filtering_ref_types=None,
        gep_filtering_quantile=(None, 1.0),
        n_top=20,
        show_filtering_info=False,
        filtering_by_gene_range=False,
        min_percentage_within_gene_range=0.95,
        gene_quantile_range=None,
        filtering_in_pca_space=True,
        pca_n_components=1,
        norm_ord=1,
    )
    space = FixedGeneFilter(
        GENES,
        reference,
        tmp_path / "tcga.csv",
        None,
        gep,
        tmp_path / "Target",
        generation_n_genes=3,
        shared_n_genes=3,
    )
    space.persist_genes()
    return space


def _make_gene_params(**overrides):
    values = {
        "enabled": True,
        "reference_file": "tcga.csv",
        "filtering_type": "high_corr_gene_and_quantile_range",
        "quantile_range": QUANTILES,
        "q_col_name": workflow._resolve_quantile_col_names(
            None, QUANTILES, "gene_filtering_quantile_range"
        ),
        "corr_threshold": 0.3,
        "n_gene_max": 1000,
        "high_corr_gene_file": None,
        "save_filtered_h5ad": True,
        "filtered_dataset_postfix": None,
        "plot_pca": False,
        "pca_n_components": 2,
        "pca_figsize": (5.0, 5.0),
        "n_sample_for_pca": None,
        "always_keep_core_marker_genes": False,
        "output_marker_genes": (),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_primary_h5ad(path, expression):
    fractions = pd.DataFrame(
        {"A": [0.2, 0.5, 0.3], "B": [0.8, 0.5, 0.7]},
        index=["d1_1", "d1_2", "d1_3"],
    )
    ad.AnnData(
        X=np.log2(expression + 1.0).astype(np.float32),
        obs=fractions,
        var=pd.DataFrame(index=GENES),
    ).write_h5ad(path)
    return fractions


def test_combined_mode_writes_separate_renormalized_h5ad_and_summary(tmp_path):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    expression = np.array(
        [
            [200_000.0, 400_000.0, 400_000.0],
            [200_000.0, 300_000.0, 500_000.0],
            [200_000.0, 500_000.0, 300_000.0],
        ]
    )
    fractions = _write_primary_h5ad(generated_file, expression)
    primary_before = generated_file.read_bytes()

    outputs = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        _make_gene_params(),
        space,
    )

    assert outputs["post_gep_quantile_pca_plot_file"] is None
    filtered_file = Path(outputs["filtered_bulk_gep_file"])
    filtered = ad.read_h5ad(filtered_file)
    assert filtered.var_names.tolist() == ["g1"]
    assert filtered.obs_names.tolist() == fractions.index.tolist()
    pd.testing.assert_frame_equal(filtered.obs, fractions)
    linear = np.expm1(np.asarray(filtered.X, dtype=np.float64) * np.log(2.0))
    np.testing.assert_allclose(linear.sum(axis=1), 1_000_000.0, rtol=1e-6)
    np.testing.assert_allclose(
        filtered.X[:, 0],
        np.full(3, np.log2(1_000_001.0)),
        rtol=1e-6,
    )
    assert outputs["fixed_gene_list_file"] == str(space.gene_list_file)
    assert pd.read_csv(outputs["gene_list_file"])["gene_name"].tolist() == ["g1"]
    assert generated_file.read_bytes() == primary_before
    assert filtered_file != generated_file

    metadata = json.loads(filtered_file.with_suffix(".metadata.json").read_text())
    assert metadata["identity"]["gene_filtering_quantile_range"] == QUANTILES
    assert metadata["identity"]["final_gene_list_hash"]
    filtered_before = filtered_file.read_bytes()
    reused = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        _make_gene_params(),
        space,
    )
    assert reused["filtered_bulk_gep_file"] == str(filtered_file)

    changed_range = [0.0, 0.5, 1.0]
    changed_params = _make_gene_params(
        quantile_range=changed_range,
        q_col_name=workflow._resolve_quantile_col_names(
            None, changed_range, "gene_filtering_quantile_range"
        ),
    )
    with pytest.raises(ValueError, match="Incompatible filtering metadata"):
        workflow._postprocess_fixed_gene_filter(
            "Target",
            generated_file,
            changed_params,
            space,
        )
    assert filtered_file.read_bytes() == filtered_before
    assert generated_file.read_bytes() == primary_before

    fraction_file = tmp_path / "cell_fractions.csv"
    fractions.to_csv(fraction_file, index_label="sample_id")
    space.identity["generation"] = {
        "simu_method": "mul",
        "total_cell_number": 100,
    }
    summary_path = workflow._build_mixed_dataset_summary(
        dataset_name="Target",
        generated_bulk_gep_fp=generated_file,
        generated_cell_fraction_fp=fraction_file,
        gep_filtering=SimpleNamespace(enabled=False, filtering_method="median_gep"),
        gene_filtering=SimpleNamespace(
            enabled=True,
            filtering_type="high_corr_gene_and_quantile_range",
            correlation_reference_dataset="source",
            reference_variance_threshold=None,
        ),
        postprocess_outputs=outputs,
        filtering_space=space,
    )
    summary = json.loads(summary_path.read_text())
    assert summary["filtered_bulk_gep_file"] == str(filtered_file)
    assert summary["gene_list_file"] == outputs["gene_list_file"]
    assert summary["fixed_gene_list_file"] == outputs["fixed_gene_list_file"]
    assert summary["post_gep_gene_quantile_filter"]["gene_count_removed"] == 2
    generation = summary["filtering_identity"]["generation"]
    assert generation["total_cell_number"] == 1
    assert generation["configured_total_cell_number"] == 100
    assert space.identity["generation"]["total_cell_number"] == 100


def test_post_gep_quantile_filter_preserves_always_keep_core_markers(
    tmp_path, monkeypatch,
):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array(
            [
                [200_000.0, 400_000.0, 400_000.0],
                [200_000.0, 300_000.0, 500_000.0],
                [200_000.0, 500_000.0, 300_000.0],
            ]
        ),
    )
    monkeypatch.setattr(
        workflow,
        "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: ["g1"],
    )

    outputs = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        _make_gene_params(
            always_keep_core_marker_genes=True,
            output_marker_genes=("g3",),
        ),
        space,
    )

    assert pd.read_csv(outputs["gene_list_file"])["gene_name"].tolist() == [
        "g1",
        "g3",
    ]
    filtered = ad.read_h5ad(outputs["filtered_bulk_gep_file"])
    assert filtered.var_names.tolist() == ["g1", "g3"]
    metadata = json.loads(
        Path(outputs["filtered_bulk_gep_file"])
        .with_suffix(".metadata.json")
        .read_text()
    )
    assert metadata["identity"]["protected_output_marker_genes"] == ["g3"]


@pytest.mark.parametrize("expression", [1.0, 3.0])
def test_quantile_gene_selector_keeps_values_equal_to_reference_bounds(expression):
    reference = pd.DataFrame({"g1": [1.0, 2.0, 3.0]})
    d1 = pd.DataFrame({"g1": [expression, expression]})

    genes = workflow.get_gene_list_filtered_by_quantile_range(
        bulk_exp=d1,
        tcga_exp=reference,
        quantile_range=[0.0, 0.5, 1.0],
        q_col_name=workflow._resolve_quantile_col_names(
            None, [0.0, 0.5, 1.0], "gene_filtering_quantile_range"
        ),
    )

    assert genes == ["g1"]


def test_combined_mode_fails_when_no_genes_pass(tmp_path, monkeypatch):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array(
            [
                [200_000.0, 400_000.0, 400_000.0],
                [200_000.0, 300_000.0, 500_000.0],
                [200_000.0, 500_000.0, 300_000.0],
            ]
        ),
    )
    monkeypatch.setattr(workflow, "get_gene_list_filtered_by_quantile_range", lambda **kwargs: [])

    with pytest.raises(ValueError, match="retained no genes"):
        workflow._postprocess_fixed_gene_filter(
            "Target",
            generated_file,
            _make_gene_params(),
            space,
        )
    assert not generated_file.with_name(
        f"{generated_file.stem}_filtered_by_high_corr_gene_and_quantile_range.h5ad"
    ).exists()


def test_combined_mode_fails_when_a_sample_has_zero_expression_on_final_genes(
    tmp_path,
):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array(
            [
                [0.0, 600_000.0, 400_000.0],
                [200_000.0, 300_000.0, 500_000.0],
                [200_000.0, 500_000.0, 300_000.0],
            ]
        ),
    )

    with pytest.raises(ValueError, match="d1_1"):
        workflow._postprocess_fixed_gene_filter(
            "Target",
            generated_file,
            _make_gene_params(),
            space,
        )


def test_combined_mode_adds_separate_post_quantile_pca_figure(tmp_path, monkeypatch):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    expression = np.array(
        [
            [200_000.0, 400_000.0, 400_000.0],
            [200_000.0, 300_000.0, 500_000.0],
            [200_000.0, 500_000.0, 300_000.0],
        ]
    )
    fractions = _write_primary_h5ad(generated_file, expression)
    monkeypatch.setattr(
        workflow,
        "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: ["g1", "g2"],
    )

    gene_params = _make_gene_params(plot_pca=True)
    outputs = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        gene_params,
        space,
    )

    pre_plot = Path(outputs["pca_plot_file"])
    post_plot = Path(outputs["post_gep_quantile_pca_plot_file"])
    pre_model = Path(outputs["pca_model_file"])
    post_model = Path(outputs["post_gep_quantile_pca_model_file"])
    post_coordinates = pd.read_csv(
        outputs["post_gep_quantile_pca_data_file"],
        index_col=0,
    )
    assert pre_plot.is_file()
    assert post_plot.is_file()
    assert pre_plot != post_plot
    assert pre_model.is_file()
    assert post_model.is_file()
    assert pre_model != post_model
    assert workflow.load(post_model).n_features_in_ == 2
    assert len(post_coordinates) == len(fractions) + len(space.reference_log)
    assert post_coordinates.columns.tolist() == ["PC1", "PC2"]
    assert post_model.with_suffix(".metadata.json").is_file()
    reused = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        gene_params,
        space,
    )
    assert reused["post_gep_quantile_pca_plot_file"] == str(post_plot)

    fraction_file = tmp_path / "cell_fractions.csv"
    fractions.to_csv(fraction_file, index_label="sample_id")
    summary_path = workflow._build_mixed_dataset_summary(
        dataset_name="Target",
        generated_bulk_gep_fp=generated_file,
        generated_cell_fraction_fp=fraction_file,
        gep_filtering=SimpleNamespace(enabled=False, filtering_method="median_gep"),
        gene_filtering=SimpleNamespace(
            enabled=True,
            filtering_type="high_corr_gene_and_quantile_range",
            correlation_reference_dataset="source",
            reference_variance_threshold=None,
        ),
        postprocess_outputs=outputs,
    )
    summary = json.loads(summary_path.read_text())
    assert summary["pca_plot_file"] == str(pre_plot)
    assert summary["post_gep_quantile_pca_plot_file"] == str(post_plot)
    assert summary["post_gep_quantile_pca_model_file"] == str(post_model)


def test_large_post_quantile_pca_uses_randomized_batches(tmp_path, monkeypatch):
    space = _make_filtering_space(tmp_path)
    filtered_file = tmp_path / "post_quantile.h5ad"
    expression = np.array(
        [
            [100_000.0, 200_000.0, 700_000.0],
            [200_000.0, 200_000.0, 600_000.0],
            [300_000.0, 300_000.0, 400_000.0],
            [400_000.0, 200_000.0, 400_000.0],
        ],
        dtype=np.float32,
    )
    ad.AnnData(
        X=np.log2(expression + 1.0),
        obs=pd.DataFrame(index=[f"filtered_{index}" for index in range(4)]),
        var=pd.DataFrame(index=GENES),
    ).write_h5ad(filtered_file)
    gene_params = _make_gene_params(
        plot_pca=True,
        n_sample_for_pca=None,
        incremental_pca_batch_size=4,
    )
    gene_params.pca_sample_seed = 7
    monkeypatch.setattr(workflow, "AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD", 2)
    monkeypatch.setattr(
        workflow,
        "filtering_by_gene_list_and_pca_plot",
        lambda *args, **kwargs: pytest.fail("full-matrix PCA path was used"),
    )

    def fake_plot(data, result_fp, color_code, **kwargs):
        Path(result_fp.replace(".png", "_PC0_PC1.png")).touch()

    monkeypatch.setattr(workflow, "plot_pca", fake_plot)
    outputs = workflow._plot_post_gep_gene_quantile_pca(
        dataset_name="Target",
        filtered_file=filtered_file,
        genes=GENES,
        gene_params=gene_params,
        filtering_space=space,
        filtered_identity_hash="post-filter-identity",
    )

    run = outputs["post_gep_quantile_pca_runs"][0]
    coordinates = pd.read_csv(run["pca_data_file"], index_col=0)
    assert run["sample_count"] == 4
    assert len(coordinates) == 4 + len(space.reference_log)
    assert Path(run["pca_model_file"]).parent.name == (
        "post_gep_quantile_all_tcga_pca_by_sample_count_randomized"
    )
    assert Path(run["pca_plot_file"]).is_file()
    assert outputs["post_gep_quantile_pca_model_file"] == run["pca_model_file"]


def test_post_quantile_rebuild_finds_randomized_pca_artifacts(tmp_path):
    space = _make_filtering_space(tmp_path)
    randomized_dir = space.result_dir / "post_gep_quantile_all_tcga_pca_by_sample_count_randomized"
    randomized_dir.mkdir()
    model = randomized_dir / "comparison_pca_2_n4.joblib"
    model.write_bytes(b"old randomized model")

    artifacts = workflow._post_gep_rebuild_artifacts(
        "Target", tmp_path / "filtered.h5ad", space
    )

    assert model.absolute() in artifacts


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize(
    "selected_types,selected_ids",
    [(None, []), (["HNSC"], ["tcga_1"]), (["HNSC", "LGG"], ["tcga_1", "tcga_2"])],
)
def test_post_quantile_pca_fits_full_reference_and_highlights_selected_cohort(
        tmp_path, monkeypatch, incremental, selected_types, selected_ids):
    space = _make_filtering_space(tmp_path)
    if selected_types:
        space.reference_log = space.reference_log.loc[selected_ids].copy()
    space.gep.filtering_ref_types = selected_types
    selected_reference = space.reference_log.copy()
    filtered_file = tmp_path / "post_quantile.h5ad"
    ad.AnnData(
        X=np.log2(np.array([
            [100_000.0, 200_000.0, 700_000.0],
            [200_000.0, 200_000.0, 600_000.0],
            [300_000.0, 300_000.0, 400_000.0],
            [400_000.0, 200_000.0, 400_000.0],
        ], dtype=np.float32) + 1),
        obs=pd.DataFrame(index=[f"filtered_{index}" for index in range(4)]),
        var=pd.DataFrame(index=GENES),
    ).write_h5ad(filtered_file)
    gene_params = _make_gene_params(
        plot_pca=True,
        n_sample_for_pca=(2,) if incremental else None,
        pca_sample_seed=7,
        incremental_pca_batch_size=4,
    )
    plotted = []

    def record_plot(data, result_fp, color_code, **kwargs):
        plotted.append(pd.Series(color_code, index=data.index))
        Path(result_fp.replace(".png", "_PC0_PC1.png")).touch()

    monkeypatch.setattr(workflow, "plot_pca", record_plot)
    old_dir = space.result_dir / "post_gep_quantile_pca_by_sample_count"
    old_dir.mkdir()
    old_model = old_dir / "comparison_pca_2_n2.joblib"
    old_model.write_bytes(b"old PCA model")
    old_standard_model = space.result_dir / "comparison_pca_2_post_gep_quantile_range.joblib"
    old_standard_model.write_bytes(b"old standard PCA model")

    outputs = workflow._plot_post_gep_gene_quantile_pca(
        "Target", filtered_file, GENES, gene_params, space, "filtered-identity",
    )

    model_path = Path(outputs["post_gep_quantile_pca_model_file"])
    data_path = Path(outputs["post_gep_quantile_pca_data_file"])
    model = workflow.load(model_path)
    coordinates = pd.read_csv(data_path, index_col=0)
    n_simulated = 2 if incremental else 4
    assert len(coordinates) == n_simulated + 3
    assert set(coordinates.index[-3:]) == {"tcga_1", "tcga_2", "tcga_3"}
    assert (model.n_samples_seen_ if incremental else model.n_samples_) == n_simulated + 3
    assert set(plotted[-1].loc[coordinates.index[:n_simulated]]) == {"Target"}
    for sample in ("tcga_1", "tcga_2", "tcga_3"):
        expected = (
            f"TCGA selected ({', '.join(selected_types)})"
            if sample in selected_ids else "TCGA other" if selected_types else "TCGA"
        )
        assert plotted[-1].loc[sample] == expected
    if selected_types:
        assert plotted[-1].index[-len(selected_ids):].tolist() == selected_ids
    pd.testing.assert_frame_equal(space.reference_log, selected_reference)
    assert old_model.read_bytes() == b"old PCA model"
    assert old_standard_model.read_bytes() == b"old standard PCA model"
    assert model_path != old_model and model_path != old_standard_model

    workflow._plot_post_gep_gene_quantile_pca(
        "Target", filtered_file, GENES, gene_params, space, "filtered-identity",
    )
    assert old_model.read_bytes() == b"old PCA model"
    assert old_standard_model.read_bytes() == b"old standard PCA model"


def test_post_quantile_pca_rejects_missing_selected_reference_ids(tmp_path, monkeypatch):
    space = _make_filtering_space(tmp_path)
    space.gep.filtering_ref_types = ["HNSC"]
    space.reference_log.index = ["tcga_1", "tcga_2", "missing"]
    filtered_file = tmp_path / "post_quantile.h5ad"
    _write_primary_h5ad(filtered_file, np.full((3, 3), 100_000.0))

    with pytest.raises(ValueError, match="missing samples from the resolved"):
        workflow._plot_post_gep_gene_quantile_pca(
            "Target", filtered_file, GENES, _make_gene_params(plot_pca=True),
            space, "filtered-identity",
        )


def test_post_quantile_pca_renders_selected_tcga_legend(tmp_path):
    import matplotlib.pyplot as plt

    space = _make_filtering_space(tmp_path)
    space.gep.filtering_ref_types = ["HNSC"]
    space.reference_log = space.reference_log.loc[["tcga_1"]].copy()
    filtered_file = tmp_path / "post_quantile.h5ad"
    _write_primary_h5ad(
        filtered_file,
        np.array([
            [200_000.0, 400_000.0, 400_000.0],
            [200_000.0, 300_000.0, 500_000.0],
            [300_000.0, 500_000.0, 200_000.0],
        ]),
    )

    outputs = workflow._plot_post_gep_gene_quantile_pca(
        "Target", filtered_file, GENES, _make_gene_params(plot_pca=True),
        space, "filtered-identity",
    )

    assert Path(outputs["post_gep_quantile_pca_plot_file"]).is_file()
    legend = plt.gcf().axes[0].get_legend()
    assert {item.get_text() for item in legend.get_texts()} == {
        "Target", "TCGA other", "TCGA selected (HNSC)",
    }
    plt.close(plt.gcf())


def test_high_corr_mode_does_not_create_post_quantile_pca_artifacts(tmp_path):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array(
            [
                [200_000.0, 400_000.0, 400_000.0],
                [200_000.0, 300_000.0, 500_000.0],
                [200_000.0, 500_000.0, 300_000.0],
            ]
        ),
    )

    outputs = workflow._postprocess_fixed_gene_filter(
        "Target",
        generated_file,
        _make_gene_params(filtering_type="high_corr_gene"),
        space,
    )

    assert outputs["post_gep_quantile_pca_plot_file"] is None
    assert outputs["post_gep_quantile_pca_model_file"] is None
    assert outputs["post_gep_quantile_pca_data_file"] is None
    assert not list(space.result_dir.glob("*post_gep_quantile_range*"))


@pytest.mark.parametrize("incremental", [False, True])
def test_rebuild_archives_and_refits_post_quantile_pca(tmp_path, monkeypatch, incremental):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array([
            [200_000.0, 400_000.0, 400_000.0],
            [200_000.0, 300_000.0, 500_000.0],
            [200_000.0, 500_000.0, 300_000.0],
        ]),
    )
    monkeypatch.setattr(
        workflow, "get_gene_list_filtered_by_quantile_range",
        lambda **kwargs: GENES if kwargs["quantile_range"][0] == 0.05 else GENES[:2],
    )
    monkeypatch.setattr(
        workflow, "plot_pca",
        lambda data, result_fp, color_code, **kwargs:
            Path(result_fp.replace(".png", "_PC0_PC1.png")).touch(),
    )
    params = _make_gene_params(
        plot_pca=True, pca_sample_seed=7, incremental_pca_batch_size=4,
        n_sample_for_pca=(3,) if incremental else None,
    )
    original = workflow._postprocess_fixed_gene_filter("Target", generated_file, params, space)
    old_post_model = Path(original["post_gep_quantile_pca_model_file"])
    old_post_data = Path(original["post_gep_quantile_pca_data_file"])
    old_post_plot = Path(original["post_gep_quantile_pca_plot_file"])
    old_model_bytes = old_post_model.read_bytes()
    pre_model = Path(
        original["pca_runs"][0]["pca_model_file"]
        if incremental else original["pca_model_file"]
    )
    pre_model_bytes = pre_model.read_bytes()
    filtered = Path(original["filtered_bulk_gep_file"])
    filtered.unlink()
    changed_range = [0.1, 0.5, 0.9]
    changed = _make_gene_params(
        plot_pca=True, pca_sample_seed=7, incremental_pca_batch_size=4,
        n_sample_for_pca=(3,) if incremental else None,
        quantile_range=changed_range,
        q_col_name=workflow._resolve_quantile_col_names(None, changed_range, "quantiles"),
    )

    marker = workflow._prepare_post_gep_quantile_rebuild(
        "Target", generated_file, changed, space
    )
    state = json.loads(marker.read_text())
    backup = Path(state["backup_dir"])
    assert list(backup.rglob(old_post_model.name))[0].read_bytes() == old_model_bytes
    assert list(backup.rglob(old_post_data.name))
    assert list(backup.rglob(old_post_plot.name))
    assert pre_model.read_bytes() == pre_model_bytes
    rebuilt = workflow._postprocess_fixed_gene_filter("Target", generated_file, changed, space)
    new_model = workflow.load(rebuilt["post_gep_quantile_pca_model_file"])
    assert new_model.n_features_in_ == 2
    assert ad.read_h5ad(rebuilt["filtered_bulk_gep_file"]).var_names.tolist() == GENES[:2]
    assert pre_model.read_bytes() == pre_model_bytes


def test_rebuild_resumes_after_interrupted_artifact_move(tmp_path, monkeypatch):
    space = _make_filtering_space(tmp_path)
    generated_file = tmp_path / "accepted_mixed.h5ad"
    _write_primary_h5ad(
        generated_file,
        np.array([
            [200_000.0, 400_000.0, 400_000.0],
            [200_000.0, 300_000.0, 500_000.0],
            [200_000.0, 500_000.0, 300_000.0],
        ]),
    )
    outputs = workflow._postprocess_fixed_gene_filter(
        "Target", generated_file, _make_gene_params(), space
    )
    Path(outputs["filtered_bulk_gep_file"]).unlink()
    original_replace = Path.replace

    def interrupted_replace(source, target):
        if source.name == "gene_list_post_gep_quantile_range.csv":
            raise OSError("interrupted archive")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", interrupted_replace)
    with pytest.raises(OSError, match="interrupted archive"):
        workflow._prepare_post_gep_quantile_rebuild(
            "Target", generated_file, _make_gene_params(), space
        )
    marker = workflow._post_gep_rebuild_marker_path(space.result_dir)
    assert json.loads(marker.read_text())["phase"] == "archiving"
    monkeypatch.setattr(Path, "replace", original_replace)
    assert workflow._prepare_post_gep_quantile_rebuild(
        "Target", generated_file, _make_gene_params(), space
    ) == marker
    state = json.loads(marker.read_text())
    assert state["phase"] == "processing"
    assert list(Path(state["backup_dir"]).rglob("gene_list_post_gep_quantile_range.csv"))
    assert list(Path(state["backup_dir"]).rglob("accepted_mixed_filtered_by_high_corr_gene_and_quantile_range.metadata.json"))
