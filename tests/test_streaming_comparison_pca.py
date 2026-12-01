import logging
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from joblib import load
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import simutme.workflow as workflow
from simutme.simulation.comparison_pca import fit_streaming_comparison_pca


def _batches(values, batch_size, passes=None):
    def iterate():
        if passes is not None:
            passes.append(0)
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            if passes is not None:
                passes[-1] += stop - start
            yield start, stop, values[start:stop]
    return iterate


def test_streaming_pca_matches_exact_low_rank_and_is_reproducible():
    rng = np.random.default_rng(13)
    values = (
        rng.normal(size=(400, 4))
        @ np.diag([8.0, 5.0, 3.0, 1.0])
        @ rng.normal(size=(4, 60))
        + rng.normal(size=(400, 60)) * 0.2
    ).astype(np.float32)
    passes = []
    with threadpool_limits(limits=1):
        actual = fit_streaming_comparison_pca(
            _batches(values, 47, passes), len(values), values.shape[1], 2, 42
        )
        repeated = fit_streaming_comparison_pca(
            _batches(values, 47), len(values), values.shape[1], 2, 42
        )
        exact = PCA(n_components=2, svd_solver="full").fit(values)

    assert len(passes) == 5
    assert all(count == len(values) for count in passes)
    np.testing.assert_allclose(actual.mean_, values.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(actual.components_, repeated.components_, atol=1e-12)
    np.testing.assert_allclose(actual.explained_variance_ratio_, exact.explained_variance_ratio_, rtol=1e-4)
    subspace_cosines = np.linalg.svd(actual.components_ @ exact.components_.T, compute_uv=False)
    assert np.min(subspace_cosines) > 0.999
    np.testing.assert_allclose(
        np.abs(actual.transform(values[:10])),
        np.abs(exact.transform(values[:10])),
        rtol=1e-4,
        atol=1e-4,
    )


def test_streaming_pca_preserves_clustered_leading_subspace():
    rng = np.random.default_rng(30)
    basis = np.linalg.qr(rng.normal(size=(40, 4)))[0]
    values = (
        rng.normal(size=(600, 4)) @ np.diag([8.0, 8.0, 1.0, 0.5]) @ basis.T
        + rng.normal(scale=0.05, size=(600, 40))
    ).astype(np.float32)
    with threadpool_limits(limits=1):
        actual = fit_streaming_comparison_pca(
            _batches(values, 64), len(values), values.shape[1], 2, 7
        )
        exact = PCA(n_components=2, svd_solver="full").fit(values)
    cosines = np.linalg.svd(actual.components_ @ exact.components_.T, compute_uv=False)
    assert np.min(cosines) > 0.999
    np.testing.assert_allclose(actual.explained_variance_ratio_, exact.explained_variance_ratio_, rtol=1e-4)


def test_streaming_pca_reports_variance_for_flat_spectrum():
    values = np.random.default_rng(21).normal(size=(500, 80)).astype(np.float32)
    with threadpool_limits(limits=1):
        model = fit_streaming_comparison_pca(
            _batches(values, 37), len(values), values.shape[1], 2, 7
        )
    scores = model.transform(values)
    total_variance = values.var(axis=0, ddof=1, dtype=np.float64).sum()
    measured = scores.var(axis=0, ddof=1, dtype=np.float64) / total_variance
    np.testing.assert_allclose(model.components_ @ model.components_.T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(model.explained_variance_ratio_, measured, rtol=1e-5)


def test_streaming_pca_rejects_incomplete_or_constant_input():
    values = np.ones((6, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="nonzero finite total variance"):
        fit_streaming_comparison_pca(_batches(values, 3), 6, 3, 2, 1)
    with pytest.raises(ValueError, match="cover all"):
        fit_streaming_comparison_pca(_batches(values[:5], 3), 6, 3, 2, 1)


def test_randomized_pca_exports_all_samples_and_preserves_incremental_cache(
    tmp_path, monkeypatch, caplog
):
    rng = np.random.default_rng(42)
    genes = [f"gene_{i}" for i in range(20)]
    simulated = rng.normal(size=(30, len(genes))).astype(np.float32)
    simulated_ids = [f"sim_{i}" for i in range(len(simulated))]
    generated_file = tmp_path / "mixed.h5ad"
    ad.AnnData(
        X=simulated,
        obs=pd.DataFrame(index=simulated_ids),
        var=pd.DataFrame(index=genes),
    ).write_h5ad(generated_file)
    reference = pd.DataFrame(
        rng.normal(size=(5, len(genes))).astype(np.float32),
        index=[f"tcga_{i}" for i in range(5)],
        columns=genes,
    )
    params = SimpleNamespace(
        n_sample_for_pca=(30,),
        pca_sample_seed=7,
        incremental_pca_batch_size=8,
        pca_n_components=2,
        pca_figsize=(5.0, 5.0),
        comparison_pca_solver="randomized",
        comparison_pca_threads=2,
    )
    legacy_dir = tmp_path / "target" / "pca_by_sample_count"
    legacy_dir.mkdir(parents=True)
    legacy_model = legacy_dir / "comparison_pca_2_n30.joblib"
    legacy_model.write_bytes(b"existing legacy model")
    monkeypatch.setattr(
        workflow, "plot_pca",
        lambda data, result_fp, color_code, **kwargs:
            Path(result_fp.replace(".png", "_PC0_PC1.png")).touch(),
    )
    real_fit = workflow.fit_streaming_comparison_pca
    observed_threads = []

    def check_threads(*args, **kwargs):
        observed_threads.extend(
            item["num_threads"] for item in threadpool_info()
            if item["user_api"] in ("blas", "openmp")
        )
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(workflow, "fit_streaming_comparison_pca", check_threads)
    before_threads = {
        item["filepath"]: item["num_threads"] for item in threadpool_info()
    }
    with caplog.at_level(logging.INFO):
        runs = workflow._run_sample_count_pca(
            generated_file, reference, genes, "target", tmp_path / "target", params,
            simulated_is_normalized_log=True,
        )
    run = runs[0]
    assert Path(run["pca_model_file"]).parent.name == "pca_by_sample_count_randomized"
    assert legacy_model.read_bytes() == b"existing legacy model"
    coordinates = pd.read_csv(run["pca_data_file"], index_col=0)
    assert coordinates.index.tolist() == simulated_ids + reference.index.tolist()
    assert load(run["pca_model_file"]).n_samples_seen_ == 35
    assert observed_threads and max(observed_threads) <= 2
    assert {
        item["filepath"]: item["num_threads"] for item in threadpool_info()
    } == before_threads
    assert "Comparison PCA projection: 35/35 samples." in caplog.text

    fractions = tmp_path / "fractions.csv"
    fractions.touch()
    identity = {"version": 1}
    summary = {
        "dataset_type": "Mixed",
        "generated_bulk_gep_file": str(generated_file),
        "generated_cell_fraction_file": str(fractions),
        "generated_n_samples": 30,
        "filtering_cache_identity": workflow.identity_hash(identity),
        "gene_filtering_enabled": False,
        "gene_filtering_type": None,
        "pca_runs": runs,
    }
    (tmp_path / "target" / "mixed_dataset_summary.json").write_text(json.dumps(summary))
    params.enabled = False
    params.filtering_type = "high_corr_gene"
    params.plot_pca = True
    cache_args = (
        "target", generated_file, fractions, SimpleNamespace(identity=identity),
        30, params, None,
    )
    assert workflow._load_completed_mixed_summary(*cache_args) == summary
    params.pca_sample_seed = 8
    assert workflow._load_completed_mixed_summary(*cache_args) is None
    params.pca_sample_seed = 7

    monkeypatch.setattr(
        workflow, "fit_streaming_comparison_pca",
        lambda *args, **kwargs: pytest.fail("cached randomized PCA was refitted"),
    )
    assert workflow._run_sample_count_pca(
        generated_file, reference, genes, "target", tmp_path / "target", params,
        simulated_is_normalized_log=True,
    ) == runs


@pytest.mark.parametrize(
    "sample_count,solver,expected",
    [
        (50_000, "auto", "incremental"),
        (50_001, "auto", "randomized"),
        (200_000, "incremental", "incremental"),
        (10, "randomized", "randomized"),
    ],
)
def test_comparison_pca_solver_selection(sample_count, solver, expected):
    assert workflow._comparison_pca_solver(sample_count, solver) == expected


def test_completed_summary_reuses_only_requested_pca_solver(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "AUTO_INCREMENTAL_PCA_SAMPLE_THRESHOLD", 3)
    generated = tmp_path / "generated.h5ad"
    fractions = tmp_path / "fractions.csv"
    generated.touch()
    fractions.touch()
    result = tmp_path / "target"
    model = result / "pca_by_sample_count" / "comparison_pca_2_n4.joblib"
    model.parent.mkdir(parents=True)
    model.touch()
    identity = {"version": 1}
    summary = {
        "dataset_type": "Mixed",
        "generated_bulk_gep_file": str(generated),
        "generated_cell_fraction_file": str(fractions),
        "generated_n_samples": 4,
        "filtering_cache_identity": workflow.identity_hash(identity),
        "gene_filtering_enabled": False,
        "gene_filtering_type": None,
        "pca_runs": [{"sample_count": 4, "pca_model_file": str(model)}],
    }
    (result / "mixed_dataset_summary.json").write_text(json.dumps(summary))
    gene = SimpleNamespace(
        enabled=False, filtering_type="high_corr_gene", plot_pca=True,
        n_sample_for_pca=None, comparison_pca_solver="auto",
    )
    args = ("target", generated, fractions, SimpleNamespace(identity=identity), 4, gene, None)
    assert workflow._load_completed_mixed_summary(*args) is None
    gene.comparison_pca_solver = "incremental"
    assert workflow._load_completed_mixed_summary(*args) == summary
