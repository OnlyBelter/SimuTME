"""Regression tests for Phase 1 correctness/packaging fixes and Phase 2 speedups."""

import importlib.util
import tomllib
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from simutme.simulation.filtering import _fit_wide_pca
from simutme.simulation.nneighbors_shared_memory import (
    CompactNeighborData,
    WorkerSamplingIndex,
    get_sample_id_with_neighbors,
    resolve_sampling_class,
)
from simutme.simulation.sampling import (
    seg_random_sampling,
    segment_sampling,
    sparse_random_sampling,
    uni_random_sampling,
)
from simutme.simulation.simulator import BulkGEPGenerator
from simutme.simulation.simulator_sct import SingleCellTypeGEPGenerator
from simutme.utility import (
    ReadExp,
    append_expression_to_h5,
    create_h5ad_dataset,
    is_expression_staging_h5,
    read_expression_staging_df,
    read_expression_staging_genes,
    read_expression_staging_ids,
)


def test_create_h5ad_dataset_accepts_str_and_path_without_future_warning(tmp_path):
    exp_df = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        index=["s1", "s2"],
        columns=["g1", "g2", "g3"],
    )
    frac_df = pd.DataFrame(
        [[0.4, 0.6], [0.7, 0.3]],
        index=["s1", "s2"],
        columns=["CT1", "CT2"],
    )
    exp_csv = tmp_path / "simu_log2cpm1p.csv"
    frac_csv = tmp_path / "fractions.csv"
    exp_df.to_csv(exp_csv)
    frac_df.to_csv(frac_csv)

    out_str = tmp_path / "out_str.h5ad"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        create_h5ad_dataset(
            simulated_bulk_exp_file_path=str(exp_csv),
            cell_fraction_file_path=str(frac_csv),
            dataset_info="str test",
            result_file_path=str(out_str),
        )
    dtype_warnings = [w for w in caught if "dtype" in str(w.message)]
    assert not dtype_warnings
    adata = ad.read_h5ad(out_str)
    assert adata.X.dtype == np.float32
    np.testing.assert_allclose(adata.X, exp_df.to_numpy(dtype=np.float32))

    # filtering=True with Path inputs
    filt_exp = tmp_path / "simu_log2cpm1p_filtered.csv"
    filt_frac = tmp_path / "fractions_filtered.csv"
    exp_df.to_csv(filt_exp)
    frac_df.to_csv(filt_frac)
    out_filt = tmp_path / "out_filt.h5ad"
    create_h5ad_dataset(
        simulated_bulk_exp_file_path=exp_csv,
        cell_fraction_file_path=frac_csv,
        dataset_info="filtered path test",
        result_file_path=out_filt,
        filtering=True,
    )
    assert ad.read_h5ad(out_filt).shape == (2, 3)


def test_read_exp_accepts_path(tmp_path):
    df = pd.DataFrame([[10.0, 20.0]], index=["s1"], columns=["g1", "g2"])
    csv_path = tmp_path / "exp.csv"
    df.to_csv(csv_path)
    obj = ReadExp(csv_path, exp_type="TPM")
    pd.testing.assert_frame_equal(obj.exp, df)


def test_hdf5_expression_staging_and_streamed_h5ad(tmp_path):
    staging = tmp_path / "bulk_log2cpm1p.staging.h5"
    chunk1 = pd.DataFrame(
        [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]],
        index=["s1", "s2"],
        columns=["g1", "g2", "g3"],
    )
    chunk2 = pd.DataFrame(
        [[7.5, 8.5, 9.5]],
        index=["s3"],
        columns=["g1", "g2", "g3"],
    )
    append_expression_to_h5(chunk1, staging)
    append_expression_to_h5(chunk2, staging)

    assert is_expression_staging_h5(staging)
    assert read_expression_staging_genes(staging) == ["g1", "g2", "g3"]
    assert read_expression_staging_ids(staging).tolist() == ["s1", "s2", "s3"]
    staged_df = read_expression_staging_df(staging)
    assert staged_df.to_numpy().dtype == np.float32
    np.testing.assert_allclose(
        staged_df.to_numpy(),
        pd.concat([chunk1, chunk2]).to_numpy(dtype=np.float32),
    )

    # Identity-order streaming into h5ad (with lzf compression option)
    frac = pd.DataFrame(
        [[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]],
        index=["s1", "s2", "s3"],
        columns=["A", "B"],
    )
    out_h5ad = tmp_path / "final.h5ad"
    create_h5ad_dataset(
        simulated_bulk_exp_file_path=staging,
        cell_fraction_file_path=frac,
        dataset_info="streamed",
        result_file_path=out_h5ad,
        compression="lzf",
    )
    loaded = ad.read_h5ad(out_h5ad)
    assert loaded.obs_names.tolist() == ["s1", "s2", "s3"]
    assert loaded.var_names.tolist() == ["g1", "g2", "g3"]
    assert loaded.X.dtype == np.float32
    np.testing.assert_allclose(loaded.X, staged_df.to_numpy())

    # Reordered + subset intersection streaming
    reordered_frac = frac.loc[["s3", "s1"], :]
    out_subset = tmp_path / "subset.h5ad"
    create_h5ad_dataset(
        simulated_bulk_exp_file_path=staging,
        cell_fraction_file_path=reordered_frac,
        dataset_info="subset",
        result_file_path=out_subset,
    )
    loaded_sub = ad.read_h5ad(out_subset)
    assert loaded_sub.obs_names.tolist() == ["s1", "s3"]
    np.testing.assert_allclose(loaded_sub.X, staged_df.loc[["s1", "s3"]].to_numpy())


def test_segment_sampling_has_finite_default_max_attempts():
    with pytest.raises(RuntimeError, match="after 100000 attempts"):
        segment_sampling(
            1,
            ["A", "B"],
            cell_prop_prior={"A": (0.9, 1.0), "B": (0.9, 1.0)},
            max_attempts=None,
            rng=np.random.default_rng(7),
        )


def test_vectorized_sampling_methods_and_negative_fractions():
    np.random.seed(123)
    cts = ["A", "B", "C", "D"]
    for fn in (seg_random_sampling, uni_random_sampling, sparse_random_sampling):
        df = fn(50, cts)
        assert df.shape == (50, 4)
        np.testing.assert_allclose(df.sum(axis=1), 1.0, atol=1e-3)
        assert (df >= 0).all().all()

    constrained = uni_random_sampling(20, ["A", "B"], fixed_range={"A": (20, 40), "B": (60, 80)})
    assert constrained.shape == (20, 2)
    np.testing.assert_allclose(constrained.sum(axis=1), 1.0, atol=1e-3)

    gen = object.__new__(SingleCellTypeGEPGenerator)
    gen.n_samples = 30
    neg = gen._generate_negative_fractions([f"neg_{i}" for i in range(30)], cts, len(cts))
    assert neg.shape == (30, 4)
    np.testing.assert_allclose(neg.sum(axis=1), 1.0, atol=1e-3)
    assert ((neg > 0).sum(axis=1) >= 2).all()


def test_worker_sampling_index_matches_sampling_behavior():
    cell_ids = [f"c{i}" for i in range(30)]
    obs_df = pd.DataFrame(
        {
            "cell_type": ["T"] * 30,
            "dataset_id": ["ds1"] * 15 + ["ds2"] * 15,
            "sample_id": ["p1"] * 15 + ["p2"] * 15,
        },
        index=cell_ids,
    )
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(30, 5))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2).astype(np.float32)
    distance_dict = {"T": (dist, cell_ids)}

    index = WorkerSamplingIndex(obs_df=obs_df, distance_dict=distance_dict)
    assert resolve_sampling_class(obs_df, "T", sampling_index=index) == ("T", "cell_type")

    np.random.seed(99)
    res_single = get_sample_id_with_neighbors(
        obs_df, 5, "T", 4, distance_dict, sep_by_patient=True, sampling_index=index
    )
    assert len(res_single) == 5
    assert all(len(group) == 4 for group in res_single)

    neighbor_indices = np.argsort(dist, axis=1)[:, :6].astype(np.int32)
    compact_dict = {"T": CompactNeighborData(neighbor_indices, cell_ids)}
    compact_index = WorkerSamplingIndex(obs_df=obs_df, distance_dict=compact_dict)
    assert compact_index.get_class_pool("cell_type", "T").full.matches_full_pool is True
    np.random.seed(99)
    res_compact = get_sample_id_with_neighbors(
        obs_df, 3, "T", 4, compact_dict, sampling_index=compact_index
    )
    assert len(res_compact) == 3
    assert all(len(group) == 4 for group in res_compact)


def test_vectorized_sct_aggregation_and_sample_noise():
    gen = object.__new__(BulkGEPGenerator)
    gen.sct_dataset_df = None
    gen.sct_dataset_reader = None
    gen.generated_sc_dataset_df = None
    gen.merged_sc_dataset_df = pd.DataFrame(
        [[100.0, 200.0, 300.0], [300.0, 400.0, 500.0], [500.0, 100.0, 0.0]],
        index=["c1", "c2", "c3"],
        columns=["g1", "g2", "g3"],
    )
    selected = pd.DataFrame(
        {
            "cell_type": ["A", "B"],
            "selected_cell_id": ["c1;c2", "c2;c3"],
            "n_cell": [2, 2],
        },
        index=["s1", "s2"],
    )
    out = gen._map_cell_id2exp(selected, gep_type="SCT", simu_method="ave")
    assert out.index.tolist() == ["s1", "s2"]
    np.testing.assert_allclose(out.sum(axis=1), 1e6, rtol=1e-4)

    noise = BulkGEPGenerator._sample_noise(n_samples=100, random_state=np.random.default_rng(5))
    assert noise.shape == (100,)
    assert np.isfinite(noise).all()
    assert (noise > 0).all()


def test_wide_dual_pca_matches_sklearn_full_svd():
    rng = np.random.default_rng(42)
    ref = rng.normal(size=(40, 400))
    sim = rng.normal(size=(25, 400))
    for n_components in (0.9, 8):
        sk = PCA(n_components=n_components, svd_solver="full", random_state=42).fit(ref)
        dual = _fit_wide_pca(ref, n_components)
        assert dual.n_components_ == sk.n_components_
        ref_sk = sk.transform(ref)
        ref_dual = dual.transform(ref)
        sim_sk = sk.transform(sim)
        sim_dual = dual.transform(sim)
        d_sk = np.linalg.norm(sim_sk - np.median(ref_sk, axis=0), axis=1)
        d_dual = np.linalg.norm(sim_dual - np.median(ref_dual, axis=0), axis=1)
        np.testing.assert_allclose(d_dual, d_sk, rtol=1e-9, atol=1e-9)


def test_packaging_metadata_and_cli_entrypoint():
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["description"].strip()
    assert project["scripts"]["simutme"] == "simutme.cli:main"
    assert not any(dep.startswith("scienceplots") for dep in project["dependencies"])
    assert any(dep.startswith("scienceplots") for dep in project["optional-dependencies"]["plot"])
    assert any(dep.startswith("anndata (>=") for dep in project["dependencies"])

    from simutme.cli import main as pkg_main

    spec = importlib.util.spec_from_file_location("shim_cli", repo_root / "src/main_simu_bulk.py")
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    assert shim.main is pkg_main


def test_phase3_workflow_package_layout_and_reexports():
    import simutme
    import simutme.workflow as workflow
    from simutme.workflow import (
        artifacts,
        config_helpers,
        pca_helpers,
        post_gep,
        reporting,
        workflow_config,
        workflow_legacy,
        workflow_mixed,
        workflow_sct,
    )

    src_simutme = Path(simutme.__file__).resolve().parent
    assert not list(src_simutme.glob("_workflow_*.py"))
    assert (src_simutme / "workflow" / "__init__.py").is_file()
    assert simutme._workflow_artifacts is artifacts
    assert simutme._workflow_config_helpers is config_helpers
    assert simutme._workflow_pca_helpers is pca_helpers
    assert simutme._workflow_post_gep is post_gep
    assert simutme._workflow_reporting is reporting
    assert workflow.SimuConfig is workflow_config.SimuConfig
    assert workflow._run_sct_simulation is workflow_sct._run_sct_simulation
    assert workflow.run_bulk_simulation is workflow_mixed.run_bulk_simulation
    assert workflow.get_gene_list_for_filtering is workflow_legacy.get_gene_list_for_filtering


def test_phase3_explicit_generators_do_not_mutate_global_rng():
    from simutme.simulation import aggregation, legacy_filtering, staging
    from simutme.simulation.sampling_seeds import stream_generator
    from simutme.simulation.simu_helper import get_sample_id_random
    from simutme.utility.pub_func import _prepare_class_sampling_tasks

    assert hasattr(aggregation, "aggregate_eager_bulk")
    assert hasattr(staging, "save_parallel_checkpoint")
    assert hasattr(legacy_filtering, "filter_simulated_geps")

    np.random.seed(2026)
    expected_next = np.random.random()

    np.random.seed(2026)
    cts = ["A", "B", "C", "D"]
    assert seg_random_sampling(10, cts, rng=stream_generator(7, 1)).equals(
        seg_random_sampling(10, cts, rng=stream_generator(7, 1))
    )
    assert uni_random_sampling(10, cts, rng=stream_generator(7, 2)).equals(
        uni_random_sampling(10, cts, rng=stream_generator(7, 2))
    )
    assert sparse_random_sampling(10, cts, rng=stream_generator(7, 3)).equals(
        sparse_random_sampling(10, cts, rng=stream_generator(7, 3))
    )

    obs = pd.DataFrame({"cell_type": ["T"] * 20}, index=[f"c{i}" for i in range(20)])
    assert get_sample_id_random(obs, 3, "T", 4, class_by="cell_type", rng=stream_generator(7, 4)) == (
        get_sample_id_random(obs, 3, "T", 4, class_by="cell_type", rng=stream_generator(7, 4))
    )
    tasks1, _ = _prepare_class_sampling_tasks(obs, "cell_type", max_cells_per_class=5, random_seed=11)
    tasks2, _ = _prepare_class_sampling_tasks(obs, "cell_type", max_cells_per_class=5, random_seed=11)
    assert tasks1[0][2] == tasks2[0][2]

    gen = object.__new__(SingleCellTypeGEPGenerator)
    gen.n_samples = 12
    assert gen._generate_negative_fractions(
        [f"n{i}" for i in range(12)], cts, 4, rng=stream_generator(7, 5)
    ).equals(
        gen._generate_negative_fractions(
            [f"n{i}" for i in range(12)], cts, 4, rng=stream_generator(7, 5)
        )
    )

    # Global np.random state must remain completely untouched
    assert np.random.random() == expected_next
