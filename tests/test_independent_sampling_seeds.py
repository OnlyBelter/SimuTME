import json
import os
import subprocess
import sys
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import simutme.simulation.sampling_seeds as sampling_seeds
import simutme.simulation.simulator as simulator
from simutme.simulation.all_cell_neighbors import AllCellNeighborSampler
from simutme.simulation.sampling import generate_cell_fraction
from simutme.simulation.sampling_seeds import resolve_dataset_seed, stream_words
from simutme.simulation.simu_helper import DatasetType, sample_random, sample_with_neighbors
from simutme.simulation.simulator import BulkGEPGenerator, GEPGenerationConfig
from simutme.simulation.simulator_sct import SingleCellTypeGEPGenerator
from simutme.utility import read_expression_staging_df
from simutme import workflow
from tests.test_parallel_candidates import setup_parallel


@pytest.fixture
def serial_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(simulator, "_candidate_batch_size", lambda *args: 5)
    source = tmp_path / "sct.h5ad"
    ad.AnnData(
        X=np.log2(np.array([[1., 9., 4.], [3., 7., 8.],
                            [8., 2., 6.], [9., 1., 3.]]) + 1),
        obs=pd.DataFrame({"A": [1., 1., 0., 0.], "B": [0., 0., 1., 1.]},
                         index=["a1", "a2", "b1", "b2"]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    ).write_h5ad(source)

    def create(name, seed=None, method="segment"):
        generator = BulkGEPGenerator(
            simu_bulk_dir=tmp_path / name,
            merged_sc_dataset_file_path=None,
            sct_dataset_file_path=source,
            cell_type2subtype={"A": ["A"], "B": ["B"]},
            sc_dataset_ids=[],
            bulk_dataset_name=name,
            check_basic_info=False,
            total_rna_coefficient={"A": 1., "B": 1.},
            subtype_col_name="cell_type",
            output_types=["A", "B"],
            mixed_sct_loading_mode="eager",
        )
        config = GEPGenerationConfig(
            n_samples=12,
            sampling_method_prop=method,
            filtering=False,
            mixed_serial_seed=seed,
            dirichlet_sampling_seed=13 if method == "dirichlet" else None,
            dirichlet_alpha={"A": 0.7, "B": 1.2} if method == "dirichlet" else None,
        )
        return generator, config

    return create


def _outputs(generator):
    return [
        read_expression_staging_df(generator._expression_intermediate_fp()),
        pd.read_csv(generator.generated_cell_fraction_fp, index_col=0),
        pd.read_csv(generator.sampled_sc_cell_id_file_path, index_col=0),
    ]


def test_segment_accepts_numpy_generator():
    def draw():
        return generate_cell_fraction(
            sampling_method="segment",
            n_cell_frac=8,
            cell_type2subtype={"A": ["A"], "B": ["B"]},
            rng=np.random.default_rng(42),
        )

    assert_frame_equal(draw(), draw())


def test_sct_selection_accepts_numpy_generator():
    obs = pd.DataFrame({"ct": ["A"] * 3}, index=["a1", "a2", "a3"])
    tasks = pd.DataFrame({"cell_type": ["A"] * 5, "class_by": ["ct"] * 5, "n_cell": [1] * 5})

    def draw():
        return sample_random(
            tasks, obs, False, DatasetType.SCT, 1, 1,
            rng=np.random.default_rng(42),
        )

    assert draw() == draw()


def test_serial_explicit_seed_reproduces_independent_streams(serial_factory):
    first, first_config = serial_factory("first", 41)
    second, second_config = serial_factory("second", 41)
    changed, changed_config = serial_factory("changed", 42)
    first.generate_gep(first_config)
    second.generate_gep(second_config)
    changed.generate_gep(changed_config)

    for left, right in zip(_outputs(first), _outputs(second)):
        assert_frame_equal(left, right)
    assert not _outputs(first)[1].equals(_outputs(changed)[1])
    metadata = json.loads(first.generated_bulk_gep_fp.with_suffix(".sampling-seed.json").read_text())
    assert metadata["seed"] == 41
    assert metadata["source"] == "configured"


def test_automatic_seeds_are_recorded_per_dataset(serial_factory, monkeypatch):
    seeds = iter([10001, 10002])
    monkeypatch.setattr(sampling_seeds.secrets, "randbits", lambda _: next(seeds))
    first, first_config = serial_factory("auto1")
    second, second_config = serial_factory("auto2")
    first.generate_gep(first_config)
    second.generate_gep(second_config)
    assert first.serial_sampling_seed_metadata["seed"] == 10001
    assert second.serial_sampling_seed_metadata["seed"] == 10002
    assert first.serial_sampling_seed_metadata["source"] == "automatic"
    assert not _outputs(first)[1].equals(_outputs(second)[1])


def test_dirichlet_fractions_and_sct_selection_use_separate_seeds(serial_factory):
    first, first_config = serial_factory("dirichlet1", 21, "dirichlet")
    second, second_config = serial_factory("dirichlet2", 22, "dirichlet")
    first.generate_gep(first_config)
    second.generate_gep(second_config)
    first_outputs, second_outputs = _outputs(first), _outputs(second)
    assert_frame_equal(first_outputs[1], second_outputs[1])
    assert not first_outputs[2].equals(second_outputs[2])


def test_serial_noise_is_reproducible(serial_factory):
    first, first_config = serial_factory("noise1", 17)
    second, second_config = serial_factory("noise2", 17)
    first_config.add_noise = second_config.add_noise = True
    first_config.noise_params = second_config.noise_params = (0.25, 100)
    first.generate_gep(first_config)
    second.generate_gep(second_config)
    for left, right in zip(_outputs(first), _outputs(second)):
        assert_frame_equal(left, right)


@pytest.mark.parametrize("method", ["segment", "dirichlet"])
def test_serial_resume_matches_uninterrupted(serial_factory, monkeypatch, method):
    baseline, baseline_config = serial_factory("baseline", 19, method)
    baseline.generate_gep(baseline_config)
    interrupted, interrupted_config = serial_factory("resumed", 19, method)
    original = interrupted._save_simulated_bulk_gep
    calls = 0

    def stop_after_two_batches(*args, **kwargs):
        nonlocal calls
        original(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(interrupted, "_save_simulated_bulk_gep", stop_after_two_batches)
    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted.generate_gep(interrupted_config)
    resumed, resumed_config = serial_factory("resumed", 19, method)
    resumed.generate_gep(resumed_config)
    for expected, actual in zip(_outputs(baseline), _outputs(resumed)):
        assert_frame_equal(expected, actual)


def test_serial_subgroup_resume_matches_uninterrupted(setup_parallel, monkeypatch):
    options = {"workers": 0, "method": "median_gep", "n_subgroup": 2}
    baseline, baseline_config = setup_parallel("serial-baseline", **options)
    baseline_config.mixed_serial_seed = 19
    baseline.generate_gep(baseline_config)

    interrupted, interrupted_config = setup_parallel("serial-resumed", **options)
    interrupted_config.mixed_serial_seed = 19
    original = interrupted_config.filtering_space.filter

    def stop_before_third_batch(*args, **kwargs):
        if kwargs.get("batch_id") == 2:
            raise RuntimeError("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(interrupted_config.filtering_space, "filter", stop_before_third_batch)
    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted.generate_gep(interrupted_config)
    resumed, resumed_config = setup_parallel("serial-resumed", **options)
    resumed_config.mixed_serial_seed = 19
    resumed.generate_gep(resumed_config)
    for expected, actual in zip(_outputs(baseline), _outputs(resumed)):
        assert_frame_equal(expected, actual)


def test_legacy_partial_artifacts_are_preserved(serial_factory):
    generator, config = serial_factory("legacy", 3)
    generator.generated_bulk_gep_csv_fp.write_text("sample,gene\nold,1\n")
    before = generator.generated_bulk_gep_csv_fp.read_bytes()
    with pytest.raises(ValueError, match="no sampling seed metadata"):
        generator.generate_gep(config)
    assert generator.generated_bulk_gep_csv_fp.read_bytes() == before
    assert not generator.generated_bulk_gep_fp.with_suffix(".sampling-seed.json").exists()


def test_incomplete_seeded_batch_is_preserved(serial_factory, monkeypatch):
    generator, config = serial_factory("incomplete", 7)
    original = generator._save_simulated_bulk_gep

    def interrupt_during_save(*args, **kwargs):
        original(*args, **kwargs)
        generator.sampled_sc_cell_id_file_path.unlink()
        raise RuntimeError("interrupted")

    monkeypatch.setattr(generator, "_save_simulated_bulk_gep", interrupt_during_save)
    with pytest.raises(RuntimeError, match="interrupted"):
        generator.generate_gep(config)
    before = generator.generated_bulk_gep_staging_fp.read_bytes()
    resumed, resumed_config = serial_factory("incomplete", 7)
    with pytest.raises(ValueError, match="Incomplete serial simulation artifacts"):
        resumed.generate_gep(resumed_config)
    assert generator.generated_bulk_gep_staging_fp.read_bytes() == before


def test_seed_provenance_rejects_changed_input_or_seed(tmp_path):
    path = tmp_path / "seed.json"
    partial = tmp_path / "partial.csv"
    initial = resolve_dataset_seed(path, 4, {"input": "a"}, [partial])
    partial.write_text("kept")
    assert resolve_dataset_seed(path, None, {"input": "a"}, [partial]) == initial
    for seed, settings in ((5, {"input": "a"}), (4, {"input": "b"})):
        with pytest.raises(ValueError, match="seed or settings differ"):
            resolve_dataset_seed(path, seed, settings, [partial])
    assert partial.read_text() == "kept"


def test_balanced_pool_is_stable_across_python_hash_seeds():
    script = (
        "from tests.test_stratify_by_dataset_balanced_quota import _make_obs, _make_generator; "
        "print(','.join(_make_generator('balanced_quota', 123)"
        "._stratify_obs_by_dataset_balanced_quota(_make_obs()).index))"
    )
    outputs = []
    for value in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=value, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, text=True, capture_output=True, check=True
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("seed", [-1, True, 1.5, "42"])
def test_invalid_serial_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="nonnegative integer"):
        GEPGenerationConfig(n_samples=1, filtering=False, mixed_serial_seed=seed)


def test_seed_settings_can_be_overridden_per_dataset():
    config = SimpleNamespace(mixed_serial_seed=42, sct_sampling_seed=123)
    assert workflow._resolve_dataset_override({"mixed_serial_seed": 43}, config, "mixed_serial_seed") == 43
    assert workflow._resolve_dataset_override({"sct_sampling_seed": None}, config, "sct_sampling_seed") is None
    assert workflow._resolve_dataset_override({}, config, "sct_sampling_seed") == 123


def test_mixed_summary_reads_seed_metadata(serial_factory):
    generator, config = serial_factory("summary", 71)
    generator.generate_gep(config)
    summary_path = workflow._build_mixed_dataset_summary(
        dataset_name="summary",
        generated_bulk_gep_fp=generator.generated_bulk_gep_fp,
        generated_cell_fraction_fp=generator.generated_cell_fraction_fp,
        gep_filtering=SimpleNamespace(enabled=False),
        gene_filtering=SimpleNamespace(
            enabled=False, correlation_reference_dataset=None, reference_variance_threshold=None,
        ),
        postprocess_outputs={},
    )
    summary = json.loads(summary_path.read_text())
    assert summary["mixed_serial_seed"] == 71
    assert summary["mixed_serial_seed_source"] == "configured"


def test_all_cell_seeded_anchors_are_chunk_independent():
    values = np.arange(100, dtype=np.float32).reshape(50, 2)
    obs = pd.DataFrame({"cell_type": ["A"] * 50}, index=[f"cell{i}" for i in range(50)])
    sampler = AllCellNeighborSampler(values, obs, "cell_type", "subtype")
    tasks = pd.DataFrame(
        {"cell_type": ["A"] * 12, "class_by": ["cell_type"] * 12, "n_cell": [3] * 12},
        index=[f"sample{i}" for i in range(12)],
    )
    seeds = {str(sample): stream_words(123, 1, i).tolist() for i, sample in enumerate(tasks.index)}
    full = sampler.sample(tasks, task_seeds=seeds)
    chunks = (
        sampler.sample(tasks.iloc[:4], task_seeds=seeds)
        + sampler.sample(tasks.iloc[4:], task_seeds=seeds)
    )
    assert full == chunks


@pytest.mark.parametrize("scheme", ["single_anchor", "two_half_anchor"])
def test_precomputed_neighbor_workers_use_task_seeds(scheme):
    values = np.arange(12, dtype=np.float32).reshape(6, 2)
    ids = [f"cell{i}" for i in range(len(values))]
    obs = pd.DataFrame({"cell_type": ["A"] * len(values)}, index=ids)
    distances = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
    tasks = pd.DataFrame(
        {"cell_type": ["A"] * 6, "class_by": ["cell_type"] * 6, "n_cell": [2] * 6},
        index=[f"sample{i}" for i in range(6)],
    )
    seeds = {str(sample): stream_words(9, 1, i).tolist() for i, sample in enumerate(tasks.index)}
    first = sample_with_neighbors(
        tasks, obs, {"A": (distances, ids)}, 1,
        task_seeds=seeds, neighbor_sampling_scheme=scheme,
    )
    second = sample_with_neighbors(
        tasks, obs, {"A": (distances, ids)}, 2,
        task_seeds=seeds, neighbor_sampling_scheme=scheme,
    )
    assert first == second


def test_auto_subtype_selection_is_stable_per_profile():
    generator = object.__new__(SingleCellTypeGEPGenerator)
    generator.selected_subtypes_by_cell_type = {"A": "auto"}
    generator.cell_type2subtype = {"A": ["a", "b"]}
    generator.cell_type_col_name = "cell_type"
    generator.subtype_col_name = "subtype"
    generator.sct_sampling_seed_metadata = {"seed": 55}
    rows = pd.DataFrame({"A": [1.] * 10}, index=[f"sample{i}" for i in range(10)])
    generator._sct_sample_ordinals = {sample: i for i, sample in enumerate(rows.index)}
    full = generator._add_auto_sampling_task_overrides(rows).attrs["sampling_task_overrides"]
    split = generator._add_auto_sampling_task_overrides(rows.iloc[4:]).attrs["sampling_task_overrides"]
    assert all(full[sample] == value for sample, value in split.items())


@pytest.fixture
def sct_factory(tmp_path):
    source = tmp_path / "source.h5ad"
    source.write_bytes(b"source")
    obs = pd.DataFrame({"cell_type": ["A"] * 20}, index=[f"cell{i}" for i in range(20)])
    values = np.column_stack((np.arange(20) + 1, np.arange(20)[::-1] + 1)).astype(np.float32)

    def create(name):
        output = tmp_path / name
        output.mkdir(exist_ok=True)
        generator = object.__new__(SingleCellTypeGEPGenerator)
        generator.generated_bulk_gep_fp = output / "sct.h5ad"
        generator.generated_bulk_gep_csv_fp = output / "sct.csv"
        generator.generated_cell_fraction_fp = output / "fractions.csv"
        generator.sampled_sc_cell_id_file_path = output / "selected.csv"
        generator.ref_neighbor_counter_fp = output / "neighbors.csv"
        generator.merged_sc_fp = source
        generator.merged_sc_dataset = ad.AnnData(X=values, obs=obs)
        generator.merged_sc_dataset_obs = obs
        generator.merged_sc_dataset_df = pd.DataFrame(values, index=obs.index, columns=["g1", "g2"])
        generator.cell_type2subtype = {"A": ["A"]}
        generator.cell_type_used = ["A"]
        generator.cell_subtype_used = []
        generator.selected_subtypes_by_cell_type = {}
        generator.sc_dataset_used = []
        generator.cancer_cell_dataset_ids = None
        generator.non_cancer_cell_dataset_ids = None
        generator.stratify_by_dataset = "none"
        generator.stratify_seed = 123
        generator.zero_ratio_threshold = 0.97
        generator.cell_type_col_name = "cell_type"
        generator.subtype_col_name = "subtype"
        generator.bulk_dataset_name = name
        generator.cell_distance_dict = {}
        generator.total_rna_coefficient = None
        generator.generated_bulk_gep_counter = 0
        generator.ref_neighbor_counter = {}
        generator._prepare_gene_expression = lambda _: None
        generator._load_sc_data_for_generation = lambda _: (obs, ["g1", "g2"], "merged_sc_dataset")
        generator._get_filtered_obs_for_chunk = lambda *args: obs
        generator._finalize_dataset = lambda **kwargs: generator.generated_bulk_gep_fp.touch()
        return generator

    return create


def _generate_sct(generator, seed):
    generator.generate_samples(
        n_sample_each_cell_type=1010,
        n_base_for_positive_samples=[2, 3],
        n_base_seed=42,
        sampling_method="n_neighbors",
        max_cells_per_cell_type="all",
        sct_sampling_seed=seed,
    )


def test_sct_seeded_profiles_and_resume_match(sct_factory, monkeypatch):
    baseline = sct_factory("baseline_sct")
    _generate_sct(baseline, 77)
    interrupted = sct_factory("resumed_sct")
    original = interrupted._save_chunk_results
    calls = 0

    def stop_after_first_chunk(*args, **kwargs):
        nonlocal calls
        original(*args, **kwargs)
        calls += 1
        if calls == 1:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(interrupted, "_save_chunk_results", stop_after_first_chunk)
    with pytest.raises(RuntimeError, match="interrupted"):
        _generate_sct(interrupted, 77)
    resumed = sct_factory("resumed_sct")
    _generate_sct(resumed, 77)
    baseline_selected = pd.read_csv(baseline.sampled_sc_cell_id_file_path, index_col=0)
    resumed_selected = pd.read_csv(resumed.sampled_sc_cell_id_file_path, index_col=0)
    baseline_selected.index = resumed_selected.index
    assert_frame_equal(baseline_selected, resumed_selected)
    baseline_expression = read_expression_staging_df(baseline.generated_bulk_gep_staging_fp)
    resumed_expression = read_expression_staging_df(resumed.generated_bulk_gep_staging_fp)
    baseline_expression.index = resumed_expression.index
    assert_frame_equal(baseline_expression, resumed_expression)
    metadata = json.loads(resumed.generated_bulk_gep_fp.with_suffix(".sampling-seed.json").read_text())
    assert metadata["seed"] == 77
    assert metadata["source"] == "configured"
    assert len(metadata["sample_fractions_sha256"]) == 64


def test_sct_auto_seeds_and_legacy_output(sct_factory, monkeypatch):
    values = iter([501, 502])
    monkeypatch.setattr(sampling_seeds.secrets, "randbits", lambda _: next(values))
    first = sct_factory("auto_sct1")
    second = sct_factory("auto_sct2")
    _generate_sct(first, None)
    _generate_sct(second, None)
    assert first.sct_sampling_seed_metadata["seed"] == 501
    assert second.sct_sampling_seed_metadata["seed"] == 502
    assert first.sct_sampling_seed_metadata["source"] == "automatic"

    legacy = sct_factory("legacy_complete")
    legacy.generated_bulk_gep_fp.write_bytes(b"existing")
    _generate_sct(legacy, None)
    assert legacy.generated_bulk_gep_fp.read_bytes() == b"existing"
    assert not legacy.generated_bulk_gep_fp.with_suffix(".sampling-seed.json").exists()


def test_sct_legacy_partial_is_preserved(sct_factory):
    legacy = sct_factory("legacy_partial")
    legacy.generated_cell_fraction_fp.write_text("sample,A\nold,1\n")
    before = legacy.generated_cell_fraction_fp.read_bytes()
    with pytest.raises(ValueError, match="no sampling seed metadata"):
        _generate_sct(legacy, 4)
    assert legacy.generated_cell_fraction_fp.read_bytes() == before


def test_sct_resume_rejects_changed_fraction_data(sct_factory, monkeypatch):
    interrupted = sct_factory("changed_fractions")
    original = interrupted._save_chunk_results

    def stop_after_first_chunk(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(interrupted, "_save_chunk_results", stop_after_first_chunk)
    with pytest.raises(RuntimeError, match="interrupted"):
        _generate_sct(interrupted, 77)
    fractions = interrupted.generated_cell_fraction_fp
    with fractions.open("a", encoding="utf-8") as handle:
        handle.write("unexpected,1\n")
    before = fractions.read_bytes()
    resumed = sct_factory("changed_fractions")
    with pytest.raises(ValueError, match="fraction data differs"):
        _generate_sct(resumed, 77)
    assert fractions.read_bytes() == before
