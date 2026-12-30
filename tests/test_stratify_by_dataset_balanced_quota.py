import sys
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pytest  # noqa: F401
except ModuleNotFoundError:
    # Direct-run mode: pytest not available; run the __main__ block only.
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simutme.workflow import SimuConfig, _resolve_stratify_by_dataset
from simutme.simulation.simulator import BulkGEPGenerator
from simutme.simulation.simulator_sct import SingleCellTypeGEPGenerator
from simutme.simulation.nneighbors_shared_memory import resolve_sampling_class


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _make_obs(n_ct1_ds1: int = 100,
              n_ct1_ds2: int = 10,
              n_ct2_ds1: int = 30,
              n_ct2_ds2: int = 60,
              n_ct3_ds1: int = 5,
              n_ct3_ds2: int = 5) -> pd.DataFrame:
    """Construct a minimal obs DataFrame for stratification testing.

    Three cell types, two datasets with intentionally imbalanced counts.
    """
    rows = []
    for cell_type, ds, n in [
        ("CT1", "ds1", n_ct1_ds1),
        ("CT1", "ds2", n_ct1_ds2),
        ("CT2", "ds1", n_ct2_ds1),
        ("CT2", "ds2", n_ct2_ds2),
        ("CT3", "ds1", n_ct3_ds1),
        ("CT3", "ds2", n_ct3_ds2),
    ]:
        for i in range(n):
            rows.append({
                "cell_id": f"cell_{cell_type}_{ds}_{i}",
                "cell_type": cell_type,
                "cell_subtype": cell_type,
                "dataset_id": ds,
                "patient_id": f"{ds}_p{i % 3}",
            })
    df = pd.DataFrame(rows).set_index("cell_id")
    return df


def _make_generator(stratify_by_dataset: str = "balanced_quota",
                    stratify_seed: int = 123,
                    cell_type_col_name: str = "cell_type",
                    stratify_min_quota: int | None = None) -> BulkGEPGenerator:
    """Build a lightweight BulkGEPGenerator without invoking the merged h5ad loader.

    We only need the __init__ attributes used by the private stratify method.
    """
    allowed = {"none", "balanced_quota"}
    if stratify_by_dataset not in allowed:
        raise ValueError
    g = object.__new__(BulkGEPGenerator)
    g.stratify_by_dataset = stratify_by_dataset
    g.stratify_seed = int(stratify_seed)
    g.stratify_min_quota = stratify_min_quota
    g.cell_type_col_name = cell_type_col_name
    return g


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestStratifyByDatasetBalancedQuota:
    def test_balanced_quota_uses_min_per_dataset(self):
        obs = _make_obs()
        g = _make_generator("balanced_quota", 7)
        out = g._stratify_obs_by_dataset_balanced_quota(obs)

        # CT1: min(100,10)=10 per dataset, total 20
        # CT2: min(30,60)=30 per dataset, total 60
        # CT3: min(5,5)=5 per dataset, total 10
        ct1 = out[out["cell_type"] == "CT1"]
        ct2 = out[out["cell_type"] == "CT2"]
        ct3 = out[out["cell_type"] == "CT3"]

        assert ct1.groupby("dataset_id").size().tolist() == [10, 10]
        assert ct2.groupby("dataset_id").size().tolist() == [30, 30]
        assert ct3.groupby("dataset_id").size().tolist() == [5, 5]

        assert ct1.groupby("dataset_id").size().tolist() == [10, 10]
        assert len(out) == 20 + 60 + 10

    def test_balanced_quota_respects_min_quota_floor_with_tiny_dataset(self):
        obs = _make_obs(
            n_ct1_ds1=100, n_ct1_ds2=2,
            n_ct2_ds1=40, n_ct2_ds2=80,
            n_ct3_ds1=5, n_ct3_ds2=12,
        )
        g = _make_generator("balanced_quota", 7, stratify_min_quota=30)
        out = g._stratify_obs_by_dataset_balanced_quota(obs)

        # CT1: min=2 < floor=30 -> K=30; ds1 capped at 30, ds2 keeps all 2 (no duplicates)
        # CT2: min=40 >= floor=30 -> K=40; both datasets capped at 40
        # CT3: min=5 < floor=30 -> K=30; both datasets below K keep all cells (5 and 12)
        ct1 = out[out["cell_type"] == "CT1"]
        ct2 = out[out["cell_type"] == "CT2"]
        ct3 = out[out["cell_type"] == "CT3"]

        assert ct1.groupby("dataset_id").size().to_dict() == {"ds1": 30, "ds2": 2}
        assert ct2.groupby("dataset_id").size().to_dict() == {"ds1": 40, "ds2": 40}
        assert ct3.groupby("dataset_id").size().to_dict() == {"ds1": 5, "ds2": 12}
        assert out.index.is_unique
        assert len(out) == 32 + 80 + 17

    @pytest.mark.parametrize("bad_quota", [0, -1, True, "30", 30.5])
    def test_bulk_gep_init_rejects_bad_stratify_min_quota(self, bad_quota):
        tmp = Path('/tmp/simutme_test_stratify')
        tmp.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="stratify_min_quota"):
            BulkGEPGenerator(
                simu_bulk_dir=str(tmp),
                merged_sc_dataset_file_path=str(tmp / "x.h5ad"),
                sct_dataset_file_path=None,
                cell_type2subtype={"CT": ["CT"]},
                sc_dataset_ids=["ds1"],
                stratify_by_dataset="balanced_quota",
                stratify_min_quota=bad_quota,
                check_basic_info=False,
            )

    def test_workflow_sct_passes_n_base_as_stratify_min_quota(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        import simutme.workflow as wf_mod
        from simutme.workflow.workflow_config import ResolvedNBaseValues
        from simutme.workflow.workflow_sct import _run_sct_simulation

        captured = []

        class _FakeSCTGenerator:
            def __init__(self, **kwargs):
                captured.append(kwargs)
                self.generated_bulk_gep_fp = tmp_path / "already_exists.h5ad"
                self.generated_bulk_gep_fp.write_text("done", encoding="utf-8")

        monkeypatch.setattr(wf_mod, "SingleCellTypeGEPGenerator", _FakeSCTGenerator)
        monkeypatch.setattr(wf_mod, "_run_sample_diversity_for_sct_dataset", lambda **kwargs: None)

        cfg = SimpleNamespace(
            cell_type2subtypes={"CT": ["CT"]},
            sc_dataset_ids=["ds1", "ds2"],
            sorted_bulk_imputation_seed=123,
            merged_sc_dataset_file_path=tmp_path / "merged.h5ad",
            output_types=["CT"],
            n_base_seed=42,
            _generated_sct_outputs={},
        )
        params = {
            "dataset_type": "SCT",
            "n_samples": 10,
            "sampling_method_gep": "n_neighbors",
            "neighbor_sampling_scheme": "single_anchor",
        }

        _run_sct_simulation(
            dataset_name="SCT_scalar",
            params=params,
            config=cfg,
            n_base=30,
            n_sc_datasets=2,
            simu_bulk_dir=tmp_path,
            resolved_stratify="balanced_quota",
        )
        _run_sct_simulation(
            dataset_name="SCT_values",
            params=params,
            config=cfg,
            n_base=ResolvedNBaseValues(values=(30, 50, 65, 80, 100), seed=42),
            n_sc_datasets=2,
            simu_bulk_dir=tmp_path,
            resolved_stratify="balanced_quota",
        )

        assert captured[0]["stratify_min_quota"] == 30
        assert captured[1]["stratify_min_quota"] == 100

    def test_all_cell_sampler_balanced_quota_samples_from_all_cells_without_dropping(self):
        from simutme.simulation.all_cell_neighbors import AllCellNeighborSampler

        rows = []
        for ds, n in [("ds1", 200), ("ds2", 20), ("ds3", 2)]:
            for i in range(n):
                rows.append({
                    "cell_id": f"{ds}_cell_{i}",
                    "cell_type": "CT1",
                    "cell_subtype": "CT1",
                    "dataset_id": ds,
                })
        obs = pd.DataFrame(rows).set_index("cell_id")
        expr = np.arange(len(obs) * 4, dtype=np.float32).reshape(len(obs), 4)
        sampler = AllCellNeighborSampler(
            expr, obs, "cell_type", "cell_subtype",
            stratify_by_dataset="balanced_quota",
            stratify_min_quota=20,
        )

        n_draws = 600
        tasks = pd.DataFrame(
            {"cell_type": ["CT1"] * n_draws, "class_by": ["cell_type"] * n_draws, "n_cell": [1] * n_draws},
            index=[f"s_{i}" for i in range(n_draws)],
        )
        task_seeds = {f"s_{i}": [100 + i] for i in range(n_draws)}
        res_a = sampler.sample(tasks, minimum_n_base=1, task_seeds=task_seeds)
        res_b = sampler.sample(tasks, minimum_n_base=1, task_seeds=task_seeds)
        assert res_a == res_b

        chosen_ids = [r[0] for r in res_a]
        ds1_chosen = [cid for cid in chosen_ids if cid.startswith("ds1_")]
        ds2_chosen = [cid for cid in chosen_ids if cid.startswith("ds2_")]
        ds3_chosen = [cid for cid in chosen_ids if cid.startswith("ds3_")]

        # Expected weights: ds1=20, ds2=20, ds3=2 -> ~47.6%, ~47.6%, ~4.8% (NOT 90% ds1)
        assert abs(len(ds1_chosen) / n_draws - 20 / 42) < 0.08
        assert abs(len(ds2_chosen) / n_draws - 20 / 42) < 0.08
        assert len(ds3_chosen) > 0 and len(ds3_chosen) / n_draws < 0.12
        # Crucial: ds1 draws span well beyond K=20 (all 200 cells remain reachable)
        assert len(set(ds1_chosen)) > 100

        # Multi-cell neighbor query uses the full 222-cell pool cleanly without duplicates
        neighbor_tasks = pd.DataFrame(
            {"cell_type": ["CT1"] * 25, "class_by": ["cell_type"] * 25, "n_cell": [15] * 25},
            index=[f"nb_{i}" for i in range(25)],
        )
        nb_seeds = {f"nb_{i}": [900 + i] for i in range(25)}
        nb_res = sampler.sample(neighbor_tasks, minimum_n_base=1, task_seeds=nb_seeds)
        assert all(len(r) == 15 and len(set(r)) == 15 for r in nb_res)

    def test_shared_memory_neighbor_sampling_balanced_quota_single_and_two_half(self):
        from simutme.simulation.nneighbors_shared_memory import (
            CompactNeighborData,
            WorkerSamplingIndex,
            get_sample_id_with_neighbors,
        )

        rows = []
        for ds, n in [("ds1", 120), ("ds2", 10), ("ds3", 2)]:
            for i in range(n):
                rows.append({
                    "cell_id": f"{ds}_c{i}",
                    "cell_type": "CT1",
                    "cell_subtype": "CT1",
                    "dataset_id": ds,
                })
        obs = pd.DataFrame(rows).set_index("cell_id")
        n_total = len(obs)
        cell_ids = obs.index.tolist()
        # Deterministic neighbor indices where each cell's first neighbor is itself
        neighbor_idx = np.tile(np.arange(n_total, dtype=np.int32), (n_total, 1))
        for i in range(n_total):
            neighbor_idx[i] = np.roll(np.arange(n_total, dtype=np.int32), -i)

        compact_dict = {"CT1": CompactNeighborData(neighbor_idx[:, :10], cell_ids)}
        compact_index = WorkerSamplingIndex(obs_df=obs, distance_dict=compact_dict)
        rng = np.random.default_rng(42)
        ds1_anchors = []
        ds2_anchors = []
        for _ in range(400):
            chosen = get_sample_id_with_neighbors(
                obs_df=obs, n_samples=1, cell_type="CT1", n_base=1,
                distance_dict=compact_dict, class_by="cell_type",
                neighbor_sampling_scheme="single_anchor",
                sampling_index=compact_index, rng=rng,
                stratify_by_dataset="balanced_quota", stratify_min_quota=10,
            )
            if chosen[0].startswith("ds1_"):
                ds1_anchors.append(chosen[0])
            elif chosen[0].startswith("ds2_"):
                ds2_anchors.append(chosen[0])

        # Weights: ds1=10, ds2=10, ds3=2 -> ~45.5% each for ds1 and ds2
        assert abs(len(ds1_anchors) / 400 - 10 / 22) < 0.09
        assert abs(len(ds2_anchors) / 400 - 10 / 22) < 0.09
        # Draws span far beyond K=10 in ds1 (all 120 cells reachable)
        assert len(set(ds1_anchors)) > 50

        # Also verify two_half_anchor with full distance matrix
        coords = np.arange(n_total, dtype=np.float32)[:, None]
        dist_mat = np.abs(coords - coords.T)
        dist_dict = {"CT1": (dist_mat, cell_ids)}
        dist_index = WorkerSamplingIndex(obs_df=obs, distance_dict=dist_dict)
        two_half = get_sample_id_with_neighbors(
            obs_df=obs, n_samples=1, cell_type="CT1", n_base=6,
            distance_dict=dist_dict, class_by="cell_type",
            neighbor_sampling_scheme="two_half_anchor",
            sampling_index=dist_index, rng=np.random.default_rng(7),
            stratify_by_dataset="balanced_quota", stratify_min_quota=10,
        )
        assert len(two_half) == 6

    def test_sample_random_balanced_quota_samples_from_all_cells(self):
        from simutme.simulation.simu_helper import sample_random

        rows = []
        for ds, n in [("ds1", 150), ("ds2", 15), ("ds3", 2)]:
            for i in range(n):
                rows.append({
                    "cell_id": f"{ds}_r{i}",
                    "cell_type": "CT1",
                    "dataset_id": ds,
                })
        obs = pd.DataFrame(rows).set_index("cell_id")
        tasks = pd.DataFrame(
            {"cell_type": ["CT1"] * 300, "class_by": ["cell_type"] * 300, "n_cell": [5] * 300},
            index=[f"rnd_{i}" for i in range(300)],
        )
        res = sample_random(
            tasks, obs, sep_by_patient=False, sc_dataset="merged_sc_dataset",
            minimum_n_base=1, n_threads=1, rng=np.random.default_rng(11),
            stratify_by_dataset="balanced_quota", stratify_min_quota=15,
        )
        assert all(len(r) == 5 and len(set(r)) == 5 for r in res)
        flat = [cid for r in res for cid in r]
        ds1_hits = [cid for cid in flat if cid.startswith("ds1_")]
        ds2_hits = [cid for cid in flat if cid.startswith("ds2_")]
        # All 150 ds1 cells are reachable and ds1/ds2 share balanced representation
        assert len(set(ds1_hits)) > 100
        assert abs(len(ds1_hits) / len(flat) - len(ds2_hits) / len(flat)) < 0.12

    def test_get_info_retains_all_eligible_cells_under_balanced_quota(self, tmp_path):
        import anndata as ad

        rows = []
        for ds, n in [("ds1", 50), ("ds2", 5)]:
            for i in range(n):
                rows.append({
                    "cell_id": f"{ds}_cell_{i}",
                    "cell_type": "CT1",
                    "cell_subtype": "CT1",
                    "dataset_id": ds,
                })
        obs = pd.DataFrame(rows).set_index("cell_id")
        adata = ad.AnnData(
            X=np.ones((len(obs), 4), dtype=np.float32),
            obs=obs,
            var=pd.DataFrame(index=["g1", "g2", "g3", "g4"]),
        )
        h5ad_path = tmp_path / "merged.h5ad"
        adata.write_h5ad(h5ad_path)

        g = SingleCellTypeGEPGenerator(
            simu_bulk_dir=str(tmp_path / "out"),
            bulk_dataset_name="test_keep_all",
            merged_sc_dataset_file_path=str(h5ad_path),
            cell_type2subtype={"CT1": ["CT1"]},
            sc_dataset_ids=["ds1", "ds2"],
            cancer_cell_dataset_ids=None,
            non_cancer_cell_dataset_ids=None,
            stratify_by_dataset="balanced_quota",
            stratify_min_quota=10,
            subtype_col_name="cell_subtype",
            output_types=["CT1"],
            check_basic_info=False,
        )
        g.merged_sc_dataset_df = pd.DataFrame(
            np.ones((len(obs), 4), dtype=np.float32), index=obs.index, columns=["g1", "g2", "g3", "g4"]
        )
        g.get_info_in_merged_single_cell_dataset(check_zero_ratio=False)
        assert len(g.merged_sc_dataset_obs) == 55
        assert g.merged_sc_dataset_obs.groupby("dataset_id", observed=True).size().to_dict() == {
            "ds1": 50,
            "ds2": 5,
        }

    def test_stratify_helper_groups_by_output_types_including_subtypes(self):
        rows = []
        # Two Fibroblast subtypes with opposite dataset imbalances + two B-cell subtypes
        spec = [
            ("Fibroblasts", "CAFs", "ds1", 60),
            ("Fibroblasts", "CAFs", "ds2", 10),
            ("Fibroblasts", "Myofibroblasts", "ds1", 10),
            ("Fibroblasts", "Myofibroblasts", "ds2", 60),
            ("B Cells", "Non-plasma B cells", "ds1", 50),
            ("B Cells", "Non-plasma B cells", "ds2", 8),
            ("B Cells", "Plasma B cells", "ds1", 8),
            ("B Cells", "Plasma B cells", "ds2", 50),
            ("CD8 T", "CD8 T (GZMK high)", "ds1", 40),
            ("CD8 T", "CD8 T (GZMK high)", "ds2", 12),
            ("CD8 T", "CD8 T effector", "ds1", 12),
            ("CD8 T", "CD8 T effector", "ds2", 40),
            ("CD4 T", "CD4 T conv", "ds1", 30),
            ("CD4 T", "CD4 Treg", "ds1", 30),
            ("CD4 T", "CD4 T conv", "ds2", 10),
        ]
        for ct, st, ds, n in spec:
            for i in range(n):
                rows.append({
                    "cell_id": f"{st}_{ds}_{i}",
                    "cell_type": ct,
                    "cell_subtype": st,
                    "dataset_id": ds,
                })
        obs = pd.DataFrame(rows).set_index("cell_id")

        g = _make_generator("balanced_quota", 7, stratify_min_quota=15)
        g.subtype_col_name = "cell_subtype"
        g.cell_type_used = ["CD4 T"]
        g.cell_subtype_used = [
            "Non-plasma B cells", "Plasma B cells",
            "CD8 T (GZMK high)", "CD8 T effector",
            "CAFs", "Myofibroblasts",
        ]
        out = g._stratify_obs_by_dataset_balanced_quota(obs)

        # Each configured subtype is stratified independently with floor=15 (NOT lumped under parent):
        assert out[out["cell_subtype"] == "CAFs"].groupby("dataset_id").size().to_dict() == {"ds1": 15, "ds2": 10}
        assert out[out["cell_subtype"] == "Myofibroblasts"].groupby("dataset_id").size().to_dict() == {"ds1": 10, "ds2": 15}
        assert out[out["cell_subtype"] == "Non-plasma B cells"].groupby("dataset_id").size().to_dict() == {"ds1": 15, "ds2": 8}
        assert out[out["cell_subtype"] == "Plasma B cells"].groupby("dataset_id").size().to_dict() == {"ds1": 8, "ds2": 15}
        assert out[out["cell_subtype"] == "CD8 T (GZMK high)"].groupby("dataset_id").size().to_dict() == {"ds1": 15, "ds2": 12}
        assert out[out["cell_subtype"] == "CD8 T effector"].groupby("dataset_id").size().to_dict() == {"ds1": 12, "ds2": 15}
        # Parent-level output type CD4 T pools its subtypes together: ds1=60->15, ds2=10->10
        assert out[out["cell_type"] == "CD4 T"].groupby("dataset_id").size().to_dict() == {"ds1": 15, "ds2": 10}

    def test_balanced_quota_covers_all_16_output_types_including_subtypes(self, tmp_path):
        import anndata as ad
        from simutme.simulation.all_cell_neighbors import AllCellNeighborSampler
        from simutme.simulation.simu_helper import sample_random

        cell_type2subtype = {
            "B Cells": ["Non-plasma B cells", "Plasma B cells"],
            "CD4 T": ["CD4 T conv", "CD4 Treg"],
            "CD8 T": ["CD8 T (GZMK high)", "CD8 T effector"],
            "DC": ["mDC", "pDC"],
            "Endothelial Cells": ["Endothelial Cells"],
            "Cancer Cells": ["Cancer Cells"],
            "Fibroblasts": ["CAFs", "Myofibroblasts"],
            "Macrophages": ["Macrophages"],
            "Mast Cells": ["Mast Cells"],
            "NK": ["NK"],
            "Neutrophils": ["Neutrophils"],
            "Double-neg-like T": ["Double-neg-like T"],
            "Monocytes": ["Monocytes"],
        }
        output_types = [
            "Non-plasma B cells",
            "Plasma B cells",
            "CD4 T",
            "CD8 T (GZMK high)",
            "CD8 T effector",
            "DC",
            "Endothelial Cells",
            "Cancer Cells",
            "CAFs",
            "Myofibroblasts",
            "Macrophages",
            "Mast Cells",
            "NK",
            "Neutrophils",
            "Double-neg-like T",
            "Monocytes",
        ]

        # Build an imbalanced dataset (ds1=60 vs ds2=10) for every leaf subtype across all 16 output_types
        # Separate ds1 (around 0) and ds2 (around 1000) in expression space so each 5-cell neighbor group
        # stays within its anchor's dataset, directly reflecting anchor dataset proportions.
        rows = []
        expr_rows = []
        for parent, subtypes in cell_type2subtype.items():
            for st in subtypes:
                for ds, n, offset in [("ds1", 60, 0.0), ("ds2", 10, 1000.0)]:
                    for i in range(n):
                        rows.append({
                            "cell_id": f"{st}__{ds}__{i}",
                            "cell_type": parent,
                            "cell_subtype": st,
                            "dataset_id": ds,
                        })
                        expr_rows.append([offset + i * 0.1, offset + i * 0.2, offset, offset + 1.0])
        obs = pd.DataFrame(rows).set_index("cell_id")
        X = np.asarray(expr_rows, dtype=np.float32)
        h5ad_path = tmp_path / "merged_16types.h5ad"
        ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["g1", "g2", "g3", "g4"])).write_h5ad(h5ad_path)

        g = SingleCellTypeGEPGenerator(
            simu_bulk_dir=str(tmp_path / "out_16"),
            bulk_dataset_name="sct_16types",
            merged_sc_dataset_file_path=str(h5ad_path),
            cell_type2subtype=cell_type2subtype,
            sc_dataset_ids=["ds1", "ds2"],
            cancer_cell_dataset_ids=None,
            non_cancer_cell_dataset_ids=None,
            stratify_by_dataset="balanced_quota",
            stratify_min_quota=10,
            subtype_col_name="cell_subtype",
            output_types=output_types,
            check_basic_info=False,
        )
        g.merged_sc_dataset_df = pd.DataFrame(X, index=obs.index, columns=["g1", "g2", "g3", "g4"])
        g.get_info_in_merged_single_cell_dataset(check_zero_ratio=False)

        # All 16 output_types are preserved with all eligible cells retained
        assert set(g.merged_sc_dataset_obs["output_types"].unique()) == set(output_types)
        assert len(g.merged_sc_dataset_obs) == len(obs)

        # Build positive-sample tasks matching SingleCellTypeGEPGenerator._prepare_sampling_tasks
        n_per_type = 120
        n_base_sample = 5
        g.total_cell_number = n_base_sample
        frac_rows = []
        frac_index = []
        for ot in output_types:
            for k in range(n_per_type):
                row = {t: 0.0 for t in output_types}
                row[ot] = 1.0
                frac_rows.append(row)
                frac_index.append(f"{ot}__{k}")
        cell_frac = pd.DataFrame(frac_rows, index=frac_index)
        tasks = g._prepare_sampling_tasks(cell_frac)
        assert len(tasks) == len(output_types) * n_per_type

        # 1) AllCellNeighborSampler (n_neighbors + max_cells_per_cell_type="all")
        sampler = AllCellNeighborSampler(
            g.merged_sc_dataset.X,
            g.merged_sc_dataset_obs,
            g.cell_type_col_name,
            g.subtype_col_name,
            g.selected_subtypes_by_cell_type,
            stratify_by_dataset="balanced_quota",
            stratify_min_quota=10,
        )
        task_seeds = {sid: [5000 + idx] for idx, sid in enumerate(tasks.index)}
        results = sampler.sample(tasks, minimum_n_base=1, task_seeds=task_seeds)
        tasks_with_res = tasks.copy()
        tasks_with_res["chosen"] = results

        for ot in output_types:
            sub = tasks_with_res[tasks_with_res["cell_type"] == ot]
            assert len(sub) == n_per_type
            assert all(len(r) == n_base_sample and len(set(r)) == n_base_sample for r in sub["chosen"])
            ds1_samples = [r for r in sub["chosen"] if "__ds1__" in r[0]]
            ds2_samples = [r for r in sub["chosen"] if "__ds2__" in r[0]]
            # With balanced_quota (K=10 for subtypes, K=20 for 2-subtype parent types), ds1 and ds2 are 50/50
            assert abs(len(ds1_samples) / n_per_type - 0.5) < 0.14, f"{ot} ds1 ratio imbalanced"
            assert abs(len(ds2_samples) / n_per_type - 0.5) < 0.14, f"{ot} ds2 ratio imbalanced"
            # All 60 ds1 cells (or 120 for CD4 T / DC) remain reachable (well beyond K=10/20)
            ds1_unique_cells = {cid for r in ds1_samples for cid in r if "__ds1__" in cid}
            assert len(ds1_unique_cells) > 40, f"{ot} did not sample broadly from all ds1 cells"

        # 2) sample_random covers all 16 output_types including subtypes
        rand_results = sample_random(
            tasks,
            g.merged_sc_dataset_obs,
            sep_by_patient=False,
            sc_dataset="merged_sc_dataset",
            minimum_n_base=1,
            n_threads=1,
            rng=np.random.default_rng(19),
            stratify_by_dataset="balanced_quota",
            stratify_min_quota=10,
        )
        tasks_with_rand = tasks.copy()
        tasks_with_rand["chosen"] = rand_results
        for ot in output_types:
            sub = tasks_with_rand[tasks_with_rand["cell_type"] == ot]
            assert all(len(r) == n_base_sample and len(set(r)) == n_base_sample for r in sub["chosen"])
            flat = [cid for r in sub["chosen"] for cid in r]
            ds1_hits = [cid for cid in flat if "__ds1__" in cid]
            assert abs(len(ds1_hits) / len(flat) - 0.5) < 0.12, f"random {ot} ds1 ratio imbalanced"

    def test_none_mode_no_op(self):
        obs = _make_obs()
        g = _make_generator("none")
        out = g._stratify_obs_by_dataset_balanced_quota(obs)
        pd.testing.assert_frame_equal(out.sort_index(), obs.sort_index())

    def test_reproducibility_same_seed(self):
        obs = _make_obs()
        g1 = _make_generator("balanced_quota", 123)
        g2 = _make_generator("balanced_quota", 123)
        out1 = g1._stratify_obs_by_dataset_balanced_quota(obs)
        out2 = g2._stratify_obs_by_dataset_balanced_quota(obs)
        pd.testing.assert_index_equal(out1.sort_index().index, out2.sort_index().index)

    def test_different_seed_different_draw(self):
        obs = _make_obs(n_ct1_ds1=1000, n_ct1_ds2=200, n_ct2_ds1=300, n_ct2_ds2=600, n_ct3_ds1=20, n_ct3_ds2=20)
        g1 = _make_generator("balanced_quota", 1)
        g2 = _make_generator("balanced_quota", 2)
        # CT1 quota = min(1000,200) = 200 from each dataset.
        ct1_ds1_ids_a = g1._stratify_obs_by_dataset_balanced_quota(obs).query("cell_type=='CT1' and dataset_id=='ds1'").index
        ct1_ds1_ids_b = g2._stratify_obs_by_dataset_balanced_quota(obs).query("cell_type=='CT1' and dataset_id=='ds1'").index
        # With probability ~1 they differ across independent draws.
        assert set(ct1_ds1_ids_a) != set(ct1_ds1_ids_b)

    def test_bulk_gep_init_rejects_bad_enum(self):
        tmp = Path('/tmp/simutme_test_stratify')
        tmp.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError):
            BulkGEPGenerator(
                simu_bulk_dir=str(tmp),
                merged_sc_dataset_file_path=str(tmp / "x.h5ad"),
                sct_dataset_file_path=None,
                cell_type2subtype={"CT": ["CT"]},
                sc_dataset_ids=["ds1"],
                stratify_by_dataset="not_allowed",
                check_basic_info=False,
            )

    def test_single_cell_type_init_accepts_knobs(self):
        tmp = Path('/tmp/simutme_test_stratify_sct')
        tmp.mkdir(parents=True, exist_ok=True)
        # Check default: should instantiate without error (stratify defaults to none).
        g = SingleCellTypeGEPGenerator(
            simu_bulk_dir=str(tmp),
            bulk_dataset_name="dummy",
            merged_sc_dataset_file_path=str(tmp / "x.h5ad"),
            cell_type2subtype={"CT": ["CT"], "DC": ["pDC", "mDC"]},
            sc_dataset_ids=["ds1"],
            cancer_cell_dataset_ids=None,
            non_cancer_cell_dataset_ids=None,
            selected_subtypes_by_cell_type={"DC": ["pDC"]},
            subtype_col_name="cell_subtype",
            check_basic_info=False,
        )
        assert g.stratify_by_dataset == "none"
        assert g.selected_subtypes_by_cell_type == {"DC": ["pDC"]}

    def test_get_obs_for_type_applies_selected_subtypes_for_parent_cell_type(self):
        g = object.__new__(SingleCellTypeGEPGenerator)
        g.cell_subtype_used = []
        g.cell_type_col_name = "cell_type"
        g.subtype_col_name = "cell_subtype"
        g.selected_subtypes_by_cell_type = {"DC": ["pDC"]}
        g.merged_sc_dataset_obs = pd.DataFrame(
            [
                {"cell_type": "DC", "cell_subtype": "pDC", "dataset_id": "ds1"},
                {"cell_type": "DC", "cell_subtype": "mDC", "dataset_id": "ds1"},
                {"cell_type": "DC", "cell_subtype": "pDC", "dataset_id": "ds2"},
                {"cell_type": "B Cells", "cell_subtype": "B Cells", "dataset_id": "ds1"},
            ],
            index=["dc_p_1", "dc_m_1", "dc_p_2", "b_1"],
        )

        filtered = g._get_obs_for_type("DC", min_n=1, warn_n=5)

        assert filtered.index.tolist() == ["dc_p_1", "dc_p_2"]
        assert set(filtered["cell_type"]) == {"DC"}
        assert set(filtered["cell_subtype"]) == {"pDC"}

    def test_auto_sampling_overrides_are_applied_per_sample(self):
        g = object.__new__(SingleCellTypeGEPGenerator)
        g.cell_type_used = ["DC"]
        g.cell_subtype_used = []
        g.cell_type_col_name = "cell_type"
        g.subtype_col_name = "cell_subtype"
        g.selected_subtypes_by_cell_type = {"DC": "auto"}
        g.cell_type2subtype = {"DC": ["pDC", "mDC"]}
        g.total_cell_number = 2

        cell_frac = pd.DataFrame({"DC": [1.0, 1.0]}, index=["sample_1", "sample_2"])
        cell_frac.attrs["sampling_task_overrides"] = {
            "sample_1": ("pDC", "cell_subtype"),
            "sample_2": ("DC", "cell_type"),
        }

        tasks = g._prepare_sampling_tasks(cell_frac)

        assert tasks.loc["sample_1", "cell_type"] == "pDC"
        assert tasks.loc["sample_1", "class_by"] == "cell_subtype"
        assert tasks.loc["sample_2", "cell_type"] == "DC"
        assert tasks.loc["sample_2", "class_by"] == "cell_type"

    def test_prepare_sampling_tasks_skips_zero_count_cell_types(self):
        g = object.__new__(SingleCellTypeGEPGenerator)
        g.cell_subtype_used = []
        g.cell_type_col_name = "cell_type"
        g.subtype_col_name = "cell_subtype"
        g.total_cell_number = 30

        cell_frac = pd.DataFrame(
            {"Endothelial Cells": [1.0], "CD4 T": [0.0]},
            index=["sample_1"],
        )

        tasks = g._prepare_sampling_tasks(cell_frac)

        assert tasks["cell_type"].tolist() == ["Endothelial Cells"]
        assert tasks["n_cell"].tolist() == [30]

    def test_sampling_class_prefers_cell_type_column(self):
        obs = pd.DataFrame(
            [
                {"cell_type": "DC", "cell_subtype": "pDC"},
                {"cell_type": "DC", "cell_subtype": "mDC"},
            ]
        )

        assert resolve_sampling_class(obs, "DC") == ("DC", "cell_type")

    def test_sampling_class_falls_back_to_subtype_column(self):
        obs = pd.DataFrame(
            [
                {"cell_type": "CD4 T", "cell_subtype": "CD4 T conv"},
                {"cell_type": "CD4 T", "cell_subtype": "CD4 Treg"},
            ]
        )

        assert resolve_sampling_class(obs, "CD4 Treg") == ("CD4 Treg", "cell_subtype")

    def test_sampling_class_reports_missing_labels(self):
        obs = pd.DataFrame(
            [{"cell_type": "CD4 T", "cell_subtype": "CD4 T conv"}]
        )

        with pytest.raises(ValueError, match="cell_type or cell_subtype"):
            resolve_sampling_class(obs, "CD8 T")

    def test_resolve_stratify_default_none(self):
        # Construct a dataclass with just the required subset of SimuConfig fields.
        from dataclasses import dataclass
        @dataclass
        class _Cfg:
            stratify_by_dataset: str = "none"
        cfg = _Cfg()
        assert _resolve_stratify_by_dataset({}, cfg) == "none"
        assert _resolve_stratify_by_dataset({"stratify_by_dataset": "balanced_quota"}, cfg) == "balanced_quota"
        with pytest.raises(ValueError):
            _resolve_stratify_by_dataset({"stratify_by_dataset": "bad"}, cfg)
        # Global bad value
        cfg_bad = _Cfg(stratify_by_dataset="banana")
        with pytest.raises(ValueError):
            _resolve_stratify_by_dataset({}, cfg_bad)


if __name__ == "__main__":
    # Direct runner equivalent for environments without pytest.
    np.random.seed(0)
    failures: list[str] = []

    def check(name, cond):
        if cond:
            print(f"[PASS] {name}")
        else:
            failures.append(name)
            print(f"[FAIL] {name}")

    t = TestStratifyByDatasetBalancedQuota()
    # test_balanced_quota_uses_min_per_dataset
    obs = _make_obs()
    g = _make_generator("balanced_quota", 7)
    out = g._stratify_obs_by_dataset_balanced_quota(obs)
    ct1 = out[out["cell_type"] == "CT1"]
    ct2 = out[out["cell_type"] == "CT2"]
    ct3 = out[out["cell_type"] == "CT3"]
    check("quota per dataset: CT1 sizes [10,10]", ct1.groupby("dataset_id").size().tolist() == [10, 10])
    check("quota per dataset: CT2 sizes [30,30]", ct2.groupby("dataset_id").size().tolist() == [30, 30])
    check("quota per dataset: CT3 sizes [5,5]", ct3.groupby("dataset_id").size().tolist() == [5, 5])
    check("total stratified rows 90", len(out) == 90)

    # test_none_mode_no_op
    out_none = _make_generator("none")._stratify_obs_by_dataset_balanced_quota(obs)
    check("none mode is no-op", out_none.sort_index().equals(obs.sort_index()))

    # test_reproducibility_same_seed
    g1 = _make_generator("balanced_quota", 123)
    g2 = _make_generator("balanced_quota", 123)
    o1 = g1._stratify_obs_by_dataset_balanced_quota(obs).sort_index().index
    o2 = g2._stratify_obs_by_dataset_balanced_quota(obs).sort_index().index
    check("reproducibility same seed", list(o1) == list(o2))

    # test_different_seed_different_draw
    obs_big = _make_obs(1000, 200, 300, 600, 20, 20)
    ga = _make_generator("balanced_quota", 1)
    gb = _make_generator("balanced_quota", 2)
    oa = ga._stratify_obs_by_dataset_balanced_quota(obs_big).query("cell_type=='CT1' and dataset_id=='ds1'").index
    ob = gb._stratify_obs_by_dataset_balanced_quota(obs_big).query("cell_type=='CT1' and dataset_id=='ds1'").index
    check("different seed → different draw", set(oa) != set(ob))

    # BulkGEPGenerator enum guard
    try:
        BulkGEPGenerator(
            simu_bulk_dir="/tmp/simutme_strat_check",
            merged_sc_dataset_file_path="/tmp/simutme_strat_check/x.h5ad",
            sct_dataset_file_path=None,
            cell_type2subtype={"CT": ["CT"]},
            sc_dataset_ids=["ds1"],
            stratify_by_dataset="not_allowed",
            check_basic_info=False,
        )
        check("BulkGEP bad enum raises", False)
    except ValueError:
        check("BulkGEP bad enum raises", True)

    # SingleCellTypeGEPGenerator default none
    try:
        g = SingleCellTypeGEPGenerator(
            simu_bulk_dir="/tmp/simutme_strat_check2",
            bulk_dataset_name="dummy",
            merged_sc_dataset_file_path="/tmp/simutme_strat_check2/x.h5ad",
            cell_type2subtype={"CT": ["CT"]},
            sc_dataset_ids=["ds1"],
            cancer_cell_dataset_ids=None,
            non_cancer_cell_dataset_ids=None,
            check_basic_info=False,
        )
        check("SCT default stratify none", g.stratify_by_dataset == "none")
    except Exception as exc:
        print(f"SCT default init unexpected exc: {exc}")
        check("SCT default stratify none", False)

    # resolve_stratify_by_dataset tests via dataclass
    from dataclasses import dataclass
    @dataclass
    class _Cfg: stratify_by_dataset: str = "none"
    cfg = _Cfg()
    check("resolve default none", _resolve_stratify_by_dataset({}, cfg) == "none")
    check("resolve override balanced", _resolve_stratify_by_dataset({"stratify_by_dataset": "balanced_quota"}, cfg) == "balanced_quota")
    check("resolve override balanced_subsampled", _resolve_stratify_by_dataset({"stratify_by_dataset": "balanced_quota_subsampled"}, cfg) == "balanced_quota_subsampled")
    try:
        _resolve_stratify_by_dataset({"stratify_by_dataset": "bad"}, cfg); check("bad override raises", False)
    except ValueError: check("bad override raises", True)
    try:
        _resolve_stratify_by_dataset({}, _Cfg("banana")); check("bad global raises", False)
    except ValueError: check("bad global raises", True)

    if failures:
        print(f"\nFAILED {len(failures)} tests: {failures}")
        sys.exit(1)
    print("\nALL DIRECT TESTS PASSED")


def test_resolve_and_workflow_balanced_quota_subsampled(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import simutme.workflow.workflow_sct as workflow_sct

    cfg = SimpleNamespace(
        simu_bulk_dir=tmp_path,
        sc_dataset_ids=["ds1", "ds2"],
        cell_type2subtypes={"CT": ["CT"]},
        output_types=["CT"],
        sorted_bulk_imputation_seed=123,
        merged_sc_dataset_file_path=tmp_path / "sc.h5ad",
        stratify_by_dataset="none",
        n_base=30,
        n_base_seed=42,
        run_sample_diversity_analysis=False,
        _generated_sct_outputs={},
    )
    assert _resolve_stratify_by_dataset(
        {"stratify_by_dataset": "balanced_quota_subsampled"}, cfg
    ) == "balanced_quota_subsampled"

    # Reject unsupported modes before constructing the generator.
    for bad_params, pattern in [
        ({"sampling_method_gep": "random", "max_cells_per_cell_type": "all"}, "balanced_quota_subsampled"),
        ({"sampling_method_gep": "n_neighbors", "max_cells_per_cell_type": 5000}, "balanced_quota_subsampled"),
        ({"sampling_method_gep": "n_neighbors", "max_cells_per_cell_type": "all", "neighbor_sampling_scheme": "two_half_anchor"}, "single_anchor"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            workflow_sct._run_sct_simulation(
                "sct_bad", bad_params, cfg, 20, 2, tmp_path, "balanced_quota_subsampled"
            )

    # Verify workflow passes stratify_min_quota = 5 * max(n_base).
    captured = {}

    class _FakeGen:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.generated_bulk_gep_fp = tmp_path / "out.h5ad"
            self.generated_bulk_gep_fp.touch()

    monkeypatch.setattr(workflow_sct._wf(), "SingleCellTypeGEPGenerator", _FakeGen)
    workflow_sct._run_sct_simulation(
        "sct_ok",
        {"sampling_method_gep": "n_neighbors", "max_cells_per_cell_type": "all", "n_samples": 10},
        cfg,
        workflow_sct.ResolvedNBaseValues(values=(30, 50, 100), seed=42),
        2,
        tmp_path,
        "balanced_quota_subsampled",
    )
    assert captured["stratify_by_dataset"] == "balanced_quota_subsampled"
    assert captured["stratify_min_quota"] == 500
