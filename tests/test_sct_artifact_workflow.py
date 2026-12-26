import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from simutme.workflow.dataset_manifest import validate_completed_manifest

workflow_sct = importlib.import_module("simutme.workflow.workflow_sct")


def _tiny_sct(path: Path) -> None:
    ad.AnnData(
        X=np.array([[1, 2], [2, 3], [4, 5], [5, 6]], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "B Cells": [1, 1, 0, 0],
                "Cancer Cells": [0, 0, 1, 1],
            },
            index=["s1", "s2", "s3", "s4"],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
        uns={"cell_types": ["B Cells", "Cancer Cells"]},
    ).write_h5ad(path)


def test_sct_sample_diversity_runs_configured_public_gene_set(tmp_path: Path):
    sct_path = tmp_path / "SCT_Test.h5ad"
    _tiny_sct(sct_path)
    gmt_path = tmp_path / "kegg.gmt"
    gmt_path.write_text(
        "PATHWAY_A\tdesc\tG1\nPATHWAY_B\tdesc\tG1\tG2\n",
        encoding="utf-8",
    )
    config = SimpleNamespace(
        run_sample_diversity_analysis=True,
        sample_diversity_gene_mode="all",
        sample_diversity_distance_metric="cosine",
        sample_diversity_n_top_genes=2,
        sample_diversity_min_samples_per_cell_type=2,
        sample_diversity_gene_list_path=None,
        merged_sc_dataset_file_path=None,
        public_gene_set_files={"kegg_legacy": gmt_path},
    )

    workflow_sct._run_sample_diversity_for_sct_dataset(
        dataset_name="SCT_Test",
        params={"run_sample_diversity_analysis": True},
        config=config,
        sct_dataset_file_path=sct_path,
        sct_artifact_version="gene_list_balanced",
    )

    result_root = tmp_path / "SCT_Test" / "sample_diversity"
    primary = pd.read_csv(result_root / "per_cell_type_distance.csv")
    public_dir = result_root / "public_gene_sets" / "kegg_legacy"
    public = pd.read_csv(public_dir / "per_cell_type_distance.csv")
    assert primary["gene_set_name"].unique().tolist() == ["primary_all"]
    assert public["gene_set_name"].unique().tolist() == ["kegg_legacy"]
    assert public["n_genes"].unique().tolist() == [2]
    assert public["sct_artifact_version"].unique().tolist() == ["gene_list_balanced"]
    assert (public_dir / "gene_list.csv").is_file()


def test_sct_manifest_lists_versions_and_cleans_staging(tmp_path: Path):
    output_root = tmp_path / "output"
    sct_dir = output_root / "generated_sct"
    sct_dir.mkdir(parents=True)
    result_dir = sct_dir / "SCT_Test"
    original = sct_dir / "sct_original.h5ad"
    selected = sct_dir / "sct_gene_list_balanced.h5ad"
    _tiny_sct(original)
    _tiny_sct(selected)
    fractions = sct_dir / "fractions.csv"
    pd.DataFrame(
        {"B Cells": [1, 1, 0, 0], "Cancer Cells": [0, 0, 1, 1]},
        index=["s1", "s2", "s3", "s4"],
    ).to_csv(fractions)
    sampled = sct_dir / "sampled_cells.csv"
    pd.DataFrame({"selected_cell_id": ["c1", "c2", "c3", "c4"]}, index=["s1", "s2", "s3", "s4"]).to_csv(sampled)
    stage = sct_dir / "sct_original.staging.h5"
    stage.write_bytes(b"staging")
    gene_list = selected.with_name("sct_gene_list_balanced.genes.txt")
    gene_list.write_text("G1\nG2\n", encoding="utf-8")
    audit = selected.with_name("sct_gene_list_balanced.audit.csv")
    audit.write_text("gene_name,selected\nG1,true\n", encoding="utf-8")
    metadata = selected.with_name("sct_gene_list_balanced.metadata.json")
    metadata.write_text(
        json.dumps({"gene_audit_report_paths": {}}),
        encoding="utf-8",
    )

    config = SimpleNamespace(
        simu_bulk_dir=output_root,
        n_base=30,
        n_base_seed=42,
        keep_intermediates=False,
    )
    generator = SimpleNamespace(
        generated_cell_fraction_fp=fractions,
        sampled_sc_cell_id_file_path=sampled,
        generated_bulk_gep_staging_fp=stage,
    )
    manifest_path = workflow_sct._publish_sct_manifest(
        dataset_name="SCT_Test",
        params={},
        config=config,
        generator=generator,
        generated_outputs={
            "original": original,
            "gene_list_balanced": selected,
            "sorted_bulk_imputed": None,
        },
        active_version="gene_list_balanced",
        active_sct_path=selected,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "sct:original" in manifest["artifacts"]
    assert "sct:gene_list_balanced" in manifest["artifacts"]
    assert manifest["metadata"]["active_sct_version"] == "gene_list_balanced"
    assert manifest["configuration_identity_hash"]
    assert manifest["expression_space"] == "log2(CPM+1)"
    assert manifest["sample_count"] == 4
    assert manifest["gene_count"] == 2
    assert not stage.exists()
    assert validate_completed_manifest(
        manifest_path,
        output_root=output_root,
        required_roles={
            "sct:original": original,
            "sct:gene_list_balanced": selected,
            "cell_fractions": fractions,
            "sampled_sct_cell_mapping": sampled,
        },
    )
