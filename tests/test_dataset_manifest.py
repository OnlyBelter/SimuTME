from pathlib import Path
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from simutme.workflow.dataset_manifest import (
    cleanup_successful_staging,
    publish_dataset_manifest,
    validate_completed_manifest,
)
from simutme.simulation.simulator import BulkGEPGenerator


def _write_tiny_artifacts(tmp_path: Path):
    output_root = tmp_path / "output"
    result_dir = output_root / "Mixed_Test"
    result_dir.mkdir(parents=True)
    h5ad_path = output_root / "mixed.h5ad"
    fractions = pd.DataFrame(
        {"Cancer Cells": [0.7, 0.4], "CAFs": [0.3, 0.6]},
        index=["s1", "s2"],
    )
    ad.AnnData(
        X=np.ones((2, 2), dtype=np.float32),
        obs=fractions,
        var=pd.DataFrame(index=["G1", "G2"]),
        uns={"cell_types": ["Cancer Cells", "CAFs"]},
    ).write_h5ad(h5ad_path)
    fraction_path = output_root / "fractions.csv"
    fractions.to_csv(fraction_path)
    map_path = output_root / "sampled_cells.csv"
    pd.DataFrame({"selected_cell_id": ["c1", "c2"]}, index=["s1", "s2"]).to_csv(map_path)
    return output_root, result_dir, h5ad_path, fraction_path, map_path


def test_manifest_records_semantic_artifacts_and_validates_cached_outputs(tmp_path: Path):
    output_root, result_dir, h5ad_path, fraction_path, map_path = _write_tiny_artifacts(tmp_path)
    manifest_path = publish_dataset_manifest(
        result_dir=result_dir,
        output_root=output_root,
        dataset_name="Mixed_Test",
        dataset_type="Mixed",
        artifacts={
            "mixed_bulk_primary": h5ad_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": map_path,
        },
        metadata={"source_sct_version": "gene_list_balanced"},
    )

    assert validate_completed_manifest(
        manifest_path,
        output_root=output_root,
        required_roles={
            "mixed_bulk_primary": h5ad_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": map_path,
        },
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifacts"]["mixed_bulk_primary"]["ordered_gene_hash"]
    assert manifest["simutme_version"]
    assert manifest["sample_count"] == 2
    assert manifest["gene_count"] == 2
    assert manifest["ordered_gene_hash"]
    assert manifest["ordered_sample_hash"]
    assert manifest["cell_types"] == ["Cancer Cells", "CAFs"]


def test_success_cleanup_removes_only_named_staging_and_checkpoint(tmp_path: Path):
    output_root, result_dir, h5ad_path, fraction_path, map_path = _write_tiny_artifacts(tmp_path)
    manifest_path = publish_dataset_manifest(
        result_dir=result_dir,
        output_root=output_root,
        dataset_name="Mixed_Test",
        dataset_type="Mixed",
        artifacts={
            "mixed_bulk_primary": h5ad_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": map_path,
        },
        metadata={},
    )
    staging = output_root / "mixed.staging.h5"
    staging.write_bytes(b"intermediate")
    checkpoint = result_dir / "parallel_candidate_checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")

    removed = cleanup_successful_staging(
        manifest_path=manifest_path,
        staging_paths=[staging],
        keep_intermediates=False,
        checkpoint_paths=[checkpoint],
    )

    assert str(staging) in removed
    assert not staging.exists()
    assert not checkpoint.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["staging_cleanup"]["status"] == "cleaned"


def test_cleanup_retains_intermediates_when_requested(tmp_path: Path):
    output_root, result_dir, h5ad_path, fraction_path, map_path = _write_tiny_artifacts(tmp_path)
    manifest_path = publish_dataset_manifest(
        result_dir=result_dir,
        output_root=output_root,
        dataset_name="Mixed_Test",
        dataset_type="Mixed",
        artifacts={
            "mixed_bulk_primary": h5ad_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": map_path,
        },
        metadata={},
    )
    staging = output_root / "mixed.staging.h5"
    staging.write_bytes(b"intermediate")

    cleanup_successful_staging(
        manifest_path=manifest_path,
        staging_paths=[staging],
        keep_intermediates=True,
    )

    assert staging.is_file()


def test_parallel_generator_accepts_completed_manifest_without_staging(tmp_path: Path):
    output_root, result_dir, h5ad_path, fraction_path, map_path = _write_tiny_artifacts(tmp_path)
    summary_path = result_dir / "mixed_dataset_summary.json"
    qc_path = result_dir / "mixed_qc_report.json"
    qc_genes_path = result_dir / "mixed_qc_gene_metrics.csv"
    filtering_path = result_dir / "filtering_metadata.json"
    for path in (summary_path, qc_path, qc_genes_path, filtering_path):
        path.write_text("{}", encoding="utf-8")
    publish_dataset_manifest(
        result_dir=result_dir,
        output_root=output_root,
        dataset_name="Mixed_Test",
        dataset_type="Mixed",
        artifacts={
            "mixed_bulk_primary": h5ad_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": map_path,
            "mixed_summary": summary_path,
            "mixed_qc_report": qc_path,
            "mixed_qc_gene_metrics": qc_genes_path,
            "filtering_metadata": filtering_path,
        },
        metadata={},
    )
    fake_generator = SimpleNamespace(
        filtering_space=SimpleNamespace(result_dir=result_dir, additional_artifacts=[]),
        generated_bulk_gep_fp=h5ad_path,
        generated_cell_fraction_fp=fraction_path,
        sampled_sc_cell_id_file_path=map_path,
        simu_bulk_dir=output_root,
    )

    assert BulkGEPGenerator._completed_mixed_manifest_is_valid(fake_generator)
