import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

from simutme.workflow.dataset_manifest import validate_completed_manifest

workflow_mixed = importlib.import_module("simutme.workflow.workflow_mixed")


def _write_inputs(tmp_path: Path):
    output_root = tmp_path / "output"
    result_dir = output_root / "Mixed_Test"
    result_dir.mkdir(parents=True)
    genes = ["G1", "G2", "G3"]
    sample_ids = [f"mix_{i}" for i in range(20)]
    rng = np.random.default_rng(7)
    linear = rng.lognormal(size=(20, len(genes))).astype(np.float32)
    linear = linear / linear.sum(axis=1, keepdims=True) * 1e6
    x = np.log2(linear + 1.0).astype(np.float32)
    fractions = pd.DataFrame(
        {
            "Cancer Cells": np.linspace(0.2, 0.8, len(sample_ids)),
            "CAFs": np.linspace(0.8, 0.2, len(sample_ids)),
        },
        index=sample_ids,
    )
    bulk_path = output_root / "mixed.h5ad"
    ad.AnnData(X=x, obs=fractions, var=pd.DataFrame(index=genes)).write_h5ad(bulk_path)
    fraction_path = output_root / "fractions.csv"
    fractions.to_csv(fraction_path)
    sampled_path = output_root / "sampled_sc_cell_id.csv"
    pd.DataFrame(
        {"selected_cell_id": [f"cell_{i}" for i in range(len(sample_ids))]},
        index=sample_ids,
    ).to_csv(sampled_path)
    mapping_path = output_root / "tcga_types.csv"
    reference_ids = [f"ref_{i}" for i in range(30)]
    pd.DataFrame(
        {"cancer_type": ["A"] * 15 + ["B"] * 15},
        index=reference_ids,
    ).to_csv(mapping_path)
    reference = pd.DataFrame(
        rng.lognormal(size=(30, len(genes))).astype(np.float32),
        index=reference_ids,
        columns=genes,
    )
    reference_path = output_root / "tcga_reference.csv"
    reference.to_csv(reference_path)
    return output_root, result_dir, bulk_path, fraction_path, sampled_path, mapping_path, reference


def _run_manifest_publication(
    tmp_path: Path,
    *,
    keep_intermediates: bool = False,
):
    (
        output_root,
        result_dir,
        bulk_path,
        fraction_path,
        sampled_path,
        mapping_path,
        reference,
    ) = _write_inputs(tmp_path)
    staging = output_root / "mixed.staging.h5"
    staging.write_bytes(b"staging")
    checkpoint = result_dir / "parallel_candidate_checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    (result_dir / "filtering_metadata.json").write_text("{}", encoding="utf-8")
    summary_path = result_dir / "mixed_dataset_summary.json"
    summary_path.write_text(json.dumps({"dataset_name": "Mixed_Test"}), encoding="utf-8")

    filtering_space = SimpleNamespace(
        reference_file=output_root / "tcga_reference.csv",
        output_reference_linear=reference,
        identity={"fixed_gene_hash": "fixed-hash"},
        gene_hash="fixed-hash",
        result_dir=result_dir,
        stats=lambda: {
            "gene_range_input_n_samples": 0,
            "gene_range_kept_n_samples": 0,
            "pc_distance_input_n_samples": 80,
            "pc_distance_kept_n_samples": 40,
        },
    )
    generator = SimpleNamespace(
        sct_dataset_file_path=output_root / "source_sct.h5ad",
        sampled_sc_cell_id_file_path=sampled_path,
        generated_bulk_gep_staging_fp=staging,
        parallel_worker_count=4,
        gep_filtering_input_n_samples=100,
        gep_filtering_kept_n_samples=40,
        gep_filtering_input_n_samples_by_cancer_type={"A": 50, "B": 50},
        gep_filtering_kept_n_samples_by_cancer_type={"A": 30, "B": 10},
    )
    generator.sct_dataset_file_path.write_text("source", encoding="utf-8")
    config = SimpleNamespace(
        simu_bulk_dir=output_root,
        tcga2cancer_type_file_path=mapping_path,
        keep_intermediates=keep_intermediates,
        mixed_qc_warning_thresholds={},
    )
    gep_params = SimpleNamespace(enabled=False, filtering_ref_types=None)
    gene_params = SimpleNamespace(reference_file=output_root / "tcga_reference.csv")

    qc_report, manifest_path = workflow_mixed._publish_mixed_qc_and_manifest(
        dataset_name="Mixed_Test",
        params={
            "sct_reference": {
                "source_type": "path",
                "file_path": str(generator.sct_dataset_file_path),
            }
        },
        config=config,
        gep_params=gep_params,
        gene_params=gene_params,
        filtering_space=filtering_space,
        bulk_generator=generator,
        generated_bulk_gep_fp=bulk_path,
        generated_cell_fraction_fp=fraction_path,
        mixed_result_dir=result_dir,
        summary_path=summary_path,
    )
    return (
        output_root,
        result_dir,
        staging,
        checkpoint,
        qc_report,
        manifest_path,
        bulk_path,
        fraction_path,
        sampled_path,
    )


def test_mixed_completion_publishes_qc_manifest_then_cleans_staging(tmp_path: Path):
    (
        output_root,
        result_dir,
        staging,
        checkpoint,
        qc_report,
        manifest_path,
        bulk_path,
        fraction_path,
        sampled_path,
    ) = _run_manifest_publication(tmp_path)

    assert qc_report["status"] == "review_required"
    gep_stage = qc_report["candidate_filtering"]["stages"]["gep_filtering"]
    assert gep_stage["acceptance_denominator"] == "input_count"
    assert gep_stage["acceptance_rate"] == 0.4
    assert gep_stage["by_cancer_type"]["A"]["acceptance_rate"] == 0.6
    assert (result_dir / "mixed_qc_gene_metrics.csv").is_file()
    assert not staging.exists()
    assert not checkpoint.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["metadata"]["source_sct_version"] == "original"
    assert validate_completed_manifest(
        manifest_path,
        output_root=output_root,
        required_roles={
            "mixed_bulk_primary": bulk_path,
            "cell_fractions": fraction_path,
            "sampled_sct_cell_mapping": sampled_path,
            "mixed_summary": result_dir / "mixed_dataset_summary.json",
        },
    )


def test_keep_intermediates_retains_successful_generation_files(tmp_path: Path):
    _, _, staging, checkpoint, _, manifest_path, *_ = _run_manifest_publication(
        tmp_path,
        keep_intermediates=True,
    )

    assert staging.is_file()
    assert checkpoint.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["staging_cleanup"]["status"] == "retained_by_config"
