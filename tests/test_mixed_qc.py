import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from simutme.simulation.mixed_qc import build_mixed_qc_report


def _write_qc_inputs(tmp_path: Path):
    rng = np.random.default_rng(4)
    genes = ["G1", "G2", "G3", "G4"]
    sample_ids = [f"mix_{i}" for i in range(40)]
    linear = rng.lognormal(mean=3.0, sigma=0.5, size=(40, len(genes))).astype(np.float32)
    normalized = linear / linear.sum(axis=1, keepdims=True) * 1e6
    logged = np.log2(normalized + 1.0).astype(np.float32)
    fractions = pd.DataFrame(
        {
            "Cancer Cells": np.linspace(0.2, 0.9, 40),
            "CAFs": np.linspace(0.8, 0.1, 40),
        },
        index=sample_ids,
    )
    h5ad_path = tmp_path / "mixed.h5ad"
    ad.AnnData(
        X=logged,
        obs=fractions.copy(),
        var=pd.DataFrame(index=genes),
    ).write_h5ad(h5ad_path)
    fraction_path = tmp_path / "fractions.csv"
    fractions.to_csv(fraction_path)

    reference_ids = [f"ref_{cancer}_{i}" for cancer in ("A", "B") for i in range(20)]
    reference = pd.DataFrame(
        rng.lognormal(mean=3.0, sigma=0.6, size=(40, len(genes))).astype(np.float32),
        index=reference_ids,
        columns=genes,
    )
    labels = pd.Series(
        [cancer for cancer in ("A", "B") for _ in range(20)],
        index=reference_ids,
    )
    return h5ad_path, fraction_path, reference, labels, genes


def test_mixed_qc_writes_alignment_metrics_and_advisory_status(tmp_path: Path):
    h5ad_path, fraction_path, reference, labels, genes = _write_qc_inputs(tmp_path)

    report = build_mixed_qc_report(
        dataset_name="Mixed_Test",
        bulk_h5ad_path=h5ad_path,
        cell_fraction_path=fraction_path,
        reference_linear=reference,
        reference_cancer_types=labels,
        selected_cancers=None,
        result_dir=tmp_path / "results",
        candidate_input_count=100,
        candidate_accepted_count=50,
        candidate_exported_count=40,
        warning_thresholds={
            "gene_mean_pearson_min": 0.99,
            "cancer_cells_below_0p05_max": 0.01,
        },
    )

    assert report["status"] == "review_required"
    assert report["candidate_filtering"]["acceptance_rate"] == 0.5
    assert report["candidate_filtering"]["exported_count"] == 40
    assert report["integrity"]["status"] == "passed"
    assert report["gene_count"] == len(genes)
    assert report["balanced_pca"]["status"] == "computed"
    assert set(report["gene_mean_alignment_by_cancer_type"]) == {"A", "B"}
    assert report["gene_mean_alignment_selected_reference_aggregate"][
        "cancer_type_count"
    ] == 2
    assert report["metrics"]["cell_type_summaries"]["CAFs"]["sample_count"] == 40
    assert "0.5" in report["metrics"]["cell_type_summaries"]["CAFs"]["quantiles"]
    assert any(warning["status"] == "warn" for warning in report["warnings"])
    assert (tmp_path / "results" / "mixed_qc_report.json").is_file()
    gene_metrics = pd.read_csv(tmp_path / "results" / "mixed_qc_gene_metrics.csv")
    assert gene_metrics["gene_name"].tolist() == genes
    assert gene_metrics["delta_mean_log2_cpm"].notna().all()
    assert "delta_mean_log2_cpm__A" in gene_metrics.columns
    assert "delta_mean_log2_cpm__B" in gene_metrics.columns


def test_mixed_qc_warns_and_continues_when_reference_lacks_final_genes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    h5ad_path, fraction_path, reference, labels, genes = _write_qc_inputs(tmp_path)
    reference = reference.drop(columns=["G4"])

    report = build_mixed_qc_report(
        dataset_name="Mixed_Test",
        bulk_h5ad_path=h5ad_path,
        cell_fraction_path=fraction_path,
        reference_linear=reference,
        reference_cancer_types=labels,
        selected_cancers=None,
        result_dir=tmp_path / "results",
    )

    assert report["reference_gene_alignment"] == {
        "status": "warn",
        "mixed_gene_count": len(genes),
        "shared_gene_count": len(genes) - 1,
        "missing_reference_gene_count": 1,
        "missing_reference_genes": ["G4"],
    }
    assert report["gene_mean_alignment_gene_count"] == len(genes) - 1
    assert report["balanced_pca"]["gene_count"] == len(genes) - 1
    assert report["warnings"][-1]["metric"] == "reference_gene_coverage"
    assert report["warnings"][-1]["missing_genes"] == ["G4"]
    assert "continuing with 3 shared genes" in caplog.text
    gene_metrics = pd.read_csv(tmp_path / "results" / "mixed_qc_gene_metrics.csv")
    assert gene_metrics["gene_name"].tolist() == genes[:-1]


def test_mixed_qc_auc_is_deterministic(tmp_path: Path):
    h5ad_path, fraction_path, reference, labels, _ = _write_qc_inputs(tmp_path)
    kwargs = dict(
        dataset_name="Mixed_Test",
        bulk_h5ad_path=h5ad_path,
        cell_fraction_path=fraction_path,
        reference_linear=reference,
        reference_cancer_types=labels,
        selected_cancers=["A"],
        result_dir=tmp_path / "results",
        random_seed=13,
    )

    first = build_mixed_qc_report(**kwargs)
    second = build_mixed_qc_report(**kwargs)

    assert first["metrics"]["balanced_pca_auc"] == second["metrics"]["balanced_pca_auc"]
    assert first["balanced_pca"]["reference_samples_by_cancer_type"] == {"A": 20}
    assert set(first["gene_mean_alignment_by_cancer_type"]) == {"A"}
    assert first["gene_mean_alignment_selected_reference_aggregate"][
        "cancer_type_count"
    ] == 1


def test_mixed_qc_rejects_misaligned_fraction_ids(tmp_path: Path):
    h5ad_path, fraction_path, reference, labels, _ = _write_qc_inputs(tmp_path)
    fractions = pd.read_csv(fraction_path, index_col=0)
    fractions.index = [f"wrong_{i}" for i in range(len(fractions))]
    fractions.to_csv(fraction_path)

    with pytest.raises(ValueError, match="sample IDs/order do not match"):
        build_mixed_qc_report(
            dataset_name="Mixed_Test",
            bulk_h5ad_path=h5ad_path,
            cell_fraction_path=fraction_path,
            reference_linear=reference,
            reference_cancer_types=labels,
            selected_cancers=None,
            result_dir=tmp_path / "results",
        )
