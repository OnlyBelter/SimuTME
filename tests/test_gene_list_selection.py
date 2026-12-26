import importlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from simutme.simulation.gene_list_selection import (
    PRESETS,
    resolve_gene_list_selection,
    select_and_renormalize_sct,
    selected_sct_imputed_version,
    selected_sct_path,
)
from simutme.workflow import _resolve_mixed_sct_dataset_path

workflow_module = importlib.import_module("simutme.workflow")
workflow_sct = importlib.import_module("simutme.workflow.workflow_sct")


def _write_screening_inputs(tmp_path: Path):
    genes = [
        "BASE",
        "MT-CO1",
        "RPLP0",
        "TCGA_OOD",
        "SCT_OOD",
        "HNSC_OOD",
        "PECAM1",
        "DEAD",
    ]
    cancer_types = [f"CANCER_{i}" for i in range(10)]
    cell_types = ["Cancer Cells", "Endothelial Cells", "CAFs"]

    sct_rows = []
    sct_labels = []
    for cell_type in cell_types:
        for sample_i in range(8):
            row = {
                "BASE": 700_000.0,
                "MT-CO1": 2_000.0,
                "RPLP0": 2_000.0,
                "TCGA_OOD": 100.0,
                "SCT_OOD": 20_000.0,
                "HNSC_OOD": 100.0,
                "PECAM1": 100.0,
                "DEAD": 0.0,
            }
            if cell_type == "Endothelial Cells":
                row["PECAM1"] = 20_000.0
            sct_rows.append([row[gene] for gene in genes])
            sct_labels.append(cell_type)

    sct_linear = np.asarray(sct_rows, dtype=np.float32)
    sct_log = np.log2(sct_linear + 1.0).astype(np.float32)
    sct_obs = pd.DataFrame(
        {
            cell_type: np.asarray(sct_labels) == cell_type
            for cell_type in cell_types
        },
        index=[f"sct_{i}" for i in range(len(sct_rows))],
    ).astype(np.uint8)
    sct_path = tmp_path / "sct.h5ad"
    ad.AnnData(
        X=sct_log,
        obs=sct_obs,
        var=pd.DataFrame(index=genes),
    ).write_h5ad(sct_path)

    tcga_rows = []
    sample_ids = []
    for cancer_i, cancer in enumerate(cancer_types):
        for sample_i in range(8):
            row = {
                "BASE": 700_000.0,
                "MT-CO1": 20_000.0,
                "RPLP0": 2_000.0,
                "TCGA_OOD": 20_000.0,
                "SCT_OOD": 100.0,
                "HNSC_OOD": 100.0,
                "PECAM1": 100.0,
                "DEAD": 0.0,
            }
            if cancer_i == 0:
                row["HNSC_OOD"] = 250_000.0
            if cancer_i == 1:
                row["PECAM1"] = 250_000.0
            tcga_rows.append([row[gene] for gene in genes] + [10.0])
            sample_ids.append(f"sample_{cancer_i}_{sample_i}")

    tcga_path = tmp_path / "tcga.csv"
    pd.DataFrame(
        tcga_rows,
        index=sample_ids,
        columns=genes + ["TCGA_ONLY"],
    ).to_csv(tcga_path)
    cancer_path = tmp_path / "cancer_types.csv"
    pd.DataFrame(
        {"cancer_type": [ct for ct in cancer_types for _ in range(8)]},
        index=sample_ids,
    ).to_csv(cancer_path)
    return sct_path, tcga_path, cancer_path, genes


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_resolve_gene_list_selection_accepts_supported_presets(preset):
    assert resolve_gene_list_selection(preset, "SCT_Test") == preset


def test_resolve_gene_list_selection_defaults_off_and_rejects_invalid_value():
    assert resolve_gene_list_selection(None, "SCT_Test") is None
    with pytest.raises(ValueError, match="Expected null or one of"):
        resolve_gene_list_selection("aggressive", "SCT_Test")


def test_selection_writes_preserved_raw_and_renormalized_derived_sct(tmp_path: Path):
    sct_path, tcga_path, cancer_path, genes = _write_screening_inputs(tmp_path)
    raw_before = ad.read_h5ad(sct_path)
    raw_values = raw_before.X.copy()
    raw_obs_names = raw_before.obs_names.tolist()

    output_path = selected_sct_path(sct_path, "balanced")
    output, metadata, reused = select_and_renormalize_sct(
        dataset_name="SCT_Test",
        source_sct_path=sct_path,
        tcga_reference_path=tcga_path,
        cancer_type_path=cancer_path,
        output_path=output_path,
        preset="balanced",
    )
    assert output == output_path
    assert reused is False
    assert output.is_file()
    assert metadata["selected_gene_count"] > 0

    selected = ad.read_h5ad(output)
    selected_genes = set(selected.var_names.astype(str))
    assert "MT-CO1" not in selected_genes
    assert "RPLP0" not in selected_genes
    assert "TCGA_OOD" not in selected_genes
    assert "SCT_OOD" not in selected_genes
    assert "HNSC_OOD" not in selected_genes
    assert "DEAD" not in selected_genes
    assert "PECAM1" in selected_genes
    assert selected.obs_names.tolist() == raw_obs_names
    audit = pd.read_csv(metadata["audit_path"])
    tcga_ood = audit.set_index("gene_name").loc["TCGA_OOD"]
    assert tcga_ood["decision_iteration"] >= 1
    assert bool(tcga_ood["criterion_pan_above_sct_envelope"])
    assert np.isfinite(tcga_ood["max_tcga_mean_tpm"])
    assert tcga_ood["sct_envelope_high_q95"] > 0
    blacklisted = audit.set_index("gene_name").loc["RPLP0"]
    assert blacklisted["decision_iteration"] == 0
    assert blacklisted["triggered_criteria"] == "platform_blacklist"
    assert pd.isna(blacklisted["max_tcga_mean_tpm"])
    base = audit.set_index("gene_name").loc["BASE"]
    assert base["decision_iteration"] >= 1
    assert "top_tcga_expression" in metadata["gene_audit_report_paths"]

    selected_linear = np.maximum(np.exp2(selected.X.astype(np.float32)) - 1.0, 0.0)
    assert np.allclose(selected_linear.sum(axis=1), 1e6, rtol=1e-5, atol=1.0)

    raw_after = ad.read_h5ad(sct_path)
    assert raw_after.var_names.tolist() == genes
    np.testing.assert_array_equal(raw_after.X, raw_values)

    _, cached_metadata, reused = select_and_renormalize_sct(
        dataset_name="SCT_Test",
        source_sct_path=sct_path,
        tcga_reference_path=tcga_path,
        cancer_type_path=cancer_path,
        output_path=output_path,
        preset="balanced",
    )
    assert reused is True
    assert cached_metadata == metadata


def test_selection_preserves_explicit_protected_genes_and_reports_gmt_rankings(tmp_path: Path):
    sct_path, tcga_path, cancer_path, _ = _write_screening_inputs(tmp_path)
    gmt_path = tmp_path / "pathways.gmt"
    gmt_path.write_text(
        "HIGH_COVERAGE\tdesc\tTCGA_OOD\tHNSC_OOD\tBASE\n"
        "SECOND_PATHWAY\tdesc\tTCGA_OOD\tSCT_OOD\n",
        encoding="utf-8",
    )
    output_path = selected_sct_path(sct_path, "balanced")

    output, metadata, reused = select_and_renormalize_sct(
        dataset_name="SCT_Protected",
        source_sct_path=sct_path,
        tcga_reference_path=tcga_path,
        cancer_type_path=cancer_path,
        output_path=output_path,
        preset="balanced",
        additional_protected_genes=["DEAD", "MT-CO1", "UNAVAILABLE"],
        public_gene_set_files={"toy_pathways": gmt_path},
        audit_top_n=5,
    )

    assert not reused
    selected = ad.read_h5ad(output)
    selected_genes = set(selected.var_names.astype(str))
    assert {"DEAD", "MT-CO1"}.issubset(selected_genes)
    assert "RPLP0" not in selected_genes
    assert "UNAVAILABLE" in metadata["unavailable_protected_genes"]

    audit = pd.read_csv(metadata["audit_path"]).set_index("gene_name")
    assert bool(audit.loc["DEAD", "protected_rescued"])
    assert bool(audit.loc["DEAD", "criterion_dead"])
    assert audit.loc["DEAD", "decision_iteration"] >= 1
    assert np.isfinite(audit.loc["DEAD", "max_tcga_mean_tpm"])
    assert bool(audit.loc["MT-CO1", "protected_rescued"])
    assert bool(audit.loc["MT-CO1", "criterion_platform_blacklist"])
    pathway_path = Path(metadata["gene_audit_report_paths"]["top_pathway_toy_pathways"])
    top_pathway = pd.read_csv(pathway_path)
    assert "TCGA_OOD" in top_pathway["gene_name"].tolist()
    assert not set(top_pathway["gene_name"]) & {"DEAD", "MT-CO1"}
    expression_path = Path(
        metadata["gene_audit_report_paths"]["top_tcga_expression"]
    )
    assert "pathway_membership_count_toy_pathways" in pd.read_csv(
        expression_path
    ).columns

    with gmt_path.open("a", encoding="utf-8") as handle:
        handle.write("THIRD_PATHWAY\tdesc\tTCGA_OOD\n")
    _, refreshed_metadata, reused = select_and_renormalize_sct(
        dataset_name="SCT_Protected",
        source_sct_path=sct_path,
        tcga_reference_path=tcga_path,
        cancer_type_path=cancer_path,
        output_path=output_path,
        preset="balanced",
        additional_protected_genes=["DEAD", "MT-CO1", "UNAVAILABLE"],
        public_gene_set_files={"toy_pathways": gmt_path},
        audit_top_n=5,
    )
    assert not reused
    refreshed_audit = pd.read_csv(refreshed_metadata["audit_path"]).set_index("gene_name")
    assert refreshed_audit.loc["TCGA_OOD", "pathway_membership_count_toy_pathways"] == 3

def test_selection_fails_when_reference_file_is_missing(tmp_path: Path):
    sct_path, _, cancer_path, _ = _write_screening_inputs(tmp_path)
    with pytest.raises(FileNotFoundError, match="TCGA expression reference"):
        select_and_renormalize_sct(
            dataset_name="SCT_Test",
            source_sct_path=sct_path,
            tcga_reference_path=tmp_path / "missing.csv",
            cancer_type_path=cancer_path,
            output_path=selected_sct_path(sct_path, "balanced"),
            preset="balanced",
        )


def test_mixed_resolver_requires_generated_selected_version(tmp_path: Path):
    raw_path = tmp_path / "sct.h5ad"
    selected_path = selected_sct_path(raw_path, "balanced")
    selected_path.write_text("selected", encoding="utf-8")
    config = type("Config", (), {})()
    config._dataset_definitions = {
        "SCT_Test": {
            "dataset_type": "SCT",
            "gene_list_selection": "balanced",
            "apply_sorted_bulk_imputation": False,
        },
        "Mixed_Test": {"dataset_type": "Mixed"},
    }
    config._dataset_order = ["SCT_Test", "Mixed_Test"]
    config._generated_sct_outputs = {
        "SCT_Test": {
            "original": raw_path,
            "sorted_bulk_imputed": None,
            "gene_list_balanced": selected_path,
        }
    }

    resolved = _resolve_mixed_sct_dataset_path(
        dataset_name="Mixed_Test",
        params={
            "sct_reference": {
                "source_type": "generated_dataset",
                "dataset_name": "SCT_Test",
                "version": "gene_list_balanced",
            }
        },
        config=config,
    )
    assert resolved == selected_path

    with pytest.raises(ValueError, match="was not generated"):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={
                "sct_reference": {
                    "source_type": "generated_dataset",
                    "dataset_name": "SCT_Test",
                    "version": selected_sct_imputed_version("balanced"),
                }
            },
            config=config,
        )


@pytest.mark.parametrize("apply_imputation", [False, True])
def test_sct_post_step_registers_selected_version_before_mixed(
    tmp_path, monkeypatch, apply_imputation
):
    tcga_path = tmp_path / "tcga.csv"
    pd.DataFrame({"GENE": [1.0]}, index=["sample_1"]).to_csv(tcga_path)
    cancer_path = tmp_path / "cancer_types.csv"
    pd.DataFrame({"cancer_type": ["CANCER_1"]}, index=["sample_1"]).to_csv(
        cancer_path
    )

    events = []

    class FakeSCTGenerator:
        def __init__(self, **kwargs):
            self.dataset_name = kwargs["bulk_dataset_name"]
            self.generated_bulk_gep_fp = (
                tmp_path / f"{self.dataset_name}_original.h5ad"
            )

        def generate_samples(self, **kwargs):
            events.append("generated")
            self.generated_bulk_gep_fp.write_text("raw", encoding="utf-8")

    selected_path = tmp_path / "SCT_Test_gene_list_balanced.h5ad"

    def fake_select(**kwargs):
        events.append("selected")
        selected_path.write_text("selected", encoding="utf-8")
        return selected_path, {"selected_gene_count": 1}, False

    def fake_imputation(**kwargs):
        source = Path(kwargs["generated_sct_fp"])
        event = "imputed_selected" if "gene_list_balanced" in source.stem else "imputed_raw"
        events.append(event)
        output = source.with_name(f"{source.stem}_sorted_bulk_imputed.h5ad")
        output.write_text(event, encoding="utf-8")
        return output

    monkeypatch.setattr(
        workflow_module, "SingleCellTypeGEPGenerator", FakeSCTGenerator
    )
    monkeypatch.setattr(
        workflow_sct,
        "_resolve_selected_subtypes_by_cell_type",
        lambda **kwargs: {},
    )
    monkeypatch.setattr(
        workflow_sct,
        "select_and_renormalize_sct",
        fake_select,
    )
    monkeypatch.setattr(
        workflow_module,
        "_run_sample_diversity_for_sct_dataset",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        workflow_sct,
        "_publish_sct_manifest",
        lambda **kwargs: tmp_path / "dataset_manifest.json",
    )
    monkeypatch.setattr(
        workflow_module,
        "_run_sorted_bulk_imputation_for_sct_dataset",
        fake_imputation,
    )

    config = type("Config", (), {})()
    config.gep_filtering_reference_file = tcga_path
    config.tcga_merged_tpm_file_path = tcga_path
    config.tcga2cancer_type_file_path = cancer_path
    config.sorted_bulk_imputation_seed = 1
    config.cell_type2subtypes = {"T": ["T"]}
    config.sc_dataset_ids = ["dataset_1"]
    config.merged_sc_dataset_file_path = tmp_path / "merged_sc.h5ad"
    config.output_types = ["T"]
    config.n_base_seed = 42
    config.run_sample_diversity_analysis = False
    config.sorted_bulk_imputation_output_suffix = "_sorted_bulk_imputed"
    config._generated_sct_outputs = {}

    output = workflow_sct._run_sct_simulation(
        dataset_name="SCT_Test",
        params={
            "dataset_type": "SCT",
            "gene_list_selection": "balanced",
            "sampling_method_gep": "random",
            "n_samples": 1,
            "apply_sorted_bulk_imputation": apply_imputation,
            "run_sample_diversity_analysis": False,
        },
        config=config,
        n_base=30,
        n_sc_datasets=1,
        simu_bulk_dir=tmp_path,
        resolved_stratify="none",
    )

    expected_events = ["generated", "selected"]
    if apply_imputation:
        expected_events.extend(["imputed_raw", "imputed_selected"])
    assert events == expected_events
    if apply_imputation:
        selected_imputed = selected_path.with_name(
            f"{selected_path.stem}_sorted_bulk_imputed.h5ad"
        )
        assert output == str(selected_imputed)
        assert (
            config._generated_sct_outputs["SCT_Test"]
            ["gene_list_balanced_sorted_bulk_imputed"]
            == selected_imputed
        )
        assert config._generated_sct_outputs["SCT_Test"]["sorted_bulk_imputed"].is_file()
    else:
        assert output == str(selected_path)
    assert config._generated_sct_outputs["SCT_Test"]["original"].is_file()
    assert (
        config._generated_sct_outputs["SCT_Test"]["gene_list_balanced"]
        == selected_path
    )
