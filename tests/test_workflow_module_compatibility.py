from pathlib import Path

import simutme.workflow as workflow
from simutme import _workflow_artifacts, _workflow_pca_helpers


def test_extracted_helpers_remain_available_from_workflow():
    assert workflow._pca_batch_slices is _workflow_pca_helpers._pca_batch_slices
    assert workflow._build_filtered_h5ad_path is _workflow_artifacts._build_filtered_h5ad_path
    assert workflow._build_filtered_h5ad_path(
        Path("bulk.h5ad"), "high_corr_gene", None
    ) == Path("bulk_filtered_by_high_corr_gene.h5ad")


def test_post_gep_wrapper_uses_current_workflow_dependencies(monkeypatch):
    captured = {}

    def selector(**kwargs):
        return []

    def fake_filter(*args, **kwargs):
        captured.update(kwargs)
        return {"filtered_bulk_gep_file": "filtered.h5ad"}

    monkeypatch.setattr(workflow, "get_gene_list_filtered_by_quantile_range", selector)
    monkeypatch.setattr(workflow, "_filter_post_gep_quantiles", fake_filter)

    result = workflow._post_gep_gene_quantile_filter("bulk.h5ad", object(), object())

    assert result["filtered_bulk_gep_file"] == "filtered.h5ad"
    assert captured["quantile_selector"] is selector
    assert captured["read_gene_list"] is workflow._read_gene_list_file


def test_rebuild_wrapper_uses_current_artifact_collector(monkeypatch):
    captured = {}

    def collector(*args):
        return []

    def fake_rebuild(*args, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(workflow, "_post_gep_rebuild_artifacts", collector)
    monkeypatch.setattr(workflow, "_prepare_post_gep_rebuild", fake_rebuild)

    assert workflow._prepare_post_gep_quantile_rebuild(
        "dataset", "bulk.h5ad", object(), object()
    ) is None
    assert captured["collect_artifacts"] is collector


def test_artifact_wrapper_uses_current_filter_type(monkeypatch):
    captured = {}
    filter_type = object()

    def fake_collector(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(workflow, "FixedGeneFilter", filter_type)
    monkeypatch.setattr(workflow, "_collect_post_gep_rebuild_artifacts", fake_collector)

    assert workflow._post_gep_rebuild_artifacts("dataset", Path("bulk.h5ad"), object()) == []
    assert captured["fixed_filter_type"] is filter_type
