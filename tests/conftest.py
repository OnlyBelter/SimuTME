from pathlib import Path

import pytest


_LEGACY_WORKFLOW_FIXTURE_MODULES = {
    "test_correlation_first_filtering.py",
    "test_dirichlet_alpha_estimation.py",
    "test_parallel_candidates.py",
    "test_reference_variance_filtering.py",
    "test_segment_prediction_caps.py",
    "test_statistics_mode.py",
    "test_stratify_by_dataset_balanced_quota.py",
}


@pytest.fixture(autouse=True)
def isolate_legacy_workflow_tests_from_artifact_finalizers(request, monkeypatch):
    """Keep older workflow unit tests focused on their mocked behavior."""
    if request.node.path.name not in _LEGACY_WORKFLOW_FIXTURE_MODULES:
        return

    from simutme.workflow import workflow_mixed, workflow_sct

    monkeypatch.setattr(
        workflow_mixed,
        "_publish_mixed_qc_and_manifest",
        lambda **kwargs: ({}, Path("dataset_manifest.json")),
    )
    monkeypatch.setattr(
        workflow_sct,
        "_publish_sct_manifest",
        lambda **kwargs: Path("dataset_manifest.json"),
    )
