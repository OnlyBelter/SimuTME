from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import simutme.workflow as workflow
from simutme.simulation.filtering import normalize_selected
from simutme.simulation.gene_list_selection import PLATFORM_BLACKLIST_PATTERN
from tests.test_correlation_first_filtering import gep_params, workflow_case


BLACKLIST_GENES = [
    "MT-CO1",
    "RPL13",
    "RPS18",
    "MRPL1",
    "HBA1",
    "MALAT1",
    "EEF1A1",
    "ACTB",
]
KEEP_GENES = ["G1", "G2", "G3"]


def _write_blacklist_fixture(tmp_path: Path):
    genes = BLACKLIST_GENES + KEEP_GENES
    sct_linear = np.array(
        [
            # CT1: low T1 mass (~18%)
            [30_000, 30_000, 30_000, 10_000, 10_000, 30_000, 20_000, 20_000, 500_000, 220_000, 100_000],
            # CT2: high T1 mass (~64%)
            [40_000, 160_000, 160_000, 10_000, 10_000, 200_000, 30_000, 30_000, 60_000, 200_000, 100_000],
        ],
        dtype=np.float64,
    )
    sct_log = np.log2(sct_linear + 1.0).astype(np.float32)
    sct_path = tmp_path / "sct_original.h5ad"
    ad.AnnData(
        X=sct_log,
        obs=pd.DataFrame(
            {"CT1": [1.0, 0.0], "CT2": [0.0, 1.0]},
            index=["sct_0", "sct_1"],
        ),
        var=pd.DataFrame(index=genes),
    ).write_h5ad(sct_path)

    ref_linear = pd.DataFrame(
        [
            [200_000, 30_000, 30_000, 5_000, 1_000, 1.0, 10_000, 10_000, 400_000, 223_999, 90_000],
            [220_000, 25_000, 25_000, 5_000, 1_000, 2.0, 10_000, 10_000, 300_000, 303_998, 100_000],
            [180_000, 35_000, 35_000, 5_000, 1_000, 3.0, 10_000, 10_000, 500_000, 123_997, 110_000],
        ],
        index=["tcga_1", "tcga_2", "tcga_3"],
        columns=genes,
        dtype=np.float64,
    )
    ref_path = tmp_path / "tcga_ref.csv"
    ref_linear.to_csv(ref_path)
    return sct_path, ref_path, sct_linear, ref_linear


def test_exclude_platform_blacklist_config_validation(workflow_case):
    config, params, _, _ = workflow_case
    assert config.exclude_platform_blacklist is False

    default_gene = workflow._resolve_gene_filtering_params("target", params, config)
    assert default_gene.exclude_platform_blacklist is False

    config.exclude_platform_blacklist = True
    inherited_gene = workflow._resolve_gene_filtering_params("target", params, config)
    assert inherited_gene.exclude_platform_blacklist is True

    override_params = {**params, "exclude_platform_blacklist": False}
    overridden_gene = workflow._resolve_gene_filtering_params(
        "target", override_params, config
    )
    assert overridden_gene.exclude_platform_blacklist is False

    for bad_value in ("true", 1, None):
        with pytest.raises(ValueError, match="exclude_platform_blacklist"):
            workflow._resolve_gene_filtering_params(
                "target",
                {**params, "exclude_platform_blacklist": bad_value},
                config,
            )


def test_prepare_fixed_gene_filter_excludes_platform_blacklist_and_renormalizes_tpm(
    workflow_case, tmp_path
):
    config, params, _, _ = workflow_case
    sct_path, ref_path, _, ref_linear = _write_blacklist_fixture(tmp_path)

    supplied = tmp_path / "supplied_with_blacklist.csv"
    pd.DataFrame({"gene_name": ["MALAT1", "MT-CO1", "G1", "G2", "G3"]}).to_csv(
        supplied, index=False
    )
    base_params = {
        **params,
        "gep_filtering": True,
        "gene_filtering": True,
        "gene_filtering_high_corr_gene_file": str(supplied),
        "gene_filtering_reference_variance_threshold": 0.0,
    }

    # Default (False) keeps blacklisted genes and omits new identity keys.
    gene_off = workflow._resolve_gene_filtering_params(
        "target", {**base_params, "exclude_platform_blacklist": False}, config
    )
    space_off = workflow._prepare_fixed_gene_filter(
        "target",
        str(sct_path),
        ["CT1", "CT2"],
        gep_params(reference_file=str(ref_path)),
        gene_off,
        config,
        tmp_path / "off",
    )
    assert "MALAT1" in space_off.filtering_genes
    assert "MT-CO1" in space_off.filtering_genes
    assert "exclude_platform_blacklist" not in space_off.identity
    assert "exclude_platform_blacklist" not in space_off.pca_identity

    # Enabled (True) removes all T1 genes and renormalizes TCGA to 1e6 linear TPM
    # BEFORE variance filtering and GEP-level PCA reference construction.
    gene_on = workflow._resolve_gene_filtering_params(
        "target", {**base_params, "exclude_platform_blacklist": True}, config
    )
    space_on = workflow._prepare_fixed_gene_filter(
        "target",
        str(sct_path),
        ["CT1", "CT2"],
        gep_params(reference_file=str(ref_path)),
        gene_on,
        config,
        tmp_path / "on",
    )
    assert space_on.filtering_genes == KEEP_GENES
    assert space_on.genes == KEEP_GENES
    assert not any(
        PLATFORM_BLACKLIST_PATTERN.search(g) for g in space_on.filtering_genes
    )
    assert not any(
        PLATFORM_BLACKLIST_PATTERN.search(g)
        for g in space_on.reference_variance_table.index
    )

    expected_ref_linear = normalize_selected(ref_linear, KEEP_GENES, "Reference")
    pd.testing.assert_frame_equal(space_on.reference_linear, expected_ref_linear)
    np.testing.assert_allclose(space_on.reference_linear.sum(axis=1), 1e6)
    np.testing.assert_allclose(
        space_on.reference_log.to_numpy(),
        np.log2(expected_ref_linear.to_numpy() + 1.0),
    )
    # Variance table matches the renormalized (blacklist-free) reference TPM.
    expected_var = expected_ref_linear.var(axis=0, ddof=0)
    np.testing.assert_allclose(
        space_on.reference_variance_table.loc[KEEP_GENES, "variance_TPM2"].to_numpy(),
        expected_var.loc[KEEP_GENES].to_numpy(),
    )

    assert space_on.platform_blacklist_metadata == {
        "exclude_platform_blacklist": True,
        "platform_blacklist_pattern": PLATFORM_BLACKLIST_PATTERN.pattern,
        "platform_blacklist_removed_n_genes": len(BLACKLIST_GENES),
    }
    assert space_on.identity["exclude_platform_blacklist"] is True
    assert space_on.identity["platform_blacklist_removed_n_genes"] == len(BLACKLIST_GENES)
    assert space_on.pca_identity["exclude_platform_blacklist"] is True


def test_exclude_platform_blacklist_invalidates_non_blacklisted_cache(
    workflow_case, tmp_path
):
    config, params, _, _ = workflow_case
    sct_path, ref_path, _, _ = _write_blacklist_fixture(tmp_path)
    result_dir = tmp_path / "shared_dir"
    base_params = {
        **params,
        "gep_filtering": True,
        "gene_filtering": False,
    }

    gene_off = workflow._resolve_gene_filtering_params(
        "target", {**base_params, "exclude_platform_blacklist": False}, config
    )
    space_off = workflow._prepare_fixed_gene_filter(
        "target",
        str(sct_path),
        ["CT1", "CT2"],
        gep_params(reference_file=str(ref_path)),
        gene_off,
        config,
        result_dir,
    )
    space_off.persist_genes()
    space_off._prepare_pca()

    gene_on = replace(gene_off, exclude_platform_blacklist=True)
    space_on = workflow._prepare_fixed_gene_filter(
        "target",
        str(sct_path),
        ["CT1", "CT2"],
        gep_params(reference_file=str(ref_path)),
        gene_on,
        config,
        result_dir,
    )
    with pytest.raises(ValueError, match="Incompatible"):
        space_on.validate_model()


def test_exclude_platform_blacklist_raises_when_no_genes_remain(
    workflow_case, tmp_path
):
    config, params, _, _ = workflow_case
    sct_path, _, _, ref_linear = _write_blacklist_fixture(tmp_path)
    only_blacklist_ref = tmp_path / "only_blacklist.csv"
    ref_linear.loc[:, BLACKLIST_GENES].to_csv(only_blacklist_ref)

    gene_on = workflow._resolve_gene_filtering_params(
        "target",
        {**params, "gep_filtering": True, "gene_filtering": False, "exclude_platform_blacklist": True},
        config,
    )
    with pytest.raises(ValueError, match="no genes remaining"):
        workflow._prepare_fixed_gene_filter(
            "target",
            str(sct_path),
            ["CT1", "CT2"],
            gep_params(reference_file=str(only_blacklist_ref)),
            gene_on,
            config,
            tmp_path / "empty",
        )


def test_post_mix_renormalization_preserves_relative_cell_type_weights_and_summary(
    workflow_case, tmp_path
):
    config, params, _, _ = workflow_case
    sct_path, ref_path, sct_linear, _ = _write_blacklist_fixture(tmp_path)
    genes = BLACKLIST_GENES + KEEP_GENES

    gene_on = workflow._resolve_gene_filtering_params(
        "target",
        {**params, "gep_filtering": True, "gene_filtering": False, "exclude_platform_blacklist": True},
        config,
    )
    space = workflow._prepare_fixed_gene_filter(
        "target",
        str(sct_path),
        ["CT1", "CT2"],
        gep_params(reference_file=str(ref_path)),
        gene_on,
        config,
        tmp_path / "post_mix",
    )

    # Linearly mix 50% CT1 (18% T1 mass) + 50% CT2 (64% T1 mass) in untouched
    # full-transcriptome CPM space, then subset to space.genes and renormalize.
    mixed_full = pd.DataFrame(
        [0.5 * sct_linear[0] + 0.5 * sct_linear[1]],
        index=["mix_0"],
        columns=genes,
    )
    post_mix_norm = normalize_selected(mixed_full, space.genes, "Mixed")

    # Exact post-mix formula: sum_c f_c * x_{c,g} / sum_c f_c * (1 - m_c) * 1e6.
    keep_idx = [genes.index(g) for g in KEEP_GENES]
    expected_num = 0.5 * sct_linear[0, keep_idx] + 0.5 * sct_linear[1, keep_idx]
    expected_post = expected_num / expected_num.sum() * 1e6
    np.testing.assert_allclose(post_mix_norm.iloc[0].to_numpy(), expected_post)

    # Contrast with distorted pre-mix renormalization (independent cell-type scaling):
    pre_mix_ct1 = sct_linear[0, keep_idx] / sct_linear[0, keep_idx].sum() * 1e6
    pre_mix_ct2 = sct_linear[1, keep_idx] / sct_linear[1, keep_idx].sum() * 1e6
    distorted_pre = 0.5 * pre_mix_ct1 + 0.5 * pre_mix_ct2
    assert not np.allclose(post_mix_norm.iloc[0].to_numpy(), distorted_pre)

    # Verify summary reporting records blacklist metadata cleanly.
    bulk_path = tmp_path / "post_mix_bulk.h5ad"
    ad.AnnData(
        X=np.log2(post_mix_norm.to_numpy(dtype=np.float32) + 1.0),
        obs=pd.DataFrame(index=["mix_0"]),
        var=pd.DataFrame(index=space.genes),
    ).write_h5ad(bulk_path)
    frac_path = tmp_path / "post_mix_frac.csv"
    pd.DataFrame({"CT1": [0.5], "CT2": [0.5]}, index=["mix_0"]).to_csv(
        frac_path, index_label="sample_id"
    )
    summary_path = workflow._build_mixed_dataset_summary(
        dataset_name="target",
        generated_bulk_gep_fp=bulk_path,
        generated_cell_fraction_fp=frac_path,
        gep_filtering=gep_params(reference_file=str(ref_path)),
        gene_filtering=gene_on,
        filtering_space=space,
        postprocess_outputs={},
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["exclude_platform_blacklist"] is True
    assert summary["platform_blacklist_removed_n_genes"] == len(BLACKLIST_GENES)
    assert summary["platform_blacklist_pattern"] == PLATFORM_BLACKLIST_PATTERN.pattern
