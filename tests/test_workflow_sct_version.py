from pathlib import Path
from types import SimpleNamespace
import importlib

import pytest
import yaml

from simutme.workflow import (
    SimuConfig,
    _resolve_selected_subtypes_by_cell_type,
    _resolve_mixed_sct_dataset_path,
    _resolve_mixed_sct_loading_mode,
    _resolve_effective_sct_n_base,
    _n_base_output_tag,
    _resolve_output_dir_naming_metadata,
    _resolve_sct_aux_output_dir,
    run_bulk_simulation,
)


def _make_config(
    dataset_definitions: dict[str, dict],
    generated_sct_outputs: dict[str, dict[str, Path | None]] | None = None,
    output_suffix: str = "_sorted_bulk_imputed",
):
    return SimpleNamespace(
        sorted_bulk_imputation_output_suffix=output_suffix,
        _dataset_definitions=dataset_definitions,
        _dataset_order=list(dataset_definitions.keys()),
        _generated_sct_outputs=generated_sct_outputs or {},
    )


def test_resolve_mixed_sct_dataset_path_supports_explicit_path_reference(tmp_path: Path):
    original_sct_path = tmp_path / "toy_sct.h5ad"
    original_sct_path.write_text("placeholder", encoding="utf-8")
    config = _make_config(
        dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
    )

    resolved_path = _resolve_mixed_sct_dataset_path(
        dataset_name="Mixed_Test",
        params={
            "sct_reference": {
                "source_type": "path",
                "file_path": str(original_sct_path),
            }
        },
        config=config,
    )

    assert resolved_path == original_sct_path


def test_resolve_mixed_sct_loading_mode_accepts_supported_values():
    assert _resolve_mixed_sct_loading_mode("auto", "test") == "auto"
    assert _resolve_mixed_sct_loading_mode("eager", "test") == "eager"
    assert _resolve_mixed_sct_loading_mode("lazy", "test") == "lazy"


def test_resolve_mixed_sct_loading_mode_rejects_invalid_value():
    with pytest.raises(ValueError, match='Invalid "mixed_sct_loading_mode"'):
        _resolve_mixed_sct_loading_mode("banana", "test")


def test_resolve_selected_subtypes_by_cell_type_validates_and_deduplicates():
    config = SimpleNamespace(
        cell_type2subtypes={
            "DC": ["pDC", "mDC"],
            "B Cells": ["B Cells"],
        }
    )

    resolved = _resolve_selected_subtypes_by_cell_type(
        {"selected_subtypes_by_cell_type": {"DC": ["pDC", "pDC"]}},
        config,
    )

    assert resolved == {"DC": ["pDC"]}

    resolved_auto = _resolve_selected_subtypes_by_cell_type(
        {"selected_subtypes_by_cell_type": {"DC": "auto"}},
        config,
    )
    assert resolved_auto == {"DC": "auto"}

    with pytest.raises(ValueError, match='Unknown parent cell type'):
        _resolve_selected_subtypes_by_cell_type(
            {"selected_subtypes_by_cell_type": {"NK": ["NK"]}},
            config,
        )

    with pytest.raises(ValueError, match='Invalid subtype'):
        _resolve_selected_subtypes_by_cell_type(
            {"selected_subtypes_by_cell_type": {"DC": ["badDC"]}},
            config,
        )


def test_simu_config_from_yaml_defaults_shared_filtering_params(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "simu_bulk_dir": "./datasets",
                    "tcga2cancer_type_file_path": "./datasets/tcga_id.csv",
                    "tcga_merged_tpm_file_path": "./datasets/merged_tpm.csv",
                    "high_corr_gene_file_path": "./datasets/high_corr.csv",
                    "merged_sc_dataset_file_path": "./datasets/merged_sc.h5ad",
                },
                "constants": {
                    "sc_dataset_ids": ["ds1"],
                    "cell_type2subtypes": {"B Cells": ["B Cells"]},
                    "total_rna_coefficient": {"B Cells": 1.0},
                    "output_types": ["B Cells"],
                },
                "parameters": {
                    "gep_filtering_quantile": [0.0, 0.95],
                    "gene_list_type": "all_genes",
                    "n_base": 30,
                    "mixed_sct_loading_mode": "auto",
                    "mixed_sct_auto_eager_max_gb": 6.5,
                },
                "datasets": {},
            }
        ),
        encoding="utf-8",
    )

    config = SimuConfig.from_yaml(str(config_path))

    assert config.gene_quantile_range == [0.005, 0.5, 0.995]
    assert config.pca_n_components == 0.9
    assert config.mixed_sct_auto_eager_max_gb == 6.5
    assert config.n_base_seed == 42


def test_simu_config_loads_shared_gene_set_and_qc_options(tmp_path: Path):
    gmt = tmp_path / "kegg.gmt"
    gmt.write_text("PATHWAY\tdesc\tGENE1\tGENE2\n", encoding="utf-8")
    protected = tmp_path / "protected.txt"
    protected.write_text("GENE1\nGENE2\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "paths": {
                "simu_bulk_dir": str(tmp_path / "output"),
                "tcga2cancer_type_file_path": str(tmp_path / "tcga_id.csv"),
                "tcga_merged_tpm_file_path": str(tmp_path / "merged_tpm.csv"),
                "high_corr_gene_file_path": None,
                "merged_sc_dataset_file_path": str(tmp_path / "merged_sc.h5ad"),
                "gene_list_selection_protected_gene_file_path": str(protected),
                "public_gene_set_files": {"kegg_legacy": str(gmt)},
            },
            "constants": {
                "sc_dataset_ids": ["ds1"],
                "cell_type2subtypes": {"B Cells": ["B Cells"]},
                "total_rna_coefficient": {"B Cells": 1.0},
                "n_base": 30,
                "output_types": ["B Cells"],
            },
            "parameters": {
                "gep_filtering_quantile": [0.0, 0.95],
                "keep_intermediates": True,
                "gene_list_selection_audit_top_n": 12,
                "mixed_qc_warning_thresholds": {
                    "balanced_pca_auc_max": 0.8,
                    "gene_mean_pearson_min": 0.7,
                },
            },
            "datasets": {},
        }),
        encoding="utf-8",
    )

    config = SimuConfig.from_yaml(str(config_path))

    assert config.public_gene_set_files == {"kegg_legacy": gmt}
    assert config.gene_list_selection_protected_gene_file_path == protected
    assert config.keep_intermediates is True
    assert config.gene_list_selection_audit_top_n == 12
    assert config.mixed_qc_warning_thresholds["balanced_pca_auc_max"] == 0.8


def test_simu_config_rejects_unknown_or_invalid_mixed_qc_thresholds(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "paths": {
                "simu_bulk_dir": str(tmp_path / "output"),
                "tcga2cancer_type_file_path": str(tmp_path / "tcga_id.csv"),
                "tcga_merged_tpm_file_path": str(tmp_path / "merged_tpm.csv"),
                "high_corr_gene_file_path": None,
                "merged_sc_dataset_file_path": str(tmp_path / "merged_sc.h5ad"),
            },
            "constants": {
                "sc_dataset_ids": ["ds1"],
                "cell_type2subtypes": {"B Cells": ["B Cells"]},
                "total_rna_coefficient": {"B Cells": 1.0},
                "n_base": 30,
                "output_types": ["B Cells"],
            },
            "parameters": {
                "gep_filtering_quantile": [0.0, 0.95],
                "mixed_qc_warning_thresholds": {"mystery": 0.5},
            },
            "datasets": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported metrics"):
        SimuConfig.from_yaml(str(config_path))


@pytest.mark.parametrize(
    ("specific_gene_filtering_type", "expected_gene_filtering_type"),
    [
        ("quantile_range", "quantile_range"),
        (None, "high_corr_gene"),
    ],
)
def test_simu_config_from_yaml_defaults_legacy_gene_list_type_when_omitted(
    tmp_path: Path,
    specific_gene_filtering_type: str | None,
    expected_gene_filtering_type: str,
):
    config_path = tmp_path / "config.yaml"
    parameters = {
        "gene_quantile_range": [0.005, 0.5, 0.995],
        "gep_filtering_quantile": [0.0, 0.95],
        "pca_n_components": 0.9,
    }
    if specific_gene_filtering_type is not None:
        parameters["gene_filtering_type"] = specific_gene_filtering_type

    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "simu_bulk_dir": "./datasets",
                    "tcga2cancer_type_file_path": "./datasets/tcga_id.csv",
                    "tcga_merged_tpm_file_path": "./datasets/merged_tpm.csv",
                    "high_corr_gene_file_path": None,
                    "merged_sc_dataset_file_path": "./datasets/merged_sc.h5ad",
                },
                "constants": {
                    "sc_dataset_ids": ["ds1"],
                    "cell_type2subtypes": {"B Cells": ["B Cells"]},
                    "total_rna_coefficient": {"B Cells": 1.0},
                    "n_base": 30,
                    "output_types": ["B Cells"],
                },
                "parameters": parameters,
                "datasets": {},
            }
        ),
        encoding="utf-8",
    )

    config = SimuConfig.from_yaml(str(config_path))

    assert config.gene_list_type == "high_corr_gene"
    assert config.gene_filtering_type == expected_gene_filtering_type


def test_simu_config_from_yaml_rejects_non_positive_mixed_sct_auto_eager_max_gb(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "simu_bulk_dir": "./datasets",
                    "tcga2cancer_type_file_path": "./datasets/tcga_id.csv",
                    "tcga_merged_tpm_file_path": "./datasets/merged_tpm.csv",
                    "high_corr_gene_file_path": "./datasets/high_corr.csv",
                    "merged_sc_dataset_file_path": "./datasets/merged_sc.h5ad",
                },
                "constants": {
                    "sc_dataset_ids": ["ds1"],
                    "cell_type2subtypes": {"B Cells": ["B Cells"]},
                    "total_rna_coefficient": {"B Cells": 1.0},
                    "output_types": ["B Cells"],
                },
                "parameters": {
                    "gene_quantile_range": [0.005, 0.5, 0.995],
                    "gep_filtering_quantile": [0.0, 0.95],
                    "pca_n_components": 0.9,
                    "gene_list_type": "all_genes",
                    "n_base": 30,
                    "mixed_sct_auto_eager_max_gb": 0,
                },
                "datasets": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match='mixed_sct_auto_eager_max_gb'):
        SimuConfig.from_yaml(str(config_path))


def test_resolve_mixed_sct_dataset_path_rejects_version_for_explicit_path_reference(tmp_path: Path):
    sct_path = tmp_path / "toy_sct_sorted_bulk_imputed.h5ad"
    sct_path.write_text("placeholder", encoding="utf-8")
    config = _make_config(
        dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
    )

    with pytest.raises(ValueError, match='must not provide "sct_reference.version"'):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={
                "sct_reference": {
                    "source_type": "path",
                    "file_path": str(sct_path),
                    "version": "sorted_bulk_imputed",
                }
            },
            config=config,
        )


def test_resolve_mixed_sct_dataset_path_supports_generated_dataset_reference(tmp_path: Path):
    original_sct_path = tmp_path / "generated_sct.h5ad"
    original_sct_path.write_text("placeholder", encoding="utf-8")
    config = _make_config(
        dataset_definitions={
            "SCT_A": {"dataset_type": "SCT", "apply_sorted_bulk_imputation": False},
            "Mixed_Test": {"dataset_type": "Mixed"},
        },
        generated_sct_outputs={"SCT_A": {"original": original_sct_path, "sorted_bulk_imputed": None}},
    )

    resolved_path = _resolve_mixed_sct_dataset_path(
        dataset_name="Mixed_Test",
        params={
            "sct_reference": {
                "source_type": "generated_dataset",
                "dataset_name": "SCT_A",
                "version": "original",
            }
        },
        config=config,
    )

    assert resolved_path == original_sct_path


def test_resolve_mixed_sct_dataset_path_rejects_forward_generated_reference():
    config = _make_config(
        dataset_definitions={
            "Mixed_Test": {"dataset_type": "Mixed"},
            "SCT_Later": {"dataset_type": "SCT", "apply_sorted_bulk_imputation": False},
        },
    )

    with pytest.raises(ValueError, match="appears later in the YAML order"):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={
                "sct_reference": {
                    "source_type": "generated_dataset",
                    "dataset_name": "SCT_Later",
                    "version": "original",
                }
            },
            config=config,
        )


def test_resolve_mixed_sct_dataset_path_rejects_non_sct_reference():
    config = _make_config(
        dataset_definitions={
            "Mixed_Source": {"dataset_type": "Mixed"},
            "Mixed_Test": {"dataset_type": "Mixed"},
        },
    )

    with pytest.raises(ValueError, match="must reference an SCT dataset"):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={
                "sct_reference": {
                    "source_type": "generated_dataset",
                    "dataset_name": "Mixed_Source",
                    "version": "original",
                }
            },
            config=config,
        )


def test_resolve_mixed_sct_dataset_path_rejects_imputed_generated_reference_without_output(tmp_path: Path):
    original_sct_path = tmp_path / "generated_sct.h5ad"
    original_sct_path.write_text("placeholder", encoding="utf-8")
    config = _make_config(
        dataset_definitions={
            "SCT_A": {"dataset_type": "SCT", "apply_sorted_bulk_imputation": False},
            "Mixed_Test": {"dataset_type": "Mixed"},
        },
        generated_sct_outputs={"SCT_A": {"original": original_sct_path, "sorted_bulk_imputed": None}},
    )

    with pytest.raises(ValueError, match='version: "original"'):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={
                "sct_reference": {
                    "source_type": "generated_dataset",
                    "dataset_name": "SCT_A",
                    "version": "sorted_bulk_imputed",
                }
            },
            config=config,
        )


def test_resolve_mixed_sct_dataset_path_rejects_legacy_sct_dataset_version():
    config = _make_config(
        dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
    )

    with pytest.raises(ValueError, match='deprecated "sct_dataset_version"'):
        _resolve_mixed_sct_dataset_path(
            dataset_name="Mixed_Test",
            params={"sct_dataset_version": "original"},
            config=config,
        )


def test_simu_config_from_yaml_rejects_legacy_top_level_sct_dataset_path(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "simu_bulk_dir": "./datasets",
                    "sct_dataset_file_path": "./datasets/toy_sct.h5ad",
                    "tcga2cancer_type_file_path": "./datasets/tcga_id.csv",
                    "tcga_merged_tpm_file_path": "./datasets/merged_tpm.csv",
                    "high_corr_gene_file_path": "./datasets/high_corr.csv",
                    "merged_sc_dataset_file_path": "./datasets/merged_sc.h5ad",
                },
                "constants": {
                    "sc_dataset_ids": ["ds1"],
                    "cell_type2subtypes": {"B Cells": ["B Cells"]},
                    "total_rna_coefficient": {"B Cells": 1.0},
                    "output_types": ["B Cells"],
                },
                "parameters": {
                    "gene_quantile_range": [0.005, 0.5, 0.995],
                    "gep_filtering_quantile": [0.0, 0.95],
                    "pca_n_components": 0.9,
                    "gene_list_type": "all_genes",
                    "n_base": 30,
                },
                "datasets": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match='paths.sct_dataset_file_path'):
        SimuConfig.from_yaml(str(config_path))


def test_output_dir_naming_metadata_uses_unique_union_of_sct_subset_lists():
    config = SimpleNamespace(
        n_base=30,
        sc_dataset_ids=["ds1", "ds2", "ds3", "ds4"],
        _dataset_definitions={},
    )

    n_datasets, n_base = _resolve_output_dir_naming_metadata(
        params={
            "dataset_type": "SCT",
            "cancer_cell_dataset_ids": ["ds2"],
            "non_cancer_cell_dataset_ids": ["ds1", "ds2", "ds3"],
        },
        config=config,
        dataset_type="sct",
    )

    assert n_datasets == 3
    assert n_base == 30


def test_sct_n_base_resolver_uses_global_fallback_and_dataset_override():
    config = SimpleNamespace(n_base=30)

    assert _resolve_effective_sct_n_base("SCT_Default", {}, config) == 30
    assert _resolve_effective_sct_n_base("SCT_Override", {"n_base": 50}, config) == 50


def test_sct_n_base_resolver_supports_per_profile_values_and_seed():
    config = SimpleNamespace(n_base=30, n_base_seed=42)

    policy = _resolve_effective_sct_n_base(
        "SCT_Randomized",
        {"n_base_values": [30, 40, 50], "n_base_seed": 17},
        config,
    )

    assert policy.values == (30, 40, 50)
    assert policy.seed == 17
    assert _n_base_output_tag(policy) == "n_base_values_30_40_50_seed17"
    assert _n_base_output_tag(30) == "n_base30"


@pytest.mark.parametrize(
    "values",
    [[], [0, 30], [-1, 30], [30, 30], [30, 40.5], [True, 30], "30,40"],
)
def test_sct_n_base_resolver_rejects_invalid_value_lists(values):
    config = SimpleNamespace(n_base=30, n_base_seed=42)

    with pytest.raises(ValueError, match="n_base_values"):
        _resolve_effective_sct_n_base(
            "SCT_Invalid",
            {"n_base_values": values},
            config,
        )


def test_sct_n_base_resolver_rejects_conflicts_and_orphan_seed():
    config = SimpleNamespace(n_base=30, n_base_seed=42)

    with pytest.raises(ValueError, match="only one of"):
        _resolve_effective_sct_n_base(
            "SCT_Conflict",
            {"n_base": 30, "n_base_values": [30, 50]},
            config,
        )
    with pytest.raises(ValueError, match='requires "n_base_values"'):
        _resolve_effective_sct_n_base(
            "SCT_OrphanSeed",
            {"n_base_seed": 7},
            config,
        )


def test_mixed_output_name_inherits_sct_n_base_distribution_and_seed():
    config = SimpleNamespace(
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        n_base_seed=42,
        _dataset_definitions={
            "SCT_A": {
                "dataset_type": "SCT",
                "n_base_values": [30, 50, 100],
                "n_base_seed": 9,
            },
        },
    )

    n_datasets, policy = _resolve_output_dir_naming_metadata(
        params={
            "dataset_type": "Mixed",
            "sct_reference": {
                "source_type": "generated_dataset",
                "dataset_name": "SCT_A",
            },
        },
        config=config,
        dataset_type="mixed",
    )

    assert n_datasets == 2
    assert policy.values == (30, 50, 100)
    assert _n_base_output_tag(policy) == "n_base_values_30_50_100_seed9"


@pytest.mark.parametrize("value", [0, -1, "not-a-number", None])
def test_sct_n_base_resolver_rejects_invalid_overrides(value):
    config = SimpleNamespace(n_base=30)

    with pytest.raises(ValueError, match='Invalid "n_base" for SCT dataset "SCT_Invalid"'):
        _resolve_effective_sct_n_base("SCT_Invalid", {"n_base": value}, config)


def test_output_dir_naming_metadata_for_mixed_generated_dataset_inherits_sct_n_base():
    config = SimpleNamespace(
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        _dataset_definitions={
            "SCT_A": {"dataset_type": "SCT", "n_base": 50},
        },
    )

    n_datasets, n_base = _resolve_output_dir_naming_metadata(
        params={
            "dataset_type": "Mixed",
            "sct_reference": {
                "source_type": "generated_dataset",
                "dataset_name": "SCT_A",
            },
        },
        config=config,
        dataset_type="mixed",
    )

    assert n_datasets == 2
    assert n_base == 50


def test_run_bulk_simulation_rejects_n_base_for_mixed():
    config = SimpleNamespace(n_base=30)

    with pytest.raises(ValueError, match='"n_base" is only supported for SCT datasets'):
        run_bulk_simulation(
            dataset_name="Mixed_Test",
            params={"dataset_type": "Mixed", "n_base": 50},
            config=config,
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [("n_base_values", [30, 50]), ("n_base_seed", 42)],
)
def test_run_bulk_simulation_rejects_random_n_base_settings_for_mixed(key, value):
    config = SimpleNamespace(n_base=30)

    with pytest.raises(ValueError, match=f'"{key}" is only supported for SCT datasets'):
        run_bulk_simulation(
            dataset_name="Mixed_Test",
            params={"dataset_type": "Mixed", key: value},
            config=config,
        )


def test_output_dir_naming_metadata_falls_back_to_sc_dataset_ids_when_sct_subset_lists_incomplete():
    config = SimpleNamespace(
        n_base=30,
        sc_dataset_ids=["ds1", "ds2", "ds3", "ds4"],
        _dataset_definitions={},
    )

    n_datasets, n_base = _resolve_output_dir_naming_metadata(
        params={
            "dataset_type": "SCT",
            "cancer_cell_dataset_ids": ["ds2"],
        },
        config=config,
        dataset_type="sct",
    )

    assert n_datasets == 4
    assert n_base == 30


def test_output_dir_naming_metadata_for_mixed_generated_dataset_uses_referenced_sct_subset_lists():
    config = SimpleNamespace(
        n_base=30,
        sc_dataset_ids=["ds1", "ds2", "ds3", "ds4", "ds5"],
        _dataset_definitions={
            "SCT_A": {
                "dataset_type": "SCT",
                "cancer_cell_dataset_ids": ["ds2"],
                "non_cancer_cell_dataset_ids": ["ds1", "ds2", "ds3"],
            }
        },
    )

    n_datasets, n_base = _resolve_output_dir_naming_metadata(
        params={
            "dataset_type": "Mixed",
            "sct_reference": {
                "source_type": "generated_dataset",
                "dataset_name": "SCT_A",
                "version": "original",
            }
        },
        config=config,
        dataset_type="mixed",
    )

    assert n_datasets == 3
    assert n_base == 30


def test_resolve_sct_aux_output_dir_places_outputs_beside_sct_dataset(tmp_path: Path):
    sct_path = tmp_path / "generated_sct_dataset_11ds_n_base30_all_subtypes" / "toy.h5ad"
    resolved = _resolve_sct_aux_output_dir(
        sct_dataset_file_path=sct_path,
        dataset_name="SCT_N10_hnscc_07Jan_01",
    )

    assert resolved == sct_path.parent / "SCT_N10_hnscc_07Jan_01"


def test_simu_config_from_yaml_ignores_deprecated_sorted_bulk_imputation_out_dir(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "simu_bulk_dir": "./datasets",
                    "sorted_bulk_imputation_out_dir": "./datasets/generated_sct_dataset_outputs",
                    "tcga2cancer_type_file_path": "./datasets/tcga_id.csv",
                    "tcga_merged_tpm_file_path": "./datasets/merged_tpm.csv",
                    "high_corr_gene_file_path": "./datasets/high_corr.csv",
                    "merged_sc_dataset_file_path": "./datasets/merged_sc.h5ad",
                    "gep_filtering_reference_file": "./datasets/gep_reference.csv",
                    "gene_filtering_reference_file": "./datasets/gene_reference.csv",
                    "pred_cell_prop_file_path": "./datasets/predicted_proportions.csv",
                },
                "constants": {
                    "sc_dataset_ids": ["ds1"],
                    "cell_type2subtypes": {"B Cells": ["B Cells"]},
                    "total_rna_coefficient": {"B Cells": 1.0},
                    "output_types": ["B Cells"],
                },
                "parameters": {
                    "gene_quantile_range": [0.005, 0.5, 0.995],
                    "gep_filtering_quantile": [0.0, 0.95],
                    "pca_n_components": 0.9,
                    "gene_list_type": "all_genes",
                    "n_base": 30,
                },
                "datasets": {},
            }
        ),
        encoding="utf-8",
    )

    config = SimuConfig.from_yaml(str(config_path))

    for name in (
        "simu_bulk_dir",
        "tcga2cancer_type_file_path",
        "tcga_merged_tpm_file_path",
        "high_corr_gene_file_path",
        "merged_sc_dataset_file_path",
        "gep_filtering_reference_file",
        "gene_filtering_reference_file",
        "pred_cell_prop_file_path",
    ):
        assert isinstance(getattr(config, name), Path)
    assert config.simu_bulk_dir == Path("./datasets")


def test_run_bulk_simulation_requires_explicit_sampling_method_gep_for_sct(tmp_path: Path):
    config = SimpleNamespace(
        simu_bulk_dir=tmp_path / "simu_bulk",
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        stratify_by_dataset="none",
        _dataset_definitions={"SCT_Test": {"dataset_type": "SCT"}},
        _dataset_order=["SCT_Test"],
        _generated_sct_outputs={},
    )

    with pytest.raises(ValueError, match='Missing "sampling_method_gep"'):
        run_bulk_simulation(
            dataset_name="SCT_Test",
            params={
                "dataset_type": "SCT",
                "n_samples": 10,
            },
            config=config,
        )


def test_run_bulk_simulation_rejects_legacy_filtering_key_for_mixed(tmp_path: Path):
    sct_path = tmp_path / "toy_sct.h5ad"
    sct_path.write_text("placeholder", encoding="utf-8")
    config = SimpleNamespace(
        simu_bulk_dir=tmp_path / "simu_bulk",
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        stratify_by_dataset="none",
        _dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
        _dataset_order=["Mixed_Test"],
        _generated_sct_outputs={},
        gep_filtering_enabled_default=False,
        gep_filtering_reference_file=None,
        tcga_merged_tpm_file_path=tmp_path / "tcga.csv",
        gep_filtering_ref_exp_type=None,
        gep_filtering_quantile=(0.0, 0.95),
        gep_filtering_method="median_gep",
        gep_n_top=20,
        gep_show_filtering_info=False,
        gep_filtering_by_gene_range=False,
        gep_min_percentage_within_gene_range=0.95,
        gep_gene_quantile_range=None,
        gene_quantile_range=[0.005, 0.5, 0.995],
        gep_filtering_in_pca_space=True,
        gep_pca_n_components=0.9,
        gep_norm_ord=1,
        high_corr_gene_file_path=tmp_path / "high_corr.csv",
        tcga2cancer_type_file_path=tmp_path / "tcga2type.csv",
        gene_filtering_enabled_default=False,
        gene_filtering_reference_file=None,
        gene_filtering_type="all_genes",
        gene_list_type="all_genes",
        gene_filtering_quantile_range=None,
        gene_filtering_q_col_name=None,
        gene_filtering_corr_threshold=0.3,
        gene_filtering_n_gene_max=1000,
        gene_filtering_save_filtered_h5ad=True,
        gene_filtering_filtered_dataset_postfix=None,
        gene_filtering_plot_pca=True,
        gene_filtering_pca_n_components=2,
        gene_filtering_pca_figsize=(5.0, 5.0),
    )

    with pytest.raises(ValueError, match='"filtering" is no longer supported'):
        run_bulk_simulation(
            dataset_name="Mixed_Test",
            params={
                "dataset_type": "Mixed",
                "sct_reference": {
                    "source_type": "path",
                    "file_path": str(sct_path),
                },
                "sampling_method_gep": "random",
                "n_samples": 10,
                "sampling_method_prop": "segment",
                "filtering": False,
            },
            config=config,
        )


def test_run_bulk_simulation_rejects_selected_subtypes_for_mixed(tmp_path: Path):
    sct_path = tmp_path / "toy_sct.h5ad"
    sct_path.write_text("placeholder", encoding="utf-8")
    config = SimpleNamespace(
        simu_bulk_dir=tmp_path / "simu_bulk",
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        stratify_by_dataset="none",
        _dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
        _dataset_order=["Mixed_Test"],
        _generated_sct_outputs={},
        gep_filtering_enabled_default=False,
        gep_filtering_reference_file=None,
        tcga_merged_tpm_file_path=tmp_path / "tcga.csv",
        gep_filtering_ref_exp_type=None,
        gep_filtering_quantile=(0.0, 0.95),
        gep_filtering_method="median_gep",
        gep_n_top=20,
        gep_show_filtering_info=False,
        gep_filtering_by_gene_range=False,
        gep_min_percentage_within_gene_range=0.95,
        gep_gene_quantile_range=None,
        gene_quantile_range=[0.005, 0.5, 0.995],
        gep_filtering_in_pca_space=True,
        gep_pca_n_components=0.9,
        gep_norm_ord=1,
        high_corr_gene_file_path=tmp_path / "high_corr.csv",
        tcga2cancer_type_file_path=tmp_path / "tcga2type.csv",
        gene_filtering_enabled_default=False,
        gene_filtering_reference_file=None,
        gene_filtering_type="all_genes",
        gene_list_type="all_genes",
        gene_filtering_quantile_range=None,
        gene_filtering_q_col_name=None,
        gene_filtering_corr_threshold=0.3,
        gene_filtering_n_gene_max=1000,
        gene_filtering_save_filtered_h5ad=True,
        gene_filtering_filtered_dataset_postfix=None,
        gene_filtering_plot_pca=True,
        gene_filtering_pca_n_components=2,
        gene_filtering_pca_figsize=(5.0, 5.0),
    )

    with pytest.raises(ValueError, match='"selected_subtypes_by_cell_type" is only supported for SCT datasets'):
        run_bulk_simulation(
            dataset_name="Mixed_Test",
            params={
                "dataset_type": "Mixed",
                "sct_reference": {
                    "source_type": "path",
                    "file_path": str(sct_path),
                },
                "sampling_method_gep": "random",
                "n_samples": 10,
                "sampling_method_prop": "segment",
                "selected_subtypes_by_cell_type": {"DC": ["pDC"]},
            },
            config=config,
        )


def test_run_bulk_simulation_mixed_uses_random_sampling_and_prefers_dataset_total_rna_coefficient(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sct_path = tmp_path / "toy_sct.h5ad"
    sct_path.write_text("placeholder", encoding="utf-8")

    tcga_path = tmp_path / "tcga.csv"
    tcga_path.write_text("sample_id,G1,G2\ns1,1,2\n", encoding="utf-8")
    tcga2type_path = tmp_path / "tcga2type.csv"
    tcga2type_path.write_text("sample_id,cancer_type\ns1,LUAD\n", encoding="utf-8")
    high_corr_path = tmp_path / "high_corr.csv"
    high_corr_path.write_text("gene_name\nG1\n", encoding="utf-8")

    config = SimpleNamespace(
        simu_bulk_dir=tmp_path / "simu_bulk",
        n_base=30,
        sc_dataset_ids=["ds1", "ds2"],
        stratify_by_dataset="none",
        _dataset_definitions={"Mixed_Test": {"dataset_type": "Mixed"}},
        _dataset_order=["Mixed_Test"],
        _generated_sct_outputs={},
        merged_sc_dataset_file_path=tmp_path / "merged_sc.h5ad",
        tcga2cancer_type_file_path=tcga2type_path,
        tcga_merged_tpm_file_path=tcga_path,
        high_corr_gene_file_path=high_corr_path,
        sorted_bulk_imputation_seed=123,
        mixed_sct_loading_mode="auto",
        mixed_sct_auto_eager_max_gb=4.0,
        cell_type2subtypes={"B Cells": ["B Cells"], "DC": ["pDC", "mDC"]},
        output_types=["B Cells", "DC"],
        total_rna_coefficient={"B Cells": 1.0, "DC": 1.0},
        gep_filtering_enabled_default=False,
        gep_filtering_reference_file=None,
        gep_filtering_ref_exp_type=None,
        gep_filtering_quantile=(0.0, 0.95),
        gep_filtering_method="median_gep",
        gep_n_top=20,
        gep_show_filtering_info=False,
        gep_filtering_by_gene_range=False,
        gep_min_percentage_within_gene_range=0.95,
        gep_gene_quantile_range=None,
        gene_quantile_range=[0.005, 0.5, 0.995],
        gep_filtering_in_pca_space=True,
        gep_pca_n_components=0.9,
        gep_norm_ord=1,
        gene_filtering_enabled_default=False,
        gene_filtering_reference_file=None,
        gene_filtering_type="all_genes",
        gene_list_type="all_genes",
        gene_filtering_quantile_range=None,
        gene_filtering_q_col_name=None,
        gene_filtering_corr_threshold=0.3,
        gene_filtering_n_gene_max=1000,
        gene_filtering_save_filtered_h5ad=True,
        gene_filtering_filtered_dataset_postfix=None,
        gene_filtering_plot_pca=True,
        gene_filtering_pca_n_components=2,
        gene_filtering_pca_figsize=(5.0, 5.0),
    )

    captured: dict[str, object] = {}

    class FakeBulkGEPGenerator:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.generated_bulk_gep_fp = tmp_path / "existing_bulk.h5ad"
            self.generated_bulk_gep_fp.write_text("placeholder", encoding="utf-8")
            self.generated_cell_fraction_fp = tmp_path / "cell_fractions.csv"
            self.generated_cell_fraction_fp.write_text("sample_id\n", encoding="utf-8")
            self.gep_filtering_input_n_samples = None
            self.gep_filtering_kept_n_samples = None
            self.gep_filtering_removed_n_samples = None
            self.gep_filtering_pca_target = None
            self.gep_filtering_n_pcs = None

    monkeypatch.setattr("simutme.workflow.BulkGEPGenerator", FakeBulkGEPGenerator)
    monkeypatch.setattr("simutme.workflow._save_cancer_cell_fraction_distribution", lambda **kwargs: None)
    monkeypatch.setattr("simutme.workflow._run_gene_filtering_postprocess", lambda **kwargs: {})
    monkeypatch.setattr("simutme.workflow._build_mixed_dataset_summary", lambda **kwargs: None)
    monkeypatch.setattr(
        importlib.import_module("simutme.workflow.workflow_mixed"),
        "_publish_mixed_qc_and_manifest",
        lambda **kwargs: ({}, tmp_path / "dataset_manifest.json"),
    )

    run_bulk_simulation(
        dataset_name="Mixed_Test",
        params={
            "dataset_type": "Mixed",
            "sct_reference": {
                "source_type": "path",
                "file_path": str(sct_path),
            },
            "n_samples": 10,
            "sampling_method_prop": "segment",
            "sampling_method_gep": "n_neighbors",
            "total_rna_coefficient": {"B Cells": 2.5},
        },
        config=config,
    )

    assert captured["sampling_method_gep"] == "random"
    assert captured["total_rna_coefficient"] == {"B Cells": 2.5}
    assert captured["output_types"] == ["B Cells", "DC"]
