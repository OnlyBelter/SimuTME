from pathlib import Path

import pytest

from simutme.simulation.gene_sets import (
    load_named_gmt_files,
    ordered_gene_hash,
    read_gmt,
    read_protected_gene_list,
)


def test_read_gmt_preserves_pathways_and_deduplicates_symbols(tmp_path: Path):
    path = tmp_path / "sets.gmt"
    path.write_text("SET_A\tdesc\tGENE2\tGENE1\tGENE2\n", encoding="utf-8")

    assert read_gmt(path) == {"SET_A": ["GENE2", "GENE1"]}


def test_read_gmt_rejects_malformed_and_duplicate_sets(tmp_path: Path):
    malformed = tmp_path / "malformed.gmt"
    malformed.write_text("SET_A\tdesc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid GMT record"):
        read_gmt(malformed)

    duplicate = tmp_path / "duplicate.gmt"
    duplicate.write_text(
        "SET_A\tdesc\tGENE1\nSET_A\tdesc\tGENE2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate gene-set name"):
        read_gmt(duplicate)


def test_load_named_gmt_files_and_ordered_gene_hash(tmp_path: Path):
    path = tmp_path / "sets.gmt"
    path.write_text("SET_A\tdesc\tGENE1\tGENE2\n", encoding="utf-8")

    loaded = load_named_gmt_files({"kegg_legacy": path})

    assert loaded == {"kegg_legacy": {"SET_A": ["GENE1", "GENE2"]}}
    assert ordered_gene_hash(["GENE1", "GENE2"]) != ordered_gene_hash(["GENE2", "GENE1"])
    with pytest.raises(ValueError, match="after trimming"):
        load_named_gmt_files({"kegg_legacy": path, " kegg_legacy ": path})


def test_read_protected_gene_list_supports_text_and_csv(tmp_path: Path):
    text_path = tmp_path / "protected.txt"
    text_path.write_text("GENE1\nGENE2\nGENE1\n", encoding="utf-8")
    csv_path = tmp_path / "protected.csv"
    csv_path.write_text("gene_name\nGENE3\nGENE4\n", encoding="utf-8")

    assert read_protected_gene_list(text_path) == ["GENE1", "GENE2"]
    assert read_protected_gene_list(csv_path) == ["GENE3", "GENE4"]
