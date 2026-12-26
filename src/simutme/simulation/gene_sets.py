"""Readers and stable identities for configured gene sets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping


def ordered_gene_hash(genes: list[str]) -> str:
    """Hash an ordered gene sequence without loading expression data."""
    return hashlib.sha256("\n".join(map(str, genes)).encode("utf-8")).hexdigest()


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read GMT records, preserving pathway and within-pathway gene order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Gene-set GMT file does not exist: {path}")

    gene_sets: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 3:
                raise ValueError(
                    f"Invalid GMT record at {path}:{line_number}; "
                    "expected set name, description, and at least one gene."
                )
            name = fields[0].strip()
            if not name:
                raise ValueError(f"Empty gene-set name at {path}:{line_number}.")
            if name in gene_sets:
                raise ValueError(f"Duplicate gene-set name {name!r} in {path}.")
            genes = list(dict.fromkeys(gene.strip() for gene in fields[2:] if gene.strip()))
            if not genes:
                raise ValueError(f"Gene set {name!r} has no genes in {path}:{line_number}.")
            gene_sets[name] = genes
    if not gene_sets:
        raise ValueError(f"GMT file contains no gene sets: {path}")
    return gene_sets


def load_named_gmt_files(paths: Mapping[str, str | Path]) -> dict[str, dict[str, list[str]]]:
    """Load named GMT files and validate stable, nonempty catalog names."""
    if not isinstance(paths, Mapping):
        raise ValueError('"paths.public_gene_set_files" must be a name-to-path mapping.')
    loaded: dict[str, dict[str, list[str]]] = {}
    for raw_name, raw_path in paths.items():
        name = str(raw_name).strip()
        if (
            not name
            or name in {".", ".."}
            or Path(name).name != name
            or "\\" in name
        ):
            raise ValueError(
                "Public gene-set catalog names must be nonempty filename-safe labels."
            )
        if name in loaded:
            raise ValueError(f"Duplicate public gene-set catalog name after trimming: {name!r}.")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError(f"Public gene-set catalog {name!r} requires a GMT path.")
        loaded[name] = read_gmt(raw_path)
    return loaded


def read_protected_gene_list(path: str | Path) -> list[str]:
    """Read a newline-delimited or single-column CSV list of gene symbols."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Protected gene list does not exist: {path}")
    if path.suffix.lower() == ".csv":
        import pandas as pd

        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Protected gene list is empty: {path}")
        if "gene_name" in frame.columns:
            values = frame["gene_name"]
        elif frame.shape[1] == 1:
            values = frame.iloc[:, 0]
        else:
            raise ValueError(
                f"Protected gene CSV must contain a gene_name column or one column: {path}"
            )
        genes = values.dropna().astype(str).str.strip().tolist()
    else:
        genes = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    genes = list(dict.fromkeys(genes))
    if not genes:
        raise ValueError(f"Protected gene list contains no gene symbols: {path}")
    return genes
