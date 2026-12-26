"""Versioned manifests for completed SCT and Mixed artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import anndata as ad
import pandas as pd

from ..simulation.gene_sets import ordered_gene_hash
from .artifacts import _write_json_atomically


MANIFEST_SCHEMA_VERSION = "simutme-dataset-manifest-v1"


def _manifest_path_value(path: Path, output_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(output_root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def describe_artifact(
    *,
    role: str,
    path: str | Path,
    output_root: str | Path,
    version: str | None = None,
) -> dict[str, Any]:
    """Describe an artifact without hashing its potentially huge payload."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Required dataset artifact "{role}" is missing: {path}')
    stat = path.stat()
    record: dict[str, Any] = {
        "role": role,
        "path": _manifest_path_value(path, Path(output_root)),
        "format": path.suffix.lstrip(".").lower(),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if version is not None:
        record["version"] = version
    if path.suffix.lower() == ".h5ad":
        data = ad.read_h5ad(path, backed="r")
        try:
            sample_ids = data.obs_names.astype(str).tolist()
            genes = data.var_names.astype(str).tolist()
            record.update({
                "shape": [int(data.n_obs), int(data.n_vars)],
                "sample_count": int(data.n_obs),
                "gene_count": int(data.n_vars),
                "ordered_sample_hash": ordered_gene_hash(sample_ids),
                "ordered_gene_hash": ordered_gene_hash(genes),
                "cell_types": [
                    str(cell_type)
                    for cell_type in data.uns.get(
                        "cell_types", data.obs.columns.tolist()
                    )
                ],
            })
        finally:
            data.file.close()
    elif path.suffix.lower() == ".csv":
        header = pd.read_csv(path, nrows=0)
        record["columns"] = [str(column) for column in header.columns]
    return record


def publish_dataset_manifest(
    *,
    result_dir: str | Path,
    output_root: str | Path,
    dataset_name: str,
    dataset_type: str,
    artifacts: Mapping[str, str | Path],
    metadata: Mapping[str, Any],
    cleanup_status: str = "pending",
) -> Path:
    """Validate and atomically publish a complete dataset manifest."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    artifact_records = {
        role: describe_artifact(
            role=role,
            path=path,
            output_root=output_root,
            version=role.split(":", 1)[1] if role.startswith("sct:") else None,
        )
        for role, path in sorted(artifacts.items())
    }
    primary_record = None
    if dataset_type.lower() == "mixed":
        primary_role = (
            "mixed_bulk_post_gep_filtered"
            if "mixed_bulk_post_gep_filtered" in artifact_records
            else "mixed_bulk_primary"
        )
        primary_record = artifact_records.get(primary_role)
    elif dataset_type.lower() == "sct":
        active_version = metadata.get("active_sct_version", "original")
        primary_record = artifact_records.get(f"sct:{active_version}")
        if primary_record is None:
            primary_record = artifact_records.get("sct:original")
    configuration_identity_hash = metadata.get(
        "configuration_identity_hash",
        metadata.get("completion_identity_hash"),
    )
    expression_space = metadata.get(
        "expression_space",
        metadata.get("normalization"),
    )
    from .. import __version__ as simutme_version

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "dataset_type": dataset_type,
        "simutme_version": simutme_version,
        "status": "complete",
        "configuration_identity_hash": configuration_identity_hash,
        "normalization": metadata.get("normalization"),
        "expression_space": expression_space,
        "cell_types": (
            primary_record.get("cell_types", []) if primary_record else []
        ),
        "sample_count": (
            primary_record.get("sample_count") if primary_record else None
        ),
        "gene_count": primary_record.get("gene_count") if primary_record else None,
        "ordered_sample_hash": (
            primary_record.get("ordered_sample_hash") if primary_record else None
        ),
        "ordered_gene_hash": (
            primary_record.get("ordered_gene_hash") if primary_record else None
        ),
        "artifacts": artifact_records,
        "metadata": dict(metadata),
        "staging_cleanup": {"status": cleanup_status, "removed_paths": []},
    }
    path = Path(result_dir) / "dataset_manifest.json"
    _write_json_atomically(path, manifest)
    return path


def update_manifest_cleanup(
    manifest_path: str | Path,
    *,
    cleanup_status: str,
    removed_paths: list[str],
    errors: list[str] | None = None,
) -> None:
    """Record the outcome of post-publication staging cleanup."""
    import json

    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("status") != "complete"
    ):
        raise ValueError(f"Cannot update cleanup status on an incomplete manifest: {path}")
    manifest["staging_cleanup"] = {
        "status": cleanup_status,
        "removed_paths": removed_paths,
        "errors": errors or [],
    }
    _write_json_atomically(path, manifest)


def cleanup_successful_staging(
    *,
    manifest_path: str | Path,
    staging_paths: list[str | Path],
    keep_intermediates: bool,
    checkpoint_paths: list[str | Path] | None = None,
) -> list[str]:
    """Clean generation staging only after a complete manifest is durable."""
    import json
    import logging

    logger = logging.getLogger(__name__)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("status") != "complete"
    ):
        raise ValueError(f"Cannot clean intermediates before manifest completion: {manifest_path}")
    if keep_intermediates:
        update_manifest_cleanup(
            manifest_path,
            cleanup_status="retained_by_config",
            removed_paths=[],
        )
        return []

    removed: list[str] = []
    errors: list[str] = []
    candidates = [Path(path) for path in staging_paths]
    candidates.extend(Path(path) for path in (checkpoint_paths or []))
    for path in candidates:
        if not path.exists():
            continue
        # Only remove the explicitly named HDF5 staging file and generation checkpoint.
        if not (
            path.name.endswith(".staging.h5")
            or path.name == "parallel_candidate_checkpoint.json"
        ):
            errors.append(f"refused_unrecognized_intermediate:{path}")
            continue
        try:
            path.unlink()
            removed.append(str(path))
        except OSError as exc:
            errors.append(f"{path}:{exc}")
            logger.warning("Could not remove completed-run staging file %s: %s", path, exc)
    update_manifest_cleanup(
        manifest_path,
        cleanup_status="cleanup_warning" if errors else "cleaned",
        removed_paths=removed,
        errors=errors,
    )
    return removed


def validate_completed_manifest(
    manifest_path: str | Path,
    *,
    output_root: str | Path,
    required_roles: Mapping[str, str | Path],
) -> bool:
    """Return true only if the manifest and required artifacts still match."""
    import json

    path = Path(manifest_path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("status") != "complete"
        or not isinstance(manifest.get("artifacts"), dict)
    ):
        return False
    root = Path(output_root).resolve()
    for record in manifest["artifacts"].values():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            return False
        artifact_path = Path(record["path"])
        if not artifact_path.is_absolute():
            artifact_path = root / artifact_path
        if not artifact_path.is_file():
            return False
        stat = artifact_path.stat()
        if (
            record.get("size_bytes") != stat.st_size
            or record.get("mtime_ns") != stat.st_mtime_ns
        ):
            return False
    for role, expected_path in required_roles.items():
        record = manifest["artifacts"].get(role)
        if not isinstance(record, dict):
            return False
        manifest_value = record.get("path")
        if not isinstance(manifest_value, str):
            return False
        artifact_path = Path(manifest_value)
        if not artifact_path.is_absolute():
            artifact_path = root / artifact_path
        expected = Path(expected_path).resolve()
        if artifact_path.resolve() != expected or not expected.is_file():
            return False
        stat = expected.stat()
        if record.get("size_bytes") != stat.st_size or record.get("mtime_ns") != stat.st_mtime_ns:
            return False
    return True
