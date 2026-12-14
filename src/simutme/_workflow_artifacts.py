"""Path and atomic-write helpers for workflow artifacts."""

import json
from pathlib import Path
from typing import Any, Dict


def _safe_filename(text: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(text))
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized.strip("_") or "unknown"


def _build_filtered_h5ad_path(
    generated_bulk_gep_fp: str | Path,
    filtering_type: str,
    filtered_dataset_postfix: str | None,
) -> Path:
    generated_bulk_gep_fp = Path(generated_bulk_gep_fp)
    postfix = filtered_dataset_postfix
    if postfix in (None, ""):
        postfix = f"filtered_by_{filtering_type}"
    postfix = str(postfix).strip("_")
    return generated_bulk_gep_fp.with_name(f"{generated_bulk_gep_fp.stem}_{postfix}{generated_bulk_gep_fp.suffix}")


def _post_gep_rebuild_marker_path(result_dir: str | Path) -> Path:
    return Path(result_dir) / ".post_gep_quantile_rebuild.json"


def _write_json_atomically(path: Path, value: Dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
