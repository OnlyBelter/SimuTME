"""Persist dataset sampling seeds and derive independent random streams."""

import hashlib
import json
import os
import secrets
import tempfile
from pathlib import Path

import numpy as np


SEED_VERSION = "dataset-sampling-v1"
# These stream identifiers are part of the persisted seed version.
SCT_SUBTYPE_STREAM = 0
SCT_NEIGHBOR_STREAM = 1
SCT_NOISE_STREAM = 2
MIXED_FRACTION_STREAM = 1
MIXED_SCT_STREAM = 2
MIXED_SUBGROUP_STREAM = 3
MIXED_CANCER_TYPE_STREAM = 4
MIXED_NOISE_STREAM = 5


def validate_seed(value, name):
    if value is not None and (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError(f'"{name}" must be a nonnegative integer or null.')
    return None if value is None else int(value)


def stream_words(seed, *keys):
    """Derive a stable 128-bit RandomState seed from integer stream keys."""
    return np.random.SeedSequence([int(seed), *(int(key) for key in keys)]).generate_state(4)


def stream_rng(seed, *keys):
    return np.random.RandomState(stream_words(seed, *keys))


def stream_generator(seed, *keys) -> np.random.Generator:
    """Derive an explicit np.random.Generator from integer stream keys."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), *(int(key) for key in keys)])
    )


def file_identity(path):
    if path is None:
        return None
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def verify_or_record_artifact(path, metadata, artifact, produced_paths):
    """Bind a generated input artifact to seed metadata before profile output."""
    digest = hashlib.sha256()
    with Path(artifact).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    recorded = metadata.get("sample_fractions_sha256")
    if recorded is not None:
        if recorded != actual:
            raise ValueError(
                "SCT fraction data differs from the seeded run. Use a new "
                "dataset name/output location; existing files were preserved."
            )
        return
    if any(Path(item).exists() for item in produced_paths):
        raise ValueError(
            "Partial SCT artifacts have no fraction identity. Use a new "
            "dataset name/output location; existing files were preserved."
        )
    metadata["sample_fractions_sha256"] = actual
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=Path(path).parent,
            prefix=Path(path).name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resolve_dataset_seed(path, configured_seed, settings, partial_paths):
    """Create or validate seed provenance without overwriting prior artifacts."""
    path = Path(path)
    configured_seed = validate_seed(configured_seed, "sampling seed")
    settings = json.loads(json.dumps(settings, sort_keys=True, default=str))

    def read_existing():
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid sampling seed metadata: {path}") from exc
        if (
            metadata.get("version") != SEED_VERSION
            or metadata.get("settings") != settings
            or validate_seed(metadata.get("seed"), "recorded sampling seed") is None
            or metadata.get("source") not in ("automatic", "configured")
            or (configured_seed is not None and metadata["seed"] != configured_seed)
        ):
            raise ValueError(
                f"Sampling seed or settings differ from {path}; "
                "use a new dataset name/output location."
            )
        return metadata

    if path.exists():
        return read_existing()
    if any(Path(item).exists() for item in partial_paths):
        raise ValueError(
            "Existing partial simulation artifacts have no sampling seed metadata. "
            "Use a new dataset name/output location; existing files were preserved."
        )
    metadata = {
        "version": SEED_VERSION,
        "seed": secrets.randbits(128) if configured_seed is None else configured_seed,
        "source": "automatic" if configured_seed is None else "configured",
        "settings": settings,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return read_existing()
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return metadata
