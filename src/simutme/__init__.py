from importlib import import_module

from .workflow import run_bulk_simulation, SimuConfig

__version__ = "0.6.0"

_LEGACY_WORKFLOW_MODULES = {
    "_workflow_artifacts": ".workflow.artifacts",
    "_workflow_config_helpers": ".workflow.config_helpers",
    "_workflow_pca_helpers": ".workflow.pca_helpers",
    "_workflow_post_gep": ".workflow.post_gep",
    "_workflow_reporting": ".workflow.reporting",
}


def __getattr__(name: str):
    target = _LEGACY_WORKFLOW_MODULES.get(name)
    if target is not None:
        return import_module(target, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "run_bulk_simulation",
    "SimuConfig",
]
