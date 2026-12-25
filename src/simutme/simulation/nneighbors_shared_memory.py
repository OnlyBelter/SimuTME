"""
Shared memory management for multiprocessing in SimuTME.

This module provides classes and functions for efficient data sharing
across multiple processes using Python's shared_memory module.
"""

import os
import pickle
import atexit
import warnings
import logging
import numpy as np
import pandas as pd
from multiprocessing import shared_memory, Pool
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Union

from .sampling import balanced_quota_dataset_probs

logger = logging.getLogger(__name__)

# Set thread limits before numpy operations
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class SampleTaskArgs:
    """Typed arguments for sampling tasks."""
    cell_type: str
    n_samples: int
    n_base: int
    class_by: str = 'leiden'
    sep_by_patient: bool = False
    sc_dataset: str = 'merged_sc_dataset'
    minimum_n_base: int = 1
    glioma_epi_ratio: float = 0.1
    neighbor_sampling_scheme: str = 'single_anchor'
    random_seed: Optional[List[int]] = None
    stratify_by_dataset: str = 'none'
    stratify_min_quota: Optional[int] = None

    def to_tuple(self) -> tuple:
        """Convert to tuple for multiprocessing."""
        return (
            self.cell_type,
            self.n_samples,
            self.n_base,
            self.class_by,
            self.sep_by_patient,
            self.sc_dataset,
            self.minimum_n_base,
            self.glioma_epi_ratio,
            self.neighbor_sampling_scheme,
            self.random_seed,
            self.stratify_by_dataset,
            self.stratify_min_quota,
        )

    @classmethod
    def from_tuple(cls, args: tuple) -> 'SampleTaskArgs':
        """Create from tuple."""
        return cls(
            cell_type=args[0],
            n_samples=args[1],
            n_base=args[2],
            class_by=args[3],
            sep_by_patient=args[4],
            sc_dataset=args[5],
            minimum_n_base=args[6],
            glioma_epi_ratio=args[7],
            neighbor_sampling_scheme=args[8],
            random_seed=args[9] if len(args) > 9 else None,
            stratify_by_dataset=args[10] if len(args) > 10 else 'none',
            stratify_min_quota=args[11] if len(args) > 11 else None,
        )

    @classmethod
    def from_dict(cls, d: dict) -> 'SampleTaskArgs':
        """Create from dictionary."""
        return cls(
            cell_type=d['cell_type'],
            n_samples=d['n_samples'],
            n_base=d['n_base'],
            class_by=d.get('class_by', 'leiden'),
            sep_by_patient=d.get('sep_by_patient', False),
            sc_dataset=d.get('sc_dataset', 'merged_sc_dataset'),
            minimum_n_base=d.get('minimum_n_base', 1),
            glioma_epi_ratio=d.get('glioma_epi_ratio', 0.1),
            neighbor_sampling_scheme=d.get('neighbor_sampling_scheme', 'single_anchor'),
            random_seed=d.get('random_seed'),
            stratify_by_dataset=d.get('stratify_by_dataset', 'none'),
            stratify_min_quota=d.get('stratify_min_quota'),
        )


@dataclass
class CompactNeighborData:
    """Top-neighbor indices for each anchor in one ordered candidate pool."""
    neighbor_indices: np.ndarray
    cell_ids: List[str]


NeighborData = Union[Tuple[np.ndarray, List[str]], CompactNeighborData]


@dataclass
class _SubPool:
    """Pre-indexed candidate pool for a cell type (or dataset/patient slice)."""
    id_pool: List[str]
    indices_pool: np.ndarray
    matches_full_pool: bool
    raw_count: int
    dataset_ids: Optional[List[str]] = None
    _patient_source_ids: Optional[np.ndarray] = None
    _patient_raw_ids: Optional[np.ndarray] = None
    _patient_pools_cache: Optional[Tuple[List[Tuple[Any, int]], Dict[Any, '_SubPool']]] = None
    _dataset_positions_cache: Optional[Tuple[Tuple[np.ndarray, ...], np.ndarray]] = None

    def get_dataset_positions(self) -> Optional[Tuple[Tuple[np.ndarray, ...], np.ndarray]]:
        if self.dataset_ids is None or not self.dataset_ids:
            return None
        if self._dataset_positions_cache is None:
            grouped: Dict[str, List[int]] = {}
            for pos, ds_id in enumerate(self.dataset_ids):
                grouped.setdefault(str(ds_id), []).append(pos)
            ordered_ds = sorted(grouped.keys())
            positions = tuple(np.asarray(grouped[ds_id], dtype=np.int64) for ds_id in ordered_ds)
            counts = np.array([len(pos) for pos in positions], dtype=np.int64)
            self._dataset_positions_cache = (positions, counts)
        return self._dataset_positions_cache


@dataclass
class _ClassPool:
    """Pre-indexed obs_df metadata for one (class_by, cell_type) pair."""
    full: _SubPool
    has_dataset_id: bool
    dataset_order: List[Any]
    dataset_counts: Dict[Any, int]
    dataset_pools: Dict[Any, _SubPool]
    has_sample_id: bool


class WorkerSamplingIndex:
    """Pre-indexed lookup tables built once per worker or sampling loop."""

    def __init__(self, obs_df: pd.DataFrame, distance_dict: Dict[str, NeighborData]):
        self.obs_df = obs_df
        self.distance_dict = distance_dict
        self.has_dataset_id = 'dataset_id' in obs_df.columns
        self.has_sample_id = 'sample_id' in obs_df.columns
        self.class_value_sets: Dict[str, set] = {}
        self.available_by_col: Dict[str, set] = {}
        for col in ('cell_type', 'cell_subtype'):
            if col in obs_df.columns:
                col_values = obs_df[col]
                self.class_value_sets[col] = set(col_values.astype(str))
                self.available_by_col[col] = set(col_values.unique().tolist())

        self.cell_id_to_matrix_idx: Dict[str, Dict[str, int]] = {}
        self.all_samples_id: Dict[str, List[str]] = {}
        for ct, neighbor_data in distance_dict.items():
            cell_ids = (
                neighbor_data.cell_ids
                if isinstance(neighbor_data, CompactNeighborData)
                else neighbor_data[1]
            )
            self.all_samples_id[ct] = cell_ids
            self.cell_id_to_matrix_idx[ct] = {cid: idx for idx, cid in enumerate(cell_ids)}

        self._class_pools: Dict[Tuple[str, str], Optional[_ClassPool]] = {}
        for ct in distance_dict:
            for col in ('cell_type', 'cell_subtype'):
                if col in self.class_value_sets and ct in self.class_value_sets[col]:
                    self.get_class_pool(col, ct)
                    break

    def get_available_values(self, class_by: str) -> set:
        if class_by not in self.available_by_col:
            self.available_by_col[class_by] = set(self.obs_df[class_by].unique().tolist())
        return self.available_by_col[class_by]

    def _build_subpool(
        self,
        obs_slice: pd.DataFrame,
        id_to_idx: Dict[str, int],
        all_ids: List[str],
    ) -> _SubPool:
        raw_count = len(obs_slice)
        raw_index = obs_slice.index.to_list()
        id_pool: List[str] = []
        indices_list: List[int] = []
        keep_positions: List[int] = []
        for pos, cid in enumerate(raw_index):
            idx = id_to_idx.get(cid)
            if idx is not None:
                id_pool.append(cid)
                indices_list.append(idx)
                keep_positions.append(pos)
        indices_pool = np.asarray(indices_list, dtype=np.int64)
        matches_full_pool = (
            len(id_pool) == len(all_ids) and id_pool == all_ids
        )
        dataset_ids = None
        if self.has_dataset_id:
            ds_values = obs_slice['dataset_id'].to_numpy()
            dataset_ids = [str(ds_values[p]) for p in keep_positions]
        patient_source_ids = None
        patient_raw_ids = None
        if self.has_sample_id:
            raw_sample_ids = obs_slice['sample_id'].to_numpy()
            patient_raw_ids = raw_sample_ids
            patient_source_ids = raw_sample_ids[keep_positions] if keep_positions else raw_sample_ids[:0]
        return _SubPool(
            id_pool=id_pool,
            indices_pool=indices_pool,
            matches_full_pool=matches_full_pool,
            raw_count=raw_count,
            dataset_ids=dataset_ids,
            _patient_source_ids=patient_source_ids,
            _patient_raw_ids=patient_raw_ids,
        )

    def get_class_pool(self, class_by: str, cell_type: str) -> Optional[_ClassPool]:
        key = (class_by, cell_type)
        if key in self._class_pools:
            return self._class_pools[key]

        obs_filtered = self.obs_df.loc[self.obs_df[class_by] == cell_type]
        if obs_filtered.empty:
            self._class_pools[key] = None
            return None

        id_to_idx = self.cell_id_to_matrix_idx[cell_type]
        all_ids = self.all_samples_id[cell_type]
        full_pool = self._build_subpool(obs_filtered, id_to_idx, all_ids)

        dataset_order: List[Any] = []
        dataset_counts: Dict[Any, int] = {}
        dataset_pools: Dict[Any, _SubPool] = {}
        if self.has_dataset_id:
            for ds_id, ds_group in obs_filtered.groupby('dataset_id', observed=True):
                dataset_order.append(ds_id)
                dataset_counts[ds_id] = len(ds_group)
                dataset_pools[ds_id] = self._build_subpool(ds_group, id_to_idx, all_ids)

        class_pool = _ClassPool(
            full=full_pool,
            has_dataset_id=self.has_dataset_id,
            dataset_order=dataset_order,
            dataset_counts=dataset_counts,
            dataset_pools=dataset_pools,
            has_sample_id=self.has_sample_id,
        )
        self._class_pools[key] = class_pool
        return class_pool

    def get_patient_pools(
        self,
        sub_pool: _SubPool,
        cell_type: str,
    ) -> Tuple[List[Tuple[Any, int]], Dict[Any, _SubPool]]:
        if sub_pool._patient_pools_cache is not None:
            return sub_pool._patient_pools_cache
        raw_series = pd.Series(sub_pool._patient_raw_ids)
        counts_series = raw_series.groupby(raw_series).size()
        patient_counts = list(zip(counts_series.index.to_list(), counts_series.to_numpy().tolist()))

        all_ids = self.all_samples_id[cell_type]
        patient_to_positions: Dict[Any, List[int]] = {}
        for pos, pid in enumerate(sub_pool._patient_source_ids):
            patient_to_positions.setdefault(pid, []).append(pos)

        patient_map: Dict[Any, _SubPool] = {}
        for pid, raw_cnt in patient_counts:
            positions = patient_to_positions.get(pid, [])
            p_ids = [sub_pool.id_pool[p] for p in positions]
            p_idx = sub_pool.indices_pool[positions] if positions else np.empty(0, dtype=np.int64)
            p_ds = (
                [sub_pool.dataset_ids[p] for p in positions]
                if sub_pool.dataset_ids is not None
                else None
            )
            patient_map[pid] = _SubPool(
                id_pool=p_ids,
                indices_pool=p_idx,
                matches_full_pool=(len(p_ids) == len(all_ids) and p_ids == all_ids),
                raw_count=raw_cnt,
                dataset_ids=p_ds,
            )

        sub_pool._patient_pools_cache = (patient_counts, patient_map)
        return sub_pool._patient_pools_cache


@dataclass
class WorkerSharedData:
    """Container for shared data in worker processes."""
    obs_df: pd.DataFrame
    distance_dict: Dict[str, NeighborData]
    shm_handles: List[shared_memory.SharedMemory] = field(default_factory=list)
    sampling_index: Optional[WorkerSamplingIndex] = None

    def close(self):
        """Close all shared memory handles (don't unlink - main process does that)."""
        for shm in self.shm_handles:
            try:
                shm.close()
            except Exception as e:
                logger.warning(f"Error closing shared memory handle: {e}")
        self.shm_handles.clear()


@dataclass
class SharedMemoryMetadata:
    """Metadata for reconstructing shared memory in worker processes."""
    obs_shm_name: str
    obs_size: int
    distance_shms: Dict[str, str]
    distance_shapes: Dict[str, Tuple[int, ...]]
    distance_dtypes: Dict[str, str]
    distance_cell_ids: Dict[str, List[str]]
    distance_kinds: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for pickling."""
        return {
            'obs_shm_name': self.obs_shm_name,
            'obs_size': self.obs_size,
            'distance_shms': self.distance_shms.copy(),
            'distance_shapes': self.distance_shapes.copy(),
            'distance_dtypes': self.distance_dtypes.copy(),
            'distance_cell_ids': self.distance_cell_ids.copy(),
            'distance_kinds': self.distance_kinds.copy(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'SharedMemoryMetadata':
        """Create from dictionary."""
        return cls(**d)


# =============================================================================
# Shared Memory Manager
# =============================================================================

class SharedDataManager:
    """
    Manager for shared memory objects across processes.

    This class handles the creation, tracking, and cleanup of shared memory
    objects used to share data between the main process and worker processes.

    Features:
    - Automatic cleanup via context manager and atexit
    - Proper error handling during creation and cleanup
    - Idempotent cleanup (safe to call multiple times)
    - Support for both numpy arrays and DataFrames

    Example
    -------
    >>> with SharedDataManager(obs_df, distance_dict) as manager:
    ...     metadata = manager.get_metadata()
    ...     with Pool(4, initializer=worker_init, initargs=(metadata,)) as pool:
    ...         results = pool.map(worker_sample, tasks)
    """

    def __init__(
        self,
        obs_df: pd.DataFrame,
        distance_dict: Dict[str, NeighborData],
        dtype: np.dtype = np.float64
    ):
        """
        Initialize shared memory for obs_df and distance matrices.

        Parameters
        ----------
        obs_df : pd.DataFrame
            The observation DataFrame to share.
        distance_dict : dict
            Distance matrices or compact neighbor data keyed by cell type.
        dtype : np.dtype
            Data type for distance matrices (default: float64).
        """
        self._cleaned_up = False
        self._shm_objects: List[shared_memory.SharedMemory] = []
        self._metadata: Optional[SharedMemoryMetadata] = None

        try:
            self._init_obs_df(obs_df)
            self._init_distance_matrices(distance_dict, dtype)
            atexit.register(self.cleanup)
            logger.debug(
                "SharedDataManager initialized with %d neighbor data arrays",
                len(distance_dict),
            )
        except Exception as e:
            self.cleanup()
            raise RuntimeError(f"Failed to initialize shared memory: {e}") from e

    def _init_obs_df(self, obs_df: pd.DataFrame) -> None:
        """Initialize shared memory for observation DataFrame."""
        obs_bytes = pickle.dumps(obs_df)
        obs_size = len(obs_bytes)

        shm_obs = shared_memory.SharedMemory(create=True, size=obs_size)
        self._shm_objects.append(shm_obs)

        # Copy data to shared memory buffer
        buffer = np.ndarray(obs_size, dtype=np.uint8, buffer=shm_obs.buf)
        np.copyto(buffer, np.frombuffer(obs_bytes, dtype=np.uint8))

        self._obs_shm_name = shm_obs.name
        self._obs_size = obs_size

    def _init_distance_matrices(
        self,
        distance_dict: Dict[str, NeighborData],
        dtype: np.dtype
    ) -> None:
        """Initialize shared memory for distance matrices."""
        self._distance_shms: Dict[str, str] = {}
        self._distance_shapes: Dict[str, Tuple[int, ...]] = {}
        self._distance_dtypes: Dict[str, str] = {}
        self._distance_cell_ids: Dict[str, List[str]] = {}
        self._distance_kinds: Dict[str, str] = {}

        for cell_type, data in distance_dict.items():
            if isinstance(data, CompactNeighborData):
                array = np.asarray(data.neighbor_indices)
                if array.dtype.kind not in 'iu':
                    raise TypeError(
                        f'Neighbor indices for {cell_type!r} must have an '
                        f'integer dtype, got {array.dtype}.'
                    )
                cell_ids = data.cell_ids
                if array.ndim != 2 or array.shape[0] != len(cell_ids):
                    raise ValueError(
                        f'Neighbor indices for {cell_type!r} must have one '
                        f'row per cell ID; got shape {array.shape} for '
                        f'{len(cell_ids)} IDs.'
                    )
                kind = 'neighbor_indices'
            else:
                dist_matrix, cell_ids = data
                array = np.asarray(dist_matrix, dtype=dtype)
                kind = 'distance_matrix'

            shm = shared_memory.SharedMemory(create=True, size=array.nbytes)
            self._shm_objects.append(shm)

            # Create view and copy data
            shm_array = np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)
            np.copyto(shm_array, array)

            self._distance_shms[cell_type] = shm.name
            self._distance_shapes[cell_type] = array.shape
            self._distance_dtypes[cell_type] = array.dtype.name
            self._distance_cell_ids[cell_type] = cell_ids
            self._distance_kinds[cell_type] = kind

    def get_metadata(self) -> dict:
        """
        Get metadata needed by worker processes.

        Returns
        -------
        dict
            Metadata dictionary for worker initialization.

        Raises
        ------
        RuntimeError
            If the manager has already been cleaned up.
        """
        if self._cleaned_up:
            raise RuntimeError("SharedDataManager has been cleaned up")

        return {
            'obs_shm_name': self._obs_shm_name,
            'obs_size': self._obs_size,
            'distance_shms': self._distance_shms.copy(),
            'distance_shapes': self._distance_shapes.copy(),
            'distance_dtypes': self._distance_dtypes.copy(),
            'distance_cell_ids': self._distance_cell_ids.copy(),
            'distance_kinds': self._distance_kinds.copy(),
        }

    def cleanup(self) -> None:
        """Clean up all shared memory objects safely."""
        if self._cleaned_up:
            return

        self._cleaned_up = True

        # Unregister atexit handler
        try:
            atexit.unregister(self.cleanup)
        except Exception:
            pass

        errors = []
        for shm in self._shm_objects:
            try:
                shm.close()
            except Exception as e:
                errors.append(f"Error closing {shm.name}: {e}")

            try:
                shm.unlink()
            except FileNotFoundError:
                pass  # Already unlinked
            except Exception as e:
                errors.append(f"Error unlinking {shm.name}: {e}")

        self._shm_objects.clear()

        if errors:
            warnings.warn(f"Errors during cleanup: {'; '.join(errors)}")

    def __enter__(self) -> 'SharedDataManager':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.cleanup()
        return False

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


# =============================================================================
# Worker Process Functions
# =============================================================================

# Global worker state (module-level for multiprocessing)
_worker_data: Optional[WorkerSharedData] = None
_worker_cleanup_registered: bool = False


def worker_init(metadata: dict) -> None:
    """
    Initialize worker process with shared memory access.

    This function is called once per worker process by Pool's initializer.

    Parameters
    ----------
    metadata : dict
        Metadata from SharedDataManager.get_metadata()
    """
    global _worker_data, _worker_cleanup_registered

    # Clean up any existing state
    if _worker_data is not None:
        _worker_data.close()
        _worker_data = None

    shm_handles: List[shared_memory.SharedMemory] = []

    try:
        # Reconstruct obs_df from shared memory
        shm_obs = shared_memory.SharedMemory(name=metadata['obs_shm_name'])
        shm_handles.append(shm_obs)

        obs_df = pickle.loads(shm_obs.buf[:metadata['obs_size']])

        # Reconstruct distance or compact neighbor arrays from shared memory.
        distance_dict = {}

        for cell_type, shm_name in metadata['distance_shms'].items():
            shm = shared_memory.SharedMemory(name=shm_name)
            shm_handles.append(shm)

            shape = metadata['distance_shapes'][cell_type]
            dtype = np.dtype(metadata['distance_dtypes'].get(cell_type, 'float64'))

            # Create a VIEW into shared memory (no copy)
            array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            cell_ids = metadata['distance_cell_ids'][cell_type]
            data_kind = metadata.get('distance_kinds', {}).get(
                cell_type, 'distance_matrix'
            )
            if data_kind == 'neighbor_indices':
                distance_dict[cell_type] = CompactNeighborData(array, cell_ids)
            else:
                distance_dict[cell_type] = (array, cell_ids)

        sampling_index = WorkerSamplingIndex(obs_df=obs_df, distance_dict=distance_dict)
        _worker_data = WorkerSharedData(
            obs_df=obs_df,
            distance_dict=distance_dict,
            shm_handles=shm_handles,
            sampling_index=sampling_index,
        )
        if not _worker_cleanup_registered:
            atexit.register(worker_cleanup)
            _worker_cleanup_registered = True

        logger.debug(f"Worker {os.getpid()} initialized with {len(distance_dict)} distance matrices")

    except Exception as e:
        for shm in shm_handles:
            try:
                shm.close()
            except Exception:
                pass
        raise RuntimeError(f"Failed to initialize worker: {e}") from e


def worker_cleanup() -> None:
    """Clean up worker process shared memory handles."""
    global _worker_data
    if _worker_data is not None:
        _worker_data.close()
        _worker_data = None


def resolve_sampling_class(
    obs_df: pd.DataFrame,
    requested_cell_type: str,
    sampling_index: Optional[WorkerSamplingIndex] = None,
) -> Tuple[str, str]:
    """Resolve a requested label using parent type before subtype metadata."""
    if sampling_index is not None:
        for class_by in ("cell_type", "cell_subtype"):
            values = sampling_index.class_value_sets.get(class_by)
            if values is not None and requested_cell_type in values:
                return requested_cell_type, class_by
    else:
        for class_by in ("cell_type", "cell_subtype"):
            if class_by in obs_df.columns and requested_cell_type in set(obs_df[class_by].astype(str)):
                return requested_cell_type, class_by

    available = {
        column: sorted(obs_df[column].dropna().astype(str).unique().tolist())
        for column in ("cell_type", "cell_subtype")
        if column in obs_df.columns
    }
    raise ValueError(
        f"Unknown cell_type '{requested_cell_type}'. "
        f"Not found in cell_type or cell_subtype columns. Available: {available}"
    )


def worker_sample(args: tuple) -> Union[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]:
    """
    Worker function that uses shared memory to sample cells.

    Parameters
    ----------
    args : tuple
        Task arguments as a tuple (for use with pool.map).

    Returns
    -------
    Union[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]
        Sample IDs with neighbors.

    Raises
    ------
    RuntimeError
        If worker was not initialized properly.
    ValueError
        If cell_type is not found in distance_dict.
    """
    global _worker_data

    if _worker_data is None:
        raise RuntimeError(
            "Worker not initialized. Ensure worker_init() is called via Pool initializer."
        )

    task = SampleTaskArgs.from_tuple(args)
    task_rng = (
        np.random.RandomState(np.asarray(task.random_seed, dtype=np.uint32))
        if task.random_seed is not None
        else np.random.default_rng()
    )

    resolved_cell_type, resolved_class_by = resolve_sampling_class(
        _worker_data.obs_df,
        task.cell_type,
        sampling_index=_worker_data.sampling_index,
    )
    if resolved_cell_type not in _worker_data.distance_dict:
        available = list(_worker_data.distance_dict.keys())
        raise ValueError(
            f"Resolved cell_type '{resolved_cell_type}' from column "
            f"'{resolved_class_by}', but no distance matrix is available. "
            f"Available: {available}"
        )

    try:
        return get_sample_id_with_neighbors(
            obs_df=_worker_data.obs_df,
            n_samples=task.n_samples,
            cell_type=resolved_cell_type,
            n_base=task.n_base,
            distance_dict=_worker_data.distance_dict,
            class_by=resolved_class_by,
            sep_by_patient=task.sep_by_patient,
            sc_dataset=task.sc_dataset,
            minimum_n_base=task.minimum_n_base,
            glioma_epi_ratio=task.glioma_epi_ratio,
            neighbor_sampling_scheme=task.neighbor_sampling_scheme,
            sampling_index=_worker_data.sampling_index,
            rng=task_rng,
            stratify_by_dataset=task.stratify_by_dataset,
            stratify_min_quota=task.stratify_min_quota,
        )
    except Exception as e:
        logger.error(f"Error processing cell_type={task.cell_type}: {e}")
        raise


# =============================================================================
# High-Level Parallel Sampling Function
# =============================================================================

def parallel_sample_with_nearest_neighbors(
    obs_df: pd.DataFrame,
    distance_dict: Dict[str, NeighborData],
    sampling_tasks: List[dict],
    n_processes: int = 4,
    show_progress: bool = True
) -> Dict[int, Any]:
    """
    Run neighbor sampling in parallel using shared-memory arrays.

    This function manages the entire lifecycle of shared memory and worker
    processes, ensuring proper cleanup even if errors occur.

    Parameters
    ----------
    obs_df : pd.DataFrame
        Observation DataFrame containing cell metadata.
    distance_dict : dict
        Pre-computed distance matrices or compact neighbor indices by cell type.
    sampling_tasks : list of dict
        Each dict contains parameters for one sampling task.
        Required keys: 'cell_type', 'n_samples', 'n_base'
        Optional keys: 'class_by', 'sep_by_patient', 'sc_dataset',
                      'minimum_n_base', 'glioma_epi_ratio'
    n_processes : int
        Number of parallel processes.
    show_progress : bool
        Whether to show progress bar.

    Returns
    -------
    dict
        Dictionary mapping task index to sampling results.

    Example
    -------
    >>> tasks = [
    ...     {'cell_type': 'T_cell', 'n_samples': 100, 'n_base': 50},
    ...     {'cell_type': 'B_cell', 'n_samples': 100, 'n_base': 50},
    ... ]
    >>> results = parallel_sample_with_nearest_neighbors(obs_df, dist_dict, tasks)
    """
    if not sampling_tasks:
        return {}

    # Convert tasks to tuples
    args_list = [SampleTaskArgs.from_dict(task).to_tuple() for task in sampling_tasks]

    # For very small task counts, run sequentially
    if len(args_list) < n_processes:
        n_processes = max(1, len(args_list))

    logger.info(f"Running {len(sampling_tasks)} tasks on {n_processes} processes...")

    # Use context manager for automatic cleanup
    with SharedDataManager(obs_df, distance_dict) as manager:
        metadata = manager.get_metadata()

        with Pool(processes=n_processes, initializer=worker_init, initargs=(metadata,)) as pool:
            if show_progress:
                from tqdm import tqdm
                results = list(tqdm(
                    pool.imap(worker_sample, args_list),
                    total=len(args_list),
                    desc="Sampling cells"
                ))
            else:
                results = pool.map(worker_sample, args_list)

    return {i: result for i, result in enumerate(results)}


def get_sample_id_with_neighbors(
        obs_df: pd.DataFrame,
        n_samples: int,
        cell_type: str,
        n_base: int,
        distance_dict: Dict[str, NeighborData],
        class_by: str = 'cell_type',
        sep_by_patient: bool = False,
        sc_dataset: str = 'merged_sc_dataset',
        minimum_n_base: int = 1,
        glioma_epi_ratio: float = 0.1,
        neighbor_sampling_scheme: str = 'single_anchor',
        sampling_index: Optional[WorkerSamplingIndex] = None,
        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
        stratify_by_dataset: str = 'none',
        stratify_min_quota: Optional[int] = None,
) -> Union[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]:
    """
    Select sample IDs using pre-computed per-class neighbor data.

    Parameters
    ----------
    obs_df : pd.DataFrame
        DataFrame corresponding to `adata.obs` from a single-cell dataset.
        The index contains unique cell IDs.
    n_samples : int
        Number of simulated samples to generate.
    cell_type : str
        Target cell type or subtype to sample from (must be a value in `obs_df[class_by]`).
    n_base : int
        Number of single cells to average per simulated sample. Must be >= 1.
    distance_dict : dict
        Dictionary from `compute_distance_matrices_by_class` mapping each class to
        (distance_matrix, cell_ids).
    class_by : str, default='cell_type'
        Column name in `obs_df` that defines the class for sampling.
    sep_by_patient : bool, default=False
        If True, sample cells for each simulated sample from a single patient.
    sc_dataset : str, Name of the single-cell dataset, which will be used to simulate sctGEPs.
    minimum_n_base : int, default=1
        Minimum number of cells required to form a simulated sample.
    glioma_epi_ratio : float, default=0.1
        Probability of sampling glioma cells (vs epithelial) when splitting cancer cells.

    Returns
    -------
    ids : tuple of str or tuple of tuple of str
        If `n_samples == 1`, returns a single tuple of cell IDs.
        If `n_samples > 1`, returns a tuple of tuples.

    Raises
    ------
    ValueError
        If the requested cell type is not found in `distance_dict`, or if constraints
        cannot be satisfied.
    """
    if n_base == 0:
        return tuple()

    if sampling_index is None:
        sampling_index = WorkerSamplingIndex(obs_df=obs_df, distance_dict=distance_dict)

    cell_type = _resolve_neighbor_sampling_cell_type(
        obs_df=obs_df,
        cell_type=cell_type,
        class_by=class_by,
        sc_dataset=sc_dataset,
        glioma_epi_ratio=glioma_epi_ratio,
        sampling_index=sampling_index,
        rng=rng,
    )
    if isinstance(distance_dict.get(cell_type), CompactNeighborData):
        if sep_by_patient or neighbor_sampling_scheme != 'single_anchor':
            raise ValueError(
                'Compact neighbor indices support only single_anchor sampling '
                'with sep_by_patient=False.'
            )

    if neighbor_sampling_scheme == "two_half_anchor":
        sampler = lambda: _sample_ids_two_half_anchor(
            obs_df=obs_df,
            cell_type=cell_type,
            n_base=n_base,
            distance_dict=distance_dict,
            class_by=class_by,
            sep_by_patient=sep_by_patient,
            minimum_n_base=minimum_n_base,
            sampling_index=sampling_index,
            rng=rng,
            stratify_by_dataset=stratify_by_dataset,
            stratify_min_quota=stratify_min_quota,
        )
    else:
        sampler = lambda: _sample_single_neighbor_group(
            obs_df=obs_df,
            cell_type=cell_type,
            n_base=n_base,
            distance_dict=distance_dict,
            class_by=class_by,
            sep_by_patient=sep_by_patient,
            minimum_n_base=minimum_n_base,
            sampling_index=sampling_index,
            rng=rng,
            stratify_by_dataset=stratify_by_dataset,
            stratify_min_quota=stratify_min_quota,
        )[0]

    selected_samples: Dict[Tuple[str, ...], int] = {}
    max_iterations = n_samples * 100
    iterations = 0

    while len(selected_samples) < n_samples:
        iterations += 1
        if iterations > max_iterations:
            raise RuntimeError(
                f"Could not generate {n_samples} unique samples after {max_iterations} iterations. "
                "Consider relaxing constraints or increasing the cell pool."
            )
        sample_ids = sampler()
        if sample_ids not in selected_samples:
            selected_samples[sample_ids] = 1

    if n_samples == 1:
        return tuple(selected_samples.keys())[0]
    return tuple(selected_samples.keys())


def _resolve_neighbor_sampling_cell_type(
        obs_df: pd.DataFrame,
        cell_type: str,
        class_by: str,
        sc_dataset: str,
        glioma_epi_ratio: float,
        sampling_index: Optional[WorkerSamplingIndex] = None,
        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
) -> str:
    if sc_dataset == 'sct_dataset' and cell_type == 'Cancer Cells':
        available_types = (
            sampling_index.get_available_values(class_by)
            if sampling_index is not None
            else obs_df[class_by].unique()
        )
        if 'Epithelial Cells' in available_types and 'Glioma Cells' in available_types:
            random = np.random if rng is None else rng
            return 'Glioma Cells' if random.random() <= glioma_epi_ratio else 'Epithelial Cells'
    return cell_type


def _sample_single_neighbor_group(
        obs_df: pd.DataFrame,
        cell_type: str,
        n_base: int,
        distance_dict: Dict[str, NeighborData],
        class_by: str = 'cell_type',
        sep_by_patient: bool = False,
        minimum_n_base: int = 1,
        required_dataset_id: Optional[str] = None,
        excluded_dataset_id: Optional[str] = None,
        sampling_index: Optional[WorkerSamplingIndex] = None,
        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
        stratify_by_dataset: str = 'none',
        stratify_min_quota: Optional[int] = None,
) -> Tuple[Tuple[str, ...], Optional[str]]:
    random = np.random if rng is None else rng
    if cell_type not in distance_dict:
        raise ValueError(
            f"Cell type '{cell_type}' not found in distance_dict. "
            f"Available types: {list(distance_dict.keys())}"
        )

    neighbor_data = distance_dict[cell_type]
    if isinstance(neighbor_data, CompactNeighborData):
        all_samples_id = neighbor_data.cell_ids
        distance_matrix = None
    else:
        distance_matrix, all_samples_id = neighbor_data

    if len(all_samples_id) < minimum_n_base:
        raise ValueError(
            f"The number of cells in '{cell_type}' ({len(all_samples_id)}) is less than "
            f"minimum_n_base ({minimum_n_base})."
        )

    if sampling_index is None:
        sampling_index = WorkerSamplingIndex(obs_df=obs_df, distance_dict=distance_dict)

    class_pool = sampling_index.get_class_pool(class_by, cell_type)
    if class_pool is None:
        raise ValueError(f"No cells found for cell type '{cell_type}'.")

    selected_dataset_id = None
    active_pool = class_pool.full
    if class_pool.has_dataset_id:
        candidate_datasets = class_pool.dataset_order
        if required_dataset_id is not None:
            if required_dataset_id not in class_pool.dataset_pools:
                raise ValueError(
                    f"Requested dataset_id {required_dataset_id!r} not available for cell type {cell_type!r}."
                )
            selected_dataset_id = required_dataset_id
        elif excluded_dataset_id is not None:
            preferred = [ds_id for ds_id in candidate_datasets if ds_id != excluded_dataset_id]
            feasible = [ds_id for ds_id in preferred if class_pool.dataset_counts[ds_id] >= minimum_n_base]
            if feasible:
                if stratify_by_dataset == "balanced_quota" and len(feasible) > 1:
                    feasible_counts = np.array(
                        [class_pool.dataset_counts[ds_id] for ds_id in feasible], dtype=np.int64
                    )
                    _, feasible_probs = balanced_quota_dataset_probs(
                        feasible_counts, min_quota=stratify_min_quota
                    )
                    selected_dataset_id = str(
                        feasible[int(random.choice(len(feasible), p=feasible_probs))]
                    )
                else:
                    selected_dataset_id = str(random.choice(feasible))
        if selected_dataset_id is not None:
            active_pool = class_pool.dataset_pools.get(selected_dataset_id)
            if active_pool is None:
                # Handle non-str dataset_id keys when str(random.choice(...)) stringifies
                for ds_key, ds_pool in class_pool.dataset_pools.items():
                    if str(ds_key) == selected_dataset_id:
                        active_pool = ds_pool
                        break
            if active_pool is None:
                active_pool = _SubPool(
                    id_pool=[],
                    indices_pool=np.empty(0, dtype=np.int64),
                    matches_full_pool=False,
                    raw_count=0,
                    dataset_ids=[] if class_pool.has_dataset_id else None,
                )

    dataset_restricted = selected_dataset_id is not None

    if sep_by_patient:
        if not class_pool.has_sample_id:
            raise KeyError('Column "sample_id" required when sep_by_patient=True.')
        patient_counts, patient_map = sampling_index.get_patient_pools(active_pool, cell_type)
        eligible_patients = [pid for pid, cnt in patient_counts if cnt > n_base + 10]
        if not eligible_patients:
            raise ValueError(
                f"No patient has enough cells (> {n_base + 10}) in '{cell_type}'."
            )
        selected_patient_id = random.choice(eligible_patients)
        if selected_patient_id in patient_map:
            active_pool = patient_map[selected_patient_id]
        else:
            # Handle numpy scalar coercion (e.g. np.str_ vs str, np.int64 vs int)
            active_pool = patient_map[selected_patient_id.item() if hasattr(selected_patient_id, 'item') else selected_patient_id]

    id_pool = active_pool.id_pool
    indices_pool = active_pool.indices_pool

    if len(id_pool) < minimum_n_base:
        raise ValueError(
            f"The restricted pool for '{cell_type}' has only {len(id_pool)} cells, which is less than "
            f"minimum_n_base ({minimum_n_base})."
        )

    if selected_dataset_id is None and active_pool.dataset_ids is not None and id_pool:
        selected_dataset_id = active_pool.dataset_ids[0]

    if minimum_n_base <= len(id_pool) <= n_base:
        return tuple(sorted(id_pool)), selected_dataset_id

    anchor_local_idx = None
    if (
        stratify_by_dataset == "balanced_quota"
        and not dataset_restricted
        and not sep_by_patient
    ):
        ds_info = active_pool.get_dataset_positions()
        if ds_info is not None and len(ds_info[0]) > 1:
            ds_positions, ds_counts = ds_info
            _, ds_probs = balanced_quota_dataset_probs(ds_counts, min_quota=stratify_min_quota)
            ds_idx = int(random.choice(len(ds_positions), p=ds_probs))
            positions = ds_positions[ds_idx]
            pos_idx = (
                int(random.integers(0, len(positions)))
                if isinstance(random, np.random.Generator)
                else int(random.randint(0, len(positions)))
            )
            anchor_local_idx = int(positions[pos_idx])

    if anchor_local_idx is None:
        anchor_local_idx = (
            int(random.integers(0, len(id_pool)))
            if isinstance(random, np.random.Generator)
            else int(random.randint(0, len(id_pool)))
        )
    anchor_id = id_pool[anchor_local_idx]
    anchor_matrix_idx = int(indices_pool[anchor_local_idx])
    if active_pool.dataset_ids is not None:
        selected_dataset_id = active_pool.dataset_ids[anchor_local_idx]

    if n_base == 1:
        return (anchor_id,), selected_dataset_id

    if isinstance(neighbor_data, CompactNeighborData):
        if not active_pool.matches_full_pool:
            raise ValueError(
                'Compact neighbor indices require the complete, ordered '
                'candidate pool without dataset or patient restrictions.'
            )
        if n_base > neighbor_data.neighbor_indices.shape[1]:
            raise ValueError(
                f'Compact neighbor data retains {neighbor_data.neighbor_indices.shape[1]} '
                f'neighbors, but this sample requests {n_base}.'
            )
        nearest_local_indices = neighbor_data.neighbor_indices[
            anchor_matrix_idx, :n_base
        ]
    else:
        distances = distance_matrix[anchor_matrix_idx, indices_pool]
        nearest_local_indices = np.argpartition(distances, n_base - 1)[:n_base]
        nearest_local_indices = nearest_local_indices[
            np.argsort(distances[nearest_local_indices])
        ]
    neighbor_ids = [id_pool[i] for i in nearest_local_indices]
    return tuple(sorted(neighbor_ids)), selected_dataset_id


def _sample_ids_two_half_anchor(
        obs_df: pd.DataFrame,
        cell_type: str,
        n_base: int,
        distance_dict: Dict[str, NeighborData],
        class_by: str = 'cell_type',
        sep_by_patient: bool = False,
        minimum_n_base: int = 1,
        sampling_index: Optional[WorkerSamplingIndex] = None,
        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
        stratify_by_dataset: str = 'none',
        stratify_min_quota: Optional[int] = None,
) -> Tuple[str, ...]:
    half_1_size = int(np.ceil(n_base / 2.0))
    half_2_size = int(n_base - half_1_size)

    first_ids, first_dataset_id = _sample_single_neighbor_group(
        obs_df=obs_df,
        cell_type=cell_type,
        n_base=half_1_size,
        distance_dict=distance_dict,
        class_by=class_by,
        sep_by_patient=sep_by_patient,
        minimum_n_base=minimum_n_base,
        sampling_index=sampling_index,
        rng=rng,
        stratify_by_dataset=stratify_by_dataset,
        stratify_min_quota=stratify_min_quota,
    )

    if half_2_size == 0:
        return tuple(sorted(first_ids))

    second_ids: Tuple[str, ...]
    used_different_dataset = False
    try:
        second_ids, second_dataset_id = _sample_single_neighbor_group(
            obs_df=obs_df,
            cell_type=cell_type,
            n_base=half_2_size,
            distance_dict=distance_dict,
            class_by=class_by,
            sep_by_patient=sep_by_patient,
            minimum_n_base=minimum_n_base,
            excluded_dataset_id=first_dataset_id,
            sampling_index=sampling_index,
            rng=rng,
            stratify_by_dataset=stratify_by_dataset,
            stratify_min_quota=stratify_min_quota,
        )
        used_different_dataset = (
            first_dataset_id is not None and second_dataset_id is not None and first_dataset_id != second_dataset_id
        )
    except ValueError:
        second_ids, _ = _sample_single_neighbor_group(
            obs_df=obs_df,
            cell_type=cell_type,
            n_base=half_2_size,
            distance_dict=distance_dict,
            class_by=class_by,
            sep_by_patient=sep_by_patient,
            minimum_n_base=minimum_n_base,
            sampling_index=sampling_index,
            rng=rng,
            stratify_by_dataset=stratify_by_dataset,
            stratify_min_quota=stratify_min_quota,
        )

    if used_different_dataset:
        logger.info("two_half_anchor used different datasets for cell type %s", cell_type)
    elif first_dataset_id is not None:
        logger.info("two_half_anchor fell back to same-dataset half groups for cell type %s", cell_type)

    return tuple(sorted(first_ids + second_ids))
