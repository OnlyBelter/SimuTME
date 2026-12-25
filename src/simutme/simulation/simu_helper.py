import numpy as np
import pandas as pd
import multiprocessing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from .nneighbors_shared_memory import NeighborData, parallel_sample_with_nearest_neighbors
from .sampling import balanced_quota_dataset_probs


class SimuMethod:
    AVERAGE = 'ave'
    MULTIPLY = 'mul'
    RANDOM_REPLACEMENT = 'random_replacement'

class DatasetType:
    MERGED_SC = 'merged_sc_dataset'
    SCT = 'sct_dataset'
    GENERATED = 'generated_sc_dataset'

class SampleType:
    POSITIVE = 'positive'
    NEGATIVE = 'negative'

class SamplingMethodGEP:
    RANDOM = 'random'
    N_NEIGHBORS = 'n_neighbors'


class NeighborSamplingScheme:
    SINGLE_ANCHOR = 'single_anchor'
    TWO_HALF_ANCHOR = 'two_half_anchor'


def normalize_n_base_values(values: Any, context: str = "n_base_values") -> Tuple[int, ...]:
    """Validate and normalize a nonempty list of distinct positive integers."""
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f'"{context}" must be a nonempty list of positive integers.')
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in values
    ):
        raise ValueError(f'"{context}" must contain only positive integers.')
    normalized = tuple(int(value) for value in values)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f'"{context}" must not contain duplicate values.')
    return normalized


def draw_n_base_assignments(
    sample_ids: List[str],
    n_base_values: Any,
    seed: int,
) -> pd.Series:
    """Draw a reproducible, uniform `n_base` value for each SCT sample ID."""
    values = normalize_n_base_values(n_base_values)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('"n_base_seed" must be a nonnegative integer.')

    sample_index = pd.Index(sample_ids, name="sample_id")
    if not sample_index.is_unique or sample_index.hasnans:
        raise ValueError("SCT sample IDs must be unique and nonmissing for n_base assignment.")
    if not len(sample_index):
        raise ValueError("At least one SCT sample ID is required for n_base assignment.")

    rng = np.random.default_rng(int(seed))
    assigned = rng.choice(np.asarray(values, dtype=np.int64), size=len(sample_index))
    return pd.Series(assigned, index=sample_index, name="n_base", dtype=np.int64)


def should_use_neighbor_sampling(
        sc_dataset: Optional[str],
        sampling_method: str
) -> bool:
    """Determine if neighbor-based sampling should be used."""
    return sc_dataset == 'merged_sc_dataset' and sampling_method == 'n_neighbors'

def sample_with_neighbors(
        sampled_cell_ids: pd.DataFrame,
        obs_df: pd.DataFrame,
        cell_distance_dict: Dict[str, NeighborData],
        n_threads: int,
        minimum_n_base: int = 1,
        sc_dataset: str = 'merged_sc_dataset',
        neighbor_sampling_scheme: str = NeighborSamplingScheme.SINGLE_ANCHOR,
        task_seeds: Optional[Dict[str, Any]] = None,
        stratify_by_dataset: str = 'none',
        stratify_min_quota: Optional[int] = None,
) -> List[Tuple[str, ...]]:
    """Sample cells using nearest neighbor method."""
    sampling_tasks = [
        {
            'cell_type': row['cell_type'],
            'n_samples': 1,
            'n_base': row['n_cell'],
            'class_by': row['class_by'],
            'minimum_n_base': minimum_n_base,
            'sc_dataset': sc_dataset,
            'neighbor_sampling_scheme': neighbor_sampling_scheme,
            'stratify_by_dataset': stratify_by_dataset,
            'stratify_min_quota': stratify_min_quota,
        }
        for _, row in sampled_cell_ids.iterrows()
    ]
    if task_seeds is not None:
        for task, sample_id in zip(sampling_tasks, sampled_cell_ids.index):
            task["random_seed"] = task_seeds[str(sample_id)]

    results = parallel_sample_with_nearest_neighbors(
        obs_df=obs_df,
        distance_dict=cell_distance_dict,
        sampling_tasks=sampling_tasks,
        n_processes=n_threads,
    )

    return [results[i] for i in range(len(sampling_tasks))]

def sample_random(
        sampled_cell_ids: pd.DataFrame,
        obs_df: pd.DataFrame,
        sep_by_patient: bool,
        sc_dataset: str,
        minimum_n_base: int,
        n_threads: int,
        rng=None,
        stratify_by_dataset: str = 'none',
        stratify_min_quota: Optional[int] = None,
) -> List[Tuple[str, ...]]:
    """Sample cells randomly."""
    if not sep_by_patient:
        random = np.random if rng is None else rng
        pools = {}
        pool_probs = {}
        results = []
        source_ids = obs_df.index.to_numpy()
        use_balanced = (
            stratify_by_dataset == "balanced_quota"
            and "dataset_id" in obs_df.columns
        )
        dataset_values = obs_df["dataset_id"].to_numpy() if use_balanced else None
        columns = sampled_cell_ids.loc[sampled_cell_ids['n_cell'] != 0, 'class_by'].unique()
        for column in columns:
            if column not in obs_df.columns:
                raise KeyError(f'Column "{column}" not found in obs_df.')
            col_pools = {}
            col_probs = {}
            for label, positions in obs_df.groupby(column, observed=True).indices.items():
                col_pools[label] = source_ids[positions]
                if use_balanced and len(positions) > 0:
                    ds_slice = dataset_values[positions]
                    unique_ds, inverse, counts = np.unique(
                        ds_slice.astype(str), return_inverse=True, return_counts=True
                    )
                    if len(unique_ds) > 1:
                        _, ds_probs = balanced_quota_dataset_probs(
                            counts, min_quota=stratify_min_quota
                        )
                        cell_weights = ds_probs[inverse] / counts[inverse]
                        col_probs[label] = cell_weights / cell_weights.sum()
                    else:
                        col_probs[label] = None
                else:
                    col_probs[label] = None
            pools[column] = col_pools
            pool_probs[column] = col_probs
        for row in sampled_cell_ids.itertuples(index=False):
            if row.n_cell == 0:
                results.append(tuple())
                continue
            cell_type = row.cell_type
            class_pools = pools[row.class_by]
            if (sc_dataset == DatasetType.SCT and cell_type == 'Cancer Cells'
                    and 'Epithelial Cells' in class_pools and 'Glioma Cells' in class_pools):
                cell_type = 'Glioma Cells' if random.random() <= 0.1 else 'Epithelial Cells'
            available = class_pools.get(cell_type, np.array([], dtype=object))
            probs = pool_probs[row.class_by].get(cell_type)
            if len(available) < minimum_n_base:
                raise ValueError(
                    f"The number of cells in '{cell_type}' ({len(available)}) is less than "
                    f"minimum_n_base ({minimum_n_base})."
                )
            if len(available) <= row.n_cell:
                chosen = available
            elif probs is not None:
                chosen = available[
                    random.choice(len(available), size=row.n_cell, replace=False, p=probs)
                ]
            elif row.n_cell == 1:
                index = (
                    random.integers(len(available), size=1)
                    if isinstance(random, np.random.Generator)
                    else random.randint(len(available), size=1)
                )
                chosen = available[index]
            else:
                chosen = available[random.choice(len(available), row.n_cell, replace=False)]
            results.append(tuple(sorted(chosen)))
        return results

    tasks = [
        (obs_df, 1, row['cell_type'], row['n_cell'], row['class_by'],
         sep_by_patient, sc_dataset, minimum_n_base)
        for _, row in sampled_cell_ids.iterrows()
    ]

    with multiprocessing.get_context('spawn').Pool(n_threads) as pool:
        return pool.starmap(get_sample_id_random, tasks)


def get_sample_id_random(
        obs_df: pd.DataFrame,
        n_samples: int,
        cell_type: str,
        n_base: int,
        class_by: str = 'leiden',
        sep_by_patient: bool = False,
        sc_dataset: Optional[str] = None,
        minimum_n_base: int = 1,
        glioma_epi_ratio: float = 0.1,
        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
) -> Union[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]:
    """
    Select sample IDs by random sampling from single-cell metadata.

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
        Number of single cells to average per simulated sample. If 0, returns an empty tuple.
    class_by : str, default='leiden'
        Column name in `obs_df` that defines the class for sampling.
    sep_by_patient : bool, default=False
        If True, sample cells for each simulated sample from a single patient
        (based on the 'sample_id' column). Only patients with more than `n_base + 10`
        cells in the target class are considered.
    sc_dataset : str, optional
        Name of the single-cell dataset. If 'sct_dataset' and `cell_type == 'Cancer Cells'`,
        further split into glioma vs epithelial cells according to `glioma_epi_ratio`.
    minimum_n_base : int, default=1
        Minimum number of cells required to form a simulated sample.
    glioma_epi_ratio : float, default=0.1
        Probability of sampling glioma cells (vs epithelial) when splitting cancer cells.

    Returns
    -------
    ids : tuple of str or tuple of tuple of str
        If `n_samples == 1`, returns a single tuple of cell IDs: `('cell1', 'cell2', ...)`.
        If `n_samples > 1`, returns a tuple of tuples: `(('cell1', 'cell2'), ('cell3', 'cell4'), ...)`.

    Raises
    ------
    ValueError
        If fewer than `minimum_n_base` cells are available, or if constraints cannot be satisfied.
    """
    if n_base == 0:
        return tuple()

    random = np.random if rng is None else rng

    # Optional splitting of cancer cells into glioma vs epithelial
    if sc_dataset == 'sct_dataset' and cell_type == 'Cancer Cells':
        available_types = obs_df[class_by].unique()
        if 'Epithelial Cells' in available_types and 'Glioma Cells' in available_types:
            cell_type = 'Glioma Cells' if random.random() <= glioma_epi_ratio else 'Epithelial Cells'

    # Filter by target class
    if class_by not in obs_df.columns:
        raise KeyError(f'Column "{class_by}" not found in obs_df.')

    obs_df = obs_df.loc[obs_df[class_by] == cell_type].copy()
    all_samples_id = obs_df.index.to_list()

    if len(all_samples_id) < minimum_n_base:
        raise ValueError(
            f"The number of cells in '{cell_type}' ({len(all_samples_id)}) is less than "
            f"minimum_n_base ({minimum_n_base})."
        )

    # Optional patient-wise sampling
    groupby_patient_count = None
    if sep_by_patient:
        if 'sample_id' not in obs_df.columns:
            raise KeyError('Column "sample_id" required when sep_by_patient=True.')

        groupby_patient_count = obs_df.groupby('sample_id')[class_by].count()
        groupby_patient_count = groupby_patient_count[groupby_patient_count > n_base + 10]

        if groupby_patient_count.empty:
            raise ValueError(
                f"No patient has enough cells (> {n_base + 10}) in '{cell_type}'."
            )

    selected_samples: Dict[Tuple[str, ...], int] = {}
    max_iterations = n_samples * 100  # Prevent infinite loop
    iterations = 0

    # Main sampling loop
    while len(selected_samples) < n_samples:
        iterations += 1
        if iterations > max_iterations:
            raise RuntimeError(
                f"Could not generate {n_samples} unique samples after {max_iterations} iterations. "
                "Consider relaxing constraints or increasing the cell pool."
            )

        # Optionally restrict to one patient per simulated sample
        if groupby_patient_count is not None and len(groupby_patient_count) > 0:
            selected_patient_id = random.choice(groupby_patient_count.index)
            all_samples_id = obs_df.loc[obs_df['sample_id'] == selected_patient_id].index.to_list()
        else:
            all_samples_id = obs_df.index.to_list()

        # Sample cells
        if minimum_n_base <= len(all_samples_id) <= n_base:
            sample_ids = tuple(sorted(all_samples_id))
        elif len(all_samples_id) < minimum_n_base:
            continue  # Skip this patient if not enough cells
        else:
            sample_ids = tuple(sorted(random.choice(all_samples_id, n_base, replace=False)))

        # Store unique samples
        if sample_ids not in selected_samples:
            selected_samples[sample_ids] = 1

    if n_samples == 1:
        return tuple(selected_samples.keys())[0]  # Single tuple of cell IDs
    return tuple(selected_samples.keys())  # Tuple of tuples


def append_to_csv(
    df: pd.DataFrame,
    filepath: Path,
    float_format: str = '%g',
    index_label: Optional[str] = None
) -> None:
    """Append DataFrame to CSV, creating file if needed."""
    file_exists = filepath.exists()
    df.to_csv(
        filepath,
        mode='a' if file_exists else 'w',
        header=not file_exists,
        float_format=float_format,
        index_label=index_label if not file_exists else None
    )


def validate_generation_params_sct(
        n_sample_each_cell_type: int,
        n_base_for_positive_samples: int,
        sample_type: str,
        simu_method: str,
        sampling_method: str,
        minimum_n_base: int,
        neighbor_sampling_scheme: str = NeighborSamplingScheme.SINGLE_ANCHOR,
) -> None:
    """Validate generation parameters."""
    if n_sample_each_cell_type <= 0:
        raise ValueError(f"n_sample_each_cell_type must be positive, got {n_sample_each_cell_type}")

    if n_base_for_positive_samples <= 0:
        raise ValueError(f"n_base_for_positive_samples must be positive, got {n_base_for_positive_samples}")

    if sample_type not in ('positive', 'negative'):
        raise ValueError(f"sample_type must be 'positive' or 'negative', got '{sample_type}'")

    if simu_method not in ('ave', 'mul', 'random_replacement'):
        raise ValueError(f"simu_method must be 'ave', 'mul', or 'random_replacement', got '{simu_method}'")

    if sampling_method not in ('random', 'n_neighbors'):
        raise ValueError(f"sampling_method must be 'random' or 'n_neighbors', got '{sampling_method}'")

    if neighbor_sampling_scheme not in (
        NeighborSamplingScheme.SINGLE_ANCHOR,
        NeighborSamplingScheme.TWO_HALF_ANCHOR,
    ):
        raise ValueError(
            f"neighbor_sampling_scheme must be 'single_anchor' or 'two_half_anchor', got '{neighbor_sampling_scheme}'"
        )

    if sampling_method != 'n_neighbors' and neighbor_sampling_scheme != NeighborSamplingScheme.SINGLE_ANCHOR:
        raise ValueError(
            'neighbor_sampling_scheme is only meaningful when sampling_method is "n_neighbors". '
            'Please use "single_anchor" with other sampling methods.'
        )

    if minimum_n_base <= 0:
        raise ValueError(f"minimum_n_base must be positive, got {minimum_n_base}")

    if n_base_for_positive_samples < minimum_n_base:
        raise ValueError(
            f"n_base_for_positive_samples ({n_base_for_positive_samples}) "
            f"must be >= minimum_n_base ({minimum_n_base})"
        )
