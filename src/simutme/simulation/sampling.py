import numpy as np
import pandas as pd
from numbers import Real
from pathlib import Path
from typing import List, Dict, Optional, Union

from ..config import DESIDE_TCGA_CELL_PROPORTION_RANGES


def flatten_cell_type2subtype(cell_type2subtype: Dict[str, List[str]]) -> List[str]:
    """Flatten the output cell-type list while preserving subtype names."""
    cell_type_with_subtype = []
    for k, v in cell_type2subtype.items():
        if len(v) == 1 and v[0] == k:
            cell_type_with_subtype.append(k)
        else:
            cell_type_with_subtype.extend(v)
    return cell_type_with_subtype


def balanced_quota_dataset_probs(
    counts: np.ndarray,
    min_quota: Optional[int] = None,
) -> tuple[int, np.ndarray]:
    """Compute balanced-quota cap K and normalized dataset sampling probabilities.

    For dataset cell counts n_d > 0:
      K = max(min(n_d), min_quota) if min_quota is provided else min(n_d)
      w_d = min(n_d, K), p_d = w_d / sum(w)
    """
    counts_arr = np.asarray(counts, dtype=np.int64)
    if counts_arr.ndim != 1 or counts_arr.size == 0 or (counts_arr <= 0).any():
        raise ValueError("Dataset cell counts must be a non-empty 1D array of positive integers.")
    min_count = int(counts_arr.min())
    quota = max(min_count, int(min_quota)) if min_quota is not None else min_count
    weights = np.minimum(counts_arr, quota).astype(np.float64)
    return quota, weights / weights.sum()


def restrict_cell_type2subtype_to_output_types(
    cell_type2subtype: Dict[str, List[str]],
    output_types: Optional[List[str]],
) -> Dict[str, List[str]]:
    """Build a fraction-label mapping constrained to the requested outputs."""
    if output_types is None:
        return {cell_type: list(subtypes) for cell_type, subtypes in cell_type2subtype.items()}

    output_type_set = set(output_types)
    resolved_mapping: Dict[str, List[str]] = {}
    for cell_type, subtypes in cell_type2subtype.items():
        if cell_type in output_type_set:
            # A parent output label represents the parent, not all of its subtypes.
            resolved_mapping[cell_type] = [cell_type]
            continue

        selected_subtypes = [subtype for subtype in subtypes if subtype in output_type_set]
        if selected_subtypes:
            resolved_mapping[cell_type] = selected_subtypes

    return resolved_mapping


def get_default_dirichlet_alpha(cell_type2subtype: Dict[str, List[str]]) -> Dict[str, float]:
    """Build the default symmetric Dirichlet prior (all ones)."""
    return {cell_type: 1.0 for cell_type in flatten_cell_type2subtype(cell_type2subtype)}


def normalize_dirichlet_alpha(
    alpha: Optional[Union[float, int, Dict[str, float]]],
    cell_types: List[str],
) -> Dict[str, float]:
    """Expand a scalar, dict, or unset Dirichlet alpha to every output cell type."""
    if alpha is None:
        return {cell_type: 1.0 for cell_type in cell_types}
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        value = float(alpha)
        return {cell_type: value for cell_type in cell_types}
    if isinstance(alpha, dict):
        return {cell_type: float(alpha.get(cell_type, 1.0)) for cell_type in cell_types}
    raise TypeError(f"Alpha must be a float or a dictionary, got {type(alpha)}")


def _select_prediction_rows_by_cancer_type(
    predictions: pd.DataFrame,
    cancer_types: Optional[List[str]],
    prediction_path: Path,
) -> pd.DataFrame:
    """Restrict prediction rows to requested cancer types when configured."""
    if not cancer_types:
        return predictions
    if "cancer_type" not in predictions.columns:
        raise ValueError(
            f'"pred_cell_prop_file_path" must contain a "cancer_type" column '
            f'when "filtering_ref_types" is set: {prediction_path}'
        )
    labels = predictions["cancer_type"].fillna("").astype(str).str.strip()
    selected = predictions.loc[labels.isin(cancer_types)]
    if selected.empty:
        raise ValueError(
            f'"pred_cell_prop_file_path" contains no rows for filtering_ref_types '
            f"{cancer_types}: {prediction_path}"
        )
    return selected


def estimate_dirichlet_alpha_from_pred_cell_props(
    pred_cell_prop_file_path: str | Path,
    cell_types: List[str],
    eps: float = 1e-6,
    cancer_types: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Estimate Dirichlet concentration parameters from predicted cell proportions.

    The input CSV can contain extra metadata columns, but it must contain one
    numeric column for every requested cell type.
    """
    try:
        import dirichlet
    except ImportError as exc:
        raise ImportError(
            'Estimating "dirichlet_alpha" from "pred_cell_prop_file_path" requires the '
            '`dirichlet` package. Please install it before using Mixed datasets with '
            '"sampling_method_prop: dirichlet" and "pred_cell_prop_file_path".'
        ) from exc

    pred_cell_prop_file_path = Path(pred_cell_prop_file_path)
    if not pred_cell_prop_file_path.exists():
        raise FileNotFoundError(
            f'"pred_cell_prop_file_path" does not exist: {pred_cell_prop_file_path}'
        )

    pred_cell_prop = pd.read_csv(pred_cell_prop_file_path)
    pred_cell_prop = _select_prediction_rows_by_cancer_type(
        pred_cell_prop,
        cancer_types,
        pred_cell_prop_file_path,
    )
    missing_cell_types = [cell_type for cell_type in cell_types if cell_type not in pred_cell_prop.columns]
    if missing_cell_types:
        raise ValueError(
            f'"pred_cell_prop_file_path" is missing required cell-type columns: {missing_cell_types}. '
            f'Expected columns for all output cell types: {cell_types}.'
        )

    pred_cell_prop = pred_cell_prop.loc[:, cell_types].apply(pd.to_numeric, errors='coerce')
    if pred_cell_prop.isnull().any().any():
        raise ValueError(
            f'"pred_cell_prop_file_path" contains non-numeric values in the requested cell-type columns: '
            f'{pred_cell_prop_file_path}'
        )
    if (pred_cell_prop < 0).any().any():
        raise ValueError(
            f'"pred_cell_prop_file_path" contains negative cell proportions: {pred_cell_prop_file_path}'
        )

    pred_cell_prop = pred_cell_prop + eps
    row_sums = pred_cell_prop.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError(
            f'"pred_cell_prop_file_path" contains rows with non-positive total proportion after smoothing: '
            f'{pred_cell_prop_file_path}'
        )
    pred_cell_prop = pred_cell_prop.div(row_sums, axis=0)

    alpha_hat = dirichlet.mle(pred_cell_prop.to_numpy(), method="meanversion")
    return {cell_type: float(alpha_value) for cell_type, alpha_value in zip(cell_types, alpha_hat)}


def estimate_cell_prop_maxima_from_pred_cell_props(
    pred_cell_prop_file_path: str | Path,
    cell_types: List[str],
) -> tuple[Dict[str, float], dict]:
    """Read, row-normalize, and summarize global per-type empirical maxima."""
    path = Path(pred_cell_prop_file_path)
    if not path.exists():
        raise FileNotFoundError(f'pred_cell_prop_file_path does not exist: {path}')
    if not cell_types or len(cell_types) != len(set(cell_types)):
        raise ValueError("Segment fraction caps require unique output cell-type labels.")
    frame = pd.read_csv(path)
    missing = [cell_type for cell_type in cell_types if cell_type not in frame.columns]
    if missing:
        raise ValueError(
            f'"pred_cell_prop_file_path" is missing required cell-type columns: {missing}. '
            f"Expected columns for all segment output types: {cell_types}."
        )
    values = frame.loc[:, cell_types].apply(pd.to_numeric, errors="coerce")
    array = values.to_numpy(dtype=np.float64)
    if array.shape[0] == 0:
        raise ValueError(f'"pred_cell_prop_file_path" has no sample rows: {path}')
    if not np.isfinite(array).all():
        raise ValueError(f'"pred_cell_prop_file_path" contains nonnumeric or non-finite cell proportions: {path}')
    if (array < 0).any():
        raise ValueError(f'"pred_cell_prop_file_path" contains negative cell proportions: {path}')
    row_sums = array.sum(axis=1)
    if not np.isfinite(row_sums).all() or (row_sums <= 0).any():
        raise ValueError(f'"pred_cell_prop_file_path" contains rows with non-positive totals: {path}')
    normalized = array / row_sums[:, None]
    maxima = normalized.max(axis=0)
    caps = {cell_type: float(value) for cell_type, value in zip(cell_types, maxima)}
    metadata = {
        "segment_fraction_cap_source": str(path.resolve()),
        "segment_fraction_cap_source_n_rows": len(normalized),
        "segment_fraction_cap_scope": "global-normalized-row-maximum",
        "segment_fraction_cap_row_normalization": "divide-by-row-sum",
        "segment_fraction_max_caps": caps,
    }
    return caps, metadata


def format_segment_fraction_caps(caps: Dict[str, float]) -> str:
    """Format empirical caps for logs without reducing stored precision."""
    formatted_caps = ", ".join(
        f"{cell_type!r}: {value:.3g}" for cell_type, value in caps.items()
    )
    return f"{{{formatted_caps}}}"


def resolve_segment_cell_prop_prior(cell_types, cell_prop_prior, enlargement=0.0):
    """Resolve and expand a segment prior without changing its source."""
    cell_types = list(cell_types)
    if not cell_types or len(cell_types) != len(set(cell_types)):
        raise ValueError("Segment fraction priors require unique output cell-type labels.")
    if (
        isinstance(enlargement, bool)
        or not isinstance(enlargement, Real)
        or not np.isfinite(enlargement)
        or enlargement < 0
    ):
        raise ValueError('"enlarge_cell_prop_prior" must be a finite nonnegative number.')
    if isinstance(cell_prop_prior, str):
        if cell_prop_prior != "DeSide_predicted_TCGA_range":
            raise ValueError(
                f'Unknown cell_prop_prior preset: {cell_prop_prior!r}. '
                'Supported preset: "DeSide_predicted_TCGA_range".'
            )
        missing = [name for name in cell_types if name not in DESIDE_TCGA_CELL_PROPORTION_RANGES]
        if missing:
            raise ValueError(f"DeSide TCGA range preset is missing output cell types: {missing}")
        prior = {name: DESIDE_TCGA_CELL_PROPORTION_RANGES[name] for name in cell_types}
    elif isinstance(cell_prop_prior, dict):
        prior = cell_prop_prior
    else:
        raise ValueError("cell_prop_prior must be a mapping or a supported preset.")

    unknown = set(prior).difference(cell_types)
    if unknown:
        raise ValueError(f"cell_prop_prior contains cell types absent from segment outputs: {sorted(unknown)}.")
    resolved = {}
    for cell_type, bounds in prior.items():
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(isinstance(value, bool) or not isinstance(value, Real)
                       or not np.isfinite(value) for value in bounds)):
            raise ValueError(f'cell_prop_prior for "{cell_type}" must be a finite [minimum, maximum] pair.')
        lower, upper = map(float, bounds)
        if not 0 <= lower <= upper <= 1:
            raise ValueError(f'cell_prop_prior for "{cell_type}" must satisfy 0 <= minimum <= maximum <= 1.')
        resolved[cell_type] = (
            max(lower - float(enlargement), 0.0),
            min(upper + float(enlargement), 1.0),
        )

    lower_sum = sum(resolved.get(name, (0.0, 1.0))[0] for name in cell_types)
    upper_sum = sum(resolved.get(name, (0.0, 1.0))[1] for name in cell_types)
    if lower_sum > 1.0 + 1e-12:
        raise ValueError("Segment fraction prior minima sum to more than one.")
    if upper_sum < 1.0 - 1e-12:
        raise ValueError("Segment fraction prior maxima sum to less than one.")
    return resolved


def merge_cell_prop_prior_with_maxima(cell_types, cell_prop_prior, maxima):
    """Intersect optional segment prior ranges with empirical upper caps."""
    cell_types = list(cell_types)
    if not cell_types or len(cell_types) != len(set(cell_types)):
        raise ValueError("Segment fraction caps require unique output cell-type labels.")
    if set(maxima) != set(cell_types):
        raise ValueError("Empirical segment caps must cover every output cell type exactly.")
    if any(not np.isfinite(value) or value < 0 or value > 1 for value in maxima.values()):
        raise ValueError("Empirical segment fraction maxima must be finite and in [0, 1].")
    if sum(maxima.values()) < 1.0:
        raise ValueError("Empirical segment fraction maxima sum to less than one; no valid composition exists.")

    manual = {} if cell_prop_prior is None else cell_prop_prior
    if not isinstance(manual, dict):
        raise ValueError("cell_prop_prior must be a mapping when empirical caps are enabled.")
    unknown = set(manual).difference(cell_types)
    if unknown:
        raise ValueError(
            f"cell_prop_prior contains cell types absent from segment outputs: {sorted(unknown)}."
        )
    combined = {}
    minimum_total = 0.0
    maximum_total = 0.0
    for cell_type in cell_types:
        bounds = manual.get(cell_type, (0.0, 1.0))
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not np.isfinite(value) for value in bounds)):
            raise ValueError(f'cell_prop_prior for "{cell_type}" must be a finite [minimum, maximum] pair.')
        lower, upper = (float(value) for value in bounds)
        if not 0 <= lower <= upper <= 1:
            raise ValueError(f'cell_prop_prior for "{cell_type}" must satisfy 0 <= minimum <= maximum <= 1.')
        upper = min(upper, maxima[cell_type])
        if lower > upper:
            raise ValueError(
                f'cell_prop_prior minimum for "{cell_type}" exceeds its empirical maximum cap.'
            )
        combined[cell_type] = (lower, upper)
        minimum_total += lower
        maximum_total += upper
    if minimum_total > 1.0:
        raise ValueError("Combined segment fraction prior minima sum to more than one.")
    if maximum_total < 1.0:
        raise ValueError("Combined segment fraction prior maxima sum to less than one.")
    return combined


def segment_sampling(n_samples: int,
                     cell_types: List[str],
                     max_value: int = 10000,
                     sample_prefix: str = 'seg',
                     cell_prop_prior: Optional[Dict[str, tuple]] = None,
                     max_attempts: Optional[int] = None,
                     rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None) -> pd.DataFrame:
    """
    Generate cell fractions using an iterative 'remainder' approach.
    This creates a distribution where some cell types have large proportions
    while others have very small proportions (sparsity).

    Args:
        n_samples: Total number of samples.
        cell_types: List of cell type names.
        max_value: Precision for integer generation (e.g., 10000).
        sample_prefix: Prefix for sample index.
        cell_prop_prior: Dictionary defining valid ranges, e.g., {'B Cells': (0.0, 0.1)}.
                         Samples violating this are rejected.
    """
    n_cell_types = len(cell_types)
    random = np.random if rng is None else rng
    is_generator = isinstance(random, np.random.Generator)
    effective_max_attempts = (
        max(100_000, n_samples * 10000) if max_attempts is None else int(max_attempts)
    )

    if n_samples == 0:
        df = pd.DataFrame(columns=cell_types, dtype=np.float64)
        df.attrs["segment_sampling_stats"] = {
            "requested": 0,
            "attempted": 0,
            "accepted": 0,
            "rejected": 0,
        }
        return df

    ct_to_col = {ct: idx for idx, ct in enumerate(cell_types)}
    prior_checks = []
    impossible_missing_prior = False
    if cell_prop_prior:
        for ct, (min_p, max_p) in cell_prop_prior.items():
            if ct in ct_to_col:
                prior_checks.append((ct_to_col[ct], float(min_p), float(max_p)))
            elif not (min_p <= 0.0 <= max_p):
                impossible_missing_prior = True

    result = np.empty((n_samples, n_cell_types), dtype=np.float64)
    accepted = 0
    attempts = 0
    inv_max_value = 1.0 / float(max_value)

    while accepted < n_samples:
        remaining_attempts = effective_max_attempts - attempts
        if remaining_attempts <= 0:
            raise RuntimeError(
                f"Segment fraction prior sampling accepted {accepted}/{n_samples} "
                f"proposals after {effective_max_attempts} attempts. Check the configured "
                "cell_prop_prior or predicted maximum caps."
            )
        needed = n_samples - accepted
        batch_size = needed if not cell_prop_prior else min(max(needed, 64), remaining_attempts)
        batch_size = min(batch_size, remaining_attempts)

        if n_cell_types == 1:
            fractions = np.ones((batch_size, 1), dtype=np.float64)
        else:
            frags = np.zeros((batch_size, n_cell_types), dtype=np.int64)
            current_max = np.full(batch_size, max_value, dtype=np.int64)
            for col in range(n_cell_types - 1):
                active = current_max > 1
                if not active.any():
                    break
                active_max = current_max[active]
                draws = (
                    random.integers(0, active_max)
                    if is_generator
                    else random.randint(0, active_max)
                )
                frags[active, col] = draws
                current_max[active] -= draws
            frags[:, -1] = current_max
            fractions = frags * inv_max_value
            keys = (
                random.random((batch_size, n_cell_types))
                if is_generator
                else random.rand(batch_size, n_cell_types)
            )
            order = np.argsort(keys, axis=1)
            fractions = np.take_along_axis(fractions, order, axis=1)

        if impossible_missing_prior:
            valid_idx = np.empty(0, dtype=np.int64)
        elif prior_checks:
            valid_mask = np.ones(batch_size, dtype=bool)
            for col_idx, min_p, max_p in prior_checks:
                col_vals = fractions[:, col_idx]
                valid_mask &= (col_vals >= min_p) & (col_vals <= max_p)
            valid_idx = np.flatnonzero(valid_mask)
        else:
            valid_idx = np.arange(batch_size, dtype=np.int64)

        if len(valid_idx) >= needed:
            take_idx = valid_idx[:needed]
            result[accepted:n_samples] = fractions[take_idx]
            attempts += int(take_idx[-1]) + 1
            accepted = n_samples
        else:
            if len(valid_idx) > 0:
                result[accepted:accepted + len(valid_idx)] = fractions[valid_idx]
                accepted += len(valid_idx)
            attempts += batch_size

    index = [f"{sample_prefix}_{i + 1}" for i in range(n_samples)]
    df = pd.DataFrame(result, index=index, columns=cell_types)
    df = df.round(4)
    df.attrs["segment_sampling_stats"] = {
        "requested": n_samples,
        "attempted": attempts,
        "accepted": accepted,
        "rejected": attempts - accepted,
    }
    return df


def _draw_uniform(random, shape):
    if isinstance(random, np.random.Generator):
        return random.random(shape)
    return random.rand(*shape)


def _draw_integers(random, low, high, size=None):
    if isinstance(random, np.random.Generator):
        return random.integers(low, high, size=size)
    return random.randint(low, high, size=size)


def seg_random_sampling(n_samples: int,
                        cell_types: List[str],
                        sample_prefix: str = 'seg_random',
                        rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None) -> pd.DataFrame:
    """
    Generate fractions by combining a dominant segment with random sampling.
    """
    n_cell_types = len(cell_types)
    if n_samples == 0:
        return pd.DataFrame(columns=cell_types, dtype=np.float64)
    random = np.random if rng is None else rng
    if n_cell_types == 1:
        fracs = np.ones((n_samples, 1), dtype=np.float64)
    else:
        first_segment = _draw_uniform(random, (n_samples, 1))
        others = _draw_uniform(random, (n_samples, n_cell_types - 1))
        others_sum = others.sum(axis=1, keepdims=True)
        zero_others = others_sum[:, 0] == 0
        if np.any(zero_others):
            others[zero_others] = 1.0
            others_sum[zero_others] = float(n_cell_types - 1)
        others = others / others_sum * (1.0 - first_segment)
        fracs = np.concatenate((first_segment, others), axis=1)
        fracs /= fracs.sum(axis=1, keepdims=True)
        order = np.argsort(_draw_uniform(random, (n_samples, n_cell_types)), axis=1)
        fracs = np.take_along_axis(fracs, order, axis=1)

    index = [f"{sample_prefix}_{i + 1}" for i in range(n_samples)]
    df = pd.DataFrame(fracs, index=index, columns=cell_types)
    return df.round(4)


def uni_random_sampling(n_samples: int,
                    cell_types: List[str],
                    sample_prefix: str = 's_random',
                    fixed_range: Optional[Dict[str, tuple]] = None,
                    rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None) -> pd.DataFrame:
    """
    Generate pure random cell fractions.
    """
    n_cell_types = len(cell_types)
    if n_samples == 0:
        return pd.DataFrame(columns=cell_types, dtype=np.float64)
    random = np.random if rng is None else rng
    if fixed_range is None:
        fracs = _draw_uniform(random, (n_samples, n_cell_types))
    else:
        fracs = np.empty((n_samples, n_cell_types), dtype=np.float64)
        for col_idx, ct in enumerate(cell_types):
            low, high = fixed_range.get(ct, (0, 100))
            fracs[:, col_idx] = _draw_integers(random, low, high, size=n_samples) / 100.0

    row_sums = fracs.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] == 0
    if np.any(zero_rows):
        fracs[zero_rows] = 1.0
        row_sums[zero_rows] = float(n_cell_types)
    fracs /= row_sums

    index = [f"{sample_prefix}_{i + 1}" for i in range(n_samples)]
    df = pd.DataFrame(fracs, index=index, columns=cell_types)
    return df.round(4)


def dirichlet_sampling(n_samples: int,
                       cell_types: List[str],
                       alpha: Union[float, Dict[str, float]] = 1.0,
                       sample_prefix: str = 'dirichlet',
                       rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None) -> pd.DataFrame:
    """
    Generate cell fractions using the Dirichlet distribution.
    This is the mathematically standard way to generate compositional data.

    Args:
        n_samples: Total number of samples.
        cell_types: List of cell type names.
        alpha: Concentration parameter.
               - If float: alpha=1.0 -> Uniform over the simplex.
                           alpha<1.0 -> Sparse (corners).
                           alpha>1.0 -> Dense (center).
               - If Dict: {'CellTypeA': 0.5, 'CellTypeB': 2.0}.
                 Missing keys default to 1.0.
        sample_prefix: Prefix for sample index.
        rng: Optional generator reused across batches for seeded sampling.

    Returns:
        pd.DataFrame: Samples x Cell Types
    """
    n_cell_types = len(cell_types)

    # Determine the alpha vector based on input type
    if isinstance(alpha, (float, int)):
        # Create an array where all values are the same alpha
        alpha_values = np.full(n_cell_types, float(alpha))

    elif isinstance(alpha, dict):
        # STRICT ORDERING:
        # We must ensure the alpha values correspond exactly to the order of `cell_types`.
        # We iterate through `cell_types` and look up the value in the `alpha` dict.
        alpha_values = np.array([alpha.get(ct, 1.0) for ct in cell_types])

    else:
        raise TypeError(f"Alpha must be a float or a dictionary, got {type(alpha)}")

    # Generate data
    # frac shape: (n_samples, n_cell_types)
    if rng is None:
        fracs = np.random.dirichlet(alpha_values, size=n_samples)
    else:
        fracs = rng.dirichlet(alpha_values, size=n_samples)

    index = [f"{sample_prefix}_{i + 1}" for i in range(n_samples)]
    df = pd.DataFrame(fracs, index=index, columns=cell_types)

    return df.round(4)


def sparse_random_sampling(n_samples: int,
                           cell_types: List[str],
                           sample_prefix: str = 'sparse',
                           rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None) -> pd.DataFrame:
    """
    Generate sparse cell fractions as described in the Scaden method (K. Menden, et al., Sci Adv 6, eaba2619, 2020).

    Methodology:
    1. For each sample, randomly determine a number of cell types to be ABSENT.
       (Constraint: At least one cell type must remain present).
    2. Randomly select which specific cell types are absent.
    3. Generate random fractions for the remaining (present) cell types.
    4. Normalize to sum to 1.

    Args:
        n_samples: Total number of samples.
        cell_types: List of cell type names.
        sample_prefix: Prefix for sample index.
        rng: Optional random generator.

    Returns:
        pd.DataFrame: Samples x Cell Types (with many zeros).
    """
    n_cell_types = len(cell_types)
    if n_samples == 0:
        return pd.DataFrame(columns=cell_types, dtype=np.float64)

    random = np.random if rng is None else rng
    n_keep = _draw_integers(random, 1, n_cell_types + 1, size=n_samples)
    perm = np.argsort(_draw_uniform(random, (n_samples, n_cell_types)), axis=1)
    keep_mask = perm < n_keep[:, None]
    fracs = _draw_uniform(random, (n_samples, n_cell_types)) * keep_mask
    row_sums = fracs.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] == 0
    if np.any(zero_rows):
        fracs[zero_rows] = keep_mask[zero_rows].astype(np.float64)
        row_sums[zero_rows] = n_keep[zero_rows, None].astype(np.float64)
    fracs /= row_sums

    index = [f"{sample_prefix}_{i + 1}" for i in range(n_samples)]
    df = pd.DataFrame(fracs, index=index, columns=cell_types)
    return df.round(4)


def generate_cell_fraction(sampling_method: Union[str, List[str]],
                           n_cell_frac: int,
                           cell_type2subtype: Dict[str, List[str]],
                           sample_prefix: str = 'sample',
                           cell_prop_prior: Optional[Dict] = None,
                           dirichlet_alpha: Optional[Union[float, Dict[str, float]]] = None,
                           rng: Optional[Union[np.random.Generator, np.random.RandomState]] = None,
                           max_segment_sampling_attempts: Optional[int] = None) -> pd.DataFrame:
    """
    Generate cell proportions for simulated bulk GEPs using various sampling strategies.

    This function supports generating cell fractions using a single method, a specific list of methods,
    or a 'mixed' mode that utilizes all available strategies. When multiple methods are used,
    the total number of samples (`n_cell_frac`) is distributed evenly among them.

    :param sampling_method: The strategy to generate cell fractions.
        - str: One of 'segment', 'seg_random', 'sparse', 'random', 'dirichlet'.
        - str: 'mixed' to use all available methods.
        - list: A list of specific methods, e.g., ['segment', 'dirichlet'].
    :param n_cell_frac: The total number of samples (cell fractions) to generate.
    :param cell_type2subtype: A dictionary mapping major cell types to their subtypes.
        Used to flatten the cell type list. e.g., {'T cells': ['CD4', 'CD8'], ...}
    :param sample_prefix: The prefix for the sample indices in the returned DataFrame.
    :param cell_prop_prior: (Optional) A dictionary defining prior proportions for specific cell types.
        Only used by the 'segment' method.
    :param rng: Optional random state for segment or Dirichlet sampling.

    :return: pd.DataFrame
        A DataFrame where rows are samples and columns are cell types.
        Values represent the proportion of each cell type (summing to 1.0 per row).
    """

    # 1. Flatten cell types (handle subtypes)
    cell_type_with_subtype = flatten_cell_type2subtype(cell_type2subtype)

    # 2. Determine which methods to use
    valid_methods = ['segment', 'seg_random', 'sparse', 'random', 'dirichlet']
    methods_to_use = []

    if isinstance(sampling_method, str):
        if sampling_method == 'mixed':
            methods_to_use = valid_methods
        elif sampling_method in valid_methods:
            methods_to_use = [sampling_method]
        else:
            raise ValueError(f"Invalid sampling_method: '{sampling_method}'. "
                             f"Supported: {valid_methods} or 'mixed'.")
    elif isinstance(sampling_method, list):
        # Validate list inputs
        for m in sampling_method:
            if m not in valid_methods:
                raise ValueError(f"Invalid method in list: '{m}'. Supported: {valid_methods}")
        methods_to_use = sampling_method
    else:
        raise TypeError("sampling_method must be a string or a list of strings.")

    # 3. Distribute n_cell_frac evenly among selected methods
    n_methods = len(methods_to_use)
    base_n = n_cell_frac // n_methods
    remainder = n_cell_frac % n_methods

    # Create a list of sample counts: [base+1, base+1, base, base...] to handle remainder
    n_samples_per_method = [base_n + 1 if i < remainder else base_n for i in range(n_methods)]

    generated_dfs = []

    # 4. Loop through methods and generate data
    for method, n_count in zip(methods_to_use, n_samples_per_method):
        if n_count == 0:
            continue

        # Update prefix to distinguish samples from different methods (optional but recommended)
        # e.g., sample_segment_0, sample_dirichlet_10
        current_prefix = f"{sample_prefix}_{method}"

        df = None
        if method == 'segment':
            df = segment_sampling(n_samples=n_count,
                                  max_value=10000,
                                  sample_prefix=current_prefix,
                                  cell_types=cell_type_with_subtype,
                                  cell_prop_prior=cell_prop_prior,
                                  max_attempts=max_segment_sampling_attempts,
                                  rng=rng)

        elif method == 'seg_random':
            df = seg_random_sampling(n_samples=n_count,
                                     sample_prefix=current_prefix,
                                     cell_types=cell_type_with_subtype,
                                     rng=rng)

        elif method == 'sparse':
            df = sparse_random_sampling(n_samples=n_count,
                                        cell_types=cell_type_with_subtype,
                                        sample_prefix=current_prefix,
                                        rng=rng)

        elif method == 'random':
            df = uni_random_sampling(n_samples=n_count,
                                     cell_types=cell_type_with_subtype,
                                     sample_prefix=current_prefix,
                                     rng=rng)

        elif method == 'dirichlet':
            df = dirichlet_sampling(n_samples=n_count,
                                    cell_types=cell_type_with_subtype,
                                    alpha=1.0 if dirichlet_alpha is None else dirichlet_alpha,
                                    sample_prefix=current_prefix,
                                    rng=rng)

        if df is not None:
            generated_dfs.append(df)

    # 5. Concatenate results
    if not generated_dfs:
        return pd.DataFrame(columns=cell_type_with_subtype)

    final_df = pd.concat(generated_dfs)
    if len(methods_to_use) == 1 and methods_to_use[0] == "segment":
        final_df.attrs["segment_sampling_stats"] = generated_dfs[0].attrs.get(
            "segment_sampling_stats", {}
        )

    # Ensure the order matches the requested n_cell_frac (though concat usually preserves order)
    return final_df
