"""Expression aggregation components shared by Mixed and SCT generators."""

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..utility import non_log2cpm
from .simu_helper import DatasetType, SimuMethod


def sample_log_normal_noise(
    miu: float = 0,
    s: float = 566.1,
    f: float = 0.25,
    n_samples: int = 10000,
    random_state=None,
) -> np.ndarray:
    """Generate log-normal expression noise in linear TPM space."""
    sigma = f * np.log2(s)
    if random_state is None:
        draws = np.random.normal(miu, sigma, size=n_samples)
    elif isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        draws = random_state.normal(miu, sigma, size=n_samples)
    else:
        draws = np.random.default_rng(random_state).normal(miu, sigma, size=n_samples)
    return np.exp2(draws)


def aggregate_sct_expression(
    selected_cell_id: pd.DataFrame,
    sc_ds_df: Optional[pd.DataFrame],
    lazy_sct_reader=None,
    simu_method: str = SimuMethod.AVERAGE,
    sct_noise_seeds: Optional[Dict[str, object]] = None,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Aggregate single-cell expression profiles into SCT profiles."""
    min_n_cell = 0 if "n_base_requested" in selected_cell_id else 1
    selected_cell_id = selected_cell_id.loc[
        selected_cell_id["n_cell"] > min_n_cell, :
    ].copy()

    if (
        sc_ds_df is not None
        and sc_ds_df.index.is_unique
        and selected_cell_id.index.is_unique
    ):
        groups = selected_cell_id.groupby("cell_type").indices
        if not groups:
            return pd.DataFrame(columns=sc_ds_df.columns, dtype=np.float64)
        ordered_positions = np.concatenate(list(groups.values()))
        ordered_df = selected_cell_id.iloc[ordered_positions]
        sample_ids = ordered_df.index.to_list()
        cell_id_lists = [str(s).split(";") for s in ordered_df["selected_cell_id"].to_list()]
        counts = np.array([len(ids) for ids in cell_id_lists], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        flat_cell_ids = [cid for ids in cell_id_lists for cid in ids]
        source_rows = sc_ds_df.index.get_indexer(flat_cell_ids)
        if (source_rows < 0).any():
            missing = [cid for cid, pos in zip(flat_cell_ids, source_rows) if pos < 0]
            raise KeyError(f"Selected cell IDs not found in expression reference: {missing[:5]}")
        n_genes = sc_ds_df.shape[1]
        source_values = sc_ds_df.to_numpy(copy=False)
        max_rows = max(1, (64 * 1024 ** 2) // max(1, n_genes * 8 * 2))
        output = np.empty((len(sample_ids), n_genes), dtype=np.float64)
        fallback_rng = rng if rng is not None else np.random.default_rng()
        first = 0
        while first < len(sample_ids):
            last = first + 1
            while last < len(sample_ids) and offsets[last + 1] - offsets[first] <= max_rows:
                last += 1
            start, stop = offsets[first], offsets[last]
            expression = np.asarray(source_values[source_rows[start:stop]], dtype=np.float64)
            chunk_offsets = offsets[first:last] - start
            chunk_means = (
                np.add.reduceat(expression, chunk_offsets, axis=0)
                / counts[first:last, None]
            )
            if simu_method == "random_replacement":
                for idx, sample_id in enumerate(sample_ids[first:last]):
                    random = (
                        fallback_rng
                        if sct_noise_seeds is None
                        else np.random.RandomState(sct_noise_seeds[str(sample_id)])
                    )
                    long_tail_noise = random.random(size=n_genes)
                    row_vals = chunk_means[idx]
                    low_mask = row_vals < 1
                    row_vals[low_mask] += long_tail_noise[low_mask]
            output[first:last] = chunk_means
            first = last
        simulated_exp_df = pd.DataFrame(output, index=sample_ids, columns=sc_ds_df.columns)
        return non_log2cpm(simulated_exp_df, sum_exp=1e6).round(3)

    # Fallback for non-unique indices or lazy readers
    def _get_rows(cell_ids: List[str]) -> pd.DataFrame:
        if sc_ds_df is not None:
            return sc_ds_df.loc[cell_ids, :].copy()
        if lazy_sct_reader is not None:
            return lazy_sct_reader.get_rows_df(cell_ids, convert_to_tpm=True)
        raise RuntimeError("Single-cell expression data is not loaded.")

    simulated_exp: Dict[str, pd.Series] = {}
    fallback_rng = rng if rng is not None else np.random.default_rng()
    n_genes = sc_ds_df.shape[1] if sc_ds_df is not None else None
    for _, group in selected_cell_id.groupby("cell_type"):
        for sample_id, row in group.iterrows():
            cell_ids = row["selected_cell_id"].split(";")
            current_gene_exp = _get_rows(cell_ids).mean(axis=0)
            if simu_method == "random_replacement":
                random = (
                    fallback_rng
                    if sct_noise_seeds is None
                    else np.random.RandomState(sct_noise_seeds[str(sample_id)])
                )
                gene_count = len(current_gene_exp) if n_genes is None else n_genes
                long_tail_noise = random.random(size=gene_count)
                mask = (current_gene_exp < 1).values.astype(int)
                current_gene_exp = current_gene_exp + long_tail_noise * mask
            simulated_exp[sample_id] = pd.Series(
                current_gene_exp.values, index=current_gene_exp.index
            )
    simulated_exp_df = pd.DataFrame.from_dict(simulated_exp, orient="index")
    return non_log2cpm(simulated_exp_df, sum_exp=1e6).round(3)


def aggregate_eager_bulk(
    selected_cell_id: pd.DataFrame,
    cell_frac: pd.DataFrame,
    source: pd.DataFrame,
    coefficients: Dict[str, float],
    has_total_rna_coefficient: bool = False,
    add_noise: bool = False,
    noise_params: tuple = (),
    noise_rng=None,
    sample_noise_fn: Callable = sample_log_normal_noise,
) -> pd.DataFrame:
    """Gather bounded chunks once and aggregate with np.add.reduceat."""
    groups = selected_cell_id.groupby(level=0).indices
    sample_ids = list(groups)
    if not sample_ids:
        return pd.DataFrame(index=sample_ids, columns=source.columns, dtype=np.float64)
    positions = np.concatenate(list(groups.values()))
    tasks = selected_cell_id.iloc[positions]
    source_rows = source.index.get_indexer(tasks["selected_cell_id"])
    fraction_rows = cell_frac.index.get_indexer(tasks.index)
    fraction_columns = cell_frac.columns.get_indexer(tasks["cell_type"])
    if (source_rows < 0).any():
        raise ValueError("Selected cell IDs are absent from the expression reference.")
    if (fraction_rows < 0).any() or (fraction_columns < 0).any():
        raise ValueError("Selected sample IDs or cell types are absent from cell fractions.")
    fractions = cell_frac.to_numpy(dtype=np.float64)[fraction_rows, fraction_columns]
    rna = np.array([coefficients[ct] for ct in tasks["cell_type"]], dtype=np.float64)
    if not np.isfinite(fractions).all() or not np.isfinite(rna).all():
        raise ValueError("Encountered non-finite aggregation weights.")
    offsets = np.concatenate(([0], np.cumsum([len(group) for group in groups.values()])))
    n_genes = source.shape[1]
    # Allow two float64 expression temporaries within a 64 MiB budget.
    max_rows = max(1, (64 * 1024 ** 2) // max(1, n_genes * 8 * 2))
    output = np.empty((len(sample_ids), n_genes), dtype=np.float64)
    first = 0
    while first < len(sample_ids):
        last = first + 1
        while last < len(sample_ids) and offsets[last + 1] - offsets[first] <= max_rows:
            last += 1
        start, stop = offsets[first], offsets[last]
        expression = source.iloc[source_rows[start:stop]].to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(expression).all():
            raise ValueError("Encountered non-finite single-cell expression before aggregation.")
        with np.errstate(over="raise", invalid="raise"):
            try:
                if has_total_rna_coefficient:
                    expression *= rna[start:stop, None]
                expression *= fractions[start:stop, None]
                chunk_offsets = offsets[first:last] - start
                chunk_values = np.add.reduceat(expression, chunk_offsets, axis=0)
                if has_total_rna_coefficient:
                    totals = chunk_values.sum(axis=1, dtype=np.float64)
                    if not np.isfinite(totals).all() or (totals <= 0).any():
                        raise ValueError("Invalid total expression after RNA coefficient weighting.")
                    chunk_values = chunk_values / totals[:, None] * 1e6
                if add_noise:
                    noise_options = {} if noise_rng is None else {"random_state": noise_rng}
                    for idx in range(last - first):
                        noise = sample_noise_fn(
                            n_samples=n_genes, f=noise_params[0], **noise_options
                        )
                        noise_sum = noise.sum()
                        if noise_sum > noise_params[1]:
                            noise = noise / noise_sum * noise_params[1]
                        chunk_values[idx] += noise
                output[first:last] = chunk_values
            except FloatingPointError as exc:
                raise ValueError("Failed to aggregate extreme or non-finite expression values.") from exc
        first = last
    if not np.isfinite(output).all():
        raise ValueError("Encountered non-finite aggregated expression.")
    return pd.DataFrame(output, index=sample_ids, columns=source.columns)


def aggregate_lazy_sct_bulk(
    sct_dataset_reader,
    selected_cell_id: pd.DataFrame,
    cell_frac: pd.DataFrame,
    ct2rna_coefficient: Dict[str, float],
    chunk_size: int = 512,
    add_noise: bool = False,
    noise_params: tuple = (),
    noise_rng=None,
    sample_noise_fn: Callable = sample_log_normal_noise,
) -> Dict[str, pd.Series]:
    """Aggregate bulk mixtures from a backed/lazy SCT reader in bounded chunks."""
    if sct_dataset_reader is None:
        raise RuntimeError("Lazy SCT reader is not available for aggregation.")

    sample_order = list(dict.fromkeys(selected_cell_id.index.to_list()))
    sample_accumulators: Dict[str, Optional[np.ndarray]] = {sample_id: None for sample_id in sample_order}
    gene_index = None

    for start in range(0, len(selected_cell_id), chunk_size):
        chunk_meta = selected_cell_id.iloc[start : start + chunk_size].copy()
        chunk_ids = chunk_meta["selected_cell_id"].astype(str).to_list()
        chunk_df = sct_dataset_reader.get_rows_df(chunk_ids, convert_to_tpm=True)
        if gene_index is None:
            gene_index = chunk_df.columns

        expression_matrix = chunk_df.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(expression_matrix).all():
            raise ValueError("Encountered non-finite lazy SCT expression values before aggregation.")

        chunk_sample_ids = chunk_meta.index.to_list()
        chunk_cell_types = chunk_meta["cell_type"].to_list()
        weights = np.array(
            [
                float(cell_frac.loc[sample_id, cell_type]) * float(ct2rna_coefficient.get(cell_type, 1.0))
                for sample_id, cell_type in zip(chunk_sample_ids, chunk_cell_types)
            ],
            dtype=np.float64,
        )
        if not np.isfinite(weights).all():
            raise ValueError("Encountered non-finite lazy SCT aggregation weights.")

        weighted_expression = expression_matrix * weights.reshape(-1, 1)
        chunk_sample_index = pd.Index(chunk_sample_ids)
        for sample_id in chunk_sample_index.unique():
            sample_values = np.sum(
                weighted_expression[chunk_sample_index == sample_id],
                axis=0,
                dtype=np.float64,
            )
            if sample_accumulators[sample_id] is None:
                sample_accumulators[sample_id] = sample_values
            else:
                sample_accumulators[sample_id] += sample_values

    simulated_exp: Dict[str, pd.Series] = {}
    for sample_id in sample_order:
        aggregated = sample_accumulators[sample_id]
        if aggregated is None or not np.isfinite(aggregated).all():
            raise ValueError(f'Encountered invalid lazy SCT aggregated expression for sample "{sample_id}".')
        current_series = pd.Series(aggregated, index=gene_index)
        if add_noise:
            noise_options = {} if noise_rng is None else {"random_state": noise_rng}
            noise = sample_noise_fn(
                n_samples=len(current_series), f=noise_params[0], **noise_options
            )
            if noise.sum() > noise_params[1]:
                noise = noise / np.sum(noise) * noise_params[1]
            current_series = current_series + noise
        simulated_exp[sample_id] = current_series

    return simulated_exp


def map_cell_ids_to_expression(
    generator,
    selected_cell_id: pd.DataFrame,
    sc_dataset: str = DatasetType.MERGED_SC,
    simu_method: str = SimuMethod.AVERAGE,
    cell_frac: Optional[pd.DataFrame] = None,
    gep_type: str = "MCT",
    add_noise: bool = False,
    noise_params: tuple = (),
    noise_rng=None,
    sct_noise_seeds=None,
) -> pd.DataFrame:
    """Aggregate single-cell expression to SCT or Mixed bulk profiles."""
    lazy_sct_reader = None
    if sc_dataset == DatasetType.SCT:
        sc_ds_df = generator.sct_dataset_df
        lazy_sct_reader = generator.sct_dataset_reader
    elif sc_dataset == DatasetType.MERGED_SC:
        sc_ds_df = generator.merged_sc_dataset_df
    else:
        sc_ds_df = generator.generated_sc_dataset_df

    if gep_type == "SCT":
        return aggregate_sct_expression(
            selected_cell_id=selected_cell_id,
            sc_ds_df=sc_ds_df,
            lazy_sct_reader=lazy_sct_reader,
            simu_method=simu_method,
            sct_noise_seeds=sct_noise_seeds,
        )

    assert simu_method == "mul", "Only support matrix multiplication for generating MCT"
    subtype2cell_type = {i: k for k, v in generator.cell_type2subtype.items() for i in v}
    ct2rna_coefficient = {ct: 1.0 for ct in selected_cell_id["cell_type"].unique()}
    if generator.total_rna_coefficient:
        for cell_type in selected_cell_id["cell_type"].unique():
            if cell_type in generator.total_rna_coefficient:
                ct2rna_coefficient[cell_type] = generator.total_rna_coefficient[cell_type]
            elif (cell_type in subtype2cell_type) and (
                subtype2cell_type[cell_type] in generator.total_rna_coefficient
            ):
                ct2rna_coefficient[cell_type] = generator.total_rna_coefficient[
                    subtype2cell_type[cell_type]
                ]
            else:
                ct2rna_coefficient[cell_type] = 1.0
        generator._maybe_log_total_rna_coefficients(ct2rna_coefficient)

    single_row_ids = (
        not selected_cell_id["selected_cell_id"].astype(str).str.contains(";", regex=False).any()
    )
    if sc_ds_df is not None and sc_ds_df.index.is_unique and single_row_ids:
        noise_options = {} if noise_rng is None else {"noise_rng": noise_rng}
        simulated_exp_df = generator._aggregate_eager_bulk(
            selected_cell_id,
            cell_frac,
            sc_ds_df,
            ct2rna_coefficient,
            add_noise,
            noise_params,
            **noise_options,
        )
        return non_log2cpm(simulated_exp_df, sum_exp=1e6).round(3)

    if lazy_sct_reader is not None and single_row_ids:
        noise_options = {} if noise_rng is None else {"noise_rng": noise_rng}
        simulated_exp = generator._aggregate_lazy_sct_bulk(
            selected_cell_id=selected_cell_id,
            cell_frac=cell_frac,
            ct2rna_coefficient=ct2rna_coefficient,
            add_noise=add_noise,
            noise_params=noise_params,
            **noise_options,
        )
    else:
        def _get_expression_rows(cell_ids: List[str]) -> pd.DataFrame:
            if sc_ds_df is not None:
                return sc_ds_df.loc[cell_ids, :].copy()
            if lazy_sct_reader is not None:
                return lazy_sct_reader.get_rows_df(cell_ids, convert_to_tpm=True)
            raise RuntimeError("Single-cell expression data is not loaded.")

        simulated_exp = {}
        for sample_id, group in selected_cell_id.groupby(level=0):
            cell_ids = group["selected_cell_id"].to_list()
            current_merged = _get_expression_rows(cell_ids)
            expression_matrix = current_merged.to_numpy(dtype=np.float64, copy=True)
            _cell_types = group["cell_type"].to_list()
            current_cell_frac = (
                cell_frac.loc[sample_id, _cell_types].to_numpy(dtype=np.float64).reshape(-1, 1)
            )
            if not np.isfinite(expression_matrix).all():
                raise ValueError(
                    f'Encountered non-finite single-cell expression values for sample "{sample_id}" '
                    "before aggregation."
                )
            if not np.isfinite(current_cell_frac).all():
                raise ValueError(
                    f'Encountered non-finite cell fractions for sample "{sample_id}" before aggregation.'
                )
            if generator.total_rna_coefficient:
                rna_coeffs = np.array(
                    [ct2rna_coefficient.get(ct, 1.0) for ct in _cell_types],
                    dtype=np.float64,
                ).reshape(-1, 1)
                expression_matrix *= rna_coeffs

            with np.errstate(over="raise", invalid="raise"):
                try:
                    matrix_mul = np.sum(
                        expression_matrix * current_cell_frac,
                        axis=0,
                        dtype=np.float64,
                    ).reshape(-1, 1)
                except FloatingPointError as exc:
                    raise ValueError(
                        f'Failed to aggregate expression for sample "{sample_id}" because the '
                        "expression matrix contains extreme or non-finite values."
                    ) from exc

            if not np.isfinite(matrix_mul).all():
                raise ValueError(
                    f'Encountered non-finite aggregated expression for sample "{sample_id}". '
                    "Please check the single-cell expression scale and total_rna_coefficient values."
                )
            if generator.total_rna_coefficient:
                total_expression = float(np.sum(matrix_mul, dtype=np.float64))
                if not np.isfinite(total_expression) or total_expression <= 0:
                    raise ValueError(
                        f'Invalid total expression ({total_expression}) for sample "{sample_id}" '
                        "after RNA coefficient weighting."
                    )
                matrix_mul = matrix_mul / total_expression * 1e6

            simulated_exp[sample_id] = pd.Series(matrix_mul.flatten(), index=current_merged.columns)
            if add_noise:
                noise_options = {} if noise_rng is None else {"random_state": noise_rng}
                noise = generator._sample_noise(
                    n_samples=len(simulated_exp[sample_id]),
                    f=noise_params[0],
                    **noise_options,
                )
                if noise.sum() > noise_params[1]:
                    noise = noise / np.sum(noise) * noise_params[1]
                simulated_exp[sample_id] += noise

    simulated_exp_df = pd.DataFrame.from_dict(simulated_exp, orient="index")
    simulated_exp_df = non_log2cpm(simulated_exp_df, sum_exp=1e6)
    return simulated_exp_df.round(3)
