"""Legacy GEP filtering helpers extracted from BulkGEPGenerator."""

import logging
import os
import warnings
from typing import Union

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.decomposition import PCA
from sklearn.exceptions import InconsistentVersionWarning

from ..utility import (
    ExpObj,
    QueryNeighbors,
    ReadExp,
    check_dir,
    get_gene_list_filtered_by_quantile_range,
    get_quantile,
    log2_transform,
    non_log2cpm,
    safe_pca_transform,
)

logger = logging.getLogger(__name__)


def filter_gep_by_reference(
    generator,
    simulated_gep: pd.DataFrame,
    n_top: int = None,
    *,
    exp_obj_cls=ExpObj,
) -> Union[pd.DataFrame, None]:
    """Filter generated GEPs by marker-ratio neighbor distance to a reference."""
    exp_obj_simu_gep = exp_obj_cls(exp_file=simulated_gep, exp_type="TPM")
    exp_obj_simu_gep.cal_marker_gene_ratio(
        agg_methods={"CD4 T": "max", "B Cells": "max"},
        cell_types=generator.cell_type_used,
    )
    marker_ratio_simu_gep = exp_obj_simu_gep.get_marker_ratios()

    if generator.q_dis_nn_ref_upper == 0:
        qn1 = QueryNeighbors(df_file=generator.marker_ratio_ref)
        generator.q_dis_nn_ref_upper = qn1.get_quantile_of_nn_distance(
            quantile=generator.filtering_quantile_upper
        )
        logger.info(
            f"Quantile distance of {generator.filtering_quantile_upper * 100}% is: "
            f"{generator.q_dis_nn_ref_upper}"
        )

    qn2 = QueryNeighbors(df_file=marker_ratio_simu_gep)
    current_ref_nc = sorted(generator.ref_neighbor_counter.items(), key=lambda x: x[1])
    _keep_ref = [i for i, j in current_ref_nc if j < generator.n_neighbors_each_ref]
    ref_neighbors_within_radius = qn2.get_neighbors_by_radius(
        radius=generator.q_dis_nn_ref_upper,
        n_top=n_top,
        share_neighbors=False,
        q_df_file=generator.marker_ratio_ref.loc[_keep_ref, :].copy(),
    )
    ref2n_neighbors = ref_neighbors_within_radius.groupby(ref_neighbors_within_radius.index).count()
    for i, n_n in ref2n_neighbors.iterrows():
        generator.ref_neighbor_counter[i] += n_n["nn"]
    if ref_neighbors_within_radius.shape[0] > 0:
        return simulated_gep.loc[ref_neighbors_within_radius["nn"], :].copy()
    return None


def filter_simulated_geps(
    generator,
    simulated_gep,
    simulated_gep_bak,
    reference_file,
    ref_exp_type,
    filtering_method,
    sample_id_for_filtering,
    gene_list_in_sc_ds,
    high_corr_gene_list,
    filtering_by_gene_range,
    min_percentage_within_gene_range,
    gene_quantile_range,
    filtering_in_pca_space,
    pca_n_components,
    norm_ord,
    n_top,
    show_filtering_info,
    *,
    exp_obj_cls=ExpObj,
    pca_transform_fn=safe_pca_transform,
    quantile_filter_fn=get_gene_list_filtered_by_quantile_range,
):
    """Legacy per-chunk filtering (Marker Ratio, Distance, PCA, Gene Range)."""
    exp_ref_df = None
    exp_obj_ref = None

    def _load_reference_df(existing_obj=None) -> pd.DataFrame:
        reference_obj = (
            existing_obj
            if existing_obj is not None
            else exp_obj_cls(exp_file=reference_file, exp_type=ref_exp_type)
        )
        reference_df = reference_obj.get_exp()
        if sample_id_for_filtering:
            filtered_ref_df = reference_df.loc[reference_df.index.isin(sample_id_for_filtering)]
            if filtered_ref_df.empty:
                logger.warning(
                    "No reference samples matched the requested filtering_ref_types; "
                    "using the full reference cohort instead."
                )
            else:
                reference_df = filtered_ref_df
        return reference_df

    def _pca_input_matrix(df: pd.DataFrame, label: str) -> np.ndarray:
        values = df.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains non-finite values before PCA.")
        return values

    if high_corr_gene_list is not None:
        gene_list_in_sc_ds = high_corr_gene_list
        simulated_gep = simulated_gep.loc[:, gene_list_in_sc_ds]
        simulated_gep = non_log2cpm(simulated_gep)

    if generator.m_gep_ref is None or filtering_method == "marker_ratio":
        exp_obj_ref = exp_obj_cls(exp_file=reference_file, exp_type=ref_exp_type)
        exp_ref_df = _load_reference_df(existing_obj=exp_obj_ref)

    if filtering_method == "marker_ratio":
        if generator.marker_ratio_ref is None:
            exp_obj_ref.cal_marker_gene_ratio(
                agg_methods={"CD4 T": "max", "B Cells": "max"},
                cell_types=generator.cell_type_used,
            )
            generator.marker_ratio_ref = exp_obj_ref.get_marker_ratios()

            n_ref = generator.marker_ratio_ref.shape[0]
            if n_ref < generator.n_samples:
                generator.n_neighbors_each_ref = int(np.ceil(generator.n_samples / max(1, n_ref - 1000)))
            if not generator.ref_neighbor_counter:
                generator.ref_neighbor_counter = {i: 0 for i in generator.marker_ratio_ref.index}
            n_top = min(n_top, generator.n_neighbors_each_ref)

        simulated_gep = generator._filter_gep_by_reference(simulated_gep, n_top=n_top)

        if (simulated_gep is None) or (simulated_gep.shape[0] < 50):
            increment = 0.001 if generator.filtering_quantile_upper < 0.999 else 0.0001
            generator.filtering_quantile_upper += increment
            qn1 = QueryNeighbors(df_file=generator.marker_ratio_ref)
            generator.q_dis_nn_ref_upper = qn1.get_quantile_of_nn_distance(
                quantile=generator.filtering_quantile_upper
            )
            print(
                f"   > Adjusting filtering quantile to {generator.filtering_quantile_upper:.4f} "
                f"(Dist: {generator.q_dis_nn_ref_upper:.4f})"
            )

    if filtering_by_gene_range and simulated_gep is not None:
        if exp_ref_df is None:
            exp_ref_df = _load_reference_df()
        quantile_range = [0.005, 0.5, 0.995] if gene_quantile_range is None else gene_quantile_range
        q_col_name = ["q_" + str(int(q * 1000) / 10) for q in quantile_range]
        tcga_gene_info = get_quantile(
            exp_ref_df, quantile_range=quantile_range, col_name=q_col_name
        )
        valid_gep_list = []
        for _, row in simulated_gep.iterrows():
            current_gene_list = quantile_filter_fn(
                bulk_exp=row,
                tcga_exp=exp_ref_df,
                tcga_gene_info=tcga_gene_info,
                quantile_range=quantile_range,
                q_col_name=q_col_name,
            )
            valid_gep_list.append(
                len(current_gene_list) / exp_ref_df.shape[1] >= min_percentage_within_gene_range
            )
        if show_filtering_info:
            logger.info(f"{np.sum(valid_gep_list)} were kept after filtering by gene range.")
        simulated_gep = simulated_gep.loc[valid_gep_list, :].copy()

    if simulated_gep is None or simulated_gep.empty:
        return None

    if (filtering_method in ["median_gep", "mean_gep", "linear_mmd"]) and (simulated_gep is not None):
        if filtering_in_pca_space:
            if exp_ref_df is None:
                exp_ref_df = _load_reference_df()
            pca_model_dir = os.path.dirname(os.path.dirname(reference_file))
            pca_model_dir = os.path.join(pca_model_dir, f"pca_model_{pca_n_components}")
            check_dir(pca_model_dir)
            pca_model_path = os.path.join(pca_model_dir, "tcga_pca_model_for_gep_filtering.pkl")
            gene_list_in_pca_file_path = os.path.join(pca_model_dir, "gene_list_for_pca.csv")
            if os.path.exists(pca_model_path) and os.path.exists(gene_list_in_pca_file_path):
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always", InconsistentVersionWarning)
                    pca_model = load(pca_model_path)
                version_warning = any(
                    issubclass(current_warning.category, InconsistentVersionWarning)
                    for current_warning in caught_warnings
                )
                if version_warning:
                    logger.warning(
                        "Stored PCA model %s was created with a different scikit-learn version; "
                        "retraining it with the current environment.",
                        pca_model_path,
                    )
                    pca_model = None
                else:
                    gene_list_in_pca = pd.read_csv(
                        gene_list_in_pca_file_path, index_col="0"
                    ).index.to_list()
                    generator._maybe_log_pca_model_loaded(
                        pca_model_path=pca_model_path,
                        gene_list_in_pca_file_path=gene_list_in_pca_file_path,
                        n_genes=len(gene_list_in_pca),
                    )
                    exp_obj_ref = ReadExp(exp_file=exp_ref_df, exp_type=ref_exp_type)
                    exp_obj_ref.align_with_gene_list(gene_list=gene_list_in_pca, fill_not_exist=True)
                    exp_ref_df = exp_obj_ref.get_exp()
            else:
                pca_model = None

            if pca_model is None:
                pca_model = PCA(n_components=pca_n_components, random_state=42)
                ref_cols = set(exp_ref_df.columns)
                gene_list_in_pca = list(dict.fromkeys(g for g in gene_list_in_sc_ds if g in ref_cols))
                exp_ref_df = exp_ref_df.loc[:, gene_list_in_pca].copy()
                if exp_ref_df.shape[0] == 0:
                    raise ValueError(
                        "Reference expression matrix is empty after filtering and cannot be used for PCA."
                    )
                exp_ref_df = non_log2cpm(exp_ref_df)
                exp_ref_df_log = log2_transform(exp_ref_df)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    pca_model.fit(_pca_input_matrix(exp_ref_df_log, "Reference expression matrix"))
                dump(pca_model, pca_model_path)
                pd.DataFrame(gene_list_in_pca).to_csv(gene_list_in_pca_file_path)
            generator.gep_filtering_pca_target = pca_model.n_components
            generator.gep_filtering_n_pcs = int(pca_model.n_components_)
            if exp_ref_df.shape[0] == 0:
                raise ValueError(
                    "Reference expression matrix is empty after filtering and cannot be used for PCA."
                )
            assert np.all(exp_ref_df.columns == gene_list_in_pca)
            exp_ref_df = log2_transform(exp_ref_df)
            exp_ref_df = pca_transform_fn(pca_model, exp_ref_df, label="Reference expression matrix")
            exp_ref_df = pd.DataFrame(
                exp_ref_df, index=range(exp_ref_df.shape[0]), columns=range(exp_ref_df.shape[1])
            )
            if not os.path.exists(os.path.join(pca_model_dir, "tcga_pca_ref.csv")):
                exp_ref_df.to_csv(os.path.join(pca_model_dir, "tcga_pca_ref.csv"))
            cumsum = np.cumsum(pca_model.explained_variance_ratio_)
            d = len(cumsum)
            generator._maybe_log_pca_variance_summary(
                pca_model_path=pca_model_path,
                n_components=d,
                explained_variance_pct=float(cumsum.max() * 100),
            )
            simulated_gep_obj = ReadExp(exp_file=simulated_gep, exp_type="TPM")
            simulated_gep_obj.align_with_gene_list(gene_list=gene_list_in_pca, fill_not_exist=True)
            simulated_gep = simulated_gep_obj.get_exp()
            assert np.all(simulated_gep.columns == gene_list_in_pca)
            simulated_gep = log2_transform(simulated_gep)
            surviving_sample_ids = simulated_gep.index.copy()
            simulated_gep = pca_transform_fn(
                pca_model, simulated_gep, label="Simulated expression matrix"
            )
            simulated_gep = pd.DataFrame(
                simulated_gep, index=surviving_sample_ids, columns=range(simulated_gep.shape[1])
            )
        assert np.all(exp_ref_df.columns == simulated_gep.columns)

        if generator.m_gep_ref is None:
            if "mean_gep" in filtering_method or "linear_mmd" in filtering_method:
                generator.m_gep_ref = exp_ref_df.mean(axis=0).values.reshape(1, -1)
            else:
                generator.m_gep_ref = exp_ref_df.median(axis=0).values.reshape(1, -1)

            dist_ref = np.linalg.norm(exp_ref_df - generator.m_gep_ref, ord=norm_ord, axis=1)
            if "linear_mmd" in filtering_method:
                dist_ref = dist_ref ** 2

            generator.q_dis_nn_ref_upper = np.quantile(dist_ref, generator.filtering_quantile_upper)
            if generator.filtering_quantile_lower is not None:
                generator.q_dis_nn_ref_lower = np.quantile(dist_ref, generator.filtering_quantile_lower)

        dis_simu = np.linalg.norm(simulated_gep.values - generator.m_gep_ref, ord=norm_ord, axis=1)
        if "linear_mmd" in filtering_method:
            dis_simu = dis_simu ** 2

        mask = dis_simu <= generator.q_dis_nn_ref_upper
        if generator.filtering_quantile_lower is not None:
            mask &= dis_simu >= generator.q_dis_nn_ref_lower

        simulated_gep = simulated_gep.loc[mask]

    if simulated_gep is not None and not simulated_gep.empty:
        return simulated_gep_bak.loc[simulated_gep.index].copy()
    return None
