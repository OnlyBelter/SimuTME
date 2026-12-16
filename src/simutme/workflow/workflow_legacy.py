"""Legacy gene-list filtering and PCA plotting workflow helpers."""

import json
import os
import sys
import yaml
import logging
import numpy as np
import pandas as pd
from contextlib import nullcontext
from pathlib import Path
from joblib import dump, load
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Literal, Optional
from threadpoolctl import threadpool_limits

from ..config import DEFAULT_OUTPUT_MARKER_GENE_LIST
from ..utility import (
    do_pca_analysis,
    plot_pca,
    safe_pca_transform,
    cal_corr_gene_exp_with_cell_frac,
    ReadH5AD,
    ReadExp,
    create_h5ad_dataset,
    check_dir,
    non_log2cpm,
    log2_transform,
    get_gene_list_filtered_by_quantile_range,
)
from ..simulation import BulkGEPGenerator, SingleCellTypeGEPGenerator, GEPGenerationConfig
from ..simulation.all_cell_neighbors import validate_cell_cap
from ..simulation.comparison_pca import (
    RANDOMIZED_PCA_OVERSAMPLES,
    RANDOMIZED_PCA_POWER_ITERATIONS,
    RANDOMIZED_PCA_VERSION,
    fit_streaming_comparison_pca,
)
from ..simulation.sampling import (
    estimate_cell_prop_maxima_from_pred_cell_props,
    estimate_dirichlet_alpha_from_pred_cell_props,
    flatten_cell_type2subtype,
    format_segment_fraction_caps,
    get_default_dirichlet_alpha,
    merge_cell_prop_prior_with_maxima,
    normalize_dirichlet_alpha,
    resolve_segment_cell_prop_prior,
    restrict_cell_type2subtype_to_output_types,
)
from ..sct_imputation import run_sorted_bulk_guided_sct_imputation
from ..simulation.sample_diversity import run_sct_sample_diversity_analysis
from ..simulation.simu_helper import normalize_n_base_values
from ..simulation.sampling_seeds import validate_seed
from ..simulation.filtering import (
    FixedGeneFilter,
    NORMALIZATION_VERSION,
    identity_hash,
    identity_differs_only_in_cached_refilter_fields,
    normalize_selected,
    select_fixed_genes,
    reference_variance_mask,
    validate_metadata,
    normalize_cancer_type_overrides,
    validate_cancer_type_pca_target,
    validate_gep_filtering_method,
    write_metadata,
)
from .config_helpers import (
    _resolve_pca_sample_counts,
    _read_gene_list_file,
    _resolve_quantile_triplet,
    _format_quantile_label,
    _resolve_quantile_col_names,
    _parse_pca_component_value,
    _resolve_mixed_sct_loading_mode,
    _resolve_positive_float,
)
from .pca_helpers import (
    _nested_pca_sample_indices,
    _comparison_plot_inputs,
    _pca_batch_slices,
    _export_pca_gene_loadings,
)
from .reporting import (
    _build_mixed_dataset_summary as _build_mixed_summary_impl,
    _write_statistics_summary,
    _write_mixed_n_base_distribution,
)
from .artifacts import (
    _safe_filename,
    _build_filtered_h5ad_path,
    _post_gep_rebuild_marker_path,
    _write_json_atomically,
)
from .post_gep import (
    _post_gep_gene_quantile_filter as _filter_post_gep_quantiles,
    _post_gep_rebuild_artifacts as _collect_post_gep_rebuild_artifacts,
    _prepare_post_gep_quantile_rebuild as _prepare_post_gep_rebuild,
    _run_cached_post_gep_refilter as _cached_post_gep_refilter_impl,
)


def _wf():
    return sys.modules["simutme.workflow"]

from .workflow_config import SimuConfig


def get_gene_list_for_filtering(bulk_exp_file: str | Path, tcga_file: str | Path, result_file_path: str | Path, q_col_name: list = None,
                                filtering_type: str = 'quantile_range',
                                corr_threshold: float = 0.3, n_gene_max: int = 1000,
                                corr_result_fp: str = None, quantile_range: list = None,
                                correlation_reference_file: str | Path | None = None,
                                full_corr_result_fp: str | Path | None = None,
                                force_recompute: bool = False) -> list:
    """
    Perform gene-level filtering based on the specific filtering type.

    :param bulk_exp_file: str, Path to the simulated bulk expression file in log2(TPM + 1) format to be filtered.
    :param tcga_file: str, Path to the TCGA reference file in TPM format
    :param result_file_path: str, Path where the filtered gene list will be saved.
    :param q_col_name: list, Optional. Column names for quantile ranges.
    :param filtering_type: str, Specify the method of filtering. Options include: 'high_corr_gene', 'quantile_range', 'all_genes', 'high_corr_gene_and_quantile_range'
      - 'high_corr_gene': Select genes that their expression values have high correlation with the cell proportions of any cell type
      - 'quantile_range': Select genes with their median of expression values within the [q_5, q_95] quantile range of their counterparts in TCGA (default)
    :param corr_result_fp: str, path to the result file after 'high_corr_gene' filtering
    :param correlation_reference_file: optional full gene/cell-type correlation matrix to reuse
    :param full_corr_result_fp: optional path for the unfiltered correlation matrix
    :param force_recompute: recompute the selected gene list using current thresholds
    :param quantile_range: tuple,  (lower_quantile, median_quantile, upper_quantile). Genes are removed if their median expression in simulated bulk GEPs is outside this range in TCGA data
        of the corresponding gene in TCGA dataset will be removed


    :param corr_threshold: float, correlation threshold for gene filtering
    :param n_gene_max: int, maximum number of genes to select for each cell type during 'high_corr_gene' filtering
    :return: list, filtered gene list
    """

    assert filtering_type in ['high_corr_gene', 'quantile_range', 'all_genes', 'high_corr_gene_and_quantile_range'], \
        f'filtering_type: {filtering_type} is not supported, only support high_corr_gene, quantile_range, all_genes, ' \
        f'high_corr_gene_and_quantile_range'
    if force_recompute or not os.path.exists(result_file_path):
        bulk_exp = _wf().ReadH5AD(bulk_exp_file).get_df(convert_to_tpm=True)
        tcga_obj = _wf().ReadExp(tcga_file, exp_type='TPM')
        tcga_obj.align_with_gene_list(gene_list=bulk_exp.columns.to_list())  # common genes will be kept
        tcga_obj.to_log2cpm1p()
        tcga = tcga_obj.get_exp()
        bulk_exp = bulk_exp.loc[:, tcga.columns].copy()
        bulk_exp = non_log2cpm(bulk_exp)
        bulk_exp = log2_transform(bulk_exp)
        assert (len(tcga.columns) == len(bulk_exp.columns)) and np.all(tcga.columns == bulk_exp.columns), \
            f'Columns of bulk_exp and tcga are not the same'
        gene_list = []
        if 'high_corr_gene' in filtering_type:
            h5_obj = _wf().ReadH5AD(bulk_exp_file)
            gene_exp = h5_obj.get_df(convert_to_tpm=True)
            cell_frac = h5_obj.get_cell_fraction()
            correlation_df = None
            if correlation_reference_file:
                correlation_df = pd.read_csv(correlation_reference_file, index_col=0)
                missing_cell_types = [
                    cell_type
                    for cell_type in cell_frac.columns
                    if cell_type not in correlation_df.columns
                ]
                if missing_cell_types:
                    raise ValueError(
                        f'Correlation reference "{correlation_reference_file}" is missing target cell types: '
                        f'{missing_cell_types}.'
                    )
                correlation_df = correlation_df.loc[
                    correlation_df.index.isin(bulk_exp.columns),
                    cell_frac.columns,
                ]
                if correlation_df.empty:
                    raise ValueError(
                        f'Correlation reference "{correlation_reference_file}" has no genes shared '
                        "with the target Mixed dataset and TCGA reference."
                    )
            corr_df = cal_corr_gene_exp_with_cell_frac(gene_exp=gene_exp, cell_frac=cell_frac,
                                                       result_file_path=corr_result_fp, filtered_by_corr=corr_threshold,
                                                       filter_by_num=n_gene_max,
                                                       full_correlation_file_path=(
                                                           full_corr_result_fp
                                                           if correlation_df is None
                                                           else None
                                                       ),
                                                       correlation_df=correlation_df)
            del gene_exp
            gene_list = corr_df.index.to_list()
            logging.info(f'{len(gene_list)} genes are selected by high correlation')
        if 'quantile_range' in filtering_type:
            # both bulk_exp and tcga are in log-space
            gene_list_qr = _wf().get_gene_list_filtered_by_quantile_range(bulk_exp=bulk_exp, tcga_exp=tcga,
                                                                    quantile_range=quantile_range,
                                                                    q_col_name=q_col_name)
            logging.info(f'{len(gene_list_qr)} genes are selected by quantile range')
            if len(gene_list) > 0:  # if high-correlation genes exist, then filter by high-correlation genes
                gene_list = [gene for gene in gene_list if gene in gene_list_qr]
                logging.info(f'{len(gene_list)} genes are selected by both high correlation and quantile range')
            else:
                gene_list = gene_list_qr
        if filtering_type == 'all_genes':
            gene_list = bulk_exp.columns.to_list()
            logging.info(f'All {len(gene_list)} genes will be used')

        gene_list_df = pd.DataFrame(columns=['gene_name'])
        gene_list_df['gene_name'] = gene_list
        gene_list_df.to_csv(result_file_path, index=False)
    else:
        logging.info(f'Loading the gene list from file: {result_file_path}')
        gene_list_df = pd.read_csv(result_file_path)
        gene_list = gene_list_df['gene_name'].to_list()
    return gene_list


def filtering_by_gene_list_and_pca_plot(bulk_exp: pd.DataFrame, tcga_exp: pd.DataFrame, gene_list: list,
                                        result_dir: str, simu_dataset_name: str,
                                        n_components=5, pca_model_name_postfix='', bulk_exp_type='log_space',
                                        tcga_exp_type='TPM', pca_model_file_path=None, pca_data_file_path=None,
                                        h5ad_file_path=None, cell_frac_file: pd.DataFrame = None, figsize=(5, 5),
                                        if_plot_pca: bool = False, normalized_log_inputs: bool = False,
                                        reference_color_code: np.ndarray | None = None):
    """
    Applying gene-level filtering based on a specific gene list to simulated bulk GEPs.
    After filtering, the bulk GEPs are rescaled to log2(TPM+1).
    And perform PCA and plot the results for both filtered bulk GEPs and TCGA samples.

    :param bulk_exp: pd.DataFrame, Simulated bulk expression data in log2cpm1p format.
    :param tcga_exp: pd.DataFrame, TCGA expression data in TPM format.
    :param gene_list: list, List of gene names used to filter the bulk GEPs.
    :param result_dir: str, Directory where results will be saved.
    :param simu_dataset_name: str, Name of the simulated dataset
    :param n_components: int, Number of PCA components to compute. Must be >= 2.
    :param pca_model_name_postfix: str, Postfix for naming the PCA model file.
    :param bulk_exp_type: str, Type of bulk GEPs, either 'TPM' or 'log_space'.
    :param tcga_exp_type: str, Type of TCGA samples, either 'TPM' or 'log_space'.
    :param pca_model_file_path: str, Path to save the fitted PCA model.
    :param pca_data_file_path: str, Path to save the PCA-transformed data.
    :param h5ad_file_path: str, Path to save the filtered bulk GEPs as a .h5ad file, if not None.
    :param cell_frac_file: pd.DataFrame, Cell proportion matrix used to generate simulated bulk GEPs. Required if h5ad_file_path is specified.
    :param figsize: tuple, Size of the figure for PCA plotting (width, height).
    :param if_plot_pca: boolean, if True plot PCA components using both simulated bulk GEPs and TCGA samples.
    :param reference_color_code: optional plot labels for TCGA samples in reference order.
    :return: None
    """
    if normalized_log_inputs:
        bulk_exp = bulk_exp.loc[:, gene_list].copy()
        tcga_exp = tcga_exp.loc[:, gene_list].copy()
    else:
        bulk_obj = _wf().ReadExp(bulk_exp, exp_type=bulk_exp_type)
        bulk_obj.align_with_gene_list(gene_list=gene_list)
        bulk_exp = bulk_obj.get_exp()

    # PCA and plot
    if if_plot_pca:
        if not normalized_log_inputs:
            bulk_linear = np.expm1(bulk_exp * np.log(2)) if bulk_exp_type == "log_space" else bulk_exp
            bulk_exp = np.log2(normalize_selected(bulk_linear, gene_list, "Comparison bulk") + 1)
            tcga_linear = np.expm1(tcga_exp * np.log(2)) if tcga_exp_type == "log_space" else tcga_exp
            tcga_exp = np.log2(normalize_selected(tcga_linear, gene_list, "Comparison reference") + 1)

        check_dir(result_dir)
        assert n_components >= 2, 'n_components must be >= 2'
        reuse_existing_pca = (
            pca_data_file_path is not None and
            pca_model_file_path is not None and
            os.path.exists(pca_data_file_path) and
            os.path.exists(pca_model_file_path)
        )
        if not reuse_existing_pca:
            if pca_data_file_path is not None and os.path.exists(pca_data_file_path):
                logging.info(
                    'PCA data exists without a reusable PCA model; recomputing PCA artifacts for %s.',
                    simu_dataset_name,
                )
            # combine both simulated bulk cell GEPs and TCGA dataset together
            simu_bulk_with_tcga = pd.concat([bulk_exp, tcga_exp])
            pca_model = _wf().do_pca_analysis(exp_df=simu_bulk_with_tcga, n_components=n_components,
                                        pca_result_fp=pca_model_file_path,
                                        save_model=pca_model_file_path is not None)
            pcs = safe_pca_transform(
                pca_model,
                simu_bulk_with_tcga,
                label='Combined simulated bulk and TCGA expression',
            )
            if n_components >= 3:
                pca_df = pd.DataFrame(pcs[:, range(3)], index=simu_bulk_with_tcga.index, columns=['PC1', 'PC2', 'PC3'])
            else:
                pca_df = pd.DataFrame(pcs[:, range(2)], index=simu_bulk_with_tcga.index, columns=['PC1', 'PC2'])
            if pca_data_file_path is not None:
                pca_df.to_csv(pca_data_file_path)
        else:
            logging.info(f'{pca_data_file_path} already exists, skip PCA analysis')
            pca_df = pd.read_csv(pca_data_file_path, index_col=0)
            pca_model = load(pca_model_file_path)

        if pca_model_file_path is not None:
            _export_pca_gene_loadings(pca_model, gene_list, pca_model_file_path)
        # plot
        title = f'{simu_dataset_name}_PCA_with_TCGA_{pca_model_name_postfix}'
        plot_data, color_code = _comparison_plot_inputs(
            pca_df, bulk_exp.shape[0], simu_dataset_name, reference_color_code
        )
        _wf().plot_pca(data=plot_data, figsize=figsize,
                 result_fp=os.path.join(result_dir, title + '.png'),
                 color_code=color_code, explained_variance_ratio=pca_model.explained_variance_ratio_)

    if h5ad_file_path is not None:
        assert cell_frac_file is not None, 'cell_frac_file should be provided if h5ad_file_path is not None'
        logging.info(f'Saving filtered bulk exp to file: {h5ad_file_path}')
        if not os.path.exists(h5ad_file_path):
            logging.info('Saving as .h5ad file...')
            dataset_info = f'Some genes were removed from this dataset for increasing the similarity ' \
                           f'between TCGA and simulated bulk cell GEPs. This similarity was evaluated by PCA analysis.'
            create_h5ad_dataset(simulated_bulk_exp_file_path=bulk_exp,
                                cell_fraction_file_path=cell_frac_file, dataset_info=dataset_info,
                                result_file_path=h5ad_file_path)

