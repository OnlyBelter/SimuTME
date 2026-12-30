import hashlib
import os
import json
import copy
import multiprocessing
from contextlib import contextmanager
from time import perf_counter
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from dataclasses import dataclass, fields
from typing import List, Dict, Union, Optional, Tuple, Any
import logging
logger = logging.getLogger(__name__)


from ..utility import check_dir, get_gene_list_filtered_by_quantile_range
from ..utility import ExpObj, ReadH5AD, read_single_cell_type_dataset
from ..utility import (
    get_available_threads,
    log2_transform,
    get_cell_num,
    create_h5ad_dataset,
    print_msg,
    safe_pca_transform,
)
from .aggregation import (
    aggregate_eager_bulk,
    aggregate_lazy_sct_bulk,
    map_cell_ids_to_expression,
    sample_log_normal_noise,
)
from .legacy_filtering import filter_gep_by_reference, filter_simulated_geps
from .staging import (
    check_intermediate_generated_gep,
    parallel_output_sizes,
    prepare_filtering_artifacts,
    resolve_active_expression_path,
    resolve_expression_staging_path,
    save_filtering_metadata,
    save_parallel_checkpoint,
    save_simulated_bulk_gep,
    validate_parallel_checkpoint,
)
from .sampling import (
    balanced_quota_dataset_probs,
    estimate_dirichlet_alpha_from_pred_cell_props,
    flatten_cell_type2subtype,
    format_segment_fraction_caps,
    generate_cell_fraction,
    normalize_dirichlet_alpha,
    restrict_cell_type2subtype_to_output_types,
)
from .simu_helper import (sample_random, sample_with_neighbors,
                          should_use_neighbor_sampling, SimuMethod, DatasetType,
                          NeighborSamplingScheme)
from .nneighbors_shared_memory import NeighborData
from .sampling_seeds import (
    MIXED_CANCER_TYPE_STREAM,
    MIXED_FRACTION_STREAM,
    MIXED_NOISE_STREAM,
    MIXED_SCT_STREAM,
    MIXED_SUBGROUP_STREAM,
    file_identity,
    resolve_dataset_seed,
    stream_rng,
    stream_words,
    validate_seed,
)
from .filtering import FixedGeneFilter, validate_gep_filtering_method


def get_cell_type_used(cell_type2subtype: Dict[str, List[str]], output_types: list[str] = None) -> Tuple[List[str], List[str],]:
    """Extracts used cell types and subtypes from the mapping dictionary."""
    cell_type_used = list(cell_type2subtype.keys())
    sub_cell_type_used = [i for v in cell_type2subtype.values() for i in v if i not in cell_type_used]  # exclude cell types without subtypes (same name)
    if output_types is not None:
        cell_type_used = [ct for ct in cell_type_used if ct in output_types]
        sub_cell_type_used = [sub_ct for sub_ct in sub_cell_type_used if sub_ct in output_types]
        all_types = set(cell_type_used + sub_cell_type_used)
        cell_type_not_existed = [ct for ct in output_types if ct not in all_types]
        if len(cell_type_not_existed) > 0:
            raise ValueError(f'The specified output_types contain cell types/subtypes not in the provided cell_type2subtype mapping: {cell_type_not_existed}. '
                             f'Please check the config.yaml file and try again.')
    return cell_type_used, sub_cell_type_used


def _candidate_batch_size(n_samples: int, filtering: bool) -> int:
    """Choose candidate profiles per iteration, oversampling filtered targets."""
    if filtering:
        return min(5000, n_samples * 30)
    return min(1000, n_samples)


@dataclass
class GEPGenerationConfig:
    """Configuration for GEP generation."""
    n_samples: int
    sampling_method_prop: str = 'segment'
    total_cell_number: int = 100
    n_threads: int = 10
    filtering: bool = True
    reference_file: Optional[Union[str, pd.DataFrame, Path]] = None
    ref_exp_type: Optional[str] = None
    gep_filtering_quantile: Tuple[Optional[float], float] = (None, 0.95)
    log_file_path: Optional[str] = None
    n_top: int = 20
    simu_method: str = 'mul'
    filtering_method: str = 'median_gep'
    add_noise: bool = False
    noise_params: tuple = ()
    filtering_ref_types: Optional[List[str]] = None
    show_filtering_info: bool = False
    cell_prop_prior: Optional[Dict] = None
    high_corr_gene_list: Optional[List[str]] = None
    filtering_by_gene_range: bool = False
    min_percentage_within_gene_range: float = 0.95
    gene_quantile_range: Optional[List[float]] = None
    filtering_in_pca_space: bool = False
    pca_n_components: Union[int, float] = 0.9
    norm_ord: int = 1
    dirichlet_alpha: Optional[Dict[str, float]] = None
    pred_cell_prop_file_path: Optional[Union[str, Path]] = None
    dirichlet_sampling_seed: Optional[int] = None
    segment_fraction_max_caps: Optional[Dict[str, float]] = None
    segment_fraction_cap_metadata: Optional[Dict[str, Any]] = None
    filtering_space: Optional[FixedGeneFilter] = None
    mixed_candidate_workers: int = 0
    mixed_candidate_seed: Optional[int] = None
    mixed_serial_seed: Optional[int] = None
    n_subgroup: Optional[int] = None
    max_samples_per_cancer_type: Optional[int] = None
    allow_cached_post_gep_refilter: bool = False

    def __post_init__(self):
        """Validate configuration."""
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if not isinstance(self.allow_cached_post_gep_refilter, bool):
            raise ValueError("allow_cached_post_gep_refilter must be a boolean.")
        if self.simu_method not in ('ave', 'mul'):
            raise ValueError(f"Invalid simu_method: {self.simu_method}")
        validate_gep_filtering_method(self.filtering_method)
        if (isinstance(self.mixed_candidate_workers, bool)
                or not isinstance(self.mixed_candidate_workers, (int, np.integer))
                or self.mixed_candidate_workers < 0):
            raise ValueError('"mixed_candidate_workers" must be a non-negative integer.')
        if self.mixed_candidate_seed is not None and (
            isinstance(self.mixed_candidate_seed, bool)
            or not isinstance(self.mixed_candidate_seed, (int, np.integer))
            or self.mixed_candidate_seed < 0
        ):
            raise ValueError('"mixed_candidate_seed" must be a non-negative integer or null.')
        validate_seed(self.mixed_serial_seed, "mixed_serial_seed")
        if self.n_subgroup is not None and (
            isinstance(self.n_subgroup, bool)
            or not isinstance(self.n_subgroup, (int, np.integer))
            or self.n_subgroup <= 0
        ):
            raise ValueError('"n_subgroup" must be a positive integer or null.')
        if self.n_subgroup is not None and (
            not self.filtering
            or self.filtering_method != "median_gep"
            or not self.filtering_in_pca_space
            or self.filtering_space is None
        ):
            raise ValueError(
                '"n_subgroup" requires enabled PCA-space "median_gep" filtering.'
            )
        if self.max_samples_per_cancer_type is not None:
            limit = self.max_samples_per_cancer_type
            if (isinstance(limit, (bool, np.bool_))
                    or not isinstance(limit, (int, np.integer)) or limit <= 0):
                raise ValueError('"max_samples_per_cancer_type" must be a positive integer or null.')
            self.max_samples_per_cancer_type = int(limit)
            if self.n_subgroup is None or self.filtering_space is None:
                raise ValueError(
                    '"max_samples_per_cancer_type" requires enabled PCA-space '
                    '"median_gep" filtering with n_subgroup.'
                )
            types = self.filtering_space.reference_cancer_type_groups
            if not types or self.n_samples > int(limit) * len(types):
                raise ValueError(
                    '"n_samples" exceeds the total max_samples_per_cancer_type '
                    'capacity of eligible reference cancer types.'
                )
        if self.filtering_space is not None and hasattr(self.filtering_space, "gep"):
            if self.n_subgroup != getattr(self.filtering_space.gep, "n_subgroup", None):
                raise ValueError(
                    '"n_subgroup" must match the value resolved into filtering_space.'
                )
        if self.mixed_candidate_workers:
            if self.mixed_candidate_seed is None:
                raise ValueError('"mixed_candidate_seed" is required for parallel candidates.')
            if (self.simu_method != "mul"
                    or self.sampling_method_prop not in ("segment", "dirichlet")
                    or not self.filtering or self.filtering_method not in ("mgep", "median_gep")
                    or self.filtering_space is None):
                raise ValueError(
                    "Parallel candidates require Mixed segment or Dirichlet sampling with "
                    "mgep or PCA-space L1 median_gep filtering."
                )
            if self.filtering_method == "median_gep" and (
                    not self.filtering_in_pca_space or self.norm_ord != 1
                    or not self.filtering_space.gep.filtering_in_pca_space
                    or self.filtering_space.gep.norm_ord != 1
                    or self.filtering_space.gep.filtering_method != "median_gep"):
                raise ValueError(
                    "Parallel median_gep requires matching PCA-space L1 filter settings."
                )
        if self.dirichlet_sampling_seed is not None and (
            isinstance(self.dirichlet_sampling_seed, bool)
            or not isinstance(self.dirichlet_sampling_seed, (int, np.integer))
            or self.dirichlet_sampling_seed < 0
        ):
            raise ValueError(
                '"dirichlet_sampling_seed" must be a non-negative integer or None.'
            )
        if self.pred_cell_prop_file_path not in (None, ""):
            self.pred_cell_prop_file_path = Path(self.pred_cell_prop_file_path)
            if not self.pred_cell_prop_file_path.exists():
                raise FileNotFoundError(
                    f'"pred_cell_prop_file_path" does not exist: {self.pred_cell_prop_file_path}'
                )
            if self.sampling_method_prop == "segment":
                if not self.filtering:
                    raise ValueError(
                        "Segment caps from pred_cell_prop_file_path require GEP filtering."
                    )
                if not self.segment_fraction_max_caps or not self.segment_fraction_cap_metadata:
                    raise ValueError(
                        "Segment prediction-file caps were not resolved before GEP generation."
                    )
            elif self.sampling_method_prop != "dirichlet":
                raise ValueError(
                    "pred_cell_prop_file_path supports Dirichlet alpha estimation or "
                    "GEP-filtered segment maximum caps only."
                )
        else:
            self.pred_cell_prop_file_path = None
            if self.segment_fraction_max_caps or self.segment_fraction_cap_metadata:
                raise ValueError("Segment fraction caps require pred_cell_prop_file_path.")
        if self.segment_fraction_max_caps and self.sampling_method_prop != "segment":
            raise ValueError("Empirical maximum caps are supported only with segment sampling.")


class BulkGEPGenerator:
    """
Generate simulated bulk gene expression profiles (GEPs) by aggregating single-cell datasets.

    Parameters
    ----------
    simu_bulk_dir : str or pathlib.Path
        Directory where simulated bulk GEPs and related outputs will be saved.
    merged_sc_dataset_file_path : str or pathlib.Path
        Path to the merged single-cell dataset (.h5ad).
    sct_dataset_file_path : str or pathlib.Path, optional
        Path to the single-cell tumor (sct) dataset file, if available. If None,
        only merged_sc_dataset_file_path will be used.
    cell_type2subtype : dict[str, list[str]]
        Mapping from major cell types to their subtypes.
    sc_dataset_ids : list[str]
        List of dataset IDs (batch labels) to select from the merged single-cell file.
    bulk_dataset_name : str, default="simulated_bulk"
        Name used to label the simulated bulk dataset (e.g., in file names or metadata).
    check_basic_info : bool, default=True
        If True, run basic consistency checks on the input single-cell datasets
        (e.g., gene overlap, cell type annotations).
    zero_ratio_threshold : float, default=0.97
        Threshold on the fraction of zero entries used to filter genes from the
        single-cell GEPs before simulation. Genes with a higher zero ratio may be removed.
    sc_dataset_gep_type : str, default="log_space"
        Type/scale of the single-cell GEP data. Typically "log_space" for log-normalized
        expression or "count" for raw counts.
    tcga2cancer_type_file_path : str or pathlib.Path, optional
        Path to a file mapping TCGA project IDs to higher-level cancer types.
        Used when simulating TCGA-like bulk cohorts. If None, TCGA-specific
        annotations will be skipped.
    total_rna_coefficient : dict[str, float], optional
        Optional mapping from cell type (or subtype) to a scaling coefficient
        representing relative total RNA content. If provided, these coefficients
        are used to weight cells when aggregating single-cell GEPs into bulk GEPs.
    subtype_col_name : str, optional
        Name of the column in the single-cell AnnData object that stores subtype labels.
        If None, only the major cell type labels are used.
    cell_type_col_name : str, default="cell_type"
        Name of the column in the single-cell AnnData object that stores major
        cell type labels.
    output_types : list[str], optional
        Types and subtypes of cells to generate. This list should be a sublist of all cell types and subtypes.
        If None, all cell types and their subtypes will be included.
    """

    def __init__(
        self,
        simu_bulk_dir: str | Path,
        merged_sc_dataset_file_path: str | Path,
        sct_dataset_file_path: Optional[Union[str, Path]],
        cell_type2subtype: Dict[str, List[str]],
        sc_dataset_ids: List[str],
        cancer_cell_dataset_ids: Optional[List[str]] = None,
        non_cancer_cell_dataset_ids: Optional[List[str]] = None,
        stratify_by_dataset: str = "none",
        selected_subtypes_by_cell_type: Optional[Dict[str, List[str]]] = None,
        stratify_seed: int = 123,
        stratify_min_quota: Optional[int] = None,
        bulk_dataset_name: str = "simulated_bulk",
        check_basic_info: bool = True,
        zero_ratio_threshold: float = 0.97,
        sc_dataset_gep_type: str = 'log_space',
        tcga2cancer_type_file_path: str | Path = None,
        total_rna_coefficient: Optional[Dict[str, float]] = None,
        subtype_col_name: Optional[str] = 'cell_subtype',
        cell_type_col_name: str = 'cell_type',
        output_types: Optional[List[str]] = None,
        sampling_method_gep: str = 'random',
        mixed_sct_loading_mode: str = "auto",
        mixed_sct_auto_eager_max_gb: float = 4.0,
    ):
        allowed_stratify = {"none", "balanced_quota", "balanced_quota_subsampled"}
        if stratify_by_dataset not in allowed_stratify:
            raise ValueError(
                f"Invalid stratify_by_dataset={stratify_by_dataset!r}; expected one of {sorted(allowed_stratify)}"
            )
        if stratify_min_quota is not None:
            if (
                isinstance(stratify_min_quota, (bool, np.bool_))
                or not isinstance(stratify_min_quota, (int, np.integer))
                or int(stratify_min_quota) < 1
            ):
                raise ValueError(
                    f"Invalid stratify_min_quota={stratify_min_quota!r}; expected a positive integer or None."
                )
            stratify_min_quota = int(stratify_min_quota)
        allowed_loading_modes = {"auto", "eager", "lazy"}
        if mixed_sct_loading_mode not in allowed_loading_modes:
            raise ValueError(
                f"Invalid mixed_sct_loading_mode={mixed_sct_loading_mode!r}; "
                f"expected one of {sorted(allowed_loading_modes)}"
            )
        if float(mixed_sct_auto_eager_max_gb) <= 0:
            raise ValueError("mixed_sct_auto_eager_max_gb must be positive")

        self.simu_bulk_dir = Path(simu_bulk_dir)
        self.simu_bulk_dir.mkdir(parents=True, exist_ok=True)
        # check_dir(simu_bulk_dir)

        self.merged_sc_fp = merged_sc_dataset_file_path
        self.sct_dataset_file_path = sct_dataset_file_path
        self.cell_type2subtype = cell_type2subtype
        self.sc_dataset_used = sc_dataset_ids
        self.cancer_cell_dataset_ids = cancer_cell_dataset_ids
        self.non_cancer_cell_dataset_ids = non_cancer_cell_dataset_ids
        self.stratify_by_dataset = stratify_by_dataset
        self.subtype_col_name = subtype_col_name
        self.cell_type_col_name = cell_type_col_name
        self.selected_subtypes_by_cell_type = self._normalize_selected_subtypes_by_cell_type(
            selected_subtypes_by_cell_type
        )
        self.stratify_seed = int(stratify_seed)
        self.stratify_min_quota = stratify_min_quota
        self.bulk_dataset_name = bulk_dataset_name
        self.zero_ratio_threshold = zero_ratio_threshold
        self.sc_dataset_gep_type = sc_dataset_gep_type
        self.tcga2cancer_type_file_path = tcga2cancer_type_file_path
        self.total_rna_coefficient = total_rna_coefficient
        self.mixed_sct_loading_mode = mixed_sct_loading_mode
        self.mixed_sct_auto_eager_max_gb = float(mixed_sct_auto_eager_max_gb)

        # Initialize state variables
        self.cell_type_in_sc = []
        self.cell_subtype_in_sc = []
        self.dataset_in_sc = []
        self.merged_sc_dataset = None
        self.merged_sc_dataset_obs = None
        self.merged_sc_dataset_df = None
        self.sct_dataset_obs = None
        self.sct_dataset_df = None
        self.sct_dataset_reader = None
        self.generated_sc_dataset_df = None
        self.generated_sc_fp = None

        # Filtering and Reference stats
        self.m_gep_ref = None
        self.marker_ratio_ref = None
        self.q_dis_nn_ref_upper = 0.0
        self.q_dis_nn_ref_lower = 0.0
        self.filtering_quantile_upper = 0.0
        self.filtering_quantile_lower = None
        self.ref_neighbor_counter = {}
        self.n_neighbors_each_ref = 1

        # Counters
        self.generated_bulk_gep_counter = 0
        self.n_round = 0
        self.n_samples = 0
        self.total_cell_number = 0
        self.gep_filtering_input_n_samples = None
        self.gep_filtering_kept_n_samples = None
        self.gep_filtering_input_n_samples_by_cancer_type = None
        self.gep_filtering_kept_n_samples_by_cancer_type = None
        self.gep_filtering_acceptance_rate_by_cancer_type = None
        self.gep_filtering_removed_n_samples = None
        self.gep_filtering_pca_target = None
        self.gep_filtering_n_pcs = None
        self.gep_filtering_n_pcs_min = None
        self.gep_filtering_n_pcs_max = None
        self.gep_filtering_subgroup_pca_batches = 0
        self.resolved_dirichlet_alpha = None
        self.serial_sampling_seed_metadata = None
        self.max_samples_per_cancer_type = None
        self.gep_retained_n_samples_by_cancer_type = None
        self.gep_discarded_by_cancer_type_limit = 0
        self.gep_discarded_by_total_target = 0
        self.capped_parallel_wave = None
        self.capped_serial_next_batch = 0

        # Process cell types
        self.cell_type_used, self.cell_subtype_used = get_cell_type_used(cell_type2subtype, output_types=output_types)
        self.cell_fraction_type2subtype = restrict_cell_type2subtype_to_output_types(
            cell_type2subtype,
            output_types,
        )

        # Define file paths
        prefix = f'simu_gep_{self.bulk_dataset_name}_gepsamp-{sampling_method_gep}'
        self.generated_cell_fraction_fp = (
            self.simu_bulk_dir / f'cell_fractions_{self.bulk_dataset_name}_gepsamp-{sampling_method_gep}.csv'
        )
        self.ref_neighbor_counter_fp = (
            self.simu_bulk_dir / f'ref2n_neighbors_{self.bulk_dataset_name}_gepsamp-{sampling_method_gep}.csv'
        )
        self.generated_bulk_gep_csv_fp = self.simu_bulk_dir / f'{prefix}_log2cpm1p.csv'
        self.sampled_sc_cell_id_file_path = self.simu_bulk_dir / f'{prefix}_sampled_sc_cell_id.csv'
        self.generated_bulk_gep_fp = self.generated_bulk_gep_csv_fp.parent / self.generated_bulk_gep_csv_fp.name.replace('.csv', '.h5ad')
        self._reset_runtime_log_state()

        if check_basic_info and not self.generated_bulk_gep_fp.exists():  # Put this checker the last one
            self._check_basic_info()

    def _reset_runtime_log_state(self) -> None:
        self._logged_total_rna_coefficients = set()
        self._logged_pca_model_loads = set()
        self._logged_pca_variance = set()

    @property
    def generated_bulk_gep_staging_fp(self) -> Path:
        return resolve_expression_staging_path(self.generated_bulk_gep_csv_fp)

    def _expression_intermediate_fp(self) -> Path:
        return resolve_active_expression_path(self.generated_bulk_gep_csv_fp)

    @staticmethod
    def _estimate_sct_matrix_bytes(reader: ReadH5AD) -> int:
        h5ad = reader.get_h5ad()
        return int(h5ad.n_obs) * int(h5ad.n_vars) * np.dtype(np.float32).itemsize

    def _resolve_sct_loading_mode(self, reader: ReadH5AD) -> str:
        if self.mixed_sct_loading_mode != "auto":
            return self.mixed_sct_loading_mode
        estimated_bytes = self._estimate_sct_matrix_bytes(reader)
        max_bytes = int(self.mixed_sct_auto_eager_max_gb * (1024 ** 3))
        return "eager" if estimated_bytes <= max_bytes else "lazy"

    @staticmethod
    def _close_backed_reader(reader: ReadH5AD) -> None:
        h5ad = reader.get_h5ad()
        file_manager = getattr(h5ad, "file", None)
        if file_manager is not None:
            file_manager.close()

    def _reset_gep_filtering_stats(self, enabled: bool, filtering_space=None) -> None:
        self.gep_filtering_pca_target = None
        self.gep_filtering_n_pcs = None
        self.gep_filtering_n_pcs_min = None
        self.gep_filtering_n_pcs_max = None
        self.gep_filtering_subgroup_pca_batches = 0
        if enabled:
            self.gep_filtering_input_n_samples = 0
            self.gep_filtering_kept_n_samples = 0
            self.gep_filtering_removed_n_samples = 0
            if getattr(getattr(filtering_space, "gep", None), "n_subgroup", None) is not None:
                self.gep_filtering_input_n_samples_by_cancer_type = {
                    cancer_type: 0
                    for cancer_type in filtering_space.reference_cancer_type_groups
                }
                self.gep_filtering_kept_n_samples_by_cancer_type = {
                    cancer_type: 0
                    for cancer_type in filtering_space.reference_cancer_type_groups
                }
                self.gep_filtering_acceptance_rate_by_cancer_type = {
                    cancer_type: None
                    for cancer_type in filtering_space.reference_cancer_type_groups
                }
            else:
                self.gep_filtering_input_n_samples_by_cancer_type = None
                self.gep_filtering_kept_n_samples_by_cancer_type = None
                self.gep_filtering_acceptance_rate_by_cancer_type = None
        else:
            self.gep_filtering_input_n_samples = None
            self.gep_filtering_kept_n_samples = None
            self.gep_filtering_removed_n_samples = None
            self.gep_filtering_input_n_samples_by_cancer_type = None
            self.gep_filtering_kept_n_samples_by_cancer_type = None
            self.gep_filtering_acceptance_rate_by_cancer_type = None

    def _record_gep_filtering_counts(
        self, input_n_samples: int, kept_n_samples: int, cancer_type=None,
    ) -> None:
        if self.gep_filtering_input_n_samples is None:
            return
        removed_n_samples = max(0, int(input_n_samples) - int(kept_n_samples))
        self.gep_filtering_input_n_samples += int(input_n_samples)
        self.gep_filtering_kept_n_samples += int(kept_n_samples)
        self.gep_filtering_removed_n_samples += removed_n_samples
        if (
            self.gep_filtering_input_n_samples_by_cancer_type is not None
            and cancer_type is not None
        ):
            self.gep_filtering_input_n_samples_by_cancer_type[cancer_type] += int(
                input_n_samples
            )
            self.gep_filtering_kept_n_samples_by_cancer_type[cancer_type] += int(
                kept_n_samples
            )
            type_input = self.gep_filtering_input_n_samples_by_cancer_type[cancer_type]
            self.gep_filtering_acceptance_rate_by_cancer_type[cancer_type] = (
                self.gep_filtering_kept_n_samples_by_cancer_type[cancer_type] / type_input
                if type_input else None
            )

    def _record_gep_filtering_pca_components(self, n_components: int) -> None:
        n_components = int(n_components)
        self.gep_filtering_n_pcs_min = (
            n_components if self.gep_filtering_n_pcs_min is None
            else min(self.gep_filtering_n_pcs_min, n_components)
        )
        self.gep_filtering_n_pcs_max = (
            n_components if self.gep_filtering_n_pcs_max is None
            else max(self.gep_filtering_n_pcs_max, n_components)
        )
        self.gep_filtering_subgroup_pca_batches += 1
        self.gep_filtering_n_pcs = (
            self.gep_filtering_n_pcs_min
            if self.gep_filtering_n_pcs_min == self.gep_filtering_n_pcs_max
            else None
        )

    def _retain_capped_batch(self, accepted, cancer_type):
        """Apply the type limit before the total target to accepted rows."""
        if cancer_type not in self.gep_retained_n_samples_by_cancer_type:
            raise ValueError(f"Missing eligible reference cancer type: {cancer_type}")
        capacity = self.max_samples_per_cancer_type - self.gep_retained_n_samples_by_cancer_type[cancer_type]
        within_type = min(len(accepted), capacity)
        remaining = self.n_samples - self.generated_bulk_gep_counter
        retained = min(within_type, remaining)
        self.gep_discarded_by_cancer_type_limit += len(accepted) - within_type
        self.gep_discarded_by_total_target += within_type - retained
        self.gep_retained_n_samples_by_cancer_type[cancer_type] += retained
        return accepted.iloc[:retained]

    def _eligible_uncapped_types(self):
        return sorted(
            name for name, count in self.gep_retained_n_samples_by_cancer_type.items()
            if count < self.max_samples_per_cancer_type
        )

    @staticmethod
    def _format_total_rna_coefficient_message(ct2rna_coefficient: Dict[str, float]) -> str:
        if not ct2rna_coefficient:
            return 'Total RNA coefficients: none applied.'

        n_cell_types = len(ct2rna_coefficient)
        non_default = {
            cell_type: float(value)
            for cell_type, value in sorted(ct2rna_coefficient.items())
            if not np.isclose(float(value), 1.0)
        }
        if not non_default:
            return f'Total RNA coefficients: all {n_cell_types} cell types use 1.0.'

        coeff_summary = ', '.join(f'{cell_type}={value:g}' for cell_type, value in non_default.items())
        return f'Total RNA coefficients: {len(non_default)}/{n_cell_types} non-default ({coeff_summary}).'

    def _maybe_log_total_rna_coefficients(self, ct2rna_coefficient: Dict[str, float]) -> None:
        if not hasattr(self, '_logged_total_rna_coefficients'):
            self._reset_runtime_log_state()
        signature = tuple((cell_type, float(value)) for cell_type, value in sorted(ct2rna_coefficient.items()))
        if signature in self._logged_total_rna_coefficients:
            return
        self._logged_total_rna_coefficients.add(signature)
        tqdm.write(f'   > {self._format_total_rna_coefficient_message(ct2rna_coefficient)}')

    def _maybe_log_pca_model_loaded(
        self,
        pca_model_path: Path,
        gene_list_in_pca_file_path: Path,
        n_genes: int,
    ) -> None:
        if not hasattr(self, '_logged_pca_model_loads'):
            self._reset_runtime_log_state()
        signature = (str(pca_model_path), str(gene_list_in_pca_file_path), int(n_genes))
        if signature in self._logged_pca_model_loads:
            return
        self._logged_pca_model_loads.add(signature)
        logger.info('PCA model loaded: %s (%d genes).', pca_model_path, n_genes)

    def _maybe_log_pca_variance_summary(self, pca_model_path: Path, n_components: int, explained_variance_pct: float) -> None:
        if not hasattr(self, '_logged_pca_variance'):
            self._reset_runtime_log_state()
        signature = (str(pca_model_path), int(n_components), round(float(explained_variance_pct), 2))
        if signature in self._logged_pca_variance:
            return
        self._logged_pca_variance.add(signature)
        logger.info('PCA reference space: %d PCs explain %.2f%% variance.', n_components, explained_variance_pct)

    @contextmanager
    def _parallel_run_lock(self):
        path = self.simu_bulk_dir / f".{self.bulk_dataset_name}.parallel.lock"
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise ValueError(
                f"Parallel run lock already exists: {path}. Another run may be active; "
                "verify ownership before removing a stale lock."
            ) from exc
        lock_stat = os.fstat(descriptor)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(f"pid={os.getpid()}\n")
                handle.flush()
            yield
        finally:
            try:
                current = path.stat()
                if (current.st_dev, current.st_ino) == (lock_stat.st_dev, lock_stat.st_ino):
                    path.unlink()
            except FileNotFoundError:
                pass

    def generate_gep(self, config: GEPGenerationConfig) -> None:
        """
        Main method to generate simulated bulk GEPs.
        """
        if config.mixed_candidate_workers:
            with self._parallel_run_lock():
                return self._generate_gep(config)
        return self._generate_gep(config)

    def generate_statistics(self, config: GEPGenerationConfig, max_batches=None) -> None:
        """Evaluate candidate batches without writing simulated profiles."""
        self._reset_runtime_log_state()
        self.filtering_space = config.filtering_space
        self.filtering_space.persist_pca = False
        self._reset_gep_filtering_stats(True, self.filtering_space)
        self.n_samples = config.n_samples
        self.statistics_batch_size = _candidate_batch_size(
            config.n_samples, config.filtering
        )
        self.total_cell_number = config.total_cell_number
        self.n_round = 0
        self.generated_bulk_gep_counter = 0
        self.resolved_dirichlet_alpha = self._resolve_dirichlet_alpha(config)
        obs, _, sc_dataset = self._load_sc_data_for_generation(config.simu_method)
        try:
            if config.mixed_candidate_workers:
                if sc_dataset != DatasetType.SCT or self.sct_dataset_df is None:
                    raise ValueError("Parallel candidates require an eager SCT reference.")
                if not self.filtering_space.uses_subgroup_reference:
                    self.filtering_space.prepare_distance_reference()
                    self.gep_filtering_n_pcs_min = int(self.filtering_space.pca.n_components_)
                    self.gep_filtering_n_pcs_max = self.gep_filtering_n_pcs_min
                if self.filtering_space.gep.filtering_by_gene_range:
                    self.filtering_space.prepare_range_reference()
                from .parallel_candidates import run_parallel_candidates
                run_parallel_candidates(self, config, obs, self.filtering_space,
                                        statistics_only=True, max_batches=max_batches)
                return

            batch_size = self.statistics_batch_size
            rng = (
                np.random.default_rng(config.dirichlet_sampling_seed)
                if config.sampling_method_prop == "dirichlet"
                and config.dirichlet_sampling_seed is not None else None
            )
            while self.generated_bulk_gep_counter < config.n_samples and (
                max_batches is None or self.n_round < max_batches
            ):
                fractions = generate_cell_fraction(
                    sampling_method=config.sampling_method_prop,
                    n_cell_frac=batch_size,
                    sample_prefix=f"s_{config.sampling_method_prop}_{self.n_round}",
                    cell_prop_prior=config.cell_prop_prior,
                    cell_type2subtype=self.cell_fraction_type2subtype,
                    dirichlet_alpha=self.resolved_dirichlet_alpha,
                    rng=rng,
                    max_segment_sampling_attempts=(
                        max(10000, batch_size * 500)
                        if config.sampling_method_prop == "segment"
                        and config.cell_prop_prior else None
                    ),
                )
                selected = self._sc_sampling(
                    cell_frac=fractions,
                    n_threads=min(multiprocessing.cpu_count() - 1, config.n_threads),
                    obs_df=obs,
                    sc_dataset=sc_dataset,
                )
                expression = self._map_cell_id2exp(
                    selected_cell_id=selected, simu_method=config.simu_method,
                    sc_dataset=sc_dataset, cell_frac=fractions,
                    add_noise=config.add_noise, noise_params=config.noise_params,
                )
                accepted = self.filtering_space.filter(expression, batch_id=self.n_round)
                if not self.filtering_space.uses_subgroup_reference and self.filtering_space.pca is not None:
                    self.gep_filtering_n_pcs_min = int(self.filtering_space.pca.n_components_)
                    self.gep_filtering_n_pcs_max = self.gep_filtering_n_pcs_min
                self._record_gep_filtering_counts(
                    len(expression), len(accepted), self.filtering_space.last_batch_cancer_type,
                )
                if self.filtering_space.last_batch_pca_n_components is not None:
                    self._record_gep_filtering_pca_components(
                        self.filtering_space.last_batch_pca_n_components
                    )
                self.generated_bulk_gep_counter += len(accepted)
                self.n_round += 1
        finally:
            if self.sct_dataset_reader is not None:
                self._close_backed_reader(self.sct_dataset_reader)

    def _resolve_dirichlet_alpha(self, config: GEPGenerationConfig) -> Optional[Dict[str, float]]:
        if config.sampling_method_prop != "dirichlet":
            self.resolved_dirichlet_alpha = None
            return None
        cell_type_with_subtype = flatten_cell_type2subtype(self.cell_fraction_type2subtype)
        if config.pred_cell_prop_file_path is not None:
            logger.info(
                'Estimating Dirichlet alpha from predicted cell proportions: %s',
                config.pred_cell_prop_file_path,
            )
            dirichlet_alpha = estimate_dirichlet_alpha_from_pred_cell_props(
                pred_cell_prop_file_path=config.pred_cell_prop_file_path,
                cell_types=cell_type_with_subtype,
                cancer_types=(
                    config.filtering_ref_types
                    if config.filtering and config.filtering_ref_types
                    else None
                ),
            )
            logger.info('Estimated Dirichlet alpha for %d cell types.', len(dirichlet_alpha))
        else:
            dirichlet_alpha = normalize_dirichlet_alpha(
                config.dirichlet_alpha, cell_type_with_subtype
            )
        self.resolved_dirichlet_alpha = dirichlet_alpha
        return dirichlet_alpha

    def _generate_gep(self, config: GEPGenerationConfig) -> None:
        self._reset_runtime_log_state()
        self._reset_gep_filtering_stats(config.filtering, config.filtering_space)
        self.max_samples_per_cancer_type = config.max_samples_per_cancer_type
        self.gep_retained_n_samples_by_cancer_type = (
            {name: 0 for name in config.filtering_space.reference_cancer_type_groups}
            if self.max_samples_per_cancer_type is not None else None
        )
        self.gep_discarded_by_cancer_type_limit = 0
        self.gep_discarded_by_total_target = 0
        self.capped_parallel_wave = None
        self.capped_serial_next_batch = 0
        self.resolved_dirichlet_alpha = None
        self.n_samples = config.n_samples
        self.total_cell_number = config.total_cell_number
        self.filtering_quantile_lower, self.filtering_quantile_upper = config.gep_filtering_quantile

        # Adjust threads
        n_total_cpus = multiprocessing.cpu_count()
        n_threads = min(n_total_cpus - 1, config.n_threads)

        if 'linear_mmd' in config.filtering_method:
            norm_ord = 2

        self.filtering_space = config.filtering_space
        self.parallel_worker_count = config.mixed_candidate_workers
        self.serial_sampling_seed_metadata = None
        seed_path = self.generated_bulk_gep_fp.with_suffix(".sampling-seed.json")
        if not config.mixed_candidate_workers and self.generated_bulk_gep_fp.exists() and seed_path.exists():
            self.serial_sampling_seed_metadata = json.loads(seed_path.read_text(encoding="utf-8"))
        if not config.mixed_candidate_workers and not self.generated_bulk_gep_fp.exists():
            settings = {
                item.name: getattr(config, item.name)
                for item in fields(config)
                if item.name not in (
                    "filtering_space", "log_file_path", "n_threads", "show_filtering_info",
                    "mixed_candidate_workers", "mixed_candidate_seed", "mixed_serial_seed",
                )
            }
            settings.update({
                "sct_source": (
                    file_identity(self.sct_dataset_file_path)
                    if config.simu_method == SimuMethod.MULTIPLY else None
                ),
                "merged_sc_source": (
                    file_identity(self.merged_sc_fp)
                    if config.simu_method == SimuMethod.AVERAGE else None
                ),
                "predicted_cell_proportions": (
                    file_identity(config.pred_cell_prop_file_path)
                    if config.sampling_method_prop == "dirichlet"
                    or config.segment_fraction_max_caps else None
                ),
                "cell_types": self.cell_fraction_type2subtype,
                "total_rna_coefficient": self.total_rna_coefficient,
                "filtering_identity": (
                    {
                        key: copy.deepcopy(value)
                        for key, value in self.filtering_space.identity.items()
                        if key != "generation"
                    }
                    if self.filtering_space is not None else None
                ),
            })
            self.serial_sampling_seed_metadata = resolve_dataset_seed(
                seed_path, config.mixed_serial_seed, settings,
                [self.generated_bulk_gep_staging_fp, self.generated_bulk_gep_csv_fp,
                 self.generated_cell_fraction_fp, self.sampled_sc_cell_id_file_path],
            )
            logger.info(
                "Serial Mixed sampling seed: %s (%s), metadata: %s",
                self.serial_sampling_seed_metadata["seed"],
                self.serial_sampling_seed_metadata["source"], seed_path,
            )
        filtering_prepared = False
        if self.filtering_space is not None and self.generated_bulk_gep_fp.is_file():
            if self.filtering_space.uses_subgroup_reference:
                self.gep_filtering_pca_target = config.pca_n_components
            self._prepare_filtering_artifacts(
                config,
                persist_filtering_metadata=False,
            )
            filtering_prepared = True

        if (
            config.mixed_candidate_workers
            and not getattr(self, "_cached_refilter_identity_reuse", False)
        ):
            if not self._completed_mixed_manifest_is_valid():
                self._validate_parallel_checkpoint()

        if self.filtering_space is not None and not filtering_prepared:
            if self.filtering_space.uses_subgroup_reference:
                self.gep_filtering_pca_target = config.pca_n_components
            self._prepare_filtering_artifacts(config)

        if self.generated_bulk_gep_fp.exists():
            logger.info(f'Previous result existed: {self.generated_bulk_gep_fp}')
            logger.info(self.__str__())
            return

        if config.mixed_candidate_workers:
            self._generate_parallel_candidates(config)
            self._finalize_generation(config.sampling_method_prop, config.filtering_method, config.log_file_path)
            self._save_filtering_metadata()
            return

        # Resume check
        self._check_intermediate_generated_gep()
        if self.max_samples_per_cancer_type is not None:
            counts = self.gep_retained_n_samples_by_cancer_type
            if (
                not isinstance(counts, dict)
                or set(counts) != set(self.filtering_space.reference_cancer_type_groups)
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    or value < 0 or value > self.max_samples_per_cancer_type
                    for value in counts.values()
                )
                or sum(counts.values()) != self.generated_bulk_gep_counter
            ):
                raise ValueError(
                    "Retained cancer-type counts differ from intermediate samples. "
                    "Use a new dataset name/output location."
                )
            self.n_round = self.capped_serial_next_batch

        # Load Data
        obs_df, gene_list_in_sc_ds, sc_dataset_key = self._load_sc_data_for_generation(config.simu_method)
        candidate_batch_size = _candidate_batch_size(
            config.n_samples,
            config.filtering,
        )

        # Setup Filtering Reference
        sample_id_for_filtering = []
        if config.filtering and config.filtering_ref_types and self.filtering_space is None:
            s2c = pd.read_csv(self.tcga2cancer_type_file_path, index_col=0)
            sample_id_for_filtering = s2c.loc[s2c['cancer_type'].isin(config.filtering_ref_types)].index.to_list()
            if sample_id_for_filtering:
                logger.info(f'{len(sample_id_for_filtering)} samples used for filtering.')
            else:
                logger.warning(
                    'No TCGA reference samples matched filtering_ref_types=%s; using the full reference cohort.',
                    config.filtering_ref_types,
                )

        # Main Generation Loop
        dirichlet_alpha = self._resolve_dirichlet_alpha(config)
        if config.segment_fraction_max_caps:
            logger.info(
                "Segment empirical maximum caps from %s: %s",
                config.segment_fraction_cap_metadata["segment_fraction_cap_source"],
                format_segment_fraction_caps(config.segment_fraction_max_caps),
            )

        dirichlet_rng = None
        if (
            config.sampling_method_prop == 'dirichlet'
            and config.dirichlet_sampling_seed is not None
        ):
            dirichlet_rng = np.random.default_rng(config.dirichlet_sampling_seed)
            for batch in range(self.n_round):
                generate_cell_fraction(
                    sampling_method="dirichlet",
                    n_cell_frac=candidate_batch_size,
                    sample_prefix=f"s_dirichlet_{batch}",
                    cell_type2subtype=self.cell_fraction_type2subtype,
                    dirichlet_alpha=dirichlet_alpha,
                    rng=dirichlet_rng,
                )

        with tqdm(total=self.n_samples) as pbar:
            if self.generated_bulk_gep_counter != 0:
                pbar.update(self.generated_bulk_gep_counter)

            while self.generated_bulk_gep_counter < self.n_samples:
                # 1. Generate Fractions
                batch_started = perf_counter()
                master_seed = self.serial_sampling_seed_metadata["seed"]
                fraction_rng = (
                    stream_rng(master_seed, MIXED_FRACTION_STREAM, self.n_round)
                    if config.sampling_method_prop == "segment" else dirichlet_rng
                )
                generated_cell_frac = generate_cell_fraction(
                    sampling_method=config.sampling_method_prop,
                    n_cell_frac=candidate_batch_size,
                    sample_prefix=f's_{config.sampling_method_prop}_{self.n_round}',
                    cell_prop_prior=config.cell_prop_prior if config.filtering else None,
                    cell_type2subtype=self.cell_fraction_type2subtype,
                    dirichlet_alpha=dirichlet_alpha,
                    rng=fraction_rng,
                    max_segment_sampling_attempts=(
                        max(10000, candidate_batch_size * 500)
                        if config.sampling_method_prop == "segment"
                        and config.filtering and config.cell_prop_prior else None
                    ),
                )
                fractions_finished = perf_counter()
                fraction_stats = generated_cell_frac.attrs.get("segment_sampling_stats")
                if (
                    config.sampling_method_prop == "segment"
                    and config.filtering
                    and config.cell_prop_prior
                    and fraction_stats
                ):
                    logger.info(
                        "Segment fraction prior proposals: requested=%d, attempted=%d, "
                        "rejected=%d, acceptance=%.3g%%.",
                        fraction_stats["requested"], fraction_stats["attempted"],
                        fraction_stats["rejected"],
                        100 * fraction_stats["accepted"] / fraction_stats["attempted"],
                    )

                # 2. Sample Cells
                selected_cell_ids = self._sc_sampling(
                    cell_frac=generated_cell_frac,
                    n_threads=n_threads,
                    obs_df=obs_df,
                    sc_dataset=sc_dataset_key,
                    rng=stream_rng(master_seed, MIXED_SCT_STREAM, self.n_round),
                )
                sampling_finished = perf_counter()

                # 3. Aggregate Expression
                noise_options = (
                    {"noise_rng": stream_rng(master_seed, MIXED_NOISE_STREAM, self.n_round)}
                    if config.add_noise else {}
                )
                simulated_gep = self._map_cell_id2exp(
                    selected_cell_id=selected_cell_ids,
                    simu_method=config.simu_method,
                    sc_dataset=sc_dataset_key,
                    cell_frac=generated_cell_frac,
                    add_noise=config.add_noise,
                    noise_params=config.noise_params,
                    **noise_options,
                )
                aggregation_finished = perf_counter()

                simulated_gep_bak = (
                    simulated_gep.copy() if self.filtering_space is None else None
                )

                # 4. Filtering (GEP-level filtering during generation)
                if self.filtering_space is not None:
                    pre_filter_n_samples = len(simulated_gep)
                    filter_options = {}
                    if self.filtering_space.uses_subgroup_reference:
                        filter_options["subgroup_seed"] = int(
                            stream_words(master_seed, MIXED_SUBGROUP_STREAM, self.n_round)[0]
                        )
                    if self.max_samples_per_cancer_type is not None:
                        filter_options["cancer_type"] = stream_rng(
                            master_seed, MIXED_CANCER_TYPE_STREAM, self.n_round
                        ).choice(self._eligible_uncapped_types())
                    simulated_gep = self.filtering_space.filter(
                        simulated_gep, batch_id=self.n_round, **filter_options,
                    )
                    if config.filtering:
                        self._record_gep_filtering_counts(
                            pre_filter_n_samples,
                            len(simulated_gep),
                            cancer_type=self.filtering_space.last_batch_cancer_type,
                        )
                    if self.filtering_space.uses_subgroup_reference:
                        self.gep_filtering_pca_target = config.pca_n_components
                        if self.filtering_space.last_batch_pca_n_components is not None:
                            self._record_gep_filtering_pca_components(
                                self.filtering_space.last_batch_pca_n_components
                            )
                    elif self.filtering_space.pca is not None:
                        self.gep_filtering_pca_target = self.filtering_space.pca.n_components
                        self.gep_filtering_n_pcs = int(self.filtering_space.pca.n_components_)
                elif config.filtering:
                    pre_filter_n_samples = int(simulated_gep.shape[0])
                    simulated_gep = self._filter_simulated_geps(
                        simulated_gep=simulated_gep,
                        simulated_gep_bak=simulated_gep_bak,
                        reference_file=config.reference_file,
                        ref_exp_type=config.ref_exp_type,
                        filtering_method=config.filtering_method,
                        sample_id_for_filtering=sample_id_for_filtering,
                        gene_list_in_sc_ds=gene_list_in_sc_ds,
                        high_corr_gene_list=config.high_corr_gene_list,
                        filtering_by_gene_range=config.filtering_by_gene_range,
                        min_percentage_within_gene_range=config.min_percentage_within_gene_range,
                        gene_quantile_range=config.gene_quantile_range,
                        filtering_in_pca_space=config.filtering_in_pca_space,
                        pca_n_components=config.pca_n_components,
                        norm_ord=config.norm_ord,
                        n_top=config.n_top,
                        show_filtering_info=config.show_filtering_info
                    )
                    kept_n_samples = 0 if simulated_gep is None else int(simulated_gep.shape[0])
                    self._record_gep_filtering_counts(
                        input_n_samples=pre_filter_n_samples,
                        kept_n_samples=kept_n_samples,
                    )

                # 5. Save Results
                filtering_finished = perf_counter()
                if simulated_gep is not None and self.max_samples_per_cancer_type is not None:
                    simulated_gep = self._retain_capped_batch(
                        simulated_gep, self.filtering_space.last_batch_cancer_type
                    )
                if simulated_gep is not None and not simulated_gep.empty:
                    # Ensure we don't exceed requested n_samples
                    remaining_needed = self.n_samples - self.generated_bulk_gep_counter
                    if simulated_gep.shape[0] > remaining_needed:
                        simulated_gep = simulated_gep.iloc[:remaining_needed]

                    # Convert back to log2(TPM+1) for saving
                    simulated_gep_log = (
                        np.log2(simulated_gep + 1) if self.filtering_space is not None
                        else log2_transform(simulated_gep)
                    )

                    count = simulated_gep.shape[0]
                    self.generated_bulk_gep_counter += count
                    pbar.update(count)

                    # Sync indices
                    valid_indices = simulated_gep.index
                    generated_cell_frac = generated_cell_frac.loc[valid_indices].copy()
                    selected_cell_ids = selected_cell_ids.loc[valid_indices].copy()

                    self._save_simulated_bulk_gep(gep=simulated_gep_log,
                                                  cell_id=selected_cell_ids,
                                                  cell_fraction=generated_cell_frac)

                self.n_round += 1
                if self.max_samples_per_cancer_type is not None:
                    self.capped_serial_next_batch = self.n_round
                if self.filtering_space is not None:
                    self._save_filtering_metadata()
                logger.info(
                    "Candidate batch timing: fractions=%.3fs, sampling=%.3fs, "
                    "aggregation=%.3fs, filtering=%.3fs, saving=%.3fs, total=%.3fs.",
                    fractions_finished - batch_started,
                    sampling_finished - fractions_finished,
                    aggregation_finished - sampling_finished,
                    filtering_finished - aggregation_finished,
                    perf_counter() - filtering_finished,
                    perf_counter() - batch_started,
                )

        # Finalize
        self._finalize_generation(config.sampling_method_prop, config.filtering_method, config.log_file_path)
        if self.filtering_space is not None:
            self._save_filtering_metadata()

    def _prepare_filtering_artifacts(self, config, *, persist_filtering_metadata=True):
        prepare_filtering_artifacts(
            self,
            config,
            candidate_batch_size_fn=_candidate_batch_size,
            persist_filtering_metadata=persist_filtering_metadata,
        )

    def _save_filtering_metadata(self):
        save_filtering_metadata(self)

    def _parallel_output_sizes(self):
        return parallel_output_sizes(self)

    def _validate_parallel_checkpoint(self):
        validate_parallel_checkpoint(self)

    def _completed_mixed_manifest_is_valid(self) -> bool:
        if self.filtering_space is None or not self.generated_bulk_gep_fp.is_file():
            return False
        from ..workflow.dataset_manifest import validate_completed_manifest

        result_dir = Path(self.filtering_space.result_dir)
        required_roles = {
            "mixed_bulk_primary": self.generated_bulk_gep_fp,
            "cell_fractions": self.generated_cell_fraction_fp,
            "mixed_summary": result_dir / "mixed_dataset_summary.json",
            "mixed_qc_report": result_dir / "mixed_qc_report.json",
            "mixed_qc_gene_metrics": result_dir / "mixed_qc_gene_metrics.csv",
            "filtering_metadata": result_dir / "filtering_metadata.json",
        }
        if self.sampled_sc_cell_id_file_path.is_file():
            required_roles["sampled_sct_cell_mapping"] = self.sampled_sc_cell_id_file_path
        filtered_path = self.filtering_space.additional_artifacts
        if filtered_path:
            for artifact in filtered_path:
                if Path(artifact).is_file():
                    required_roles["mixed_bulk_post_gep_filtered"] = Path(artifact)
                    break
        return validate_completed_manifest(
            result_dir / "dataset_manifest.json",
            output_root=self.simu_bulk_dir,
            required_roles=required_roles,
        )

    def _save_parallel_checkpoint(self):
        save_parallel_checkpoint(self)

    def _generate_parallel_candidates(self, config):
        from .parallel_candidates import run_parallel_candidates

        checkpoint = self._parallel_checkpoint
        if checkpoint is not None:
            self.n_round = checkpoint["next_batch"]
            self.generated_bulk_gep_counter = checkpoint["accepted"]
            if self.generated_bulk_gep_counter > self.n_samples:
                raise ValueError("Parallel checkpoint contains too many accepted profiles.")
        else:
            self._save_parallel_checkpoint()

        if self.generated_bulk_gep_counter >= self.n_samples:
            return
        obs_df, _, sc_dataset = self._load_sc_data_for_generation(config.simu_method)
        if sc_dataset != DatasetType.SCT or self.sct_dataset_df is None:
            raise ValueError(
                'Parallel candidates require an eager SCT reference; set '
                '"mixed_sct_loading_mode: eager" or increase the auto threshold.'
            )
        if self.filtering_space.uses_subgroup_reference:
            self.gep_filtering_pca_target = config.pca_n_components
        else:
            self.filtering_space.prepare_distance_reference()
            if self.filtering_space.pca is not None:
                self.gep_filtering_pca_target = self.filtering_space.pca.n_components
                self.gep_filtering_n_pcs = int(self.filtering_space.pca.n_components_)
                self._save_filtering_metadata()
                self._save_parallel_checkpoint()
        if self.filtering_space.gep.filtering_by_gene_range:
            self.filtering_space.prepare_range_reference()
        worker_filter = copy.copy(self.filtering_space)
        worker_filter.reference_linear = None
        if not worker_filter.uses_subgroup_reference:
            worker_filter.reference_log = None
        worker_filter.reference_coordinates = None
        self._resolve_dirichlet_alpha(config)
        run_parallel_candidates(self, config, obs_df, worker_filter)

    def _load_sc_data_for_generation(
            self,
            simu_method: str
    ) -> Tuple[pd.DataFrame, List[str], str]:
        """
        Load and prepare single-cell dataframes for generation.

        Parameters
        ----------
        simu_method : str
            Simulation method ('ave' or 'mul').

        Returns
        -------
        tuple
            (obs_df, gene_list, sc_dataset_key)
        """
        if (self.merged_sc_fp is None) and (self.sct_dataset_file_path is None):
            raise FileNotFoundError('Either "merged_sc_dataset_file_path" or "sct_dataset_file_path" is required.')
        obs_df = pd.DataFrame()
        sc_dataset = ''
        gene_list = []

        if simu_method == SimuMethod.AVERAGE: # generate average expression profiles for sctGEPs
            obs_df = self.merged_sc_dataset_obs
            sc_dataset = DatasetType.MERGED_SC

            if (self.merged_sc_fp is not None) and (self.merged_sc_dataset_df is None):
                reader = ReadH5AD(self.merged_sc_fp)  # TODO, improve to read faster??
                self.merged_sc_dataset_df = reader.get_df(
                    convert_to_tpm=True) if self.sc_dataset_gep_type == 'log_space' else reader.get_df()

            gene_list = self.merged_sc_dataset_df.columns.to_list()

        elif simu_method == SimuMethod.MULTIPLY:  # generate multi-cell-type bulk GEPs by matrix multiplication
            self.total_cell_number = 1
            if (self.sct_dataset_file_path is not None) and (self.sct_dataset_reader is None):
                probe_reader = ReadH5AD(self.sct_dataset_file_path, backed='r')
                resolved_loading_mode = self._resolve_sct_loading_mode(probe_reader)
                estimated_bytes = self._estimate_sct_matrix_bytes(probe_reader)
                self._close_backed_reader(probe_reader)

                if resolved_loading_mode == "eager":
                    self.sct_dataset_obs, self.sct_dataset_df, self.sct_dataset_reader = self._read_sct_dataset(
                        load_expression=True,
                        backed=None,
                    )
                else:
                    self.sct_dataset_obs, self.sct_dataset_df, self.sct_dataset_reader = self._read_sct_dataset(
                        load_expression=False,
                        backed='r',
                    )
                logger.info(
                    'Using Mixed SCT loading mode "%s" for %s (%d rows x %d genes, estimated %.2f GiB; auto eager threshold %.2f GiB).',
                    resolved_loading_mode,
                    self.sct_dataset_file_path,
                    int(self.sct_dataset_reader.get_h5ad().n_obs),
                    int(self.sct_dataset_reader.get_h5ad().n_vars),
                    estimated_bytes / float(1024 ** 3),
                    self.mixed_sct_auto_eager_max_gb,
                )
                sc_dataset = DatasetType.SCT
                obs_df = self.sct_dataset_obs
                gene_list = self.sct_dataset_reader.get_h5ad().var.index.to_list()

        else:
            supported = ", ".join(
                [
                    v
                    for k, v in SimuMethod.__dict__.items()
                    if (not k.startswith("__")) and isinstance(v, str)
                ]
            )
            raise TypeError(
                f'Invalid simulation method "{simu_method}", only {supported} are supported.'
            )

        return obs_df, gene_list, sc_dataset

    def _filter_simulated_geps(
        self, simulated_gep, simulated_gep_bak, reference_file, ref_exp_type,
        filtering_method, sample_id_for_filtering, gene_list_in_sc_ds,
        high_corr_gene_list, filtering_by_gene_range, min_percentage_within_gene_range,
        gene_quantile_range, filtering_in_pca_space, pca_n_components, norm_ord, n_top,
        show_filtering_info,
    ):
        return filter_simulated_geps(
            self, simulated_gep, simulated_gep_bak, reference_file, ref_exp_type,
            filtering_method, sample_id_for_filtering, gene_list_in_sc_ds,
            high_corr_gene_list, filtering_by_gene_range, min_percentage_within_gene_range,
            gene_quantile_range, filtering_in_pca_space, pca_n_components, norm_ord, n_top,
            show_filtering_info,
            exp_obj_cls=ExpObj,
            pca_transform_fn=safe_pca_transform,
            quantile_filter_fn=get_gene_list_filtered_by_quantile_range,
        )

    def _sc_sampling(
            self,
            cell_frac: pd.DataFrame,
            obs_df: pd.DataFrame,
            n_threads: int = 10,
            total_cell_number: Optional[int | pd.Series] = None,
            sep_by_patient: bool = False,
            sc_dataset: Optional[str] = None,
            minimum_n_base: int = 1,
            cell_distance_dict: Optional[Dict[str, NeighborData]] = None,
            sampling_method_gep: str = 'random',
            neighbor_sampling_scheme: str = NeighborSamplingScheme.SINGLE_ANCHOR,
            rng=None,
            task_seeds=None,
    ) -> pd.DataFrame:
        """Select single cells to construct bulk samples."""
        if total_cell_number is not None:
            self.total_cell_number = total_cell_number

        # Prepare sampling tasks by getting the required number of cells per type to be sampled
        sampled_cell_ids = self._prepare_sampling_tasks(cell_frac)

        # Adjust thread count
        n_threads = get_available_threads(n_threads)

        # Execute sampling based on method
        use_balanced_stratify = (
            (sc_dataset or DatasetType.MERGED_SC) == DatasetType.MERGED_SC
            and getattr(self, "stratify_by_dataset", "none") == "balanced_quota"
        )
        stratify_options = {}
        if use_balanced_stratify:
            stratify_options = {
                "stratify_by_dataset": "balanced_quota",
                "stratify_min_quota": getattr(
                    self, "_active_stratify_min_quota", getattr(self, "stratify_min_quota", None)
                ),
            }
        if should_use_neighbor_sampling(sc_dataset, sampling_method_gep):
            neighbor_options = {} if task_seeds is None else {"task_seeds": task_seeds}
            results = sample_with_neighbors(
                sampled_cell_ids,
                obs_df,
                cell_distance_dict,
                n_threads,
                minimum_n_base=minimum_n_base,
                sc_dataset=sc_dataset or DatasetType.MERGED_SC,
                neighbor_sampling_scheme=neighbor_sampling_scheme,
                **neighbor_options,
                **stratify_options,
            )
        else:
            random_options = {} if rng is None else {"rng": rng}
            results = sample_random(
                sampled_cell_ids, obs_df, sep_by_patient,
                sc_dataset, minimum_n_base, n_threads,
                **random_options,
                **stratify_options,
            )

        # Format results
        sampled_cell_ids['selected_cell_id'] = [';'.join(r) for r in results]
        sampled_cell_ids.index.name = 'sample_id'
        sampled_cell_ids.sort_values(by=['sample_id', 'cell_type'], inplace=True)

        return sampled_cell_ids

    def _map_cell_id2exp(
        self, selected_cell_id: pd.DataFrame, sc_dataset: str = DatasetType.MERGED_SC,
        simu_method: str = SimuMethod.AVERAGE, cell_frac: pd.DataFrame = None,
        gep_type="MCT", add_noise: bool = False, noise_params: tuple = (),
        noise_rng=None, sct_noise_seeds=None,
    ) -> pd.DataFrame:
        return map_cell_ids_to_expression(
            self,
            selected_cell_id=selected_cell_id,
            sc_dataset=sc_dataset,
            simu_method=simu_method,
            cell_frac=cell_frac,
            gep_type=gep_type,
            add_noise=add_noise,
            noise_params=noise_params,
            noise_rng=noise_rng,
            sct_noise_seeds=sct_noise_seeds,
        )

    @staticmethod
    def _lazy_sct_chunk_size() -> int:
        return 512

    def _aggregate_eager_bulk(
        self, selected_cell_id, cell_frac, source, coefficients,
        add_noise=False, noise_params=(), noise_rng=None,
    ):
        return aggregate_eager_bulk(
            selected_cell_id=selected_cell_id,
            cell_frac=cell_frac,
            source=source,
            coefficients=coefficients,
            has_total_rna_coefficient=bool(self.total_rna_coefficient),
            add_noise=add_noise,
            noise_params=noise_params,
            noise_rng=noise_rng,
            sample_noise_fn=self._sample_noise,
        )

    def _aggregate_lazy_sct_bulk(
        self,
        selected_cell_id: pd.DataFrame,
        cell_frac: pd.DataFrame,
        ct2rna_coefficient: Dict[str, float],
        add_noise: bool = False,
        noise_params: tuple = (),
        noise_rng=None,
    ) -> Dict[str, pd.Series]:
        return aggregate_lazy_sct_bulk(
            sct_dataset_reader=self.sct_dataset_reader,
            selected_cell_id=selected_cell_id,
            cell_frac=cell_frac,
            ct2rna_coefficient=ct2rna_coefficient,
            chunk_size=self._lazy_sct_chunk_size(),
            add_noise=add_noise,
            noise_params=noise_params,
            noise_rng=noise_rng,
            sample_noise_fn=self._sample_noise,
        )

    def _finalize_generation(self, sampling_method, filtering_method, log_file_path):
        """Prints summary and creates final h5ad."""
        msg = f'   > Generated {self.generated_bulk_gep_counter} samples.'
        print(msg)

        data_info = f'Simulated {self.generated_bulk_gep_counter} bulk GEPs by {sampling_method}, log2(TPM+1)'
        create_h5ad_dataset(simulated_bulk_exp_file_path=self._expression_intermediate_fp(),
                            cell_fraction_file_path=self.generated_cell_fraction_fp,
                            dataset_info=data_info,
                            result_file_path=self.generated_bulk_gep_fp)

        if log_file_path:
            print_msg(str(self), log_file_path=log_file_path)

    def _prepare_sampling_tasks(self, cell_frac: pd.DataFrame) -> pd.DataFrame:
        """Prepare sampling task DataFrame from cell fractions."""
        cell_num = get_cell_num(cell_type_frac=cell_frac, total_num=self.total_cell_number)

        tasks = []
        for cell_type in cell_num.columns:
            part = pd.DataFrame({'n_cell': cell_num[cell_type]})
            part = part.loc[part['n_cell'] > 0]
            if part.empty:
                continue
            part['cell_type'] = cell_type
            part['class_by'] = (
                self.subtype_col_name
                if cell_type in self.cell_subtype_used
                else self.cell_type_col_name
            )
            tasks.append(part)

        sampled_tasks = pd.concat(tasks)
        overrides = cell_frac.attrs.get("sampling_task_overrides", {})
        for sample_id, override in overrides.items():
            if sample_id not in sampled_tasks.index:
                continue
            sampled_tasks.loc[sample_id, ["cell_type", "class_by"]] = override
        return sampled_tasks

    @staticmethod
    def _sample_noise(miu=0, s=566.1, f=0.25, n_samples=10000, random_state=None) -> np.ndarray:
        """Generate log-normal noise."""
        return sample_log_normal_noise(
            miu=miu, s=s, f=f, n_samples=n_samples, random_state=random_state
        )

    def _check_basic_info(self):
        """Validates that requested cell types/datasets exist in the source file."""
        self.get_info_in_merged_single_cell_dataset(zero_ratio_threshold=self.zero_ratio_threshold)

        # Check Cell Types
        missing_ct = set(self.cell_type_used) - set(self.cell_type_in_sc)
        if missing_ct:
            raise ValueError(f"Invalid cell types: {missing_ct}. Available: {self.cell_type_in_sc}")

        # Check Datasets
        missing_ds = set(self.sc_dataset_used) - set(self.dataset_in_sc)
        if missing_ds:
            raise ValueError(f"Invalid datasets: {missing_ds}. Available: {self.dataset_in_sc}")

        print(f"   > Using {len(self.cell_type_used)} cell types, "
              f"{len(self.cell_subtype_used)} subtypes and {len(self.sc_dataset_used)} datasets.")

    def _normalize_selected_subtypes_by_cell_type(
        self,
        selected_subtypes_by_cell_type: Optional[Dict[str, List[str] | str]],
    ) -> Dict[str, List[str] | str] | None:
        """Validate and normalize optional SCT parent-type subtype restrictions."""
        if selected_subtypes_by_cell_type in (None, ""):
            return None
        if not isinstance(selected_subtypes_by_cell_type, dict):
            raise ValueError(
                '"selected_subtypes_by_cell_type" must be a mapping from parent cell type to subtype list.'
            )
        if self.subtype_col_name in (None, ""):
            raise ValueError(
                '"selected_subtypes_by_cell_type" requires a valid subtype column name.'
            )

        normalized: Dict[str, List[str]] = {}
        for parent_cell_type, subtypes in selected_subtypes_by_cell_type.items():
            parent_name = str(parent_cell_type).strip()
            if parent_name == "":
                raise ValueError('Invalid empty parent cell type in "selected_subtypes_by_cell_type".')
            if parent_name not in self.cell_type2subtype:
                raise ValueError(
                    f'Unknown parent cell type in "selected_subtypes_by_cell_type": {parent_name!r}. '
                    f'Available parent cell types: {sorted(self.cell_type2subtype)}'
                )
            if isinstance(subtypes, str) and subtypes.strip().lower() == "auto":
                normalized[parent_name] = "auto"
                continue
            if isinstance(subtypes, str) or subtypes in (None, ""):
                raise ValueError(
                    f'"selected_subtypes_by_cell_type[{parent_name}]" must be a non-empty list of subtype names.'
                )
            cleaned_subtypes = [str(subtype).strip() for subtype in list(subtypes)]
            if any(subtype == "" for subtype in cleaned_subtypes):
                raise ValueError(
                    f'Invalid empty subtype name found in "selected_subtypes_by_cell_type[{parent_name}]".'
                )
            deduped_subtypes = list(dict.fromkeys(cleaned_subtypes))
            if not deduped_subtypes:
                raise ValueError(
                    f'"selected_subtypes_by_cell_type[{parent_name}]" must contain at least one subtype.'
                )
            allowed_subtypes = set(self.cell_type2subtype[parent_name])
            invalid_subtypes = [subtype for subtype in deduped_subtypes if subtype not in allowed_subtypes]
            if invalid_subtypes:
                raise ValueError(
                    f'Invalid subtype(s) for parent cell type {parent_name!r}: {invalid_subtypes}. '
                    f'Allowed subtypes: {self.cell_type2subtype[parent_name]}'
                )
            normalized[parent_name] = deduped_subtypes
        return normalized

    def _validate_dataset_id_subset(self, dataset_ids: Optional[List[str]], label: str) -> None:
        """Validate configured dataset_id filters against the merged scRNA-seq obs."""
        if not dataset_ids:
            return
        cleaned = [str(i).strip() for i in dataset_ids]
        if any(i == '' for i in cleaned):
            raise ValueError(f'Invalid empty dataset_id found in {label}.')
        missing_ds = set(cleaned) - set(self.dataset_in_sc)
        if missing_ds:
            raise ValueError(f"Invalid datasets in {label}: {missing_ds}. Available: {self.dataset_in_sc}")

    def _resolve_stratify_group_labels(self, obs_df: pd.DataFrame) -> Optional[pd.Series]:
        """Resolve per-row target labels (parent cell types + configured subtypes) for stratification."""
        if "output_types" in obs_df.columns:
            return obs_df["output_types"]

        cell_type_col = self.cell_type_col_name
        subtype_col = getattr(self, "subtype_col_name", None)
        cell_subtype_used = getattr(self, "cell_subtype_used", None) or []

        if subtype_col and subtype_col in obs_df.columns and cell_subtype_used:
            subtype_mask = obs_df[subtype_col].isin(cell_subtype_used)
            if cell_type_col in obs_df.columns:
                labels = np.where(
                    subtype_mask,
                    obs_df[subtype_col].astype(str),
                    obs_df[cell_type_col].astype(str),
                )
                return pd.Series(labels, index=obs_df.index, name="output_types")
            return obs_df[subtype_col]

        if cell_type_col in obs_df.columns:
            return obs_df[cell_type_col]

        logger.warning(
            "stratify_by_dataset=balanced_quota skipped: obs_df has no column %r",
            cell_type_col,
        )
        return None

    def _stratify_obs_by_dataset_balanced_quota(self, obs_df: pd.DataFrame) -> pd.DataFrame:
        """Down-sample obs so each (target_type, dataset_id) group has a balanced quota.

        Target types follow ``output_types`` (including configured subtypes such as
        B-cell, Fibroblast, and CD8-T subtypes) rather than only parent cell types.

        For each target type c present in obs_df:
          - group rows by dataset_id -> n_d(c) rows per dataset
          - K(c) = max(min_d n_d(c), stratify_min_quota) if stratify_min_quota is set,
            otherwise min_d n_d(c)
          - from each dataset, sample min(n_d(c), K(c)) rows without replacement.

        Preserves existing DataFrame columns. Rows within each group are sampled with an
        RNG seeded from self.stratify_seed XOR a stable hash of the target label, so
        results are reproducible across runs with identical inputs / stratify_seed.

        If obs_df is empty, returns unchanged. If stratify_by_dataset is not
        "balanced_quota", returns obs_df unchanged.
        """
        if self.stratify_by_dataset != "balanced_quota":
            return obs_df
        if obs_df is None or len(obs_df) == 0:
            return obs_df

        group_labels = self._resolve_stratify_group_labels(obs_df)
        if group_labels is None:
            return obs_df

        min_quota = getattr(self, "stratify_min_quota", None)
        per_cell_type_parts = []
        for cell_type, ct_df in obs_df.groupby(group_labels, sort=False, observed=True):
            if len(ct_df) == 0:
                continue
            per_ds = ct_df.groupby("dataset_id", sort=False, observed=True)
            counts = per_ds.size()
            if counts.min() <= 0:
                # No-op if any dataset contributes zero rows for this type (groupby already handled).
                per_cell_type_parts.append(ct_df.iloc[0:0])
                continue
            min_ds_count = int(counts.min())
            K = max(min_ds_count, int(min_quota)) if min_quota is not None else min_ds_count
            bottleneck_ds = str(counts.idxmin())
            before_rows = len(ct_df)

            if min_quota is None and K < 10:
                logger.warning(
                    "Balanced quota for cell_type %s is only K=%s rows per dataset "
                    "(bottleneck dataset: %s). Consider widening the source dataset pool.",
                    cell_type, K, bottleneck_ds,
                )

            ct_rows_kept_indices: list = []
            # Stable per-(cell_type, seed) RNG so repeated runs produce identical draws.
            label_hash = int.from_bytes(
                hashlib.sha256(str(cell_type).encode("utf-8")).digest()[:8], "big"
            )
            seed_offset = int(self.stratify_seed) ^ label_hash
            rng = np.random.default_rng(seed_offset)
            for ds_id, ds_df in per_ds:
                ds_df = ds_df.copy()
                n_ds = len(ds_df)
                n_keep = min(K, n_ds)
                if n_keep <= 0:
                    continue
                choice_idx = rng.choice(n_ds, size=n_keep, replace=False)
                ct_rows_kept_indices.extend(ds_df.index.take(choice_idx).tolist())

            stratified_ct = ct_df.loc[ct_rows_kept_indices]
            after_rows = len(stratified_ct)
            n_datasets = int(counts.shape[0])
            n_below_quota = int((counts < K).sum())
            if min_quota is not None and after_rows < int(min_quota):
                logger.warning(
                    "Balanced quota for cell_type %s kept all %d available rows across %d datasets, "
                    "which is still below stratify_min_quota=%d.",
                    cell_type, after_rows, n_datasets, int(min_quota),
                )
            if min_quota is not None:
                logger.info(
                    "Stratified %s: K=%d (min_dataset=%d from %s, floor=%d, %d/%d datasets below K), "
                    "kept %d rows across %d datasets (was: %d rows before)",
                    cell_type, K, min_ds_count, bottleneck_ds, int(min_quota),
                    n_below_quota, n_datasets, after_rows, n_datasets, before_rows,
                )
            else:
                logger.info(
                    "Stratified %s: K=%d (bottleneck dataset: %s, %d datasets total), "
                    "kept %d rows per dataset × %d datasets = %d rows (was: %d rows before)",
                    cell_type, K, bottleneck_ds, n_datasets,
                    K, n_datasets, after_rows, before_rows,
                )
            per_cell_type_parts.append(stratified_ct)

        if not per_cell_type_parts:
            return obs_df.iloc[0:0]
        return pd.concat(per_cell_type_parts, axis=0)

    def get_info_in_merged_single_cell_dataset(self, check_zero_ratio: bool = True, zero_ratio_threshold: float = 0.95):
        """Reads metadata from the merged single-cell dataset."""
        reader = ReadH5AD(self.merged_sc_fp)
        if self.merged_sc_dataset is None:
            self.merged_sc_dataset = reader.get_h5ad()

        self.cell_type_in_sc = [str(i) for i in self.merged_sc_dataset.obs[self.cell_type_col_name].unique() if
                                str(i) != 'nan']
        self.dataset_in_sc = list(self.merged_sc_dataset.obs['dataset_id'].unique())

        self._validate_dataset_id_subset(self.cancer_cell_dataset_ids, 'cancer_cell_dataset_ids')
        self._validate_dataset_id_subset(self.non_cancer_cell_dataset_ids, 'non_cancer_cell_dataset_ids')

        if self.cancer_cell_dataset_ids is not None or self.non_cancer_cell_dataset_ids is not None:
            cancer_dataset_ids = self.cancer_cell_dataset_ids or self.sc_dataset_used
            non_cancer_dataset_ids = self.non_cancer_cell_dataset_ids or self.sc_dataset_used
            is_cancer = self.merged_sc_dataset.obs[self.cell_type_col_name].astype(str) == 'Cancer Cells'
            cancer_mask = is_cancer & self.merged_sc_dataset.obs['dataset_id'].isin(cancer_dataset_ids)
            non_cancer_mask = (~is_cancer) & self.merged_sc_dataset.obs['dataset_id'].isin(non_cancer_dataset_ids)
            self.merged_sc_dataset_obs = self.merged_sc_dataset.obs.loc[cancer_mask | non_cancer_mask].copy()
        else:
            # Filter obs by selected datasets
            self.merged_sc_dataset_obs = self.merged_sc_dataset.obs.loc[
                self.merged_sc_dataset.obs['dataset_id'].isin(self.sc_dataset_used)
            ].copy()

        # Zero ratio check
        if check_zero_ratio:
            if self.merged_sc_dataset_df is None:
                self.merged_sc_dataset_df = reader.get_df(
                    convert_to_tpm=True) if self.sc_dataset_gep_type == 'log_space' else reader.get_df()

            zero_ratios = (self.merged_sc_dataset_df < 1).sum(axis=1) / self.merged_sc_dataset_df.shape[1]
            high_zero_cells = zero_ratios[zero_ratios > zero_ratio_threshold].index

            if not high_zero_cells.empty:
                logger.info(f'Removing {len(high_zero_cells)} cells with zero ratio > {zero_ratio_threshold}')
                self.merged_sc_dataset_obs = self.merged_sc_dataset_obs.drop(high_zero_cells, errors='ignore')
        output_types = self.cell_type_used + self.cell_subtype_used
        cond_a = self.merged_sc_dataset_obs[self.subtype_col_name].isin(output_types)
        cond_b = self.merged_sc_dataset_obs[self.cell_type_col_name].isin(output_types)
        choices = [self.merged_sc_dataset_obs[self.subtype_col_name], self.merged_sc_dataset_obs[self.cell_type_col_name]]
        self.merged_sc_dataset_obs['output_types'] = np.select(
            condlist=[cond_a, cond_b],
            choicelist=choices,
            default='Unknown'
        )
        self.merged_sc_dataset_obs = self.merged_sc_dataset_obs[
            self.merged_sc_dataset_obs['output_types'] != 'Unknown'].copy()
        self.merged_sc_dataset_df = self.merged_sc_dataset_df.loc[self.merged_sc_dataset_obs.index, :].copy()
        self.merged_sc_dataset = self.merged_sc_dataset[self.merged_sc_dataset_obs.index, :]

        # Keep all eligible cells in the candidate pool; when
        # stratify_by_dataset is "balanced_quota" or "balanced_quota_subsampled",
        # balanced dataset quotas are applied dynamically per sample for every
        # target type in output_types (including configured subtypes) so every
        # draw can reach all cells.
        if (
            self.stratify_by_dataset in {"balanced_quota", "balanced_quota_subsampled"}
            and "dataset_id" in self.merged_sc_dataset_obs.columns
        ):
            if self.stratify_by_dataset == "balanced_quota_subsampled":
                logger.info(
                    "stratify_by_dataset='balanced_quota_subsampled': retaining all %d eligible "
                    "cells across %d output_types and drawing a per-sample balanced pool P "
                    "(floor=%s) for anchor selection and neighbor search.",
                    len(self.merged_sc_dataset_obs),
                    len(output_types),
                    self.stratify_min_quota,
                )
            else:
                logger.info(
                    "stratify_by_dataset='balanced_quota': retaining all %d eligible cells across %d "
                    "output_types and applying per-sample balanced-quota weighting (floor=%s).",
                    len(self.merged_sc_dataset_obs),
                    len(output_types),
                    self.stratify_min_quota,
                )
            for target_type, ct_df in self.merged_sc_dataset_obs.groupby(
                "output_types", sort=False, observed=True
            ):
                ds_counts = ct_df.groupby("dataset_id", sort=False, observed=True).size()
                if ds_counts.empty:
                    continue
                counts_arr = ds_counts.to_numpy(dtype=np.int64)
                quota, ds_probs = balanced_quota_dataset_probs(
                    counts_arr,
                    min_quota=self.stratify_min_quota,
                )
                if self.stratify_by_dataset == "balanced_quota_subsampled":
                    subsampled_size = int(np.minimum(counts_arr, quota).sum())
                    logger.info(
                        "Balanced-quota subsampled pool [%s]: %d cells across %d datasets "
                        "(min_ds=%d, K=%d, floor=%s, |P|=%d, max_ds_prob=%.1f%%)",
                        target_type,
                        len(ct_df),
                        len(ds_counts),
                        int(ds_counts.min()),
                        quota,
                        self.stratify_min_quota,
                        subsampled_size,
                        float(ds_probs.max()) * 100.0,
                    )
                else:
                    logger.info(
                        "Balanced-quota pool [%s]: %d cells across %d datasets "
                        "(min_ds=%d, K=%d, floor=%s, max_ds_prob=%.1f%%)",
                        target_type,
                        len(ct_df),
                        len(ds_counts),
                        int(ds_counts.min()),
                        quota,
                        self.stratify_min_quota,
                        float(ds_probs.max()) * 100.0,
                    )

    def _check_intermediate_generated_gep(self):
        check_intermediate_generated_gep(self)

    def _save_simulated_bulk_gep(
        self,
        gep: pd.DataFrame,
        cell_id: pd.DataFrame,
        cell_fraction: Optional[pd.DataFrame] = None,
    ) -> None:
        save_simulated_bulk_gep(self, gep=gep, cell_id=cell_id, cell_fraction=cell_fraction)

    def _filter_gep_by_reference(self, simulated_gep, n_top: int = None) -> Union[pd.DataFrame, None]:
        return filter_gep_by_reference(
            self, simulated_gep=simulated_gep, n_top=n_top, exp_obj_cls=ExpObj
        )

    def _read_sct_dataset(self, latent_z_nn_info_file=None, load_expression: bool = True, backed: Optional[str] = None):
        """
        positive samples of SCT (single cell type), generated by BulkGEPGeneratorSCT
        :param latent_z_nn_info_file: neighbor information of latent z for all samples, used for QC
        """
        sct_dataset_obs, sct_dataset_df, sct_dataset_obj = \
            read_single_cell_type_dataset(sct_dataset_file_path=self.sct_dataset_file_path,
                                          latent_z_nn_info_file=latent_z_nn_info_file,
                                          load_expression=load_expression,
                                          backed=backed)
        return sct_dataset_obs, sct_dataset_df, sct_dataset_obj

    def _validate_inputs(self) -> None:
        """Validate initialization inputs."""
        if not self.merged_sc_fp and not self.sct_dataset_file_path:
            raise ValueError(
                "At least one of 'merged_sc_dataset_file_path' or "
                "'sct_dataset_file_path' must be provided."
            )

        if self.merged_sc_fp and not Path(self.merged_sc_fp).exists():
            raise FileNotFoundError(f"Merged SC dataset not found: {self.merged_sc_fp}")

        if self.sct_dataset_file_path and not Path(self.sct_dataset_file_path).exists():
            raise FileNotFoundError(f"SCT dataset not found: {self.sct_dataset_file_path}")

        if not self.cell_type2subtype:
            raise ValueError("cell_type2subtype mapping cannot be empty")

        if self.zero_ratio_threshold < 0 or self.zero_ratio_threshold > 1:
            raise ValueError(f"zero_ratio_threshold must be in [0, 1], got {self.zero_ratio_threshold}")

    def __str__(self):
        """JSON representation of the object configuration."""
        config = {k: v for k, v in self.__dict__.items() if isinstance(v, (list, str, int, float, dict))}
        return f"{self.__class__.__name__}:\n{json.dumps(config, indent=2)}"
