import os
import json
from time import perf_counter
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional
from .simulator import BulkGEPGenerator
from ..utility import (
    ReadExp,
    log2_transform,
    create_h5ad_dataset,
    get_distance_matrices_by_class,
    get_neighbor_indices_by_class,
    read_expression_staging_ids,
)
from .nneighbors_shared_memory import CompactNeighborData, NeighborData
from .all_cell_neighbors import AllCellNeighborSampler, validate_cell_cap
from .sampling_seeds import (
    SCT_NEIGHBOR_STREAM,
    SCT_NOISE_STREAM,
    SCT_SUBTYPE_STREAM,
    file_identity,
    resolve_dataset_seed,
    stream_rng,
    stream_words,
    validate_seed,
    verify_or_record_artifact,
)
from .simu_helper import (
    validate_generation_params_sct,
    normalize_n_base_values,
    draw_n_base_assignments,
    SimuMethod,
    SamplingMethodGEP,
    SampleType,
    NeighborSamplingScheme,
)
import logging
logger = logging.getLogger(__name__)


class SingleCellTypeGEPGenerator(BulkGEPGenerator):
    """
    Generator for Single Cell Type (SCT) GEPs or specific mixtures.
    Inherits from BulkGEPGenerator.
    """

    def __init__(self,
                 merged_sc_dataset_file_path: str | Path,
                 cell_type2subtype: Dict[str, List[str]],
                 sc_dataset_ids: List[str],
                 cancer_cell_dataset_ids: Optional[List[str]],
                 non_cancer_cell_dataset_ids: Optional[List[str]],
                 simu_bulk_dir: str | Path,
                 bulk_dataset_name: str,
                 selected_subtypes_by_cell_type: Optional[Dict[str, List[str] | str]] = None,
                 zero_ratio_threshold: float = 0.97,
                 sc_dataset_gep_type: str = 'log_space',
                 subtype_col_name: Optional[str] = None,
                 cell_type_col_name: str = 'cell_type',
                 output_types: Optional[List[str]] = None,
                 sampling_method_gep: str = 'random',
                 stratify_by_dataset: str = "none",
                 stratify_seed: int = 123,
                 stratify_min_quota: Optional[int] = None,
                 check_basic_info: bool = True):

        super().__init__(
            merged_sc_dataset_file_path=merged_sc_dataset_file_path,
            simu_bulk_dir=simu_bulk_dir,
            cell_type2subtype=cell_type2subtype,
            sc_dataset_ids=sc_dataset_ids,
            cancer_cell_dataset_ids=cancer_cell_dataset_ids,
            non_cancer_cell_dataset_ids=non_cancer_cell_dataset_ids,
            stratify_by_dataset=stratify_by_dataset,
            selected_subtypes_by_cell_type=selected_subtypes_by_cell_type,
            stratify_seed=stratify_seed,
            stratify_min_quota=stratify_min_quota,
            bulk_dataset_name=bulk_dataset_name,
            zero_ratio_threshold=zero_ratio_threshold,
            sct_dataset_file_path=None,
            sc_dataset_gep_type=sc_dataset_gep_type,
            subtype_col_name=subtype_col_name,
            cell_type_col_name=cell_type_col_name,
            output_types=output_types,
            sampling_method_gep=sampling_method_gep,
            check_basic_info=check_basic_info,
        )

        # Per-class distance matrices or compact neighbor indices.
        self.cell_distance_dict: Dict[str, NeighborData] = {}

    def generate_samples(self,
                         n_sample_each_cell_type: int = 10000,
                         n_base_for_positive_samples: int | List[int] = 100,
                         n_base_seed: int = 42,
                         sample_type: str = 'positive',
                         sep_by_patient: bool = False,
                         simu_method: str = 'ave',
                         test_set: bool = False,
                         minimum_n_base: int = 1,
                         ref_gene_list_file_path: Optional[str] = None,
                         sampling_method: str = 'random',
                         neighbor_sampling_scheme: str = NeighborSamplingScheme.SINGLE_ANCHOR,
                         max_cells_per_cell_type: int | str = 15000,
                         sct_sampling_seed: Optional[int] = None,
                         ) -> None:
        """
        Generate simulated samples (Positive: pure cell types; Negative: mixtures).

        :param n_sample_each_cell_type: Number of samples per cell type.
        :param n_base_for_positive_samples: Fixed count or per-profile count values.
        :param n_base_seed: Seed for independent per-profile count draws.
        :param sample_type: 'positive' (1 cell type) or 'negative' (mixed types).
        :param sep_by_patient: If True, sample from a single patient's cells.
        :param simu_method: 'ave' (average) or other simulation methods.
        :param test_set: If True, restricts cell types to major types only.
        :param minimum_n_base: Minimum required cells to form a sample.
        :param ref_gene_list_file_path: Path to a CSV containing the gene list to filter by.
        :param max_cells_per_cell_type: Max cells to consider per cell type for distance calculation.
        :param sampling_method: 'random' or 'n_neighbors' for cell selection.
            n_neighbors considers cell similarity to find (n_base - 1) nearest neighbors around 1 randomly selected cell within the same cell type.
        """
        n_base_values = None
        if isinstance(n_base_for_positive_samples, (list, tuple)):
            if sample_type != SampleType.POSITIVE:
                raise ValueError("n_base_values are only supported for positive SCT samples.")
            n_base_values = normalize_n_base_values(n_base_for_positive_samples)
            if min(n_base_values) < minimum_n_base:
                raise ValueError(
                    "Every n_base_values entry must be >= minimum_n_base "
                    f"({minimum_n_base})."
                )
            max_n_base = max(n_base_values)
            if (
                isinstance(n_base_seed, (bool, np.bool_))
                or not isinstance(n_base_seed, (int, np.integer))
                or n_base_seed < 0
            ):
                raise ValueError('"n_base_seed" must be a nonnegative integer.')
            n_base_seed = int(n_base_seed)
        else:
            max_n_base = n_base_for_positive_samples

        validate_generation_params_sct(
            n_sample_each_cell_type=n_sample_each_cell_type,
            n_base_for_positive_samples=max_n_base,
            sample_type=sample_type,
            simu_method=simu_method,
            sampling_method=sampling_method,
            minimum_n_base=minimum_n_base,
            neighbor_sampling_scheme=neighbor_sampling_scheme,
        )
        max_cells_per_cell_type = validate_cell_cap(
            max_cells_per_cell_type, sampling_method, neighbor_sampling_scheme, sep_by_patient)
        stratify_mode = getattr(self, "stratify_by_dataset", "none")
        if stratify_mode == "balanced_quota_subsampled" and (
            sampling_method != "n_neighbors"
            or max_cells_per_cell_type != "all"
            or neighbor_sampling_scheme != "single_anchor"
            or sep_by_patient
        ):
            raise ValueError(
                'stratify_by_dataset: "balanced_quota_subsampled" requires '
                'sampling_method="n_neighbors", max_cells_per_cell_type="all", '
                'neighbor_sampling_scheme="single_anchor", and sep_by_patient=False.'
            )

        if self.generated_bulk_gep_fp.exists():
            logger.info(f'Previous result exists: {self.generated_bulk_gep_fp}')
            return
        validate_seed(sct_sampling_seed, "sct_sampling_seed")
        mode_path = Path(str(self.generated_bulk_gep_csv_fp) + ".sampling.json")
        mode = {"max_cells_per_cell_type": max_cells_per_cell_type}
        if n_base_values is not None:
            mode.update(
                n_base_values=list(n_base_values),
                n_base_seed=n_base_seed,
            )
        if mode_path.exists():
            if json.loads(mode_path.read_text()) != mode:
                raise ValueError("SCT sampling mode changed; use a new SCT dataset name.")
        elif max_cells_per_cell_type == "all" and (
            self.generated_bulk_gep_staging_fp.exists() or self.generated_bulk_gep_csv_fp.exists()
        ):
            raise ValueError("Unmarked partial SCT output cannot resume in all-cell mode; use a new name.")
        default_min_quota = (
            5 * int(max_n_base)
            if stratify_mode == "balanced_quota_subsampled"
            else int(max_n_base)
        )
        effective_stratify_min_quota = (
            self.stratify_min_quota
            if getattr(self, "stratify_min_quota", None) is not None
            else default_min_quota
        )
        self._active_stratify_min_quota = effective_stratify_min_quota
        self.sct_sampling_seed_metadata = None
        if sampling_method == "n_neighbors":
            seed_path = self.generated_bulk_gep_fp.with_suffix(".sampling-seed.json")
            settings = {
                "source": file_identity(self.merged_sc_fp),
                "n_sample_each_cell_type": n_sample_each_cell_type,
                "n_base": n_base_for_positive_samples,
                "n_base_seed": n_base_seed if n_base_values is not None else None,
                "sample_type": sample_type,
                "sep_by_patient": sep_by_patient,
                "simu_method": simu_method,
                "test_set": test_set,
                "minimum_n_base": minimum_n_base,
                "reference_gene_list": file_identity(ref_gene_list_file_path),
                "sampling_method": sampling_method,
                "neighbor_sampling_scheme": neighbor_sampling_scheme,
                "max_cells_per_cell_type": max_cells_per_cell_type,
                "cell_type2subtype": self.cell_type2subtype,
                "selected_subtypes": self.selected_subtypes_by_cell_type,
                "sc_dataset_ids": self.sc_dataset_used,
                "cancer_cell_dataset_ids": self.cancer_cell_dataset_ids,
                "non_cancer_cell_dataset_ids": self.non_cancer_cell_dataset_ids,
                "stratify_by_dataset": self.stratify_by_dataset,
                "stratify_seed": self.stratify_seed,
                "zero_ratio_threshold": self.zero_ratio_threshold,
                "cell_type_col": self.cell_type_col_name,
                "cell_subtype_col": self.subtype_col_name,
                "output_types": self.cell_type_used + self.cell_subtype_used,
            }
            if self.stratify_by_dataset == "balanced_quota":
                settings["stratify_mode"] = "per_sample"
                settings["stratify_min_quota"] = effective_stratify_min_quota
            elif self.stratify_by_dataset == "balanced_quota_subsampled":
                settings["stratify_mode"] = "per_sample_subsampled"
                settings["stratify_min_quota"] = effective_stratify_min_quota
            self.sct_sampling_seed_metadata = resolve_dataset_seed(
                seed_path, sct_sampling_seed, settings,
                [self.generated_bulk_gep_staging_fp, self.generated_bulk_gep_csv_fp,
                 self.generated_cell_fraction_fp, self.sampled_sc_cell_id_file_path],
            )
            logger.info(
                "SCT sampling seed: %s (%s), metadata: %s",
                self.sct_sampling_seed_metadata["seed"],
                self.sct_sampling_seed_metadata["source"], seed_path,
            )
        if not mode_path.exists() and (max_cells_per_cell_type == "all" or n_base_values is not None):
            mode_path.write_text(json.dumps(mode))
        self.all_cell_sampler = None
        if sampling_method == "n_neighbors" and max_cells_per_cell_type == "all":
            self.all_cell_sampler = AllCellNeighborSampler(
                self.merged_sc_dataset.X, self.merged_sc_dataset_obs,
                self.cell_type_col_name, self.subtype_col_name,
                self.selected_subtypes_by_cell_type,
                stratify_by_dataset=self.stratify_by_dataset,
                stratify_min_quota=effective_stratify_min_quota,
            )

        # 1. Setup Configuration
        if test_set:
            self.cell_type_used = [k for k, v in self.cell_type2subtype.items() if k == v[0]]

        total_types = len(self.cell_type_used) + len(self.cell_subtype_used)
        self.n_samples = n_sample_each_cell_type * total_types

        # 2. Prepare Fractions (Manager Step)
        self._prepare_fractions(sample_type, n_sample_each_cell_type)
        if self.sct_sampling_seed_metadata is not None:
            verify_or_record_artifact(
                seed_path, self.sct_sampling_seed_metadata, self.generated_cell_fraction_fp,
                [self.generated_bulk_gep_staging_fp, self.generated_bulk_gep_csv_fp,
                 self.sampled_sc_cell_id_file_path],
            )
            seed_ids = pd.read_csv(
                self.generated_cell_fraction_fp, index_col=0, usecols=[0]
            ).index.astype(str)
            if not seed_ids.is_unique or len(seed_ids) != self.n_samples:
                raise ValueError(
                    "SCT sample IDs must be unique and match the configured sample count "
                    "for seeded sampling."
                )
            self._sct_sample_ordinals = {sample_id: i for i, sample_id in enumerate(seed_ids)}
        n_base_assignment = None
        if n_base_values is not None:
            fractions = pd.read_csv(self.generated_cell_fraction_fp, index_col=0)
            sample_ids = fractions.index.astype(str).tolist()
            n_base_assignment = draw_n_base_assignments(
                sample_ids=sample_ids,
                n_base_values=n_base_values,
                seed=n_base_seed,
            )
            assignment_path = self.generated_bulk_gep_csv_fp.with_name(
                f"{self.generated_bulk_gep_csv_fp.stem}_n_base_assignment.csv"
            )
            if assignment_path.exists():
                saved_assignment = pd.read_csv(assignment_path, index_col=0)
                saved_assignment.index = saved_assignment.index.astype(str)
                if (
                    saved_assignment.columns.tolist() != ["n_base"]
                    or not saved_assignment.index.equals(n_base_assignment.index)
                    or not np.array_equal(
                        saved_assignment["n_base"].to_numpy(dtype=np.int64),
                        n_base_assignment.to_numpy(),
                    )
                ):
                    raise ValueError(
                        "Saved SCT n_base assignments do not match the configured "
                        "sample IDs, values, and seed. Use a new SCT dataset name."
                    )
            else:
                n_base_assignment.to_frame().to_csv(assignment_path, index_label="sample_id")

            cell_types = fractions.idxmax(axis=1).astype(str)
            counts_by_cell_type = {}
            for cell_type in sorted(cell_types.unique()):
                counts = n_base_assignment.loc[cell_types == cell_type].value_counts().sort_index()
                counts_by_cell_type[cell_type] = {
                    str(value): int(count) for value, count in counts.items()
                }
            assignment_metadata = {
                "distribution": "uniform_independent",
                "n_base_values": list(n_base_values),
                "n_base_seed": n_base_seed,
                "sample_count": len(n_base_assignment),
                "counts_by_cell_type": counts_by_cell_type,
            }
            metadata_path = assignment_path.with_suffix(".json")
            if metadata_path.exists():
                saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if saved_metadata != assignment_metadata:
                    raise ValueError(
                        "Saved SCT n_base assignment metadata differs from the "
                        "configured values or seed. Use a new SCT dataset name."
                    )
            else:
                metadata_path.write_text(
                    json.dumps(assignment_metadata, indent=2) + "\n",
                    encoding="utf-8",
                )
            logger.info(
                "Assigned per-profile n_base values %s with seed %d: %s",
                list(n_base_values),
                n_base_seed,
                counts_by_cell_type,
            )

        # 3. Prepare Gene Expression Data (Manager Step)
        self._prepare_gene_expression(ref_gene_list_file_path)

        # 4. Calculate cell distance dict if using n_neighbors sampling
        if sampling_method == 'n_neighbors' and self.all_cell_sampler is None and not self.cell_distance_dict:
            use_compact_neighbors = (
                neighbor_sampling_scheme == NeighborSamplingScheme.SINGLE_ANCHOR
                and not sep_by_patient
            )
            self._get_cell_distance_dict(
                max_cells_per_cell_type=max_cells_per_cell_type,
                n_neighbors=max_n_base,
                use_compact_neighbors=use_compact_neighbors,
            )

        # 5. Main Generation Loop
        chunk_size = max(100, int(n_sample_each_cell_type / 5)) if n_sample_each_cell_type > 1000 else n_sample_each_cell_type
        total_rows = self.n_samples
        n_chunks = (total_rows + chunk_size - 1) // chunk_size

        # Check for existing partial results
        existed_ids = pd.Index([])
        expression_fp = self._expression_intermediate_fp()
        if expression_fp.exists():
            existed_ids = read_expression_staging_ids(expression_fp)
        if self.sct_sampling_seed_metadata is not None:
            selected_exists = self.sampled_sc_cell_id_file_path.exists()
            if bool(len(existed_ids)) != selected_exists or existed_ids.has_duplicates:
                raise ValueError(
                    "Incomplete SCT sampling artifacts cannot be resumed. "
                    "Use a new dataset name/output location; existing files were preserved."
                )
            if selected_exists:
                selected_ids = pd.read_csv(
                    self.sampled_sc_cell_id_file_path, index_col=0, usecols=[0]
                ).index.unique()
                if (
                    set(selected_ids) != set(existed_ids)
                    or not set(existed_ids).issubset(self._sct_sample_ordinals)
                ):
                    raise ValueError(
                        "SCT expression and sampled-cell artifacts do not match. "
                        "Use a new dataset name/output location; existing files were preserved."
                    )
                self.generated_bulk_gep_counter = len(existed_ids)

        logger.info(f"Starting generation: {self.n_samples} samples in ~{n_chunks} chunks of size {chunk_size}.")

        processed_samples = 0
        with pd.read_csv(self.generated_cell_fraction_fp, chunksize=chunk_size, index_col=0) as reader:
            pbar = tqdm(reader, desc="Processing Chunks", total=n_chunks)
            for chunk_rows in pbar:
                # Filter already generated samples
                if not existed_ids.empty:
                    chunk_rows = chunk_rows.loc[~chunk_rows.index.isin(existed_ids)].copy()
                    # Update existed_ids by removing interactions
                    existed_ids = existed_ids.difference(chunk_rows.index)

                if not chunk_rows.empty:
                    self._process_chunk(
                        rows=chunk_rows,
                        sample_type=sample_type,
                        n_base=max_n_base,
                        min_n_base=minimum_n_base,
                        sep_by_patient=sep_by_patient,
                        simu_method=simu_method,
                        sampling_method_gep=sampling_method,
                        neighbor_sampling_scheme=neighbor_sampling_scheme,
                        n_base_by_sample=(
                            n_base_assignment.reindex(chunk_rows.index)
                            if n_base_assignment is not None else None
                        ),
                    )
                    processed_samples += chunk_rows.shape[0]
                    pbar.set_postfix({'processed': processed_samples, 'total': self.n_samples})
        logger.info(f"Generation completed: {self.generated_bulk_gep_counter} samples generated.")
        # 6. Finalize
        self._finalize_dataset(sampling_method=sampling_method)

    def _prepare_fractions(self, sample_type: str, n_sample_each_cell_type: int):
        """Helper to generate or verify cell fraction file."""
        if not self.generated_cell_fraction_fp.exists():
            logging.info(f'Generating cell proportions for {self.bulk_dataset_name} ({sample_type})...')
            generated_cell_frac = self.generate_frac_sc(
                sample_type=sample_type,
                sample_prefix=f'{self.bulk_dataset_name}_{sample_type[:3]}'
            )
            generated_cell_frac.to_csv(self.generated_cell_fraction_fp, float_format='%g', index_label='sample_id')
        else:
            logging.info(f'Using existing cell fractions: {self.generated_cell_fraction_fp}')

    def _prepare_gene_expression(self, ref_gene_list_fp: Optional[str]):
        """Helper to align expression data with reference gene list."""
        if ref_gene_list_fp:
            logging.info(f'Aligning with reference genes from: {ref_gene_list_fp}')
            ref_gene_list = pd.read_csv(ref_gene_list_fp, index_col=0).index.to_list()

            # Use ReadExp for safe handling
            sc_df_obj = ReadExp(self.merged_sc_dataset_df, exp_type='TPM')
            sc_df_obj.align_with_gene_list(ref_gene_list)
            # Update the main dataframe in memory
            self.merged_sc_dataset_df = sc_df_obj.get_exp()
            logging.info(f'Dataset aligned. Genes: {self.merged_sc_dataset_df.shape[1]}')

    def _get_cell_distance_dict(
            self,
            max_cells_per_cell_type: int = 15000,
            n_neighbors: Optional[int] = None,
            use_compact_neighbors: bool = False,
    ) -> None:
        """Prepare neighbor data for the requested SCT sampling mode."""
        logging.info('Calculating cell distance dictionary for n_neighbors sampling...')
        adata_X = self.merged_sc_dataset.X
        if use_compact_neighbors:
            if n_neighbors is None:
                raise ValueError(
                    'n_neighbors is required when preparing compact neighbor indices.'
                )
            parent_neighbors = get_neighbor_indices_by_class(
                adata_X=adata_X,
                obs_df=self.merged_sc_dataset_obs,
                class_by='output_types',
                n_neighbors=n_neighbors,
                max_cells_per_class=max_cells_per_cell_type,
            )
            self.cell_distance_dict = {
                cell_type: CompactNeighborData(indices, cell_ids)
                for cell_type, (indices, cell_ids) in parent_neighbors.items()
            }
        else:
            max_cpu = os.cpu_count() - 2 if os.cpu_count() and os.cpu_count() >= 4 else 1
            dense_X = (
                adata_X.toarray()
                if hasattr(adata_X, 'toarray')
                else np.asarray(adata_X)
            )
            self.cell_distance_dict = get_distance_matrices_by_class(
                adata_X=dense_X,
                obs_df=self.merged_sc_dataset_obs,
                class_by='output_types',
                n_jobs=min(max_cpu, 10),
                max_cells_per_class=max_cells_per_cell_type,
            )

        if self.subtype_col_name in self.merged_sc_dataset_obs.columns:
            if use_compact_neighbors:
                subtype_neighbors = get_neighbor_indices_by_class(
                    adata_X=adata_X,
                    obs_df=self.merged_sc_dataset_obs,
                    class_by=self.subtype_col_name,
                    n_neighbors=n_neighbors,
                    max_cells_per_class=max_cells_per_cell_type,
                    classes_to_skip=set(self.cell_distance_dict),
                )
                for cell_type, (indices, cell_ids) in subtype_neighbors.items():
                    self.cell_distance_dict.setdefault(
                        cell_type,
                        CompactNeighborData(indices, cell_ids),
                    )
            else:
                subtype_distance_dict = get_distance_matrices_by_class(
                    adata_X=dense_X,
                    obs_df=self.merged_sc_dataset_obs,
                    class_by=self.subtype_col_name,
                    n_jobs=min(max_cpu, 10),
                    max_cells_per_class=max_cells_per_cell_type,
                )
                for cell_type, matrix in subtype_distance_dict.items():
                    self.cell_distance_dict.setdefault(cell_type, matrix)

    def _process_chunk(
            self,
            rows: pd.DataFrame,
            sample_type: str,
            n_base: int,
            min_n_base: int,
            sep_by_patient: bool,
            simu_method: str = 'ave',
            sampling_method_gep: str = 'random',
            neighbor_sampling_scheme: str = NeighborSamplingScheme.SINGLE_ANCHOR,
            n_base_by_sample: Optional[pd.Series] = None,
    ) -> None:
        """Process a single chunk of samples: select cells -> aggregate -> save."""
        # Determine total cells to aggregate
        if n_base_by_sample is not None:
            total_cell_number = n_base_by_sample.reindex(rows.index)
            if total_cell_number.isna().any():
                raise ValueError("Missing n_base assignment for an SCT sample in this chunk.")
            total_cell_number = total_cell_number.astype(int)
        else:
            total_cell_number = n_base if (sample_type == SampleType.POSITIVE and n_base > 1) else 0

        # Load base data
        current_obs_df, gene_list_in_sc_ds, sc_dataset_key = self._load_sc_data_for_generation(simu_method)

        # For positive samples, optimize by filtering obs if chunk is homogeneous
        if sample_type == SampleType.POSITIVE:
            current_obs_df = self._get_filtered_obs_for_chunk(rows, min_n_base, n_base)
            rows = self._add_auto_sampling_task_overrides(rows)

        # Sampling
        started = perf_counter()
        task_seeds = None
        seed_metadata = getattr(self, "sct_sampling_seed_metadata", None)
        if seed_metadata is not None and sampling_method_gep == "n_neighbors":
            task_seeds = {
                str(sample_id): stream_words(
                    seed_metadata["seed"], SCT_NEIGHBOR_STREAM,
                    self._sct_sample_ordinals[str(sample_id)],
                ).tolist()
                for sample_id in rows.index
            }
        all_cell_sampler = getattr(self, "all_cell_sampler", None)
        if all_cell_sampler is not None and sampling_method_gep == "n_neighbors":
            self.total_cell_number = total_cell_number
            selected_cell_ids = self._prepare_sampling_tasks(rows)
            sample_options = {} if task_seeds is None else {"task_seeds": task_seeds}
            results = all_cell_sampler.sample(selected_cell_ids, min_n_base, **sample_options)
            selected_cell_ids["selected_cell_id"] = [";".join(ids) for ids in results]
            selected_cell_ids.index.name = "sample_id"
            selected_cell_ids.sort_values(["sample_id", "cell_type"], inplace=True)
        else:
            sample_options = {} if task_seeds is None else {"task_seeds": task_seeds}
            selected_cell_ids = self._sc_sampling(
                cell_frac=rows,
                total_cell_number=total_cell_number,
                obs_df=current_obs_df,
                sep_by_patient=sep_by_patient,
                minimum_n_base=min_n_base,
                sc_dataset=sc_dataset_key,
                cell_distance_dict=self.cell_distance_dict,
                sampling_method_gep=sampling_method_gep,
                neighbor_sampling_scheme=neighbor_sampling_scheme,
                **sample_options,
            )
        if n_base_by_sample is not None:
            selected_cell_ids["n_base_requested"] = selected_cell_ids.index.map(
                n_base_by_sample
            ).astype(int)
            selected_cell_ids["n_cell_actual"] = selected_cell_ids[
                "selected_cell_id"
            ].map(
                lambda cell_ids: len(
                    [cell_id for cell_id in str(cell_ids).split(";") if cell_id]
                )
            )
        sampled = perf_counter()

        # Aggregation
        noise_options = {}
        if seed_metadata is not None and simu_method == "random_replacement":
            noise_options["sct_noise_seeds"] = {
                str(sample_id): stream_words(
                    seed_metadata["seed"], SCT_NOISE_STREAM,
                    self._sct_sample_ordinals[str(sample_id)],
                ).tolist()
                for sample_id in rows.index
            }
        simulated_gep = self._map_cell_id2exp(
            selected_cell_id=selected_cell_ids,
            simu_method=simu_method,
            cell_frac=rows,
            sc_dataset='merged_sc_dataset',
            gep_type='SCT',
            **noise_options,
        )
        aggregated = perf_counter()

        # Save
        self._save_chunk_results(simulated_gep, selected_cell_ids)
        if all_cell_sampler is not None:
            logger.info(
                "All-cell SCT chunk: sampling=%.3gs, aggregation=%.3gs, export=%.3gs; %s",
                sampled - started, aggregated - sampled, perf_counter() - aggregated,
                "{" + ", ".join(
                    f"{key!r}: {value:.3g}" if isinstance(value, float)
                    else f"{key!r}: {value}"
                    for key, value in all_cell_sampler.stats.items()
                ) + "}",
            )

    def _add_auto_sampling_task_overrides(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Choose a parent or one subtype independently for each auto sample."""
        auto_types = {
            cell_type: subtypes
            for cell_type, subtypes in (self.selected_subtypes_by_cell_type or {}).items()
            if subtypes == "auto"
        }
        if not auto_types:
            return rows

        rows = rows.copy()
        overrides = {}
        for sample_id, row in rows.iterrows():
            cell_type = str(row.idxmax())
            if cell_type not in auto_types:
                continue
            subtypes = list(self.cell_type2subtype[cell_type])
            seed_metadata = getattr(self, "sct_sampling_seed_metadata", None)
            random = (
                np.random if seed_metadata is None else stream_rng(
                    seed_metadata["seed"], SCT_SUBTYPE_STREAM,
                    self._sct_sample_ordinals[str(sample_id)],
                )
            )
            selected_type = random.choice([cell_type, *subtypes])
            class_by = self.subtype_col_name if selected_type != cell_type else self.cell_type_col_name
            overrides[sample_id] = (selected_type, class_by)
        rows.attrs["sampling_task_overrides"] = overrides
        return rows

    def _get_filtered_obs_for_chunk(
            self,
            rows: pd.DataFrame,
            min_n_base: int,
            n_base: int
    ) -> pd.DataFrame:
        """Get filtered observation DataFrame for a chunk."""
        unique_targets = rows.idxmax(axis=1).unique()

        auto_targets = {
            target
            for target in unique_targets
            if (self.selected_subtypes_by_cell_type or {}).get(target) == "auto"
        }
        if auto_targets:
            return self.merged_sc_dataset_obs
        if len(unique_targets) == 1:
            # Homogeneous chunk - filter to single cell type
            return self._get_obs_for_type(unique_targets[0], min_n_base, n_base)
        else:
            # Mixed chunk - return full obs, let _sc_sampling handle filtering
            logger.debug(f"Mixed chunk with {len(unique_targets)} cell types, using full obs")
            return self.merged_sc_dataset_obs

    def _save_chunk_results(
            self,
            simulated_gep: Optional[pd.DataFrame],
            selected_cell_ids: pd.DataFrame
    ) -> None:
        """Save chunk results if valid."""
        if simulated_gep is None or simulated_gep.empty:
            return

        simulated_gep = log2_transform(simulated_gep)
        self.generated_bulk_gep_counter += simulated_gep.shape[0]

        # Ensure alignment
        valid_indices = simulated_gep.index
        selected_cell_ids = selected_cell_ids.loc[valid_indices].copy()

        self._save_simulated_bulk_gep(gep=simulated_gep, cell_id=selected_cell_ids)

    def _get_obs_for_type(
            self,
            cell_type: str,
            min_n: int,
            warn_n: int
    ) -> pd.DataFrame:
        """
        Filter observation DataFrame for a specific cell type.

        Parameters
        ----------
        cell_type : str
            Target cell type to filter.
        min_n : int
            Minimum required cells (raises error if not met).
        warn_n : int
            Warning threshold for low cell count.

        Returns
        -------
        pd.DataFrame
            Filtered observation DataFrame.

        Raises
        ------
        ValueError
            If column not found or insufficient cells.
        """
        # Determine which column to use
        if cell_type in self.cell_subtype_used:
            col_name = self.subtype_col_name
        else:
            col_name = self.cell_type_col_name

        if col_name not in self.merged_sc_dataset_obs.columns:
            available_cols = list(self.merged_sc_dataset_obs.columns)
            raise ValueError(
                f"Column '{col_name}' not found in obs. "
                f"Available columns: {available_cols}"
            )

        filtered_obs = self.merged_sc_dataset_obs[
            self.merged_sc_dataset_obs[col_name] == cell_type
            ].copy()
        if cell_type not in self.cell_subtype_used and self.selected_subtypes_by_cell_type:
            allowed_subtypes = self.selected_subtypes_by_cell_type.get(cell_type, None)
            if allowed_subtypes is not None and allowed_subtypes != "auto":
                if self.subtype_col_name not in filtered_obs.columns:
                    available_cols = list(filtered_obs.columns)
                    raise ValueError(
                        f"Column '{self.subtype_col_name}' not found in obs. "
                        f"Available columns: {available_cols}"
                    )
                filtered_obs = filtered_obs[
                    filtered_obs[self.subtype_col_name].isin(allowed_subtypes)
                ].copy()

        n_cells = filtered_obs.shape[0]

        if n_cells < min_n:
            raise ValueError(
                f"Insufficient cells for '{cell_type}': found {n_cells}, "
                f"minimum required is {min_n}. "
                f"Consider reducing 'minimum_n_base' or 'n_base_for_positive_samples'."
            )

        if n_cells <= warn_n:
            logger.warning(
                f"Cell type '{cell_type}' has only {n_cells} cells "
                f"(requested {warn_n}). Results may have limited diversity."
            )

        return filtered_obs

    def _finalize_dataset(self, sampling_method: str = 'random') -> None:
        """Create final H5AD."""
        data_info = f'Simulated {self.generated_bulk_gep_counter} SCT GEPs, log2(TPM + 1)'
        create_h5ad_dataset(
            simulated_bulk_exp_file_path=self._expression_intermediate_fp(),
            cell_fraction_file_path=self.generated_cell_fraction_fp,
            dataset_info=data_info,
            result_file_path=self.generated_bulk_gep_fp
        )

    def generate_frac_sc(
            self,
            sample_prefix: Optional[str] = None,
            sample_type: str = 'positive'
    ) -> pd.DataFrame:
        """
        Generate cell fractions for single cell samples.

        Parameters
        ----------
        sample_prefix : str, optional
            Prefix for sample names.
        sample_type : str
            'positive' (100% one cell type) or 'negative' (mixture).

        Returns
        -------
        pd.DataFrame
            DataFrame (samples x cell_types) with fractions.
        """
        if sample_prefix is None:
            sample_prefix = f's_sc_{sample_type}'

        cols = self.cell_type_used + self.cell_subtype_used
        n_cell_types = len(cols)

        sample_names = [f'{sample_prefix}_{i}' for i in range(self.n_samples)]

        if sample_type == SampleType.POSITIVE:
            return self._generate_positive_fractions(sample_names, cols, n_cell_types)
        else:
            return self._generate_negative_fractions(sample_names, cols, n_cell_types)

    def _generate_positive_fractions(
            self,
            sample_names: List[str],
            cols: List[str],
            n_cell_types: int
    ) -> pd.DataFrame:
        """Generate fractions for positive (pure) samples."""
        # Create sparse representation first, then convert to DataFrame
        samples_per_type = self.n_samples // n_cell_types

        # Pre-allocate array
        data = np.zeros((self.n_samples, n_cell_types), dtype=np.float32)

        for i in range(n_cell_types):
            start_idx = i * samples_per_type
            end_idx = self.n_samples if i == n_cell_types - 1 else (i + 1) * samples_per_type
            data[start_idx:end_idx, i] = 1.0

        return pd.DataFrame(data, index=sample_names, columns=cols).round(4)

    def _generate_negative_fractions(
            self,
            sample_names: List[str],
            cols: List[str],
            n_cell_types: int,
            rng: Optional[np.random.Generator] = None,
    ) -> pd.DataFrame:
        """Generate fractions for negative (mixed) samples - vectorized."""
        generator = np.random.default_rng() if rng is None else rng
        # Pre-allocate array
        data = np.zeros((self.n_samples, n_cell_types), dtype=np.float32)

        # Complexity levels: 2 to n_cell_types
        complexity_levels = list(range(2, n_cell_types + 1))
        n_levels = len(complexity_levels)
        samples_per_level = self.n_samples // n_levels

        current_idx = 0

        for level_i, n_ct in enumerate(complexity_levels):
            # Determine range for this complexity level
            is_last = level_i == n_levels - 1
            end_idx = self.n_samples if is_last else current_idx + samples_per_level
            n_rows = end_idx - current_idx

            if n_rows <= 0:
                break

            frac_val = 1.0 / n_ct

            if n_ct == n_cell_types:
                # All cell types - simple assignment
                data[current_idx:end_idx, :] = frac_val
            else:
                chosen_indices = np.argpartition(
                    generator.random((n_rows, n_cell_types)), n_ct, axis=1
                )[:, :n_ct]
                row_indices = np.arange(current_idx, end_idx)[:, None]
                data[row_indices, chosen_indices] = frac_val

            current_idx = end_idx

        return pd.DataFrame(data, index=sample_names, columns=cols).round(4)
