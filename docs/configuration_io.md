# Configuration and I/O Reference

## YAML Structure

SimuTME expects a YAML file with four top-level sections:

- `paths`
- `constants`
- `parameters`
- `datasets`

The package loads `paths`, `constants`, and `parameters` into `SimuConfig`, and
then reads `datasets` separately when executing the workflow.

## Paths

### Core paths

- `simu_bulk_dir`
  Root output directory for generated datasets.

- `merged_sc_dataset_file_path`
  Merged single-cell input `.h5ad`.

- `tcga2cancer_type_file_path`
  Sample-to-cancer-type annotation for TCGA reference data.

- `tcga_merged_tpm_file_path`
  TCGA bulk expression matrix used by filtering and PCA-based validation.

- `high_corr_gene_file_path`
  Optional shared fallback high-correlation gene list used by Mixed
  filtering and post-processing. Set it to `null` for a clean first run.

### Optional Mixed reference paths

These paths let Mixed datasets share expression references and predicted
proportion data. Dataset-level fields with the same names override the shared
paths. Dirichlet sampling uses the shared prediction path to estimate alpha.
GEP-filtered segment sampling uses it for maximum caps only when no explicit
`cell_prop_prior` is configured.

- `gep_filtering_reference_file`
  Reference expression matrix for Mixed GEP filtering. Defaults to
  `tcga_merged_tpm_file_path` when unset or `null`.

- `gene_filtering_reference_file`
  Reference expression matrix for fixed-gene selection and normalization when
  GEP filtering is disabled. Defaults to `tcga_merged_tpm_file_path` when
  unset or `null`.

- `pred_cell_prop_file_path`
  Optional predicted cell-proportion CSV shared by Mixed datasets. Dirichlet
  sampling uses it to estimate concentration parameters. Segment sampling
  uses it for caps only when GEP filtering is enabled and no `cell_prop_prior`
  is supplied. Other sampling modes leave the shared path unused. A dataset
  can override it with its own `pred_cell_prop_file_path`.

### Shared gene-audit inputs

These optional paths support SCT gene-list auditing and sample-diversity
analysis.

- `gene_list_selection_protected_gene_file_path`
  Optional newline-delimited gene list or single-column CSV. SimuTME adds these
  genes to its default protected marker list and retains them when they occur
  in both the SCT and TCGA reference. Requested genes absent from that shared
  universe are listed in selection metadata. An SCT dataset can override this
  path.
- `public_gene_set_files`
  Mapping from a unique name to a local GMT file. SimuTME uses the same named
  gene sets for removed-gene pathway reports and optional SCT sample-diversity
  analyses. Each file must contain valid GMT records and overlap the SCT gene
  universe.

### Optional sorted-bulk-guided SCT imputation paths

- `sorted_bulk_expr_file_path`
  Sorted bulk reference expression matrix.

- `sorted_bulk_annot_file_path`
  Annotation table for the sorted bulk samples.

- `sorted_bulk_cell_type_mapping_file_path`
  Cell-type mapping file from SCT labels to sorted bulk reference labels. This
  file must also include an `included` column:
  - `included == 1`: average the SCT TPM profile with the Euclidean-nearest
    matched sorted-bulk TPM profile using `0.5 / 0.5`
  - `included == 0`: keep the zero-guided replacement workflow

## Constants

### `sc_dataset_ids`

List of single-cell dataset identifiers to retain from the merged scRNA-seq
dataset.

### `cell_type2subtypes`

Maps major cell types to the subtypes used in simulation.

### `output_types`

Defines which cell types or subtypes should appear in generated outputs.

### `total_rna_coefficient`

Per-cell-type scaling coefficients used during bulk simulation.

## Parameters

### Core simulation parameters

These parameters affect shared simulation behavior across workflows.

- `n_base`
  Fixed number of source cells combined into each simulated profile. It remains
  the global fallback when an SCT dataset does not set its own `n_base` or
  `n_base_values`.

- `n_base_seed`
  Nonnegative seed for uniform per-profile draws from `n_base_values`. Defaults
  to `42`; an SCT dataset can override it.

- `sct_sampling_seed`
  Optional nonnegative seed for new SCT `n_neighbors` sampling. If `null`,
  SimuTME records a fresh automatic seed. An SCT dataset can override this
  value. This setting is separate from `n_base_seed`.

- `mixed_serial_seed`
  Optional nonnegative seed for serial full Mixed simulations. If `null`,
  SimuTME records a fresh automatic seed. An individual Mixed dataset can
  override this value. It controls segment proportions and SCT-profile
  selection through separate streams; it doesn't replace an explicit
  `dirichlet_sampling_seed`.

- `datasets.<SCT dataset>.n_base_values`
  Optional nonempty list of distinct positive integers. SimuTME draws one value
  independently for each SCT GEP. A dataset cannot set both `n_base` and
  `n_base_values`.

- `gene_quantile_range`
  Legacy global quantile triplet still reused by some quantile-based
  filtering paths. Defaults to `[0.005, 0.5, 0.995]` when omitted.

- `gep_filtering_quantile`
  Legacy global quantile pair still reused by some GEP-level filtering paths.

- `pca_n_components`
  Legacy global PCA default still reused by some filtering paths. Defaults to
  `0.9` when omitted.

- `gene_list_type`
  Legacy global gene-filtering mode. It maps to `gene_filtering_type`
  and defaults to `high_corr_gene`.

### Gene audit, Mixed QC, and artifact lifecycle

These optional parameters control audit report size, advisory Mixed QC, and
successful-run staging cleanup.

- `gene_list_selection_audit_top_n`
  Maximum number of removed genes in each expression-ranked and named-GMT
  pathway-ranked audit table. It defaults to `50` and must be positive.
- `mixed_qc_warning_thresholds`
  Optional mapping of metric thresholds that adds per-metric warnings to the
  Mixed QC report. Biological warnings are advisory and don't block training
  or artifact completion. Supported keys are:
  `gene_mean_pearson_min`, `gene_mean_mae_max`,
  `fraction_abs_delta_gt_1_max`, `balanced_pca_auc_max`,
  `cancer_cells_below_0p01_max`, `cancer_cells_below_0p05_max`, and
  `cancer_cells_below_0p10_max`.
- `keep_intermediates`
  Defaults to `false`. After a successful manifest publication and validation,
  SimuTME removes only recognized generation staging HDF5 files and parallel
  candidate checkpoints. Set this to `true` to retain them. A dataset can
  override the global value.

For example:

```yaml
paths:
  gene_list_selection_protected_gene_file_path: "./genes/protected.txt"
  public_gene_set_files:
    kegg_legacy: "./genes/c2.cp.kegg_legacy.v2026.1.Hs.gmt"

parameters:
  gene_list_selection_audit_top_n: 50
  mixed_qc_warning_thresholds:
    gene_mean_pearson_min: 0.9
    cancer_cells_below_0p05_max: 0.1
  keep_intermediates: false
```

### Statistics-only Mixed simulations

`simu_mode` defaults to `full_simulation` and can be overridden per Mixed
dataset with `simulation_for_stat`. The statistics mode requires enabled
PCA-space `median_gep` filtering with `n_subgroup` and existing SCT and
gene-selection inputs. Its dataset-level `max_batches` defaults to `null`
(unlimited); otherwise it must be a positive integer. The run stops at
`n_samples` accepted candidates or the batch limit, whichever occurs first.
See [statistics-only simulation](workflow_mixed.md#statistics-only-simulation)
for output and stopping details.

### Parallel Mixed candidates

These optional parameters control candidate generation. A Mixed dataset can
override the global `parameters` values with fields of the same names.

- `mixed_candidate_workers` defaults to `0`, retaining the existing serial
  path. A positive integer enables the parallel engine; `1` uses that engine
  with one worker.
- `mixed_candidate_seed` defaults to `null`. A nonnegative integer is
  required when the parallel engine is enabled.

Parallel generation supports segment or Dirichlet cell-proportion sampling
with either `mgep` or PCA-space L1 `median_gep` GEP filtering and an eager SCT
reference. For `median_gep`, set `gep_filtering_in_pca_space: true` and
`gep_norm_ord: 1`. Set `mixed_sct_loading_mode: "eager"`, or ensure `auto`
resolves to eager loading. Other combinations fail before generation. A
dataset-level override can enable the engine for one target while the global
default remains serial.

Dirichlet candidate batches use `dirichlet_sampling_seed` for cell fractions
when set; otherwise they derive the fraction stream from `mixed_candidate_seed`.
The candidate seed controls SCT-profile sampling and other worker randomness.
Both streams are deterministic across worker counts, but parallel draws need
not match historical serial draws.

The parallel engine uses deterministic batch seeds. For unchanged inputs,
seed, and batch size, its output is independent of worker count, but does not
reproduce historical serial random draws. Changing the seed requires a new
output location. Do not use a serial intermediate as a parallel checkpoint.
Changing only the dataset name or run date doesn't change the random stream.
To generate distinct Mixed replicates, change `mixed_candidate_seed` and use a
fresh dataset name or output location. For Dirichlet replicates, also change
`dirichlet_sampling_seed` if it is explicitly set. See
[generate distinct parallel replicates](workflow_mixed.md#generate-distinct-parallel-replicates)
for examples and other seed roles.
The coordinator validates checkpoints and intermediate files before resuming;
inconsistent files cause an error and are not automatically removed.
An exclusive lock prevents two parallel runs from writing the same target.
After a forced termination, verify that no run is active before removing a
stale `.parallel.lock` file.

Workers share a temporary memory-mapped copy of the eager SCT matrix in a
unique `simutme-candidates-*` directory under the dataset result directory.
Statistics-only runs use its `simulation_for_stat` subdirectory. Subgroup
filtering also stores a shared log-expression GEP reference there. The output
filesystem must have enough free space for these matrices and the simulation
outputs, in addition to the RAM needed by the parent and per-worker batches.
PCA-space `median_gep` also keeps a copy of the fitted PCA state in each worker.
The temporary directory is removed after workers finish or a handled error.
Forced termination or filesystem errors can leave it behind; verify that no
run is using it before removing it manually.

### Mixed filtering parameters

These parameters define the global defaults for Mixed dataset filtering.
Dataset-level Mixed fields can override them.

#### GEP-level filtering defaults

- `gep_filtering_enabled_default`
- `gep_filtering_ref_exp_type`
- `gep_filtering_method`
- `gep_filtering_quantile`
- `gep_n_top`
- `gep_show_filtering_info`
- `gep_filtering_by_gene_range`
- `gep_min_percentage_within_gene_range`
- `gep_gene_quantile_range`
- `gep_filtering_in_pca_space`
- `gep_pca_n_components`
- `n_subgroup`
- `gep_norm_ord`

#### Gene-level filtering and PCA comparison defaults

- `gene_filtering_enabled_default`
- `always_keep_core_marker_genes`
- `gene_filtering_type`
- `calculate_gene_cell_prop_correlation`
- `gene_filtering_correlation_reference_dataset`
- `gene_filtering_corr_threshold`
- `gene_filtering_reference_variance_threshold`
- `gene_filtering_n_gene_max`
- `gene_filtering_save_filtered_h5ad`
- `gene_filtering_filtered_dataset_postfix`
- `plot_pca_for_comparison`
- `gene_filtering_pca_n_components`
- `gene_filtering_pca_figsize`
- `n_sample_for_pca`
- `pca_sample_seed`
- `incremental_pca_batch_size`
- `comparison_pca_solver`
- `comparison_pca_threads`

For GEP-filtered segment sampling, `cell_prop_prior` accepts either a mapping
from output cell types to `[minimum, maximum]` pairs or the
`"DeSide_predicted_TCGA_range"` preset. The preset selects raw per-cell-type
minimum and maximum values from
`simutme.config.DESIDE_TCGA_CELL_PROPORTION_RANGES`. An explicit mapping may
constrain only selected output cell types; omitted cell types remain
unconstrained. Unknown cell types and invalid ranges fail validation.

`enlarge_cell_prop_prior` optionally expands every configured range by the
same additive amount before sampling. It defaults to `0`, must be a finite
nonnegative number, and clips expanded bounds to `[0, 1]`. For example, `0.15`
expands `[0.2, 0.9]` to `[0.05, 1.0]`. This setting requires an explicit
`cell_prop_prior`.

An explicit `cell_prop_prior` takes precedence over the shared or
dataset-level `pred_cell_prop_file_path`: SimuTME does not read that file or
apply its segment maximum caps for this dataset. Without a prior, GEP-filtered
segment sampling uses the prediction file to cap each output cell type at its
global maximum. SimuTME normalizes each prediction row over the output cell
types before calculating these caps. Dirichlet sampling continues to use the
file to estimate alpha values.

`simutme.config.DESIDE_TCGA_CELL_PROPORTION_RANGES` records raw minimum and
maximum predictions for each cell type from DeSide `Table_S3.csv` (7,699
samples). Import it with
`from simutme.config import DESIDE_TCGA_CELL_PROPORTION_RANGES`. These values
are a reference snapshot and are not applied automatically; unlike segment
caps, they are not row-normalized. Set `cell_prop_prior` to
`"DeSide_predicted_TCGA_range"` to use them explicitly.

`gene_filtering_reference_variance_threshold` accepts a finite, nonnegative
number in TPM squared or `null` to disable selection (the code default).
The example sets `1.0`. Genes must have population variance (`ddof=0`)
strictly above the threshold in linear reference expression before subsetting.
The selected reference cohort is used when either gene or GEP filtering is
enabled. Screening runs before correlation/supplied-list selection, and both
reference and simulated profiles are renormalized on the final genes to
1,000,000. Dataset overrides take precedence, including `null`. Unfiltered
correlation sources remain unchanged.

`plot_pca_for_comparison` is independent of `gene_filtering`: when enabled
without gene filtering, the PCA comparison uses all genes shared by the Mixed
dataset and TCGA. The legacy `gene_filtering_plot_pca` key remains supported;
the new key takes precedence if both are set.

`n_sample_for_pca` optionally limits each comparison PCA fit to selected
simulated profiles. It accepts one positive integer or a nonempty list of
unique positive integers. Each requested count applies to simulated profiles
only, and every figure also includes the complete TCGA reference. When this
setting is `null`, SimuTME uses full PCA for datasets with at most 50,000
generated samples and streamed randomized PCA across all simulated samples
above 50,000.
Each explicit count must not exceed the dataset's `n_samples` or its actual
generated sample count. For example:

```yaml
n_sample_for_pca: [10000, 50000, 100000, 200000]
pca_sample_seed: 42
incremental_pca_batch_size: 5000
comparison_pca_solver: "auto"
comparison_pca_threads: 4
```

Explicit counts use nested, seeded random subsets. With
`comparison_pca_solver: "auto"`, each fit above 50,000 simulated samples uses
randomized PCA, while smaller explicit fits use IncrementalPCA. Set the solver
to `"incremental"` to use the previous batched method or `"randomized"` to
use the streamed approximation at any sample count. Randomized PCA includes
all samples in its fit but may change the resulting components and explained
variance. `comparison_pca_threads` limits numerical threads during comparison
postprocessing and defaults to `4`; it does not limit candidate generation or
GEP-filtering PCA.

Randomized artifacts use a separate `pca_by_sample_count_randomized/`
directory; existing incremental artifacts remain in `pca_by_sample_count/`.
Post-GEP gene-quantile PCA artifacts are stored separately.
`incremental_pca_batch_size` controls the row batch size for both streamed
solvers. `pca_sample_seed` defaults to `42` and also seeds randomized PCA. The
`pca_runs` and
`post_gep_quantile_pca_runs` fields in `mixed_dataset_summary.json` list the
corresponding artifacts.

`calculate_gene_cell_prop_correlation` writes the complete, unfiltered
gene-by-cell-type correlation table for a Mixed dataset. A target can name an
earlier segment-sampled, unfiltered Mixed dataset with
`gene_filtering_correlation_reference_dataset`; its own correlation threshold
and maximum genes per cell type are applied without changing the source table.
An explicit `gene_filtering_high_corr_gene_file` or
`paths.high_corr_gene_file_path` gene list takes precedence.

Gene selection runs before target generation, using only output cell types.
The selected list G is intersected with SCT and reference genes, persisted
in a deterministic order, and reused for normalization, profile checks,
PCA, and export by default. Each profile is normalized over G to 1,000,000
before `log2(TPM + 1)` transformation. When GEP filtering is enabled,
`paths.gep_filtering_reference_file` and `filtering_ref_types` define the
reference space. Otherwise, SimuTME uses `paths.gene_filtering_reference_file`.
Both paths default to `paths.tcga_merged_tpm_file_path`.

`always_keep_core_marker_genes` defaults to `false` and can be set globally
under `parameters` or overridden for an individual Mixed dataset. When true
and `gene_filtering` is enabled, SimuTME adds available core markers and
immune-state markers to the output gene set after reference-variance and
correlation or supplied-list selection. A gene must occur in both the SCT
reference and the resolved gene-filtering reference. Immune-state markers are
output-retention-only; they don't become cell-type marker-ratio features.
Neither marker set enters the GEP-filtering feature set, so neither changes
profile acceptance. In `high_corr_gene_and_quantile_range` mode, these markers
also remain in the filtered output even if they fail the post-GEP quantile
criterion. SimuTME logs unavailable markers and records requested
and available output markers in filtering metadata.

Use `gene_filtering_type: high_corr_gene` for correlation-only gene
selection. To also remove genes after GEP-level sample filtering, use
`gene_filtering_type: high_corr_gene_and_quantile_range` and configure
`gene_filtering_quantile_range`. Without a supplied gene list,
`gene_filtering_correlation_reference_dataset` is required for either mode.
The combined mode requires `gene_filtering_save_filtered_h5ad: true`; it
writes a separate filtered `.h5ad` and preserves the primary accepted dataset.

Set `gene_filtering_quantile_range: [0.05, 0.5, 0.95]` for the q5-q95
criterion. The middle quantile is calculated across final accepted Mixed
samples and compared inclusively with the lower and upper TCGA quantiles.
After genes are removed, each sample is renormalized over the remaining genes
to 1,000,000 and transformed to `log2(TPM + 1)`. This is distinct from
`gep_gene_quantile_range`, which checks profiles against per-gene ranges on
the fixed list G.

When comparison PCA is enabled, the post-quantile figure fits the filtered
Mixed samples and the full TCGA comparison reference. It distinguishes samples
from the selected `filtering_ref_types` from other TCGA samples; this doesn't
change the reference used for gene filtering. Explicit `n_sample_for_pca`
settings still select the simulated samples used for the comparison.

To change this range for an existing accepted Mixed dataset, remove only the
post-filter H5AD identified by `filtered_bulk_gep_file` in its summary and
rerun with the updated range and the same output name and postfix. SimuTME
validates and reuses the accepted data, archives old post-filter artifacts,
and regenerates the filtered output. See the post-GEP filtering procedure in
`workflow_mixed.md` for details.

`gep_pca_n_components` configures GEP-filtering PCA dimensions or its
explained-variance target. `gep_filtering_n_pcs` is read-only summary metadata
obtained from the fitted model.
The supported methods are `median_gep`, `mean_gep`, `mgep`, and `linear_mmd`.
Removed or unknown method names fail during configuration resolution with the
supported-method list.

`n_subgroup` is an optional global GEP-filtering parameter and accepts a
dataset-level override. It applies only to enabled PCA-space `median_gep`.
When omitted or `null`, all eligible reference samples are used and the
full-reference PCA is fit or loaded once for reuse. A positive integer sets a
per-cancer-type sample cap for each candidate batch. Each batch chooses one
cancer type uniformly from those in the eligible reference, then draws up to
`n_subgroup` samples from that type without replacement. A type with fewer
samples contributes its entire cohort. Values above the total reference count
are valid. Every eligible type must have enough samples for the configured PCA
component target. The eligible pool is the configured GEP reference after
`filtering_ref_types` selection, with cancer types read from
`tcga2cancer_type_file_path`. Fixed-gene selection, gene-range bounds, and
post-GEP gene-level filtering continue to use all eligible reference samples.
With multiple cancer types, each batch uses a type-specific PCA even if the cap
includes every sample of its selected type. If only one type is present and
the cap selects its full cohort, the full-reference PCA can be reused.
Per-batch PCA models are not saved.

For dataset-level cancer-type overrides, set `gep_filtering_by_cancer_type`
to a mapping from exact eligible labels to `n_subgroup` and/or
`gep_pca_n_components`. A missing type or field uses the resolved scalar
dataset setting, falling back to the global setting. A nonempty mapping
requires a positive scalar `n_subgroup` and enabled PCA-space `median_gep`.
Unknown or excluded type names and unsupported settings raise an error.
PCA targets must be positive integer component counts or variance fractions
strictly between zero and one. Each eligible type must have enough reference
samples and selected genes for its effective PCA target.

The summary and filtering identity record the effective settings in
`gep_filtering_parameters_by_cancer_type`. Changing an effective setting
invalidates prior filtering artifacts and resumable checkpoints; use a fresh
dataset name or output location. Scalar-only configurations keep their
existing identity and behavior.

For full Mixed simulations, the dataset-level
`max_samples_per_cancer_type` limits GEP-accepted samples retained for each
selected reference cancer type. It defaults to `null`, meaning no limit, and
requires enabled PCA-space `median_gep` filtering with `n_subgroup`. The
positive integer limit must provide enough total capacity for `n_samples`.
When the total equals the limit times the number of eligible types, retained
counts are equal at the GEP stage. Lower totals need not be equal. The setting
is ignored in `simulation_for_stat` and doesn't change later gene filtering.
The summary reports retained counts and samples discarded by each limit
separately from raw GEP-filtering acceptance rates. A type with very low
acceptance can make a full run take a long time or run indefinitely.

`mgep` computes a coordinate-wise median from all resolved reference samples
using linear TPM values normalized over the selected genes to 1,000,000. It
keeps simulated profiles whose L1 distance from this mGEP is at or below the
upper quantile in `gep_filtering_quantile`. A positive lower quantile adds an
inclusive lower-distance cutoff; `null` or `0` leaves the lower cutoff disabled.
This method requires `filtering_in_pca_space: false`. Unlike `median_gep`,
`mgep` does not transform expression to `log2(TPM + 1)` or project it into PCA
space.

### SCT sample-diversity parameters

These parameters control the optional SCT sample-diversity analysis step.

- `run_sample_diversity_analysis`
- `sample_diversity_gene_mode`
- `sample_diversity_n_top_genes`
- `sample_diversity_gene_list_path`
- `sample_diversity_distance_metric`
- `sample_diversity_min_samples_per_cell_type`

### Dirichlet sampling

When `sampling_method_prop: "dirichlet"` is selected without
`pred_cell_prop_file_path` or a dataset-level `dirichlet_alpha`, SimuTME falls
back to a symmetric prior (`alpha = 1.0` for every output cell type, uniform
over the simplex) and does not write
`dirichlet_alpha_estimated_from_pred_cell_props.csv`. GEP filtering can still
shift the accepted cell-fraction distribution away from this pre-filtering
prior.

When GEP filtering sets `filtering_ref_types` and Dirichlet alpha is estimated
from `pred_cell_prop_file_path`, SimuTME uses only prediction rows whose
`cancer_type` matches the selected labels. The prediction CSV must contain a
`cancer_type` column and at least one matching row. This does not change
segment sampling or its prediction-file caps.

- `dirichlet_sampling_seed`
  Optional seed for Dirichlet cell-fraction draws. A Mixed dataset can override
  the global value with its own `dirichlet_sampling_seed`. If neither value is
  set, serial mode uses the global NumPy random state and parallel mode falls
  back to `mixed_candidate_seed`.

### Optional sorted-bulk-guided SCT imputation parameters

- `sorted_bulk_cell_type_col`
  Cell-type column in the sorted bulk annotation file.

- `sorted_bulk_imputation_eps`
  Zero threshold used by sparsity calculations and imputation logic.

- `sorted_bulk_imputation_seed`
  Random seed used for diagnostic sampling such as boxplot subsampling.

- `sorted_bulk_imputation_batch_size`
  Batch size used during SCT post-imputation.

- `sorted_bulk_imputation_boxplot_sample_size`
  Number of SCT samples used when drawing diagnostic boxplots.

- `sorted_bulk_imputation_bulk_weight`
  Sorted-bulk contribution used by the `included == 1` averaging branch during
  SCT post-imputation. A value of `0.5` keeps the previous 50/50 blend, `0.0`
  keeps the SCT profile, and `1.0` uses only the matched sorted-bulk profile.

- `sorted_bulk_imputation_y_frac_threshold`
  Maximum fraction of newly added expression allowed in each SCT sample for the
  `included == 0` zero-guided branch. It is not used for rows processed by the
  `included == 1` averaging branch.

- `sorted_bulk_imputation_output_suffix`
  Suffix appended to the imputed SCT `.h5ad` filename.

## Dataset Definitions

Each entry under `datasets:` defines one simulation task.

### Common dataset fields

- `dataset_type`
- `n_samples`
- `filtering`
- `cell_prop_prior`
- `enlarge_cell_prop_prior`
- `zero_ratio_threshold`
- `cell_type_col`
- `cell_subtype_col`
- `keep_intermediates`

`filtering` is no longer a Mixed workflow field. Mixed datasets now use
`gep_filtering` and `gene_filtering` explicitly.

### SCT-only fields

- `sampling_method_gep`
- `max_cells_per_cell_type`
- `apply_sorted_bulk_imputation`
- `neighbor_sampling_scheme`
- `gene_list_selection_protected_gene_file_path` (optional dataset override)
- `run_sample_diversity_analysis`
- `stratify_by_dataset`
- `cancer_cell_dataset_ids`
- `non_cancer_cell_dataset_ids`

For SCT datasets:

- `max_cells_per_cell_type` accepts a positive integer or `"all"`; omitted
  values default to 15,000. `"all"` retains all eligible cells and uses
  multi-threaded exact sampled-anchor queries (with squared Euclidean ranking
  and cross-`n_base` cache reuse) for `n_neighbors` with `single_anchor` and
  no patient constraints. Other neighbor schemes reject `"all"` before loading.
  Existing QC and dataset selection still apply.
- `stratify_by_dataset` accepts `"none"` (default), `"balanced_quota"`, or
  `"balanced_quota_subsampled"`. `"balanced_quota"` retains all eligible cells
  and weights anchor selection per sample across datasets while searching
  neighbors in the full pool. `"balanced_quota_subsampled"` draws a per-sample
  balanced pool `P` with up to `K = max(min_ds, 5 * max(n_base))` cells per
  dataset for both anchor selection and exact nearest-neighbor search inside
  `P` (requires `sampling_method_gep: "n_neighbors"`,
  `max_cells_per_cell_type: "all"`, and `neighbor_sampling_scheme: "single_anchor"`).
- `sampling_method_gep` is required and must be set explicitly to `random` or `n_neighbors`

### Mixed-only fields

- `sct_reference`
- `sampling_method_prop`
- `gep_filtering`
- `filtering_ref_types`
- `gene_filtering`
- `filtering_in_pca_space`
- `gep_filtering_method`
- `gep_filtering_quantile`
- `gep_filtering_reference_file`
- `gep_filtering_by_gene_range`
- `gep_min_percentage_within_gene_range`
- `gep_gene_quantile_range`
- `gep_pca_n_components`
- `n_subgroup`
- `gep_filtering_by_cancer_type`
- `max_samples_per_cancer_type`
- `gep_norm_ord`
- `gep_n_top`
- `gep_show_filtering_info`
- `gene_filtering_type`
- `gene_filtering_reference_file`
- `gene_filtering_high_corr_gene_file`
- `calculate_gene_cell_prop_correlation`
- `gene_filtering_correlation_reference_dataset`
- `gene_filtering_corr_threshold`
- `gene_filtering_n_gene_max`
- `plot_pca_for_comparison`
- `gene_filtering_pca_n_components`
- `gene_filtering_pca_figsize`
- `n_sample_for_pca`
- `pca_sample_seed`
- `incremental_pca_batch_size`
- `comparison_pca_solver`
- `comparison_pca_threads`
- `dirichlet_alpha` (only when `sampling_method_prop: "dirichlet"`)
- `pred_cell_prop_file_path` as an optional dataset-level override of
  `paths.pred_cell_prop_file_path`
- `dirichlet_sampling_seed` (only when `sampling_method_prop: "dirichlet"`)
- `mixed_qc_warning_thresholds`

For Mixed datasets:

- `sampling_method_gep` is ignored if provided; Mixed generation always uses `random`
  when drawing SCT profiles from the referenced SCT dataset
- `gep_filtering` controls GEP-level filtering during Mixed generation
- `filtering_ref_types` accepts a list of exact labels from the `cancer_type`
  column in `paths.tcga2cancer_type_file_path`; a single string is also
  accepted. `null` leaves the reference unrestricted, while `["all"]` selects
  all nonmissing labels and only samples present in the mapping file. For the
  provided TCGA files, these settings select the same samples because every
  expression sample is mapped. They differ only when the expression reference
  contains samples absent from the mapping. A selection with no matching
  reference samples fails. See the
  [Mixed workflow guide](workflow_mixed.md#selecting-tcga-reference-cancer-types)
  for examples.
- `gene_filtering` selects the fixed gene list before generation
- `parameters.mixed_sct_loading_mode` controls whether the upstream SCT
  reference is loaded eagerly in memory, lazily in backed mode, or selected
  automatically based on matrix size
- `paths.high_corr_gene_file_path` is the shared fallback when a dataset does
  not provide a filtering-specific high-correlation gene file
- the old Mixed key `filtering` is no longer supported

### Global Mixed SCT loading mode

Set `parameters.mixed_sct_loading_mode` to control how Mixed simulation loads
its SCT reference `.h5ad`:

```yaml
parameters:
  mixed_sct_loading_mode: "auto"
  mixed_sct_auto_eager_max_gb: 4.0
```

Supported values:

- `auto`
  Use eager in-memory loading for smaller SCT references and lazy backed
  loading for larger ones. `mixed_sct_auto_eager_max_gb` sets the cutoff in
  GiB. SimuTME estimates the dense `float32` matrix size as
  `n_obs * n_vars * 4`.
- `eager`
  Load the full SCT matrix into memory before Mixed generation. This is usually
  the fastest option when RAM is sufficient.
- `lazy`
  Keep the SCT reference backed on disk and materialize rows on demand during
  Mixed aggregation. This uses less memory but can be slower for large runs.

### Mixed `sct_reference` schema

Each Mixed dataset must define:

```yaml
sct_reference:
  source_type: "path" | "generated_dataset"
  file_path: "..."      # required when source_type == "path"
  dataset_name: "..."   # required when source_type == "generated_dataset"
  version: "original" | "sorted_bulk_imputed"  # required only when source_type == "generated_dataset"
```

Notes:

- `source_type: "path"` uses the exact external SCT `.h5ad` file in `file_path`.
  No path inference is applied, and `version` must not be provided.
- `source_type: "generated_dataset"` references an SCT dataset defined earlier
  in the same YAML file.
- `version: "sorted_bulk_imputed"` applies only to `source_type: "generated_dataset"`
  and requires an imputed SCT output to exist.

## Input Files By Workflow

### SCT simulation inputs

Required:

- merged scRNA-seq `.h5ad`
- YAML configuration file

Optional:

- sorted bulk expression matrix
- sorted bulk annotation table
- SCT-to-sorted-bulk cell-type mapping file

### Mixed simulation inputs

Required:

- YAML configuration file
- merged scRNA-seq `.h5ad`
- SCT reference `.h5ad` resolved from each Mixed dataset's `sct_reference`
- explicit `sampling_method_prop`

Optional but commonly used:

- TCGA TPM matrix
- TCGA sample annotation
- high-correlation gene list
- predicted cell-proportion CSV for Dirichlet alpha estimation when using
  `sampling_method_prop: "dirichlet"`

## Output Files By Workflow

### SCT simulation outputs

Typical outputs:

- cell fraction table
- sampled single-cell ID table
- simulated SCT CSV in `log2(TPM+1)` format
- simulated SCT `.h5ad`
- optional `sample_diversity/` result folder with:
  - `config_used.yaml`
  - `per_cell_type_distance.csv`
  - `per_cell_type_summary.csv`
  - `per_cell_type_mGEP_log.csv`
  - cell-type boxplots and distance-distribution figures
- `dataset_manifest.json` describing the completed SCT dataset and its
  available SCT versions

If sorted-bulk-guided post-imputation is enabled:

- imputed SCT `.h5ad`
- pre/post SCT sparsity tables
- pre/post SCT sparsity boxplots
- `y_fraction` per-cell tables and summaries
- `y_fraction` before/after-adjustment boxplots
- sorted bulk sparsity summaries

Rows processed through the `included == 1` averaging branch still appear in the
same output files, but their `y` values are recorded as zero because no
zero-guided addition or cap step is applied there.

Sample-diversity outputs are saved under:

- `<generated_sct_parent>/<dataset_name>/sample_diversity/`

### Mixed simulation outputs

Typical outputs:

- cell fraction table
- sampled single-cell ID table
- neighbor usage table
- simulated mixed bulk CSV in `log2(TPM+1)` format
- simulated mixed bulk `.h5ad`
- dataset-local `Cancer Cells` fraction diagnostics under
  `paths.simu_bulk_dir/<dataset_name>/`:
  - `cancer_cell_fraction_distribution.png`
  - `cancer_cell_fraction_distribution.pdf`
  - `cancer_cell_fraction_summary.csv`
- when Dirichlet sampling or GEP filtering is enabled, per-cell-type fraction
  plots and `cell_fraction_summary_all_cell_types.csv` for non-cancer cell types

Optional post-processing outputs:

- filtered `.h5ad`
- gene list CSVs
- gene and cell-fraction correlation tables
- PCA model files
- PCA score tables
- PCA figures
- dataset-level summary JSON
- `mixed_qc_report.json` with advisory expression, separability, filtering,
  and cell-fraction metrics
- `mixed_qc_gene_metrics.csv` with aggregate and per-cancer-type gene means
- `dataset_manifest.json` describing the final bulk artifacts and upstream
  SCT reference

The workflow publishes the manifest only after required artifacts and
structural integrity checks pass. Biological QC warnings do not block
completion. By default, successful runs remove only generation staging files
and parallel candidate checkpoints after manifest publication. Failed runs
retain intermediates; set `keep_intermediates: true` globally or per dataset to
retain them after success as well.

For targets with gene or GEP filtering enabled, the primary CSV and `.h5ad`
contain exactly the fixed list G in normalized `log2(TPM + 1)` space.
`gene_filtering_save_filtered_h5ad` controls an additional named copy, not
whether the primary output is restricted to G.

Dataset-local filtering artifacts include `fixed_filtering_gene_list.csv`,
`filtering_metadata.json`, and, when PCA filtering is used,
`gep_filtering_pca.joblib` with `gep_filtering_pca.metadata.json`.
The summary separates `pre_selection_n_genes`, `shared_n_genes`, and
`exported_n_genes`; `generated_n_genes` reports the actual artifact dimension.
It also records `sampling_method_prop`, and for Dirichlet runs reports
`dirichlet_alpha_source` (`"default_symmetric"`, `"configured"`, or
`"pred_cell_prop_file"`), the resolved per-cell-type `dirichlet_alpha` vector,
and the effective `dirichlet_sampling_seed` (all three are `null` for other
sampling methods).
For cancer-type-specific `n_subgroup` filtering, the summary also reports
input and accepted candidate counts by batch reference type, plus their
acceptance rates in `gep_filtering_acceptance_rate_by_cancer_type`. Each rate
is accepted divided by input candidates and ranges from 0 to 1; it is `null`
when no candidates were assigned to that cancer type.

Missing or incompatible filtering metadata prevents reuse of target outputs,
models, and intermediate batches. Use a new dataset name/output location.
Existing unfiltered correlation-source artifacts remain reusable.

## Usage Pattern

Minimal execution pattern:

```python
import yaml
from simutme import SimuConfig, run_bulk_simulation

config_path = "config.yaml"
config = SimuConfig.from_yaml(config_path)

with open(config_path, "r", encoding="utf-8") as f:
    datasets_to_run = yaml.safe_load(f).get("datasets", {})

for dataset_name, params in datasets_to_run.items():
    run_bulk_simulation(dataset_name, params, config)
```

## Ordering Recommendation

If a Mixed dataset uses:

```yaml
sct_reference:
  source_type: "generated_dataset"
```

then define the referenced SCT dataset earlier than the Mixed dataset in the
YAML file.
