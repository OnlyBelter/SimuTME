# Mixed Bulk RNA-seq Workflow

## Goal

The Mixed workflow generates synthetic bulk RNA-seq gene expression profiles by
combining cell-type proportions with sampled expression profiles from
single-cell-derived references.

Each generated mixed sample is stored in `log2(TPM+1)` format together with its
ground-truth cell fractions.

## Mixed QC and artifact lifecycle

For each completed Mixed dataset, SimuTME compares the final downstream H5AD
with the resolved TCGA reference over the exact ordered genes in that H5AD.
Both matrices are renormalized to 1,000,000 CPM over those genes and compared
in `log2(CPM + 1)` space. When the reference includes multiple cancer types,
the aggregate reference gives each type equal weight; the report also includes
gene-mean alignment against each cancer type separately.

The workflow writes `mixed_qc_report.json` and
`mixed_qc_gene_metrics.csv` in the dataset result directory. The report
includes:

- Gene-mean Pearson correlation, MAE, and the fraction of genes whose absolute
  mean difference exceeds one log2 unit, for the balanced aggregate and each
  reference cancer type.
- Balanced 2D-PCA separability AUC from held-out folds, with the seed and
  simulated/reference sample counts.
- Candidate acceptance counts and rates for each available filtering stage.
  Every rate names its input-count denominator, and available GEP acceptance
  counts are also broken down by cancer type. The exported sample count is
  reported separately after caps or truncation.
- Per-cell-type fraction counts, means, spread, and quantiles, plus the
  Cancer Cells quantiles and shares below 1%, 5%, and 10%.
- Input identities, the ordered gene hash, reference cancer types, and
  structural integrity checks.

QC status is advisory: biological thresholds can add `warn` entries, but
they don't prevent dataset completion or training handoff. Structural
integrity failures, including misaligned sample IDs or invalid proportions,
stop completion and preserve staging files. Configure optional thresholds with
`parameters.mixed_qc_warning_thresholds`; a Mixed dataset can override the
mapping. Supported keys are `gene_mean_pearson_min`,
`gene_mean_mae_max`, `fraction_abs_delta_gt_1_max`,
`balanced_pca_auc_max`, `cancer_cells_below_0p01_max`,
`cancer_cells_below_0p05_max`, and `cancer_cells_below_0p10_max`.

After QC and all declared artifacts validate, SimuTME atomically publishes
`dataset_manifest.json`. It describes semantic artifact roles, ordered gene
and sample identities, the upstream SCT dataset/version/path, and QC status.
The manifest is a SimuTME handoff record; VAEDecon continues to use explicit
paths in this release.

Successful runs remove only recognized generation `.staging.h5` files and
parallel candidate checkpoints by default. Set
`parameters.keep_intermediates: true` or the Mixed dataset field
`keep_intermediates: true` to retain them after success. Any generation,
post-processing, QC, or manifest error leaves staging files in place. A
completed parallel dataset can be reused from its final artifacts and valid
manifest without its generation staging file or checkpoint.

## High-Level Steps

1. Load the YAML configuration and dataset-specific parameters.
2. Determine which SCT reference dataset should be used.
3. Initialize `BulkGEPGenerator`.
4. When gene or GEP filtering is enabled, apply reference-variance screening
   using `gene_filtering_reference_variance_threshold` when it is not `null`,
   then resolve and persist the fixed gene list G before target generation.
5. Generate cell-type proportions and sample SCT profiles.
6. Compose bulk GEPs in the original linear expression space.
7. Subset reference and simulated profiles to the configured GEP-filtering
   feature set and normalize each row to 1,000,000 in linear TPM. If
   `always_keep_core_marker_genes` is enabled, the output gene set also
   includes available core and immune-state markers; neither set enters the
   GEP-filtering feature set.
8. Optionally reject profiles by gene ranges and the configured
   reference-based GEP filtering method.
9. Save output expression on G as `log2(TPM + 1)` with matching cell-fraction
   rows.
10. Save summaries, fraction distributions, and optional comparison PCA.
11. Validate final artifacts, write advisory QC and a dataset manifest, then
    clean successful-run staging files unless configured to retain them.

The independent unfiltered correlation source retains its full gene universe
and existing generation behavior.

## Statistics-only simulation

Set `simu_mode: "simulation_for_stat"` on a Mixed dataset to evaluate GEP
filtering without saving simulated profiles. It requires existing SCT and gene
selection inputs, enabled PCA-space `median_gep` filtering, and `n_subgroup`.
Existing referenced SCT and correlation-source artifacts are read without
regenerating them.

```yaml
datasets:
  Mixed_Filter_Pilot:
    dataset_type: "Mixed"
    simu_mode: "simulation_for_stat"
    n_samples: 100000
    max_batches: 100
    gep_filtering: true
    gep_filtering_method: "median_gep"
    gep_filtering_in_pca_space: true
    n_subgroup: 100
```

The existing `sct_reference` and other sampling settings remain required.
`max_batches` defaults to `null`, meaning no batch limit. A run stops after
the first complete batch that reaches either the accepted `n_samples` target
or the configured batch limit. The final batch is counted in full. If both
limits are reached together, the stop reason is `n_samples_reached`.

The run persistently writes only `mixed_dataset_summary.json` under
`<dataset-result-directory>/simulation_for_stat/`. It records input, kept,
and acceptance-rate totals by the cancer type selected for each batch, plus
configuration and stopping metadata. An unselected cancer type has a `null`
acceptance rate.
The mode does not write simulated expression or fractions, PCA model files,
plots, or checkpoints; the PCA needed by the filter is still fitted in memory.
Use a new dataset name or output location if the summary already exists.
Statistics-only runs cannot resume from a checkpoint.

## CPU candidate generation

Random sampling without patient constraints builds eligible ID pools once per
batch and avoids spawning worker processes for individual selection tasks.
Eager mixed-profile aggregation gathers bounded expression chunks and uses
float64 arithmetic. These paths activate automatically; no YAML change is
required. Patient-constrained sampling, neighbor generation, and lazy
aggregation retain their existing implementations.

Sampling probabilities and constraints are preserved, but random draws can
differ from the old multiprocessing implementation. RNA weighting,
normalization, noise, and filtering rules are unchanged. Each completed batch
logs time spent on fractions, sampling, aggregation, filtering, and saving.
Restart the simulation process to load updated source code.

Use `scripts/benchmark_cpu_candidates.py` to compare against Git revision
`801f248`. It supports synthetic workloads and `--reference <SCT_H5AD>` for
actual SCT expression. Filtering and file export are excluded from benchmark
timings.

## Required Inputs

### Global YAML fields

- `paths.simu_bulk_dir`
- `paths.merged_sc_dataset_file_path`
- `paths.tcga2cancer_type_file_path` when selecting reference cancer types with
  `filtering_ref_types`
- `paths.tcga_merged_tpm_file_path` for filtering and PCA reference
- `paths.gep_filtering_reference_file` as an optional GEP reference override
- `paths.gene_filtering_reference_file` as an optional gene-selection
  reference override when GEP filtering is disabled
- `paths.pred_cell_prop_file_path` (optional) for Dirichlet inference or
  segment caps when GEP filtering is enabled
- `constants.sc_dataset_ids`
- `constants.cell_type2subtypes`
- `constants.total_rna_coefficient`
- `parameters.n_base`

### Dataset-level fields

- `dataset_type: "Mixed"`
- `sct_reference`
- `n_samples`
- `sampling_method_prop`
- `gep_filtering`
- `gene_filtering`

### Common optional dataset-level fields

- `filtering_ref_types`
- `always_keep_core_marker_genes`
- `cell_prop_prior`
- `filtering_in_pca_space`
- `gep_filtering_method`
- `gep_filtering_quantile`
- `gep_filtering_reference_file` as a dataset-level override for
  `paths.gep_filtering_reference_file`
- `gep_filtering_by_gene_range`
- `gep_min_percentage_within_gene_range`
- `gep_gene_quantile_range`
- `gep_pca_n_components`
- `n_subgroup`
- `gep_filtering_by_cancer_type`
- `gep_norm_ord`
- `gep_n_top`
- `gep_show_filtering_info`
- `gene_filtering_type`
- `gene_filtering_reference_file` as a dataset-level override for
  `paths.gene_filtering_reference_file`
- `gene_filtering_high_corr_gene_file`
- `calculate_gene_cell_prop_correlation`
- `gene_filtering_correlation_reference_dataset`
- `gene_filtering_corr_threshold`
- `gene_filtering_reference_variance_threshold`
- `gene_filtering_n_gene_max`
- `plot_pca_for_comparison`
- `gene_filtering_pca_n_components`
- `gene_filtering_pca_figsize`
- `n_sample_for_pca`
- `pca_sample_seed`
- `incremental_pca_batch_size`
- `comparison_pca_solver`
- `comparison_pca_threads`
- `dirichlet_alpha` for `sampling_method_prop: "dirichlet"`
- `pred_cell_prop_file_path` as an optional dataset-level override of
  `paths.pred_cell_prop_file_path`
- `dirichlet_sampling_seed` for `sampling_method_prop: "dirichlet"`

The old Mixed-dataset key `filtering` is no longer supported. Use
`gep_filtering` for GEP-level filtering instead.

### Selecting TCGA reference cancer types

When `gep_filtering` is enabled, `filtering_ref_types` optionally limits the
TCGA expression samples used as the GEP-filtering reference. Set it to a YAML
list of exact labels from the `cancer_type` column in
`paths.tcga2cancer_type_file_path`:

```yaml
filtering_ref_types: ["BRCA", "LUAD"]
```

A single string such as `"BRCA"` is also accepted, but a list makes the
selection explicit. Use `null` to leave the reference unrestricted. Use
`["all"]` to select every nonmissing cancer type in the mapping file. In the
provided TCGA files, `null` and `["all"]` select the same samples because
every expression sample has a cancer-type annotation. With other files,
`null` keeps all reference samples, while `["all"]` selects only samples listed
in the mapping. If no reference samples match an explicit selection, SimuTME
stops with an error.

For Dirichlet sampling, the same selection also restricts rows used to estimate
`dirichlet_alpha` when `pred_cell_prop_file_path` is configured. The prediction
CSV must include a `cancer_type` column and at least one row matching the
selection. This row filtering applies only to Dirichlet alpha estimation;
segment sampling continues to use its existing priors and prediction-file caps.

## Reference Source Used By Mixed Simulation

Mixed simulation now requires an explicit `sct_reference` block in each Mixed
dataset entry.

### `sct_reference` fields

`source_type` is required and determines which remaining fields are valid:

| `source_type` | Required fields | Purpose and constraints |
| --- | --- | --- |
| `"path"` | `file_path` | Uses the specified external SCT `.h5ad` file directly. Do not set `dataset_name` or `version`. |
| `"generated_dataset"` | `dataset_name`, `version` | References an SCT dataset defined earlier in the same YAML file and generated during the current workflow run. `version` must be `"original"` or `"sorted_bulk_imputed"`. The latter requires the referenced SCT dataset to have produced its imputed output. |

Supported modes:

1. external path

```yaml
sct_reference:
  source_type: "path"
  file_path: "./datasets/.../toy_sct.h5ad"
```

2. earlier SCT dataset in the same YAML file

```yaml
sct_reference:
  source_type: "generated_dataset"
  dataset_name: "SCT_N6K_31Jul_07"
  version: "sorted_bulk_imputed"  # Requires imputation on the referenced SCT dataset
```

For `source_type: "generated_dataset"`, `version` must be one of:

- `"original"`: use the generated SCT output before sorted-bulk imputation.
  This output remains available even when imputation is enabled.
- `"sorted_bulk_imputed"`: use the SCT output after sorted-bulk-guided
  imputation. Set `apply_sorted_bulk_imputation: true` on the referenced SCT
  dataset, not on the Mixed dataset, and run that SCT dataset first so its
  imputed output is recorded and available.

`version` selects an output; it does not enable or perform imputation.
If the referenced SCT dataset has imputation disabled or no recorded imputed
output, requesting `"sorted_bulk_imputed"` raises an error. There is no
automatic fallback to `"original"`. Use `version: "original"` when you want
the pre-imputation reference.

For `source_type: "path"`, SimuTME uses `file_path` directly and does not infer
another SCT path from it.

Mixed generation always uses `random` when drawing SCT profiles from the
referenced SCT dataset. If `sampling_method_gep` is present in a Mixed dataset
entry, it is ignored and the workflow logs that `random` is being used.

This removes the previous implicit behavior where Mixed simulation depended on
the last in-memory SCT path update.

## Mixed SCT loading mode

Mixed simulation uses the global parameter
`parameters.mixed_sct_loading_mode` to choose how the referenced SCT `.h5ad`
is loaded before aggregation.

Supported values:

- `auto`
  Use eager in-memory loading for smaller SCT references and lazy backed
  loading for larger ones. The global parameter
  `parameters.mixed_sct_auto_eager_max_gb` sets the cutoff in GiB. SimuTME
  estimates the dense `float32` SCT matrix size as `n_obs * n_vars * 4`.
- `eager`
  Load the full SCT matrix into memory up front. This is usually the fastest
  option when the SCT reference fits comfortably in RAM.
- `lazy`
  Keep the SCT `.h5ad` backed on disk and materialize rows on demand. This
  reduces memory pressure for very large SCT references but can slow down large
  Mixed runs because it performs repeated row reads.

We recommend `auto` unless you already know the memory limits of the machine
running the workflow.

## Proportion Sampling Modes

Supported values for `sampling_method_prop`:

- `segment`: iteratively allocates fractions from the remaining total, producing
  uneven compositions; optional `cell_prop_prior` ranges are enforced by
  rejection sampling.
- `seg_random`: assigns one randomly sized fraction, then distributes the
  remaining fraction across the other cell types using normalized random draws.
- `sparse`: randomly selects the cell types present in each sample, sets all
  other cell types to zero, and normalizes random fractions among the present
  types.
- `random`: draws an independent uniform value for every cell type and
  normalizes the values to sum to one.
- `dirichlet`: draws a composition from a Dirichlet distribution; the
  `dirichlet_alpha` vector controls each cell type's expected abundance and the
  overall concentration of compositions.
- `segment` with GEP filtering and `pred_cell_prop_file_path`: rejects segment
  compositions that exceed any output cell type's global maximum in the
  normalized prediction table.
- `mixed` (a composite mode that distributes samples across all five methods above)

These control how cell-type proportions are generated before composing the mixed
bulk samples.

Set `paths.pred_cell_prop_file_path` once to share a predicted proportion CSV
across Mixed datasets. A dataset-level `pred_cell_prop_file_path` overrides
the shared path. Dirichlet sampling uses the file to estimate alpha values;
segment sampling uses it for maximum caps only when `gep_filtering: true`
and no `cell_prop_prior` is supplied.
If a dataset is neither Dirichlet nor segment with GEP filtering enabled, the
shared path is not used.

For `sampling_method_prop: "dirichlet"`, the workflow also supports:

- `dirichlet_alpha`
  A dictionary of concentration parameters keyed by output cell type (or a
  scalar concentration applied to every output cell type). Missing keys default
  to `1.0` at the sampling layer.
- `pred_cell_prop_file_path`
  An optional dataset-level override of `paths.pred_cell_prop_file_path`.
  When a file is configured, SimuTME estimates `dirichlet_alpha` from the
  matched cell-type columns and uses the estimated values instead of the
  manual dictionary (in both serial and parallel modes), and writes
  `dirichlet_alpha_estimated_from_pred_cell_props.csv`.
  When GEP filtering also sets `filtering_ref_types`, SimuTME estimates alpha
  using only rows whose `cancer_type` matches the selected labels. A missing
  `cancer_type` column or a selection with no matching prediction rows raises
  an error.
- `dirichlet_sampling_seed`
  An optional seed for reproducible Dirichlet cell-fraction draws. A dataset
  value overrides `parameters.dirichlet_sampling_seed`; the seed does not
  control other stochastic steps in Mixed generation.

If neither `pred_cell_prop_file_path` nor `dirichlet_alpha` is provided for a
Dirichlet dataset, SimuTME runs with the default symmetric prior (`alpha = 1.0`
for every output cell type, uniform over the simplex) and does not write
`dirichlet_alpha_estimated_from_pred_cell_props.csv`. Before GEP filtering, each
of the `K` output cell types has an expected fraction of `1 / K`, while
individual draws vary and sum to 1. When `gep_filtering: true` is enabled,
candidate rejection can shift the accepted cell-fraction distribution away from
the pre-filtering Dirichlet prior. `cell_prop_prior` presets (such as
`"DeSide_predicted_TCGA_range"`) and `enlarge_cell_prop_prior` are supported
only for GEP-filtered segment sampling and raise a validation error with
Dirichlet sampling.

For GEP-filtered segment sampling, set `cell_prop_prior` to a mapping from
output cell types to `[minimum, maximum]` ranges, or to the
`"DeSide_predicted_TCGA_range"` preset. The preset uses the raw ranges in
`simutme.config.DESIDE_TCGA_CELL_PROPORTION_RANGES`. Set the optional
`enlarge_cell_prop_prior` to a nonnegative number, default `0`, to subtract it
from each minimum and add it to each maximum, clipped to `[0, 1]`.
For example, `0.15` expands `[0.2, 0.9]` to `[0.05, 1.0]`.

When a prior is supplied, it takes precedence and prediction-file maximum
caps are not applied. Missing labels in an explicit mapping remain
unconstrained; the preset must cover every output label. The workflow checks
invalid or infeasible bounds before candidate expression generation.

`filtering_ref_types` does not change segment sampling. The static DeSide
prior, explicit `cell_prop_prior` bounds, and prediction-file caps retain their
existing behavior; prediction-file caps continue to use all rows.

Without a prior, `paths.pred_cell_prop_file_path` or its dataset-level override
provides caps. SimuTME requires a numeric, nonnegative column for every
output cell type, normalizes each row to sum to one, and uses the maximum
normalized value in each column as that cell type's cap. Extra metadata
columns are ignored.

These caps constrain marginal maxima across the complete file; they do not
condition on its `cancer_type` column or reproduce the joint distribution of
observed cell fractions. Segment proposals are rejection-sampled before
expression aggregation, and constrained runs log proposal acceptance. If proposal
acceptance is too low, fraction generation stops at a bounded attempt count
with an error rather than looping indefinitely. The DeSide file contains
predicted proportions, so these maxima define a sampling constraint rather
than biological ground truth.

## Main Outputs

For a dataset named `<dataset_name>`, the Mixed workflow writes files under:

`paths.simu_bulk_dir/<sampling_method_prop>_<n_sc_datasets>ds_n_base<n_base>_<output_tag>/`

When `gep_filtering: false`, `<output_tag>` is `no_filtering`, regardless of
the configured `gep_filtering_method`. When filtering is enabled, methods other
than `mgep` retain the historical `<filtering_tag>_median_gep` suffix.

The `mgep` method uses a distinct
`<sampling_method_prop>_<n_sc_datasets>ds_n_base<n_base>_<filtering_tag>_mgep/`
suffix.
Because the non-`mgep` methods share an output suffix, use a new target name or
output location when switching between them; filtering metadata rejects
incompatible reuse.

Main files:

- `cell_fractions_<dataset_name>_gepsamp-random.csv`
- `ref2n_neighbors_<dataset_name>_gepsamp-random.csv`
- `simu_gep_<dataset_name>_gepsamp-random_sampled_sc_cell_id.csv`
- `simu_gep_<dataset_name>_gepsamp-random_log2cpm1p.csv`
- `simu_gep_<dataset_name>_gepsamp-random_log2cpm1p.h5ad`

Dataset-local diagnostic outputs under:

`paths.simu_bulk_dir/<dataset_name>/`

- `cancer_cell_fraction_distribution.png`
- `cancer_cell_fraction_distribution.pdf`
- `cancer_cell_fraction_summary.csv`
- `cell_fraction_summary_all_cell_types.csv` when `sampling_method_prop: "dirichlet"` or GEP filtering is enabled; contains non-cancer cell types
- `<cell_type>_fraction_distribution.png` when `sampling_method_prop: "dirichlet"` or GEP filtering is enabled
- `<cell_type>_fraction_distribution.pdf` when `sampling_method_prop: "dirichlet"` or GEP filtering is enabled
- `dirichlet_alpha_estimated_from_pred_cell_props.csv` when `sampling_method_prop: "dirichlet"` and `pred_cell_prop_file_path` is provided
- `mixed_qc_report.json`
- `mixed_qc_gene_metrics.csv`
- `dataset_manifest.json`

The plots use the fraction table of accepted samples after GEP filtering.
Gene filtering or PCA visualization alone does not enable all-cell-type plots.

## Serial sampling seeds

For a new full Mixed dataset using the serial engine, `mixed_serial_seed`
controls separate streams for segment proportions and SCT-profile selection.
It also seeds candidate subgroup selection and optional aggregation noise.
Set it globally or on a Mixed dataset to a nonnegative integer for
reproducible draws, or leave it `null` to generate a fresh seed automatically
for each new dataset.

The effective seed and its source are logged, saved in a
`.sampling-seed.json` file beside the generated H5AD, and included in
`mixed_dataset_summary.json`. An interrupted run reuses its recorded seed;
completed datasets retain the existing output-reuse behavior. If an older
partial dataset has no seed metadata, use a fresh dataset name or output
location. Existing files aren't deleted.

`dirichlet_sampling_seed` independently controls Dirichlet fractions and
retains its existing global or dataset-level setting. A fixed Dirichlet seed
can therefore repeat the same fraction sequence even when `mixed_serial_seed`
changes. When it is `null`, serial Dirichlet fractions use NumPy's global
random state; full interrupted-run reproducibility is not guaranteed. The new
serial seed does not change the parallel engine or statistics-only runs.

## Parallel candidate generation

The optional CPU engine processes independent Mixed candidate batches in
parallel. It supports segment or Dirichlet cell-proportion sampling with
`mgep` or PCA-space L1 `median_gep` GEP filtering and an eager SCT reference.
Fraction sampling is a distinct batch stage; generated fractions determine the
per-cell-type SCT sampling counts, after which all methods share the same
aggregation and filtering path. The default `mixed_candidate_workers: 0`
uses the serial workflow, including its loading mode. To enable
parallel generation for one dataset, add a worker count and seed to that
dataset:

```yaml
mixed_candidate_workers: 8
mixed_candidate_seed: 42
```

For `median_gep`, also set `gep_filtering_in_pca_space: true` and
`gep_norm_ord: 1`. With `n_subgroup` unset, the coordinator fits or loads the
full-reference PCA once and workers reuse it. When `n_subgroup` is configured,
each candidate batch chooses one cancer type uniformly from the eligible
reference, samples up to `n_subgroup` rows from that type without replacement,
and fits a transient PCA, median, and distance distribution. If the selected
type has fewer than `n_subgroup` samples, the batch uses all of them. All
candidates in that batch use the same fitted state. Each spawned worker fits
transient batch models as needed; these models are not saved. If the reference
contains only one cancer type and the cap selects its full cohort, workers can
reuse the full-reference PCA.

Start with a fresh dataset name and output location. Set
`mixed_sct_loading_mode: "eager"` globally, or set the auto eager threshold
high enough for the SCT reference. Parallel runs create a unique
`simutme-candidates-*` temporary directory under the dataset result directory,
or under its `simulation_for_stat` subdirectory in statistics-only mode. The
output filesystem must have space for a shared SCT expression matrix, the
log-expression GEP reference when subgroup filtering is active, and simulation
outputs. The temporary directory is removed after workers finish or a handled
error. Forced termination or filesystem errors can leave it behind; verify
that no run is using it before removing it manually.
For parallel Dirichlet batches, `dirichlet_sampling_seed` controls fraction
draws when set; otherwise the fraction stream is derived from
`mixed_candidate_seed`. The candidate seed controls SCT-profile sampling and
other worker randomness. Results are independent of worker count and
completion order, but parallel draws need not match historical serial draws.
Parallel workers preserve the configured filtering and sampling rules, but
their seeded random draws differ from existing serial runs.

### Generate distinct parallel replicates

Separate runs on different dates can generate identical datasets when they use
the same inputs, settings, batch size, and seeds. The dataset name and date
don't change the random stream. For example, separately generated LIHC and LGG
dataset pairs were found to have identical sample IDs, cell fractions, and
expression values despite having different names.

To generate distinct parallel Mixed replicates from the same SCT reference:

1. Give each replicate a new dataset name or output location so it doesn't
   reuse existing outputs or checkpoints.
2. Set a different nonnegative `mixed_candidate_seed` for each replicate.
   For segment sampling, this changes the candidate fraction, SCT-profile,
   and subgroup-filtering random streams.
3. For Dirichlet sampling, also set a different `dirichlet_sampling_seed`
   when it is explicitly configured. If it is `null`, the parallel fraction
   stream instead derives from `mixed_candidate_seed`.

For example, add these fields to two otherwise equivalent Mixed dataset
definitions:

```yaml
datasets:
  Mixed_LIHC_replicate_1:
    mixed_candidate_workers: 8
    mixed_candidate_seed: 42
  Mixed_LIHC_replicate_2:
    mixed_candidate_workers: 8
    mixed_candidate_seed: 43
```

The example shows only the fields that distinguish the replicates; retain the
other required Mixed settings in each definition. Dataset-level seed values
override global `parameters` values. For explicitly seeded Dirichlet
replicates, also set distinct dataset-level `dirichlet_sampling_seed` values.
Keeping that seed fixed repeats the pre-filter Dirichlet fraction draws even
when the candidate seed changes.

`n_base_seed` controls averaging-depth assignments when creating SCT profiles;
it doesn't replace the Mixed candidate seed. Reusing the same SCT reference is
appropriate when only the Mixed draws need to vary. To vary SCT averaging
depths as well, use a different `n_base_seed` with `n_base_values`, generate a
new SCT reference, and point the Mixed dataset at it. This seed does not
control all SCT sampling randomness. `pca_sample_seed` affects diagnostic PCA
and doesn't generate new Mixed samples. With `mixed_candidate_workers: 0`,
the serial path does not use `mixed_candidate_seed` to control all randomness.

Different seeds produce different random streams, but they don't guarantee
that samples are disjoint or statistically independent. Generated sample IDs
can also overlap across replicates, so distinguish their sources when
combining datasets. For a held-out evaluation, also consider shared SCT
profiles and source cells. When comparing the effect of one simulation
setting, keeping seeds fixed can instead help isolate that change.

### Benchmark parallel candidates

Benchmark before choosing a worker count. From the directory used to run the
configuration, run the following command with paths for the real SCT file,
TCGA configuration, and previously selected fixed gene list:

```bash
python /path/to/SimuTME/scripts/benchmark_parallel_candidates.py --config /path/to/config.yaml --dataset Mixed_N100K --sct /path/to/sct.h5ad --gene-list /path/to/fixed_filtering_gene_list.csv --workers 0 1 4 8 16 --batch-size 5000 --batches 10 --repeats 3
```

The benchmark uses temporary files and prints JSON with setup time,
throughput, acceptance, speedup, and process-tree RSS. Candidate timings include
CSV writes but exclude checkpoint writes, final H5AD creation, PCA setup, and
plotting. PCA setup is included in the separate setup time. The
optional `psutil` package is required for process-tree RSS; summed RSS counts
shared pages more than once. `--workers 0` measures the serial candidate
stages with the same batch seeds, and positive counts measure the parallel
engine. Shared-matrix setup and worker warm-up are reported separately from
steady-state timings. Synthetic results do not establish server performance.

## Optional Filtering And PCA Outputs

Gene selection runs before GEP-level profile filtering. With
`gene_filtering: true`, use `gene_filtering_type: high_corr_gene` for
correlation-only selection or
`high_corr_gene_and_quantile_range` to add a post-GEP gene filter. A supplied
`gene_filtering_high_corr_gene_file`, falling back to
`paths.high_corr_gene_file_path`, takes precedence over a correlation source.
Otherwise, `gene_filtering_correlation_reference_dataset` is required.
The reference-variance screen described below runs before correlation-based or
supplied-list selection when either gene or GEP filtering is enabled.

In the combined mode, SimuTME compares each gene's configured middle
quantile across final accepted Mixed samples with that gene's lower and upper
quantiles in the resolved TCGA reference. The comparison is inclusive. Set
`gene_filtering_quantile_range: [0.05, 0.5, 0.95]` to use the q5-q95 interval.
SimuTME saves a separate filtered `.h5ad`; the primary accepted dataset
remains unchanged. Before export, each filtered sample is renormalized over
the passing genes to 1,000,000 and transformed to `log2(TPM + 1)`.
When PCA comparison is enabled, SimuTME also writes a second PCA figure using
the filtered dataset and G2 with the full TCGA comparison reference. When
`filtering_ref_types` selects cancer types, the plot distinguishes the
selected cohort from other TCGA samples. Multiple selected types share one
group. When no types are selected, all TCGA samples share one group. This
changes only the diagnostic PCA; gene-quantile filtering still uses the
resolved filtering reference. SimuTME fits the PCA separately from the
pre-filter figure, so coordinates aren't directly comparable between plots.
Existing completed datasets retain their saved plots and aren't refitted.

To recompute the post-GEP gene filter without regenerating Mixed profiles:

1. Change `gene_filtering_quantile_range` in the existing dataset configuration.
2. Remove only the filtered `.h5ad` identified by `filtered_bulk_gep_file` in
   `mixed_dataset_summary.json`. Keep the primary accepted `.h5ad`, the cell
   fractions, and all generation caches.
3. Rerun the same dataset configuration with the original output name and
   filtered dataset postfix.

After validating the accepted data and generation identity, SimuTME moves the
old post-filter metadata, gene list, and PCA artifacts into a unique directory
under `post_gep_quantile_backups/`. It then regenerates the filtered H5AD and
post-filter PCA and updates the summary. It retains pre-filter PCA and
generation artifacts. If the filtered H5AD still exists, incompatible quantile
settings fail instead of overwriting it. If a rebuild is interrupted, rerun
with the same configuration to resume; the summary indicates an in-progress
rebuild until all requested outputs are complete. Run only one process for a
given dataset at a time; the rebuild journal is not a concurrency lock.

The same rerun procedure can refresh output-marker retention after updating
SimuTME. Keep the original YAML unchanged and remove only the post-quantile
filtered H5AD before rerunning. If that file exists, the cached refilter is
skipped. When it is absent, generation settings are treated as provenance,
not refilter inputs; SimuTME reuses the accepted H5AD when all filtering and
reference identity fields match. The fixed gene order, sample count, and
cell-fraction rows must still match, and every requested output marker must be
present in both the fixed gene list and accepted H5AD. The quantile range in
the current configuration is applied to the cached accepted profiles.
The accepted H5AD, cell fractions, generation caches, and original
`filtering_metadata.json` remain unchanged. Any incompatible filtering or
gene-list difference fails without starting candidate generation.

By default, the fixed list G is shared by normalization, optional per-gene
range checks, reference-only GEP-filtering PCA, and accepted-profile export.
With `gene_filtering: false` and `gep_filtering: true`, G starts from the
common reference/SCT gene universe and is narrowed by reference-variance
screening when that threshold is configured. With GEP filtering disabled and
gene filtering enabled, all generated profiles are normalized and exported on
G without profile rejection.

Set `always_keep_core_marker_genes: true` globally under `parameters` or on an
individual Mixed dataset to preserve available core and immune-state markers
in its output gene set when `gene_filtering` is enabled. The option defaults
to `false` when omitted. A marker must occur in both the SCT reference and the
resolved gene-filtering reference. SimuTME adds these markers after
reference-variance and correlation or supplied-list selection. Immune-state
markers are output-retention-only; they don't become cell-type marker-ratio
features. Neither marker set enters the GEP-filtering feature set, so they
don't change gene-range, distance, or PCA-based profile acceptance. In
`high_corr_gene_and_quantile_range` mode, preserved markers that occur in the
output gene set also remain in the filtered output even when they fail the
post-GEP quantile criterion. SimuTME logs unavailable markers and records
requested and available output markers in filtering metadata.

`gep_filtering` gates profile rejection. `gep_filtering_by_gene_range`
enables the range acceptance check; it does not remove genes. The supported
reference-distance methods are `median_gep`, `mean_gep`, `mgep`, and
`linear_mmd`. Removed or unknown method names fail during configuration
resolution and list the supported methods.

Set `gep_filtering_method: "mgep"` with `filtering_in_pca_space: false` to
filter in linear TPM space. SimuTME normalizes reference and simulated
profiles over G to 1,000,000, calculates the per-gene median across the
resolved reference samples, and computes each reference profile's L1 distance
to that mGEP. It keeps simulated profiles at or below the configured upper
reference-distance quantile. A positive lower value in
`gep_filtering_quantile` adds an inclusive lower-distance cutoff. Set the
lower value to `null` or `0` to apply only the upper cutoff.

The other centroid methods use `log2(TPM + 1)` values, either in G or in
reference-fitted PCA space according to `filtering_in_pca_space`.

For PCA-space `median_gep`, `parameters.n_subgroup` sets the maximum number of
reference samples drawn from one cancer type for each candidate batch. The
batch first chooses one cancer type uniformly from those represented in the
eligible reference, then samples from that type without replacement. If the
type has fewer than `n_subgroup` samples, the batch uses all of them. `null` or
an omitted value uses the full resolved reference and fits or loads its PCA
once. The eligible pool is the configured GEP reference after
`filtering_ref_types` selection, and each sample's cancer type comes from
`tcga2cancer_type_file_path`. Batches can select the same type and reuse
reference samples. A configured value may exceed the total reference count.
Every eligible type must have enough samples for the configured PCA. The
transient batch PCA is not saved. With multiple cancer types, each batch uses
its selected type's PCA even when the cap includes every sample of that type.
If only one type is present and its full cohort is selected, the full-reference
PCA can be reused. Gene selection, gene-range bounds, and post-GEP gene-level
filtering continue to use the full resolved reference. The setting can be
overridden per dataset:

```yaml
parameters:
  n_subgroup: null

datasets:
  Mixed_N100K:
    n_subgroup: 200
```

You can override the subgroup cap and PCA target for individual eligible
cancer types. For example, BLCA uses the scalar defaults below, while ACC
and LIHC use their listed overrides:

```yaml
datasets:
  Mixed_N100K:
    gep_filtering: true
    gep_filtering_method: median_gep
    gep_filtering_in_pca_space: true
    filtering_ref_types: [ACC, BLCA, LIHC]
    n_subgroup: 200
    gep_pca_n_components: 0.9
    gep_filtering_by_cancer_type:
      ACC:
        n_subgroup: 100
        gep_pca_n_components: 0.95
      LIHC:
        n_subgroup: 150
        gep_pca_n_components: 0.99
```

The mapping requires a positive scalar `n_subgroup` and applies in both
`full_simulation` and `simulation_for_stat`. Omit either field within a
type to use its scalar default. Overrides don't change the eligible types:
`filtering_ref_types` still selects the reference cohort. Unknown or
excluded types and PCA targets unsupported by a type's available reference
samples or selected genes raise an error before candidate generation.

In parallel mode, both the cancer-type choice and sample draw are
deterministically derived from `mixed_candidate_seed` and the candidate batch
ID, so worker count and resume do not change a batch's reference subgroup. In
serial mode, selection uses the existing NumPy random stream. Nonpositive or
noninteger values, missing cancer-type labels, or eligible types too small for
the PCA target fail with an error.

For full simulations, you can limit the number of GEP-accepted samples
retained for each batch reference cancer type:

```yaml
datasets:
  Mixed_Balanced:
    n_samples: 3000
    gep_filtering: true
    gep_filtering_method: median_gep
    gep_filtering_in_pca_space: true
    filtering_ref_types: [ACC, BLCA, LIHC]
    n_subgroup: 200
    max_samples_per_cancer_type: 1000
```

This setting requires enabled PCA-space `median_gep` filtering. It defaults
to `null`, preserving the existing workflow, and is ignored in
`simulation_for_stat`. The total target must not exceed the limit times the
number of eligible types. Equal counts are guaranteed at the GEP stage only
when the total equals that capacity and the run completes. Later gene-level
filtering remains unchanged and can alter the final balance.

Once a type reaches its limit, subsequent scheduling waves exclude it;
parallel batches already assigned to it may still run. Parallel scheduling
is deterministic across worker counts and checkpoint resume. The summary
reports `gep_retained_n_samples_by_cancer_type`,
`gep_discarded_by_cancer_type_limit`, and `gep_discarded_by_total_target`
separately from raw acceptance counts and rates. A type with low or zero
acceptance can make a full simulation run for a long time or indefinitely.
Changing the limit requires a compatible fresh output location.

Full-reference distance-filtered Mixed datasets save
`gep_filtering_distance_distribution.png` and `.svg` in their result directory.
The figure compares the filtering-reference distances with distances of the
final saved simulated profiles. Dotted lines mark the applicable reference
quantile cutoffs. The labels identify the distance space, metric, and sample
counts. The reference is the cohort used for filtering, including any
`filtering_ref_types` selection. Rejected candidates are not shown.

Reduced `n_subgroup` runs skip this pooled plot: raw distances from different
batch-specific PCA spaces are not directly comparable in one histogram.

The figure is regenerated for compatible cached outputs. Saved log-expression
values are converted back to linear TPM and normalized on G before calculating
distances, so rounding can cause small differences near a cutoff. The
diagnostic does not change the filter or its accepted dataset.

Set `gene_filtering_reference_variance_threshold: 1.0` to retain only reference
genes with population variance strictly greater than 1 TPM squared
(`ddof=0`, calculated in linear expression before subsetting or
renormalization). This criterion applies before correlation-based or supplied
gene-list selection and cannot be bypassed by a supplied gene list. The
selected reference cohort is used for variance screening.

The example YAML uses 1.0; the code default is `null` (disabled) for existing
configurations. Dataset-level values override the global setting. Zero removes
constant genes only. Negative or non-finite thresholds are invalid. The
criterion runs when either gene or GEP filtering is enabled; fully unfiltered
datasets, including reusable correlation sources, retain their gene universe.

After selection, both reference and simulated profiles are subset to final G
and renormalized to 1,000,000 before the log transform. The input reference CSV
is not modified. Changing the threshold requires a fresh target name/output
location because existing filtering caches are incompatible.

`plot_pca_for_comparison` independently enables a diagnostic joint PCA on
the same normalized gene space. Its component count is separate from the
reference-only GEP-filtering PCA target.

Set `n_sample_for_pca` to a positive integer or a list of unique positive
integers to create one comparison for each simulated sample count. For
example, `n_sample_for_pca: [10000, 50000, 100000, 200000]` creates four
figures when the dataset contains at least 200,000 simulated samples. Every
comparison also includes all samples from the TCGA reference. SimuTME checks
the counts against both configured `n_samples` and the generated dataset.
The subsets are reproducible and nested, controlled by `pca_sample_seed`.
With `comparison_pca_solver: "auto"`, explicit sample counts above 50,000 use
streamed randomized PCA, and smaller counts use IncrementalPCA.

When `n_sample_for_pca` is `null`, SimuTME uses the actual generated sample
count to choose the PCA method. Datasets with more than 50,000 samples use
streamed randomized PCA across all simulated samples; datasets with 50,000
samples or fewer retain full PCA. The randomized solver approximates the
leading components and can produce different coordinates from IncrementalPCA.
Set `comparison_pca_solver: "incremental"` to use the previous batched
method, or `"randomized"` to use streamed randomized PCA for any sample count.
`incremental_pca_batch_size` controls row batches for both streamed solvers.
`comparison_pca_threads` defaults to `4` and limits numerical threads during
comparison postprocessing, not during generation or GEP filtering.

These artifacts are written under the dataset-local directory:

`<mixed_output_dir>/<dataset_name>/`

Typical files include:

- `fixed_filtering_gene_list.csv` for targets with either filter enabled
- `filtering_metadata.json` for output and intermediate compatibility
- `gep_filtering_pca.joblib` and `gep_filtering_pca.metadata.json`
- `comparison_pca_<n_components>.joblib`, `.csv`, and `.metadata.json`
- `reference_gene_variance.csv` when variance selection is enabled, including
  `variance_TPM2`, `variance_pass`, and `selected_in_G` for each reference gene
- `comparison_pca_<n_components>_gene_loadings_sorted_PC1.csv`
- `<dataset_name>_PCA_with_TCGA_correlation-first-v1_PC0_PC1.png`
- `pca_by_sample_count/` contains per-count PCA models, coordinates,
  metadata, figures, and PC1 loadings for IncrementalPCA
- `pca_by_sample_count_randomized/` contains the corresponding streamed
  randomized PCA artifacts without replacing incremental artifacts
- `post_gep_quantile_all_tcga_pca_by_sample_count/` contains separate batched
  incremental PCA artifacts for the post-GEP gene-quantile dataset and full
  TCGA reference; randomized artifacts use the `_randomized` directory suffix
- `full_gene_corr_with_cell_fraction.csv` for reusable, unfiltered correlations
- `mixed_dataset_summary.json`

The summary records `sampling_method_prop`, the workflow version, cache
identity, pre-selection, shared, and exported gene counts, and acceptance
totals. For Dirichlet datasets, it also reports `dirichlet_alpha_source`
(`"default_symmetric"`, `"configured"`, or `"pred_cell_prop_file"`), the
resolved per-cell-type `dirichlet_alpha` vector actually used for sampling, and
the effective `dirichlet_sampling_seed` (falling back to `mixed_candidate_seed`
in parallel mode when unset, or `null` in serial mode when unset); these three
Dirichlet fields are `null` for other sampling methods. It records
`gep_pca_n_components` as the configured target and `gep_filtering_n_pcs`
as the actual fitted count, not a second configuration setting. Both PCA
fields are null when GEP filtering does not use PCA space. Per-count
comparison artifact paths are listed in `pca_runs`; post-GEP gene-quantile
PCA paths are listed in `post_gep_quantile_pca_runs`.
When reduced `n_subgroup` filtering is active, the summary also records the
per-type sample cap, full reference sample count, subgroup PCA fit count, and
minimum/maximum fitted component counts across batches. It also reports kept
and input candidate counts by the cancer type selected for each batch, plus
`gep_filtering_acceptance_rate_by_cancer_type`. Each rate is kept divided by
input candidates and ranges from 0 to 1; it is `null` when no candidates were
assigned to that type. No per-batch PCA model artifacts are written.
When cancer-type overrides are configured, the summary also records every
eligible type's resolved parameters under
`gep_filtering_parameters_by_cancer_type`. The scalar summary fields retain
the configured defaults. Changing an effective per-type setting invalidates
existing filtering outputs and resumable checkpoints; use a fresh dataset
name or output location.

The single loading table includes all final genes with signed `PC1_loading`
and `PC2_loading`. It is sorted descending by `PC1_loading`, with
gene names breaking ties; sorting is by signed value, not absolute magnitude.
It describes the joint comparison PCA, not the TCGA-only acceptance model,
and is saved beside the comparison plot for fresh and reused models.
The summary records its path and the variance threshold, scope, input gene
count, removed gene count, and number of reference samples used for selection.

For correlation-based gene selection, `calculate_gene_cell_prop_correlation`
creates `full_gene_corr_with_cell_fraction.csv` without applying a threshold
or top-N limit. Each value is the correlation between a gene's expression and
one cell type's fraction across source samples. A target can reuse that matrix
by naming an earlier Mixed dataset with
`gene_filtering_correlation_reference_dataset`. The source must use segment
sampling with GEP- and gene-level filtering disabled. Each target applies its
own `gene_filtering_corr_threshold` and selects up to
`gene_filtering_n_gene_max` genes per output cell type. The final list is the
union across cell types, so a gene is included when it passes the threshold
and top-N selection for at least one cell type. These selections do not alter
the reusable matrix. No correlations are calculated from target samples, and
no implicit pilot dataset is created. A supplied high-correlation gene list
takes precedence and is not modified by correlation thresholds.

The primary target `.h5ad` contains exactly G as normalized
`log2(TPM + 1)`. `gene_filtering_save_filtered_h5ad` optionally creates an
additional named copy beside it, using `gene_filtering_filtered_dataset_postfix`
or the default `filtered_by_high_corr_gene` suffix.

Existing targets or resumable batches with missing or incompatible filtering
metadata fail before reuse. Use a new dataset name/output location; SimuTME
does not delete old artifacts or relabel historical summaries. The independent
unfiltered correlation source remains reusable. Existing KNN-generated files
are left untouched and are never automatically reused.

## Global Defaults And Dataset Overrides

Global filtering options live under `parameters`; shared reference-file paths
live under `paths`. Dataset-level values for `gep_filtering_reference_file`
and `gene_filtering_reference_file` override their corresponding shared paths.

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
- `gene_filtering_enabled_default`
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

Mixed datasets may override these defaults with the flat dataset-level fields
listed above.

The legacy `gene_filtering_plot_pca` key remains supported as an alias for
`plot_pca_for_comparison`; the new key takes precedence when both are set.

For backward compatibility, older global fields still work:

- `gene_list_type` maps to `gene_filtering_type`
- `gene_quantile_range` still supplies the default profile-range quantiles
- `pca_n_components` still feeds GEP-level PCA filtering defaults
- `gene_filtering` is independent from `gep_filtering`

Use `high_corr_gene_and_quantile_range` only when you want the additional
post-GEP gene filter. Keep `gep_gene_quantile_range` for the separate
per-profile range acceptance check; it does not remove genes from the
post-GEP output.

## When To Use This Workflow

Use Mixed simulation when you need:

- training data with known cell fractions
- benchmarking data for deconvolution methods
- mixed bulk data with different composition priors
- explicit reuse of either an external SCT reference or an SCT dataset
  generated earlier in the same workflow run
