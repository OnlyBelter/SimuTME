# SCT Workflow

## Goal

The SCT workflow generates single-cell-type gene expression profiles from a
merged scRNA-seq dataset. Each simulated sample represents one cell type or
subtype and is stored in `log2(TPM+1)` format.

This workflow is used to:

- create SCT reference datasets
- provide reference profiles for later Mixed bulk simulation
- optionally produce an imputed SCT reference using a sorted bulk dataset
- optionally measure within-cell-type sample diversity from the generated SCT
  profiles

## High-Level Steps

1. Load the merged scRNA-seq dataset.
2. Restrict to the selected datasets and configured cell types/subtypes.
3. Optionally remove cells with very high zero ratio.
4. Sample cells for each target cell type or subtype.
5. Average the sampled cells into SCT profiles.
6. Save CSV and `.h5ad` outputs.
7. Optionally select a TCGA-aligned gene list and renormalize a derived SCT.
8. Optionally apply sorted-bulk-guided SCT post-imputation.
9. Optionally run sample-diversity analysis on the final active SCT profiles.

The visual summary is shown below.

![SCT workflow](figures/workflow_sct.svg)

## All-cell neighbor sampling

Set `max_cells_per_cell_type: "all"` on an SCT dataset to keep all eligible
cells available for exact neighbor sampling. The default remains 15,000 when
the parameter is omitted. Positive integers keep the existing capped path.

```yaml
sampling_method_gep: "n_neighbors"
neighbor_sampling_scheme: "single_anchor"
stratify_by_dataset: "none"
max_cells_per_cell_type: "all"
```

The all-cell path draws anchors uniformly, queries only the sampled anchors,
and caches neighbor indices. Queries retain the existing float32 Euclidean
metric (using squared distances to skip unnecessary `sqrt` calls while keeping
identical ranking) and run bounded distance blocks concurrently via
`ThreadPoolExecutor` (up to 16 threads by default for pools with at least
1,000 cells). Cached neighbor lists are keyed per anchor and reused across
`n_base_values` via prefix slicing, and `sample()` coalesces requests per pool
to query once at the maximum requested `n_cell`. Parent subtype restrictions
and auto subtype choices remain active. `"all"` currently requires
`single_anchor` without patient constraints; unsupported combinations fail
before loading.

QC and dataset restrictions still apply. `"balanced_quota"` retains all
eligible cells and applies per-sample balanced dataset weights when selecting
the anchor (searching neighbors across the full pool).
`"balanced_quota_subsampled"` also retains all eligible cells, but for each
sample draws a balanced subsampled pool `P` with up to
`K = max(min_ds, 5 * max(n_base))` cells per dataset, picks the anchor from
`P`, and searches for its `n_base` nearest neighbors strictly within `P` to
encourage cross-patient/cross-dataset mixing and speed up large pools
(requires `sampling_method_gep: "n_neighbors"`, `max_cells_per_cell_type: "all"`,
and `neighbor_sampling_scheme: "single_anchor"`). All cells are eligible, but a
finite generated dataset need not use every cell. Exact search across a larger
pool can still take longer than capped search.

Use a new dataset name when changing from capped to all-cell generation.
Completed outputs are reused, and a sampling-mode marker prevents mixing
incompatible partial runs. Chunk logs report sampling, aggregation, export,
queries, and cache statistics. Existing dense expression loading still
contributes to RAM use.

Run `scripts/benchmark_all_cell_neighbors.py` for reduced-feature scaling
comparisons at the observed pool sizes. Its default measures a bounded number
of anchors and explicitly marks full-workload estimates as extrapolations.
See the [measured scaling results](all_cell_sct_benchmark.md) for timings,
memory measurements, and production-benchmark limitations.

## Required Inputs

### Global YAML fields

- `paths.merged_sc_dataset_file_path`
- `paths.simu_bulk_dir`
- `constants.sc_dataset_ids`
- `constants.cell_type2subtypes`
- `constants.output_types`
- `parameters.n_base`
- `parameters.n_base_seed`

### Dataset-level fields

- `dataset_type: "SCT"`
- `n_samples`
- `sampling_method_gep`

### Common optional dataset-level fields

- `zero_ratio_threshold`
- `n_base_values`
- `n_base_seed`
- `gene_list_selection`
- `cell_type_col`
- `cell_subtype_col`
- `max_cells_per_cell_type`
- `neighbor_sampling_scheme`
- `selected_subtypes_by_cell_type`
- `run_sample_diversity_analysis`
- `sample_diversity_gene_mode`
- `sample_diversity_n_top_genes`
- `sample_diversity_gene_list_path`
- `sample_diversity_distance_metric`
- `sample_diversity_min_samples_per_cell_type`

## Sampling Behavior

`sampling_method_gep` is required for every SCT dataset and must be set
explicitly to either `random` or `n_neighbors`.

### Randomized SCT averaging depth

Keep `parameters.n_base` or a dataset-level `n_base` override to use one fixed
cell count for every SCT GEP. To vary the averaging depth per generated SCT
profile, set `n_base_values` on an SCT dataset:

```yaml
parameters:
  n_base: 30
  n_base_seed: 42

datasets:
  SCT_N10K_pan_cancer:
    dataset_type: "SCT"
    n_base_values: [30, 40, 50, 60, 70, 80, 90, 100]
```

SimuTME draws one value independently and uniformly for each SCT sample ID.
`n_base_values` cannot be combined with a dataset-level scalar `n_base`.
`n_base_seed` controls the draw and defaults to `42`; an SCT dataset can
override the global seed. The assignment is saved by sample ID, and its value
counts are recorded in a metadata JSON file. If the eligible cell pool is
smaller than a requested count, the sampler keeps the available cells when
they meet `minimum_n_base`.

The SCT output directory name includes the complete value list and seed. A
Mixed dataset that references the generated SCT dataset inherits that policy
in its output directory name. The configured maximum also determines the
largest neighbor count prepared by compact nearest-neighbor sampling.

### `selected_subtypes_by_cell_type`

Use this SCT-only mapping to control which subtype cells contribute to samples
whose output label is a parent cell type. The configured subtype list comes
from `constants.cell_type2subtypes`.

For example:

```yaml
selected_subtypes_by_cell_type:
  DC: "auto"
```

With `"auto"`, SimuTME independently chooses one sampling pool for each
positive sample:

- the parent cell type, which includes all configured subtypes; or
- one subtype selected from the configured subtype list.

The generated sample remains labeled as the parent cell type, such as `DC`,
regardless of which pool was selected. The parent pool and each subtype are
selected with equal probability. To restrict every sample to specific
subtypes, provide an explicit list instead:

```yaml
selected_subtypes_by_cell_type:
  DC: ["pDC"]
```

Omit the mapping to sample from the default parent-cell-type candidate pool.

### `sampling_method_gep: "random"`

Randomly sample cells from the target class and average them.

### `sampling_method_gep: "n_neighbors"`

Select a seed cell and then use its nearest neighbors within the same class to
construct the SCT profile. This mode is more expensive and may require limiting
the number of cells per class via `max_cells_per_cell_type`.

Use `sct_sampling_seed` globally or on an SCT dataset to set a nonnegative
seed for neighbor-anchor and automatic subtype selection. When it is `null`,
each new SCT dataset receives a fresh automatic seed. The effective seed and
its source are logged and saved in a `.sampling-seed.json` file beside the SCT
H5AD. `n_base_seed` remains separate and controls only averaging-depth draws.

An interrupted run reuses its recorded seed. A completed dataset is reused
without generating another seed. For an older partial dataset without seed
metadata, use a fresh dataset name or output location; existing files are
preserved. Different seeds don't guarantee unique profiles.
For `stratify_by_dataset: "balanced_quota"`, candidate pools now use a stable
cell-type hash; newly generated pools can differ from older SimuTME runs.

#### `neighbor_sampling_scheme`

This SCT-only option controls how cells are grouped when
`sampling_method_gep: "n_neighbors"`. Its default is `"single_anchor"`; it
must remain `"single_anchor"` when `sampling_method_gep: "random"`.

- `"single_anchor"`: select one anchor cell and construct the entire SCT
  profile from its nearest neighbors. This preserves the original
  nearest-neighbor sampling behavior.
- `"two_half_anchor"`: construct one SCT profile from two approximately
  half-sized nearest-neighbor groups, each selected from its own anchor cell.
  When cells from multiple source datasets are available, SimuTME preferentially
  selects the second group from a different dataset. It falls back to the same
  dataset when a second source dataset is not feasible.

Use `"two_half_anchor"` when the requested number of SCT GEPs for a cell
type is large relative to the available single cells. Under `"single_anchor"`,
the nearest-neighbor group is determined by the selected anchor; selecting the
same anchor again can therefore reproduce the same SCT profile. By combining
two independently anchored half-groups, `"two_half_anchor"` increases the
number of possible cell combinations and reduces repeated SCT profiles in small
candidate pools. It improves diversity but does not guarantee that all
simulated profiles are unique.

## Optional TCGA-guided gene-list selection

Set `gene_list_selection` on an SCT dataset to screen its pure-cell-type
profiles against TCGA bulk expression, write a separately normalized SCT
version, and make that version available to later Mixed datasets.

```yaml
datasets:
  SCT_N10K_pan_cancer:
    dataset_type: "SCT"
    gene_list_selection: "balanced"  # null, conservative, balanced, or strict

  Mixed_N150K_pan_cancer:
    dataset_type: "Mixed"
    sct_reference:
      source_type: "generated_dataset"
      dataset_name: "SCT_N10K_pan_cancer"
      version: "gene_list_balanced"
```

The selector treats each SCT sample as one pure cell-type profile. It screens
TCGA cancer-type medians against the convex expression envelope spanned by the
SCT cell types, with fixed-point CPM/TPM renormalization after each removal
round. It does not generate mixed bulk data for this step. The selected profile
is converted from `log2(CPM + 1)` to linear CPM, subset to the selected genes,
renormalized to `1e6`, and stored again as `log2(CPM + 1)`.

The preset accepts four values:

- `null` disables selection and preserves existing SCT behavior.
- `conservative` removes clear platform, annotation, and expression outliers.
- `balanced` applies the default pan-cancer and cancer-specific envelope
  thresholds.
- `strict` applies tighter envelope thresholds for a smaller unified list.

SimuTME keeps the generated SCT unchanged as `original`. It writes selected
versions beside that file using names such as
`<original_stem>_gene_list_balanced.h5ad`. Each selected version includes a
gene list, a per-gene audit CSV, and metadata recording the selected preset,
reference files, thresholds, and normalization.

The TCGA TPM reference follows the existing GEP-filtering path resolution:
the SCT dataset-level `gep_filtering_reference_file` override takes precedence,
then the global `paths.gep_filtering_reference_file`, and finally
`paths.tcga_merged_tpm_file_path`. For example, set
`paths.gep_filtering_reference_file: "./datasets/TCGA/tpm/merged_tpm.csv"`.
SimuTME also uses `paths.tcga2cancer_type_file_path` to group TCGA samples.
When selection is enabled, SimuTME checks both paths before generating SCT
profiles and reports missing or unreadable inputs explicitly.

When sorted-bulk imputation is enabled as well, SimuTME preserves the existing
raw `sorted_bulk_imputed` version and also creates a selected-and-imputed
version. A Mixed dataset must name the exact version it consumes:

```yaml
version: "gene_list_balanced_sorted_bulk_imputed"
```

The valid selected version names are `gene_list_conservative`,
`gene_list_balanced`, and `gene_list_strict`. Their selected-and-imputed forms
append `_sorted_bulk_imputed`. SimuTME rejects a Mixed reference if the
requested version was not generated by the upstream SCT dataset.

### Gene-selection audit and protected genes

Each selected SCT version keeps the default protected marker list. You can add
custom protected genes with
`paths.gene_list_selection_protected_gene_file_path` or an SCT dataset-level
override. Use a newline-delimited file or a single-column CSV. A requested
custom gene is retained when it occurs in both the SCT and TCGA reference;
unavailable genes are recorded in selection metadata.

The per-gene audit records the first decision iteration, criteria triggered,
expression evidence from that iteration, primary exclusion reason, and
protected or rescued status. Genes removed by the platform blacklist are
marked as excluded before expression screening, with screening metrics
reported as not applicable.

Set `paths.public_gene_set_files` once to share named GMT files with the SCT
sample-diversity analysis. The selector writes diagnostic tables for up to
`parameters.gene_list_selection_audit_top_n` removed genes (default `50`):

- `<selected-stem>.removed_top_tcga_expression.csv`, ranked by maximum TCGA
  mean TPM
- `<selected-stem>.removed_top_pathway_<name>.csv`, ranked separately for
  each named GMT by pathway-membership count

These reports help review removed genes; they don't change selection or
automatically restore genes.

## Main Outputs

For a dataset named `<dataset_name>` and sampling method `<sampling_method_gep>`,
the SCT generator writes files under:

`paths.simu_bulk_dir/generated_sct_dataset_<n_sc_datasets>ds_n_base<n_base>_all_subtypes/`

For per-profile `n_base_values`, the directory uses the configured values and
seed. Its policy suffix follows this pattern:
`n_base_values_<values>_seed<seed>_all_subtypes/`.

Main files:

- `cell_fractions_<dataset_name>_gepsamp-<sampling_method_gep>.csv`
- `simu_gep_<dataset_name>_gepsamp-<sampling_method_gep>_sampled_sc_cell_id.csv`
- `simu_gep_<dataset_name>_gepsamp-<sampling_method_gep>_log2cpm1p.csv`
- `simu_gep_<dataset_name>_gepsamp-<sampling_method_gep>_log2cpm1p.h5ad`

## Optional Sample-Diversity Analysis

This workflow is enabled globally or per SCT dataset with:

```yaml
run_sample_diversity_analysis: true
```

It only applies to datasets with:

```yaml
dataset_type: "SCT"
```

### Additional Optional Parameters

- `sample_diversity_gene_mode`
- `sample_diversity_n_top_genes`
- `sample_diversity_gene_list_path`
- `sample_diversity_distance_metric`
- `sample_diversity_min_samples_per_cell_type`

### What The Sample-Diversity Step Does

1. Load the generated SCT `.h5ad`.
2. Read the saved sample-level `log2(TPM+1)` profiles directly.
3. Infer each sample's cell type from the one-hot SCT fraction table in
   `adata.obs`.
4. Analyze each cell type separately.
5. Select genes according to `sample_diversity_gene_mode`:
   - `all`
   - `hvg` (uses a shared HVG ranking derived from `paths.merged_sc_dataset_file_path` and caches the full gene-variance table next to that `.h5ad`)
   - `provided_gene_list`
6. Compute the log-space median centroid `mGEP_log` for each cell type.
7. Compute sample-to-centroid distances using:
   - `cosine` (default)
   - `l2`
8. Save per-sample distances, per-cell-type summaries, the `mGEP_log` table,
   and figures.

When sample-diversity analysis is enabled and `paths.public_gene_set_files` is
configured, SimuTME also runs one separate analysis for each named GMT using
its intersection with the active SCT gene space. These results are stored under
`sample_diversity/public_gene_sets/<name>/`; a missing or malformed GMT, or a
GMT with no SCT-gene overlap, stops the requested analysis with an error.
Every result records the selected ordered-gene hash, gene-set name, SCT
artifact version, and distance metric. Multi-dataset diversity comparisons
require matching ordered-gene hashes and distance metrics; results from
different gene spaces aren't pooled. Older distance CSVs without a gene-space
hash can't be compared; rerun their diversity analysis to record the identity.

### Outputs From The Sample-Diversity Step

Outputs are saved under:

`<output_parent>/<dataset_name>/sample_diversity/`

where `<output_parent>` is the parent directory of the SCT `.h5ad` used for the
analysis.

Main files:

- `config_used.yaml`
- `per_cell_type_distance.csv`
- `per_cell_type_summary.csv`
- `per_cell_type_mGEP_log.csv`
- `figures/distance_boxplot_by_cell_type.png`
- `figures/distance_boxplot_by_cell_type.pdf`
- `figures/<cell_type>_distance_distribution.png`
- `figures/<cell_type>_distance_distribution.pdf`

### Dataset manifest and staging cleanup

After SCT outputs and optional analyses validate, SimuTME atomically publishes
`dataset_manifest.json` in the dataset result directory. The manifest lists
available SCT versions and supporting gene-selection and diversity artifacts,
with relative artifact paths when they are inside the configured output root.

After manifest publication, the default `keep_intermediates: false` removes
only recognized generation staging HDF5 files and generation-only parallel
checkpoints. Set the global parameter or SCT dataset override to `true` to
retain those files after success. Errors during generation, analysis, or
manifest publication preserve intermediates.

## Optional Sorted-Bulk-Guided SCT Post-Imputation

This workflow is enabled at the dataset level with:

```yaml
apply_sorted_bulk_imputation: true
```

It only applies to datasets with:

```yaml
dataset_type: "SCT"
```

### Additional Required Inputs

- `paths.sorted_bulk_expr_file_path`
- `paths.sorted_bulk_annot_file_path`
- `paths.sorted_bulk_cell_type_mapping_file_path`

### Additional Optional Global Parameters

- `parameters.sorted_bulk_cell_type_col`
- `parameters.sorted_bulk_imputation_eps`
- `parameters.sorted_bulk_imputation_seed`
- `parameters.sorted_bulk_imputation_batch_size`
- `parameters.sorted_bulk_imputation_boxplot_sample_size`
- `parameters.sorted_bulk_imputation_bulk_weight`
- `parameters.sorted_bulk_imputation_y_frac_threshold`
- `parameters.sorted_bulk_imputation_output_suffix`

### What The Post-Imputation Step Does

1. Load the newly generated SCT `.h5ad`.
2. Load and align the sorted bulk expression matrix to the SCT gene list.
3. Map each SCT cell type to a sorted bulk reference cell type.
4. For each SCT sample, find the Euclidean-nearest sorted bulk sample in TPM
   space within the mapped reference class.
5. Branch by the `included` flag in the mapping file:
   - `included == 1`: replace the SCT profile with the weighted TPM-space
     blend `(1 - bulk_weight) * SCT + bulk_weight * bulk`, controlled by
     `sorted_bulk_imputation_bulk_weight`
   - `included == 0`: impute genes that are near zero in the SCT sample using
     the chosen sorted bulk sample
6. For `included == 0`, limit the newly added expression by
   `sorted_bulk_imputation_y_frac_threshold`.
7. Save an imputed SCT `.h5ad`.
8. Save diagnostics such as pre/post sparsity summaries and `y_fraction`
   summaries.

### Outputs From The Post-Imputation Step

The imputed SCT `.h5ad` is saved beside the original SCT `.h5ad` using:

`<original_stem><sorted_bulk_imputation_output_suffix>.h5ad`

Diagnostic outputs are saved under:

`<generated_sct_parent>/<dataset_name>/`

Examples of diagnostic files:

- `<dataset_name>_pre_imputation_sct_sparsity_per_cell.csv`
- `<dataset_name>_pre_imputation_sct_sparsity_summary.csv`
- `<dataset_name>_pre_imputation_sct_sparsity_boxplot.png`
- `<dataset_name>_post_imputation_sct_sparsity_per_cell.csv`
- `<dataset_name>_post_imputation_sct_sparsity_summary.csv`
- `<dataset_name>_post_imputation_sct_sparsity_boxplot.png`
- `<dataset_name>_sct_added_expression_y_per_cell.csv`
- `<dataset_name>_sct_added_expression_y_summary.csv`
- `<dataset_name>_sct_added_expression_y_fraction_before_adjustment_boxplot.png`
- `<dataset_name>_sct_added_expression_y_fraction_after_adjustment_boxplot.png`

The `y` diagnostics remain meaningful for rows processed with `included == 0`.
Rows processed with `included == 1` use direct TPM averaging and therefore
contribute zero in the `y` output tables.

## Handoff To Mixed Simulation

SCT generation no longer changes a global Mixed reference path implicitly.
Instead, SimuTME records the generated SCT outputs for each SCT dataset:

- the original SCT `.h5ad`
- the `_sorted_bulk_imputed` SCT `.h5ad`, when post-imputation is enabled
- a `gene_list_<preset>` SCT `.h5ad`, when gene-list selection is enabled
- a `gene_list_<preset>_sorted_bulk_imputed` SCT `.h5ad`, when both optional
  steps are enabled

Later Mixed datasets must opt into one of these outputs explicitly through
their `sct_reference` block.

If a Mixed dataset references:

```yaml
sct_reference:
  source_type: "generated_dataset"
  dataset_name: "<sct_dataset_name>"
```

then the SCT dataset should appear earlier than that Mixed dataset in the YAML
order.
