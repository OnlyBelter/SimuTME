# Changelog

This page records notable documentation, workflow, and implementation changes in
`SimuTME`. Use it to track recent updates and to find the files and behaviors
that changed on a given date.

## December 30, 2026

### v0.7.1 — Faster exact all-cell SCT neighbor sampling

- Parallelized exact anchor-block distance queries in `AllCellNeighborSampler`
  with `ThreadPoolExecutor` (`n_workers`, defaulting to `min(os.cpu_count() or 1, 16)`)
  for pools with at least 1,000 cells, keeping cache updates, evictions, and
  results deterministic.
- Switched exact neighbor ranking to squared Euclidean distances
  (`squared=True`) to skip unnecessary `sqrt` calls while preserving identical
  nearest-neighbor order.
- Reused cached neighbor lists across `n_base_values` by keying the LRU cache
  on `(*key, anchor)` with prefix slicing, and coalesced `sample()` requests
  per pool to query once at the maximum requested `n_cell`.

### v0.7.2 — Add balanced subsampled SCT sampling

- Added `stratify_by_dataset: "balanced_quota_subsampled"`, which draws a
  per-sample balanced subsampled pool `P` with up to
  `K = max(min_ds, 5 * max(n_base))` cells per dataset for both anchor
  selection and exact nearest-neighbor search inside `P` (requires
  `sampling_method_gep: "n_neighbors"`, `max_cells_per_cell_type: "all"`, and
  `neighbor_sampling_scheme: "single_anchor"`).

## December 26, 2026

### Mixed QC, gene audit, and artifact lifecycle

- Added advisory Mixed QC reports with balanced and per-cancer gene-mean
  alignment, held-out 2D-PCA AUC, explicit filtering denominators, and
  cell-fraction distribution summaries.
- Extended SCT gene-selection audits with decision iteration and evidence,
  optional custom protected genes, and per-GMT diagnostic reports.
- Added shared named GMT inputs for gene-audit reports and SCT sample-diversity
  analyses. Diversity outputs now identify their ordered gene space.
- Added versioned SCT and Mixed `dataset_manifest.json` files and cleanup of
  successful-run generation staging files, with an opt-in retention setting.
- Kept biological QC advisory and VAEDecon manifest consumption out of scope.

## December 25, 2026

### v0.7.0 — TCGA-aligned SCT gene-list selection

- Added optional `conservative`, `balanced`, and `strict` gene selection after
  SCT generation, with fixed-point CPM renormalization and an auditable gene
  list.
- Preserved raw SCT outputs and added explicit selected-version references for
  Mixed simulations.

## December 16, 2026

### v0.6.0 — Packaging, Correctness, Performance, and Architecture Refactor

#### Optional CLI email notifications

- Added `--email-config` for an optional completion email after all configured
  datasets finish successfully.
- Added `SIMUTME_EMAIL_*` and `SIMUTME_SMTP_*` environment variable support;
  email delivery errors do not change successful simulation results.
- Added a credential-free example configuration and CLI usage instructions.

#### Phase 1 — Correctness & Packaging
- Fixed `str` / `Path` handling in `create_h5ad_dataset` and `ReadExp.__init__`,
  and replaced `O(N^2)` sample-ID intersections with `Index.intersection(..., sort=False)`.
- Removed deprecated `AnnData(..., dtype=...)`, duplicate `multiprocessing`
  imports, and CLI `FutureWarning` suppression.
- Replaced nondeterministic set-intersection PCA gene ordering with deterministic
  insertion-order preservation, added a finite default `max_attempts` cap in
  `segment_sampling`, and registered `atexit` cleanup in
  `nneighbors_shared_memory.worker_init`.
- Moved the CLI entrypoint to `simutme.cli:main` with `[project.scripts]`
  (`simutme`), kept `src/main_simu_bulk.py` as a compatibility shim, filled in
  package metadata, relaxed `anndata` to `>=0.12.0,<0.13.0`, declared `h5py`
  explicitly, and moved `scienceplots` to optional `plot` dependencies.

#### Phase 2 — High-ROI Simulation Speedups
- Replaced `"%.17g"` CSV intermediate expression staging with chunked `float32`
  HDF5 staging (`*.staging.h5` with `lzf` compression) and bounded-RAM streamed
  `.h5ad` finalization while preserving automatic fallback resume for existing
  legacy `_log2cpm1p.csv` runs and parallel checkpoint verification.
- Pre-indexed `obs_df`, `cell_id -> matrix_idx`, dataset/patient pools, and
  full-pool flags once inside `nneighbors_shared_memory.WorkerSamplingIndex`.
- Vectorized SCT expression aggregation, replaced the inner loop in eager bulk
  aggregation with `np.add.reduceat`, simplified log-normal noise generation to
  `np.exp2(rng.normal(...))`, and vectorized `sampling.py` and
  `SingleCellTypeGEPGenerator._generate_negative_fractions`.
- Cached reference distance quantile thresholds and added dual/Gram
  eigendecomposition (`_fit_wide_pca`) for wide subgroup PCA in `filtering.py`;
  switched `sample_diversity.py` to `backed="r"` chunked column slicing; and
  replaced `np.einsum` with direct BLAS matmul plus vectorized `_impute_batch`
  in `sct_imputation.py`.

#### Phase 3 — Maintainability & Architecture Cleanup
- Consolidated all workflow modules and `_workflow_*.py` helpers into the
  `simutme.workflow` package (`workflow_config.py`, `workflow_sct.py`,
  `workflow_mixed.py`, `workflow_legacy.py`, `artifacts.py`,
  `config_helpers.py`, `pca_helpers.py`, `post_gep.py`, `reporting.py`) with
  full backward-compatible re-exports in `simutme.workflow` and legacy module
  aliases in `simutme`.
- Extracted expression aggregation (`simulation/aggregation.py`),
  staging/checkpointing (`simulation/staging.py`), and legacy filtering
  (`simulation/legacy_filtering.py`) out of `BulkGEPGenerator` in
  `simulation/simulator.py` into shared, composable modules.
- Migrated remaining global `np.random` / `np.random.seed` callers to explicit
  local `np.random.Generator` / `RandomState` streams using `sampling_seeds.py`.

## December 14, 2026

### Refilter cached Mixed profiles for output-marker retention

After updating SimuTME, the same Mixed configuration can reuse accepted
profiles when generation settings and/or output-marker retention differ.
Generation settings remain provenance because no Mixed profiles are generated
during this refilter. The current gene-quantile range is applied when the
post-quantile filtered H5AD is removed; an existing filtered file is skipped.
The accepted H5AD, cell fractions, and original filtering metadata remain
unchanged.

## November 25, 2026

### Per-cancer-type retained sample limit

Full Mixed simulations can limit the number of GEP-accepted samples retained
per reference cancer type. Summaries distinguish retained counts from raw
filtering acceptance.

### Cancer-specific GEP PCA settings

Mixed datasets can override subgroup size and PCA target for each eligible
cancer type. Summaries record the resolved settings, and changed settings
invalidate incompatible filtering artifacts and checkpoints.

### Statistics-only Mixed simulation

Mixed datasets can set `simu_mode: "simulation_for_stat"` to evaluate
per-cancer-type GEP-filter acceptance without exporting simulated profiles.
The optional dataset-level `max_batches` bounds the run.

## November 24, 2026

### Cancer-type-filtered Dirichlet alpha estimation

When GEP filtering uses `filtering_ref_types`, Dirichlet alpha estimation from
`pred_cell_prop_file_path` uses only prediction rows matching those cancer
types. This applies only to Dirichlet sampling; segment priors and prediction
caps are unchanged.

### Dirichlet summary reporting and default symmetric alpha docs

Mixed dataset summaries (`mixed_dataset_summary.json`) now record
`sampling_method_prop` along with `dirichlet_alpha_source`
(`"default_symmetric"`, `"configured"`, or `"pred_cell_prop_file"`), the
resolved per-cell-type `dirichlet_alpha` vector, and the effective
`dirichlet_sampling_seed` for Dirichlet runs. Parallel Dirichlet generation now
also applies alpha estimates from `pred_cell_prop_file_path` when configured.
Documentation now explicitly describes the symmetric `alpha = 1.0` fallback when
neither `pred_cell_prop_file_path` nor `dirichlet_alpha` is provided.

### Parallel Dirichlet candidate generation

Mixed datasets can use Dirichlet cell-proportion sampling with the parallel
candidate engine and supported GEP filters. Fraction draws use a deterministic
per-batch stream from `dirichlet_sampling_seed`, falling back to
`mixed_candidate_seed`; SCT-profile sampling retains the candidate seed stream.

## November 7, 2026

### Parallel PCA-space median-GEP filtering

Mixed segment datasets can use parallel candidate workers with `median_gep`
filtering in PCA space and L1 distance. Workers reuse the reference PCA and
preserve the configured distance quantiles, filter counters, and checkpoint
recovery. The benchmark also accepts this filtering mode.

## November 1, 2026

### Parallel Mixed candidate generation

Mixed segment datasets using mGEP filtering can opt into deterministic CPU
candidate workers with `mixed_candidate_workers` and `mixed_candidate_seed`.
The default remains serial. Workers share an eager SCT reference, and one
coordinator writes ordered outputs and validates checkpoints. A standalone
benchmark compares candidate throughput and memory across worker counts.

## October 31, 2026

### mGEP lower-distance quantile

The `mgep` filter accepts a positive lower reference-distance quantile and
keeps profiles within both inclusive cutoffs. Its distance plot shows both
cutoffs. A lower quantile of `null` or `0` retains upper-only filtering and
existing compatible cache behavior.

### GEP filtering distance distributions

Distance-filtered Mixed datasets automatically export PNG and SVG histograms
comparing filtering-reference distances with the final saved simulated
profiles. The plots label the filtering metric and applicable quantile
cutoffs, and are regenerated for compatible cached datasets.

## October 30, 2026

### DeSide range priors for segment sampling

GEP-filtered Mixed segment sampling accepts
`cell_prop_prior: "DeSide_predicted_TCGA_range"` to use the raw per-cell-type
DeSide TCGA ranges recorded in `simutme.config`. Explicit mappings of
`[minimum, maximum]` ranges are also supported.

- Expand configured bounds with `enlarge_cell_prop_prior`, clipped to `[0, 1]`.
- Give explicit priors precedence over prediction-file maximum caps.
- Validate prior values, output cell types, and composition feasibility before
  dataset generation.
- Preflight all configured datasets before the CLI starts running them.
- Include resolved ranges in filtering-cache identity and bound rejection
  sampling attempts.
- Keep prediction-file caps for filtered segment datasets with no explicit
  prior; preserve Dirichlet alpha estimation.

The example configuration
`SimuTME_example/config_n_neighborGEP_nbase_30_eps1e-pan_cancer_filtered_imputation_1%_mgep_no_gene_gep_filtering_1K_3_var1_segment_new_sct.yaml`
uses the DeSide preset with `enlarge_cell_prop_prior: 0.15`.

## October 25, 2026

Mixed runs with GEP filtering disabled use the method-independent
`no_filtering` output tag, even when a filtering method is configured.

## October 23, 2026

### Linear-TPM mGEP filtering

Mixed GEP filtering supports `gep_filtering_method: "mgep"` for an
upper-quantile L1 cutoff from the coordinate-wise median of reference profiles
in linear TPM space. Existing `median_gep` behavior is unchanged.

## October 22, 2026

### Reference variance selection and PCA loadings

Mixed filtering supports a linear-TPM population-variance threshold before
fixed-gene selection. The example uses 1.0 TPM squared; omitted settings
preserve existing behavior.

- Use fitting TCGA rows only for variance selection in local KNN methods.
- Renormalize reference and candidates on the final gene set.
- Record variance-selection metadata and per-gene audit values.
- Export one complete signed PC1/PC2 gene-loading table sorted by PC1
  beside joint PCA plots, including reused PCA models.

### Segment sampling caps from predicted proportions

When GEP filtering is enabled, segment sampling can use
`pred_cell_prop_file_path` to cap each output cell type at its global maximum
predicted fraction.

- Normalize prediction rows before deriving maxima.
- Apply empirical caps when no explicit `cell_prop_prior` is configured.
- Record cap provenance and bound rejection-sampling attempts.
- Preserve the existing Dirichlet alpha behavior.

## October 21, 2026

### All-cell SCT neighbor sampling

SCT datasets accept `max_cells_per_cell_type: "all"` to retain every eligible
cell for single-anchor neighbor generation.

- Query sampled anchors against complete pools without full distance matrices.
- Cache repeated queries and preserve explicit subtype restrictions.
- Keep integer caps unchanged and reject unsupported all-cell schemes early.
- Record sampling mode for partial-output compatibility and log chunk timings.
- Add exact-query tests and reduced-feature scaling benchmarks.

## October 20, 2026

### CPU candidate simulation

Mixed candidate generation now avoids repeated metadata scans and per-sample pandas expression lookups on the ordinary eager path.

- Build random-selection pools per classification column once per batch.
- Avoid a spawn pool for random sampling without patient constraints.
- Aggregate eager expression in bounded chunks with float64 arithmetic.
- Log per-batch stage timings and provide a baseline CPU benchmark script.
- Preserve filtering rules; random draws can differ from the legacy workers.

## August 1, 2026

### Explicit Mixed SCT reference selection

This update removes the old public YAML dependency on
`paths.sct_dataset_file_path` for Mixed bulk simulation and replaces it with an
explicit per-dataset `sct_reference` block.

- Mixed datasets must now declare their SCT source explicitly:
  - external path via `sct_reference.source_type: "path"`
  - earlier SCT dataset via `sct_reference.source_type: "generated_dataset"`
- Removed the previous implicit behavior where an SCT run mutated the in-memory
  Mixed reference path for later datasets.
- Added validation for forward references, non-SCT references, and unavailable
  `_sorted_bulk_imputed` outputs.
- Updated the example config and workflow/configuration docs to describe the
  new schema.

Relevant files:

- `src/simutme/workflow.py`
- `src/config_example.yaml`
- `tests/test_workflow_sct_version.py`
- `docs/configuration_io.md`
- `docs/workflow_mixed.md`
- `docs/workflow_sct.md`
- `docs/superpowers/specs/2026-08-01-explicit-mixed-sct-reference-design.md`

## July 29, 2026

### Mixed Dirichlet alpha estimation from predicted proportions

This update adds two Mixed-only dataset parameters for
`sampling_method_prop: "dirichlet"`:

- `dirichlet_alpha`
- `pred_cell_prop_file_path`

When `pred_cell_prop_file_path` is provided, SimuTME now estimates the
Dirichlet concentration parameters from the matched predicted cell-proportion
columns and uses the estimated values during mixed bulk simulation.

Relevant files:

- `src/simutme/workflow.py`
- `src/simutme/simulation/sampling.py`
- `src/simutme/simulation/simulator.py`
- `src/config_example.yaml`
- `docs/workflow_mixed.md`
- `docs/configuration_io.md`

### Mixed Cancer Cells fraction distribution output

This update adds a Mixed-only post-processing output that plots the
distribution of `Cancer Cells` proportions across all simulated samples.

- Reused the existing Mixed cell-fraction CSV rather than generating new data.
- Added a histogram with KDE for the `Cancer Cells` proportion distribution.
- Saved the figure in both `png` and `pdf` formats.
- Added a summary CSV with sample count and basic distribution statistics.
- Wrote all outputs under:
  - `paths.simu_bulk_dir/<dataset_name>/`

Relevant files:

- `src/simutme/workflow.py`
- `docs/workflow_mixed.md`
- `docs/configuration_io.md`

### Related spec

- `docs/superpowers/specs/2026-07-29-mixed-cancer-cell-fraction-distribution-design.md`

## July 28, 2026

### SCT sample-diversity analysis

This update adds an optional final post-simulation analysis step for each SCT
dataset to measure within-cell-type sample diversity directly from the saved
`log2(TPM+1)` profiles.

- Added optional SCT post-step controls:
  - `run_sample_diversity_analysis`
  - `sample_diversity_gene_mode`
  - `sample_diversity_n_top_genes`
  - `sample_diversity_gene_list_path`
  - `sample_diversity_distance_metric`
  - `sample_diversity_min_samples_per_cell_type`
- Defaulted the analysis to use all genes and cosine distance on the saved
  `log2(TPM+1)` SCT profiles.
- Computed one log-space median centroid (`mGEP_log`) per cell type and saved
  sample-to-centroid distances, summaries, and the centroid table.
- Saved per-dataset figures and tables under:
  - `<output_parent>/<dataset_name>/sample_diversity/`
- Kept the scope limited to SCT datasets only.

Relevant files:

- `src/simutme/workflow.py`
- `src/simutme/simulation/sample_diversity.py`
- `src/config_example.yaml`
- `docs/workflow_sct.md`
- `docs/configuration_io.md`

### Related spec

- `docs/superpowers/specs/2026-07-28-sct-sample-diversity-analysis-design.md`


## July 27, 2026

This release adds an explicit weight parameter for the sorted-bulk contribution
used by the SCT post-imputation averaging branch.

### Sorted-bulk imputation weight control

This update removes the hard-coded `0.5 * SCT + 0.5 * bulk` blend for rows with
`included == 1` and makes that contribution configurable.

- Added a new parameter:
  - `parameters.sorted_bulk_imputation_bulk_weight`
- Defaulted the new parameter to `0.5` so existing workflows keep the previous
  50/50 averaging behavior.
- Applied the weight only to the `included == 1` averaging branch using:
  - `(1 - bulk_weight) * SCT + bulk_weight * bulk`
- Kept the `included == 0` zero-guided replacement branch unchanged.
- Added validation so the weight must stay within `[0, 1]`.

Relevant files:

- `src/simutme/workflow.py`
- `src/simutme/sct_imputation.py`
- `src/config_example.yaml`
- `README.md`

### Related spec

- `docs/superpowers/specs/2026-07-27-sorted-bulk-imputation-weight-design.md`

## July 25, 2026

This release adds an explicit Mixed-dataset selector for choosing whether Mixed
simulation should use the original SCT dataset or the sorted-bulk-imputed SCT
dataset.

### Mixed SCT version selection

This update makes the Mixed dataset's SCT input explicit instead of relying
only on the last in-memory `config.sct_dataset_file_path` update.

- Added a new Mixed-only dataset parameter:
  - `sct_dataset_version`
- Supported values are:
  - `original`
  - `sorted_bulk_imputed`
- Defaulted omitted values to `sorted_bulk_imputed` so existing workflows keep
  preferring the imputed SCT dataset when it is available.
- Added reversible path resolution so Mixed simulation can:
  - use the original SCT path directly
  - infer the imputed SCT path from `paths.sct_dataset_file_path` and
    `sorted_bulk_imputation_output_suffix`
- Added validation so:
  - invalid `sct_dataset_version` values raise a clear error
  - `sct_dataset_version` cannot be used on SCT datasets
  - requesting the imputed SCT version fails clearly if the inferred file does
    not exist

Relevant files:

- `src/simutme/workflow.py`
- `src/config_example.yaml`

### Related spec

- `docs/superpowers/specs/2026-07-25-mixed-sct-version-selection-design.md`

## July 24, 2026

This release adds SCT-only dataset source selection by `dataset_id`, so you can
choose different source cohorts for cancer and non-cancer cells before SCT
simulation.

### SCT dataset_id source selection

This update lets you control where cancer and non-cancer cells come from during
SCT dataset generation.

- Added two optional SCT dataset parameters:
  - `cancer_cell_dataset_ids`
  - `non_cancer_cell_dataset_ids`
- Applied the split filtering rule on the merged scRNA-seq metadata using the
  major cell-type column:
  - rows with `cell_type == "Cancer Cells"` are filtered by
    `cancer_cell_dataset_ids`
  - all other rows are filtered by `non_cancer_cell_dataset_ids`
- Kept backward compatibility by falling back to `constants.sc_dataset_ids`
  when either new parameter is omitted.
- Kept the scope limited to SCT datasets only. Later Mixed simulations still
  use the SCT dataset produced earlier in the workflow, so they inherit this
  source selection automatically.
- Added validation so invalid `dataset_id` values raise a clear error, and so
  the new parameters cannot be used on Mixed datasets.

Relevant files:

- `src/simutme/workflow.py`
- `src/simutme/simulation/simulator.py`
- `src/simutme/simulation/simulator_sct.py`
- `src/config_example.yaml`

### Related spec

This spec note records the approved design for the new SCT source-selection
workflow.

- `docs/superpowers/specs/2026-07-24-sct-dataset-id-source-selection-design.md`

## July 19, 2026

This release updates the SCT post-imputation workflow and the nearest-neighbor
sampling implementation used during simulation.

### Sorted-bulk-guided SCT post-imputation

This update changes how `SimuTME` selects the sorted-bulk donor profile for SCT
post-imputation.

- Replaced random donor selection with Euclidean-nearest donor matching in TPM
  space within the mapped sorted-bulk cell type.
- Kept the existing `included` branch behavior:
  - `included == 1` still uses TPM-space averaging with `0.5 * SCT + 0.5 * bulk`.
  - `included == 0` still uses the zero-guided replacement workflow with
    `y_frac_threshold`.
- Clarified that after sorted-bulk-guided imputation, `SimuTME` updates the
  in-memory SCT reference path so later Mixed bulk RNA-seq simulation uses the
  newly imputed SCT dataset, not the original SCT dataset without imputation.
- Updated the SCT workflow documentation and configuration reference to describe
  nearest matched donor selection.

Relevant files:

- `src/simutme/sct_imputation.py`
- `README.md`
- `docs/workflow_sct.md`
- `docs/configuration_io.md`
- `src/config_example.yaml`

### Nearest-neighbor shared-memory sampling

This update makes the nearest-neighbor sampling path more efficient and removes
an import-time multiprocessing side effect.

- Removed the module-level `multiprocessing.set_start_method('spawn', force=True)`
  call from `nneighbors_shared_memory.py`.
- Moved the `spawn` start-method setup to the example entrypoint
  `src/main_example.py`.
- Reduced worker initialization overhead by unpickling `obs_df` directly from
  the shared-memory buffer.
- Sped up neighbor lookup by:
  - building a `cell_id -> matrix_index` map once per sampling call
  - using `np.argpartition(...)` for top-k selection
  - sorting only the selected neighbor subset by distance

Relevant files:

- `src/simutme/simulation/nneighbors_shared_memory.py`
- `src/main_example.py`

### Related specs

These spec notes record the approved design for today's changes.

- `docs/superpowers/specs/2026-07-19-sorted-bulk-nearest-match-design.md`
- `docs/superpowers/specs/2026-07-19-nneighbors-shared-memory-necessary-fixes.md`
