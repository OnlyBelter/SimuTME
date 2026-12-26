# Mixed QC, Gene Audit, And Artifact Lifecycle

## Goal

Make SimuTME's SCT-to-Mixed workflow produce reproducible quality evidence,
explain gene-list exclusions, and provide a stable artifact handoff while
reducing successful-run staging storage. This design preserves existing
simulation and gene-selection thresholds unless a user explicitly configures
additional protected genes or QC warning thresholds.

## Scope

1. Generate an advisory, quantitative QC report for each completed Mixed
   dataset. Data-integrity failures remain hard errors; biological QC metrics
   do not block a run in the initial release.
2. Extend SCT gene-selection auditing with the evidence and iteration that
   caused each gene decision, and summarize excluded high-expression and
   high-pathway-coverage genes.
3. Make sample-diversity outputs identify the exact SCT artifact and gene space
   used, and optionally calculate diversity over configured public gene sets.
4. Publish a versioned `dataset_manifest.json` for SCT and Mixed datasets.
5. Remove generation staging files only after successful artifact validation,
   QC generation, and atomic manifest publication. Preserve intermediates on
   failures and allow users to retain them on successful runs.

The manifest is produced by SimuTME only. Reading the manifest directly from
VAEDecon is a future integration and is not part of this change.

## 1. Mixed QC Report

### Inputs And Timing

Run QC after generation and all configured post-GEP filtering are complete.
Use the final Mixed H5AD that would be handed downstream: the filtered H5AD
when post-GEP filtering produced one, otherwise the accepted primary H5AD.
Use the cell-fraction table aligned by sample ID. Resolve the reference using
the existing GEP-filtering/gene-filtering reference precedence and apply the
configured cancer-type subset.

Every expression comparison uses the exact ordered genes in the final H5AD.
Renormalize both simulated and reference expression to 1e6 CPM over those
genes, then compare in log2(CPM + 1) space. For pan-cancer references,
balance reference contribution by cancer type so large TCGA cohorts do not
dominate the reference mean. When an explicit cancer subset is selected,
report metrics for each cancer type and for the selected reference aggregate.

### Metrics

- Candidate acceptance: report overall accepted/input counts and rates for
  every available filtering stage, with each denominator named explicitly.
  Also report exported sample count after caps/truncation; do not conflate it
  with candidate acceptance.
- Gene-mean alignment: Pearson correlation of per-gene means, mean absolute
  difference (MAE), and fraction of genes with absolute mean difference
  greater than 1 log2 unit.
- Cell fractions: per-cell-type summaries and Cancer Cells quantiles, plus the
  final fraction of samples below 1%, 5%, and 10% Cancer Cells.
- Balanced 2D-PCA separability: equal-size simulated/reference sampling with
  a recorded random seed and counts. Evaluate a logistic classifier using
  held-out folds and a PCA(2) + logistic-regression pipeline so evaluation
  samples do not fit their own PCA/classifier. For pan-cancer references,
  balance cancer types before the class balancing step.
- Integrity checks: sample IDs/counts align across H5AD and fraction table;
  sample and gene labels are unique and ordered as declared; expression and
  fractions are finite; fractions are within valid bounds and sum to one
  within tolerance.

### Outputs And Status

Write a machine-readable `mixed_qc_report.json` and compact tabular
`mixed_qc_gene_metrics.csv` in the Mixed result directory. Include report
schema version, input identities, reference subset, gene-list hash, sample
counts, normalization, sampling seed, all metrics, and integrity results.
Link both files from the Mixed summary and manifest.

Initial biological status is `review_required` because universal thresholds
for correlation, MAE, AUC, and low-purity share have not been established.
Optional user-configured thresholds may produce per-metric `warn` flags but
must not prevent completion or staging cleanup in this release. Structural
integrity failures stop completion and preserve intermediates.

## 2. Gene-Selection Audit And Sample Diversity

### Gene-Selection Audit

Keep the existing preset thresholds, reason precedence, and selected gene
behavior. For each decision, record the iteration, every criterion triggered
in that iteration, the evidence values used at that point, the primary reason,
and whether the gene was protected/rescued. Blacklisted genes must state that
they were excluded before expression screening and that screening metrics are
not applicable, rather than appearing to have zero-valued evidence.

The existing default protected marker list remains mandatory. Add an optional
user-defined protected-gene list. Any protected gene present in the SCT and
reference universe is retained regardless of screening reason; requested
protected genes absent from the shared universe are reported as unavailable.
Protected genes are excluded from removal Top-N lists.

Accept one shared, named mapping of public gene-set names to local GMT files.
Configure it once as `paths.public_gene_set_files`; use these same GMT files
for the audit and sample-diversity analysis. The optional
`gene_list_selection_audit_top_n` defaults to 50. Emit one removed-gene table
ranked by maximum TCGA mean TPM and a separate pathway-membership Top-N table
for each named GMT, so larger catalogs do not dominate smaller ones. Include
exclusion reason, decision iteration, expression evidence, protected state,
pathway-membership count, and pathway names. Break ties deterministically by
gene symbol. These tables are diagnostic only; they do not automatically
rescue genes or change selection.

Bump the selector/audit cache identity so an old cached H5AD cannot cause an
old-format audit to be treated as current.

### Sample-Diversity Gene-Space Identity

Keep the existing sample-diversity mode as the primary analysis. For each
configured public gene set, optionally compute a separate distance analysis
using its intersection with the SCT genes. Record SCT artifact version,
named gene set, input path, selected-gene count, ordered-gene hash, and
distance metric in `config_used.yaml` and every distance row.

Multi-dataset comparisons require matching gene-space hashes and distance
metrics. Inputs with different hashes must be rejected or reported in
separate groups; their distances are not pooled as if directly comparable.
The current gene mode, including HVG, remains available and is explicitly
identified in results.

## 3. Manifest And Staging Lifecycle

### Manifest Contract

Publish `dataset_manifest.json` in each SCT or Mixed dataset result directory
with a schema version, dataset identity/type, SimuTME version, completion
status, scientific configuration identity, normalization/expression-space
definition, ordered cell types, sample and gene counts, and ordered gene/sample
identity hashes.

Represent outputs by semantic role rather than filename convention. SCT
manifests list each available version (`original`, selected gene-list
versions, and imputed variants) with path, format, shape, and gene identity.
Mixed manifests list primary and post-GEP-filtered bulk artifacts, cell
fractions, sampled-SCT-cell mapping, gene lists, summary, QC report, and the
exact upstream SCT dataset name/version/path used.

Use paths relative to the configured output root where possible, and record
file size and format. Avoid hashing every byte of multi-gigabyte H5AD files;
reuse existing generation/filtering identities and ordered gene/sample
hashes. Write manifests atomically. Mark artifact status `complete` only after
all declared required artifacts and integrity checks pass. Advisory biological
QC may have `review_required` status while the dataset artifacts remain
complete.

### Safe Cleanup

Default to removing only large generation staging files and their
generation-only parallel checkpoint after final outputs, summaries, QC, and
manifest validate and the manifest is atomically published. Preserve final
H5ADs, cell-fraction tables, sampled-cell mappings, seed metadata, gene lists,
selection/filtering audits, and filtering provenance.

Add `keep_intermediates` with a dataset override and global default of false.
When true, retain successful-run staging and checkpoint files. On any
generation, post-processing, QC, or manifest error, do not clean staging.

Change parallel Mixed cache validation so a completed artifact is validated
from its final H5AD, aligned fractions/mapping, filtering metadata, and
completion manifest. It must not require staging or a generation checkpoint
after a successful cleanup. Incomplete runs continue to use the current
checkpoint/staging resume validation.

## 4. Compatibility And Failure Handling

- Existing YAML remains valid; new gene-set lists and `keep_intermediates` are
  optional.
- Existing explicit VAEDecon paths remain the supported handoff in this
  release. The manifest is designed to support a later consumer.
- Completed old datasets without a manifest may be reused under existing
  validation rules but are not advertised as manifest-verified; provide a
  clear migration/recompute behavior rather than silently fabricating
  provenance.
- No staging or generated data is deleted before completion metadata is
  durable.
- If a configured GMT is missing, malformed, or has no overlap with the SCT
  universe, fail that requested gene-set analysis with a specific diagnostic;
  do not change the main SCT/Mixed gene set.

## 5. Verification

- QC tests cover same-gene-set CPM normalization, balanced reference sampling,
  held-out AUC determinism, cancer-fraction thresholds, explicit denominators,
  alignment checks, and warning-only biological status.
- Gene-audit tests cover iterative decision evidence, reason precedence,
  protected-marker/custom-gene retention, unavailable protected genes, GMT
  membership ranking, and cache invalidation.
- Sample-diversity tests cover artifact-version/gene-hash reporting,
  configured GMT intersections, and rejection/separation of mismatched
  feature-space comparisons.
- Manifest tests cover schema, semantic roles, ordered identities, atomic
  publication, and incomplete/artifact-invalid states.
- Lifecycle tests cover successful default staging cleanup, opt-in retention,
  preservation on each failure point, and parallel cache reuse after staging
  cleanup.
- Run the focused Mixed/QC, gene-selection, sample-diversity, and parallel
  resume suites, followed by the complete SimuTME suite.
