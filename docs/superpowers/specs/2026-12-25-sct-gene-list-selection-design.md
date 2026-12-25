# SCT gene-list selection and explicit Mixed references

## Summary

This design adds an optional post-generation gene-list selection step for
single-cell-type gene expression profile (`SCT`) datasets. The step compares
TCGA bulk TPM profiles across cancer types with pure-cell-type `sctGEP`
profiles, selects a preset gene list using the existing convex-envelope
screening workflow, and renormalizes each SCT profile over the selected genes.

The raw generated SCT file remains unchanged. Each selected and renormalized
SCT is written as a separate derived version. A downstream Mixed dataset names
the exact version it consumes through `sct_reference.version`.

The workflow uses only the pure-cell-type SCT profiles and TCGA samples. It
does not generate additional mixed bulk datasets to select genes.

## Goals

- Let each SCT dataset opt into gene-list selection or retain the current
  behavior without changes.
- Support the `conservative`, `balanced`, and `strict` screening presets.
- Apply selection and renormalization once per SCT preset and reuse the
  resulting artifact across any number of Mixed datasets.
- Preserve the raw SCT artifact and its current `original` version.
- Make the selected SCT version explicit in each Mixed dataset configuration.
- Keep the output gene list, normalization, and selection metadata auditable.

## Non-goals

- Change the existing mixed-bulk gene filtering or GEP acceptance workflow.
- Infer new marker genes or change marker definitions.
- Generate additional mixed bulk datasets to estimate the screening gene list.
- Replace the existing `original` or `sorted_bulk_imputed` SCT versions.
- Change gene-selection preset thresholds as part of this integration.

## Configuration

The SCT dataset definition gains one optional field. Its default is `null`,
which disables selection and preserves current outputs.

```yaml
datasets:
  SCT_N10K_pan_cancer:
    dataset_type: "SCT"
    gene_list_selection: "balanced"
```

The accepted values are `null`, `conservative`, `balanced`, and `strict`.
Values are validated during configuration loading or SCT workflow preflight.
Any other value raises a `ValueError` that names the SCT dataset and accepted
choices.

Each Mixed dataset explicitly references the generated preset version:

```yaml
  Mixed_N150K_pan_cancer:
    dataset_type: "Mixed"
    sct_reference:
      source_type: "generated_dataset"
      dataset_name: "SCT_N10K_pan_cancer"
      version: "gene_list_balanced"
```

The generated versions are named `gene_list_conservative`,
`gene_list_balanced`, and `gene_list_strict`. A Mixed dataset can reference only
a version that the upstream SCT dataset generated. Requesting a version that
was not enabled or whose output is missing raises an actionable error.

When selection is disabled, `original` and `sorted_bulk_imputed` keep their
current meanings. When selection is enabled, those meanings also remain
unchanged: `original` is the raw SCT, and `sorted_bulk_imputed` is its existing
imputed counterpart.

## Screening method

The screening implementation brings the existing TCGA-versus-SCT
convex-envelope workflow and its three named presets into the SimuTME package.
It treats each SCT row as a pure-cell-type profile. Any non-negative mixture of
the pure-cell-type profiles must lie within their gene-wise expression envelope
after both datasets are renormalized over the current candidate gene set.

The screening logic belongs in a focused module such as
`src/simutme/simulation/gene_list_selection.py`. It must use SimuTME's configured
TCGA expression and cancer-type paths and the package marker list; it must not
import code from `VAEDecon_example` or rely on a remote H20 path.

The TCGA expression input follows the existing GEP-filtering reference
resolution order: use the SCT dataset's `gep_filtering_reference_file` override
when present, otherwise use `paths.gep_filtering_reference_file`, and fall back
to `paths.tcga_merged_tpm_file_path` when the optional GEP reference is unset.
For example, the supplied training configuration sets
`paths.gep_filtering_reference_file: "./datasets/TCGA/tpm/merged_tpm.csv"`.
That path currently exists at
`SimuTME_example/datasets/TCGA/tpm/merged_tpm.csv`; the associated cancer-type
map is `paths.tcga2cancer_type_file_path`, configured as
`./datasets/TCGA/tpm/tcga_sample_id2cancer_type.csv`.

When an SCT dataset enables selection, SimuTME must resolve these paths using
the same relative-to-working-directory behavior as the CLI and validate them
before starting the SCT post-step. It must check that both files exist and are
readable, the TPM matrix has sample IDs and gene-symbol columns with usable
numeric values, the cancer-type map has a `cancer_type` column, and the inputs
share at least one gene with the generated SCT. Missing or invalid inputs must
fail with the resolved path and a specific validation message. The code must
not silently switch to a different TCGA file when an explicitly configured
`gep_filtering_reference_file` is invalid.

The screening process follows these steps:

1. Intersect the TCGA genes and SCT genes to form the shared input space.
   Identify protected markers that are present in this shared space. Apply the
   established Tier 1 technical platform blacklist before the first
   normalization.
2. Convert SCT `log2(CPM + 1)` values back to linear CPM. Keep TCGA values in
   linear TPM.
3. For the selected preset, iteratively renormalize each TCGA sample and SCT
   profile to `1e6` over the active genes, compute cancer-type and cell-type
   summaries, and remove genes that meet that preset's Tier 2–4 criteria.
4. Repeat until the active gene set stops changing or the configured iteration
   safeguard is reached. If the set does not converge, fail clearly rather than
   silently writing a partial result.
5. Protect the current `DEFAULT_OUTPUT_MARKER_GENE_LIST` from abnormal-shift
   removal, except for the existing rule that permits removal when a gene is
   unexpressed in both datasets.

The preset definitions preserve the screening workflow's established
thresholds. `conservative` uses a `2.0` log2 pan-cancer envelope excess across
at least half of the cancer cohorts, a `3.0` log2 cancer-specific q95 excess,
and the less restrictive high-TPM cap. `balanced` uses `1.5` and `2.0` log2
envelope excess thresholds with a moderate high-TPM cap. `strict` uses a `1.2`
log2 pan-cancer threshold across fewer cancer cohorts and a `1.25` log2
cancer-specific q95 excess. The exact values and all Tier 2 cutoffs must be
centralized in the preset definitions and recorded in output metadata.

The screening uses TCGA cancer-type labels from
`paths.tcga2cancer_type_file_path` and resolves the expression reference using
the same precedence as Mixed GEP filtering: an SCT dataset-level
`gep_filtering_reference_file`, then global
`paths.gep_filtering_reference_file`, then
`paths.tcga_merged_tpm_file_path`. It does not require a predicted
cell-proportion file.

## SCT post-processing and output versions

The post-step runs after the raw SCT file has been generated or found in cache,
and before the workflow registers outputs for subsequent Mixed datasets.
Selection never edits the raw file in place.

For each selected preset, SimuTME writes a sibling AnnData file with a
preset-specific suffix and registers it under the matching version key, such
as `gene_list_balanced`. The derived file preserves SCT sample identifiers,
`obs` annotations, and the selected genes' `var` annotations.

Renormalization occurs in linear space for every SCT profile:

1. Recover linear CPM using `max(2**X - 1, 0)`.
2. Subset the profile to the selected gene list.
3. Renormalize the selected expression values to `1e6` CPM.
4. Store `log2(CPM + 1)` as the derived AnnData `X`.

If an SCT profile has no positive expression across the selected genes,
selection fails with the affected sample identifiers. SimuTME does not silently
write a profile that could not be normalized.

The selected artifact includes a gene-list file and metadata recording the
source SCT path, source file identity, preset, screening thresholds, selected
gene order, normalization definition, and output path. Re-running the same
configuration reuses a matching artifact. If the source or preset metadata
does not match, SimuTME rebuilds the derived artifact without changing the raw
SCT.

## Sorted-bulk imputation interaction

Selection precedes sorted-bulk imputation so the imputer sees the same selected
feature space that the Mixed dataset will consume. The existing raw
`sorted_bulk_imputed` version remains available. When imputation is enabled for
an SCT dataset with selection, SimuTME also registers a combined
`gene_list_<preset>_sorted_bulk_imputed` version. The Mixed config must name
that combined version to consume both operations.

Sample-diversity analysis runs on the final active SCT artifact: the selected
version when selection is enabled, otherwise the current original or imputed
version.

## Mixed reference resolution

`_generated_sct_outputs` stores each available SCT artifact by explicit
version. The Mixed reference resolver accepts the three gene-list version
names, plus their selected-and-imputed forms when those artifacts were
generated. It checks that:

- The referenced upstream dataset is an SCT dataset and appears before the
  Mixed dataset in YAML order.
- The requested version was generated for that SCT dataset.
- The derived file exists and its screening metadata matches the request.

Direct-path references are unchanged. Existing `original` and
`sorted_bulk_imputed` references retain their current behavior.

Statistics-only registration computes the same deterministic derived paths and
registers only artifacts that exist. It does not generate or silently substitute
a missing selected SCT version.

## Error handling and compatibility

- Omitting `gene_list_selection` or setting it to `null` preserves all current
  SCT and Mixed behavior.
- Unknown preset values fail during configuration validation.
- An unavailable Mixed version fails with the SCT dataset name, requested
  version, and available versions.
- Missing TCGA input files, missing required columns, no shared genes, invalid
  gene lists, non-finite expression values, or zero selected-expression rows
  fail before Mixed simulation begins.
- The source SCT remains available as `original` after selection succeeds or
  fails.

## Testing

Unit and workflow tests must verify the following behavior:

- `gene_list_selection` accepts only `null`, `conservative`, `balanced`, or
  `strict`; omitted configuration defaults to `null`.
- A small synthetic TCGA/SCT fixture selects the expected genes for each
  preset and converges deterministically.
- Every derived SCT preserves observation order and annotations, contains only
  selected variables in deterministic order, and has row sums of `1e6` in
  recovered linear CPM within numerical tolerance.
- Protected markers remain in derived outputs when they are present in both
  source datasets and are not unexpressed in both.
- Raw SCT files and the `original` version remain unchanged.
- Mixed resolution accepts generated preset versions and rejects ungenerated
  versions with a useful error.
- Existing behavior remains unchanged when selection is disabled.
- Sorted-bulk imputation can consume a selected SCT and registers the combined
  version without replacing existing raw-imputed output semantics.
- The end-to-end workflow runs SCT post-processing before the next Mixed
  dataset and records the exact derived version in logs and metadata.

## Acceptance criteria

- A user can select any of the three presets under an SCT dataset.
- The selected SCT artifact is generated and renormalized before subsequent
  Mixed datasets run.
- The raw SCT artifact is preserved.
- Each Mixed dataset explicitly selects its SCT artifact through
  `sct_reference.version`.
- Existing configurations without the new setting pass unchanged.
- The focused SCT-version, configuration-validation, and Mixed-reference tests
  pass.
