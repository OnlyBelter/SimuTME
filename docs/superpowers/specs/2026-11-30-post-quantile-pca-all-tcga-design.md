# Post-quantile PCA with all TCGA samples

## Purpose

For new Mixed simulations, fit the post-GEP gene-quantile comparison PCA on
the filtered simulated dataset and the full TCGA comparison reference. Show
the selected filtering cohort separately from other TCGA samples. This is a
diagnostic plot; it does not change the simulation or filtering.

## PCA and display

Use the post-quantile gene list and the existing normalization for both
filtered simulated samples and the complete TCGA reference. Preserve the
existing PCA method selection, batch size, seed, and explicit
`n_sample_for_pca` settings. When no sample count is configured, use all
simulated samples as before.

When `filtering_ref_types` selects one or more cancer types, show three
labeled groups: simulated samples, the selected TCGA cohort, and other TCGA
samples. Group multiple selected cancer types together and identify them in
the label. Derive membership from the resolved filtering reference sample
IDs, and ensure that all of those IDs exist in the full reference. When no
cancer types are selected, show simulated samples and one TCGA group.

Apply this behavior to both standard and IncrementalPCA comparison paths.
The pre-quantile comparison PCA remains unchanged.

## Compatibility

Use distinct post-quantile PCA artifact names and cache identities for the
full-reference model. Do not reuse or overwrite an older selected-reference
PCA model as if it contained all TCGA samples. Keep existing completed
datasets and their artifacts untouched; do not initiate a refit of existing
datasets. An already running process continues with its loaded code.

Retain the selected TCGA cohort for GEP filtering, post-GEP gene-quantile
selection, and other existing filtering behavior. The summary records the
new post-quantile PCA output paths as it does for current PCA outputs.

## Verification

Test standard and IncrementalPCA paths with a selected cohort and additional
TCGA types. Verify that the complete reference participates in the fit,
selected and other TCGA sample IDs are plotted in the correct groups, and
explicit sample counts remain respected. Test the unselected and multiple
selected-type cases and existing-cache handling. Confirm that GEP filtering,
gene selection, and the pre-quantile PCA are unchanged. Update the Mixed
workflow and configuration documentation.
