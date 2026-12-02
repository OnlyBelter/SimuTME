# Refresh the test-set simulation configuration

Update the test-set configuration using the current training configuration as
a reference while preserving the existing test dataset definitions.

## Configuration

For each SCT dataset, set `n_base_values` to `[30, 50, 65, 80, 100]`, use
`n_base_seed: 42`, disable sorted-bulk imputation, keep all eligible cells,
and select `DC` and `CD4 T` subtypes with `"auto"`. Keep the existing
`single_anchor` and `none` sampling settings.

Switch every generated Mixed SCT reference to `version: "original"`. Update
the TCGA paths to the current `datasets/TCGA/tpm` locations. Preserve dataset
names, sample counts, cell sources, Mixed sampling methods, filtering switches,
and predicted cell-proportion file settings.

## Verification

Parse the YAML with the current package, verify each SCT and Mixed reference,
and check the resolved n-base and subtype settings without starting simulation.
Check that required input paths exist when available locally.
