# Record the reference variance threshold in mixed dataset summaries

New mixed dataset summaries record the resolved reference variance threshold
alongside the existing gene-filtering settings.

## Design

The summary builder writes `gene_filtering_reference_variance_threshold` from
`ResolvedGeneFilteringParams.reference_variance_threshold`. This preserves
dataset overrides, global defaults, numeric thresholds, and explicit `null`
values. The field records the resolved configuration, not whether the threshold
was applied.

Reference-variance screening occurs before simulation when the threshold is
not `null` and either gene filtering or GEP filtering is enabled. It is
independent of the post-simulation gene quantile-range filter.

The change does not modify filtering, validation, caching, or existing
datasets.

## Verification

Tests check that a new simulation records a numeric threshold and that the
summary records `null` when the resolved threshold is disabled. Tests also
cover the resolved global default and dataset override behavior.
