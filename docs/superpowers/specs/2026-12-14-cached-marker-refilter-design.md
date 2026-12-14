# Refilter Cached Mixed Profiles for Marker Retention

## Goal

Allow the existing Mixed workflow and unchanged YAML configuration to refresh
the post-GEP gene-quantile output after `DEFAULT_OUTPUT_MARKER_GENE_LIST`
changes, while reusing the already accepted Mixed H5AD and preserving its
samples and cell fractions.

This is a cache-compatibility path for output-only marker changes. It must not
weaken validation for changes to generation, GEP acceptance, reference data,
or the fixed gene list.

## User Workflow

Use the same configuration file and command as the original simulation.

- If the accepted Mixed H5AD and its post-quantile filtered H5AD both exist,
  leave the completed artifacts unchanged and skip post-quantile filtering.
- To request a rebuild, remove only the post-quantile filtered H5AD named by
  `filtered_bulk_gep_file` in `mixed_dataset_summary.json`, then rerun the
  same configuration.
- The workflow archives the old post-filter gene list, metadata, PCA products,
  and summary before rebuilding. The accepted Mixed H5AD, cell fractions,
  generation caches, and primary filtering metadata are not modified.

No new YAML fields, command-line flags, or dataset names are required.

## Reuse Eligibility

The workflow may reuse an accepted H5AD when its saved filtering identity and
the current identity differ only in generation provenance and/or
`always_keep_output_marker_genes`. Generation settings, including seeds, do
not affect post-GEP filtering and are not regenerated. All filtering identity
fields must match exactly, including reference identity, GEP-filtering
settings, and fixed gene-list hash.
The saved summary's gene-filtering type and filtered-output path must match.
When the filtered H5AD is removed, the current `gene_filtering_quantile_range`
is used, so the range may be changed in the same way as a normal post-GEP
quantile rebuild.

Before re-filtering:

1. Read the saved `fixed_filtering_gene_list.csv`.
2. Require its ordered genes to equal the accepted H5AD `var_names`.
3. Require the current fixed gene list to have the same ordered genes.
4. Require every requested output-retained marker to occur in that fixed list
   and accepted H5AD. Report missing markers and stop; never add genes outside
   G or silently omit a requested marker.
5. Require accepted sample IDs and order to match the corresponding cell
   fraction rows.

Any failed check, or any filtering-identity difference beyond the output-marker
set, fails with an actionable error and does not start Mixed candidate
generation. Generation differences are ignored for this post-GEP operation.

## Refilter Stage

Reuse the existing post-GEP gene-quantile selector and normalization path.
The selector compares the configured middle quantile of the accepted Mixed
profiles against the lower and upper quantiles from the resolved reference.
The final set is the union of passing genes and the available protected output
markers, ordered as in the fixed gene list G.

Write the filtered H5AD and its metadata using the existing combined-mode
filenames. Preserve accepted sample IDs, order, cell fractions, and observation
metadata. As in the normal post-quantile workflow, renormalize each output
sample over the final genes to 1,000,000 in linear expression and store
`log2(TPM + 1)`. The accepted primary H5AD and all generation artifacts remain
unchanged.

If the filtered H5AD already exists, skip the post-quantile rebuild without
overwriting it. If it has been removed, archive the stale post-filter
derivatives using the existing `post_gep_quantile_backups` rebuild mechanism,
then write a fresh filtered H5AD at the same configured output path, gene list,
artifact metadata, and refreshed summary. Keep `filtering_metadata.json` as
immutable provenance for the original generation identity; record that source
generation identity and the current protected-marker set in the new post-filter
artifact metadata and summary.

## Scope Boundaries

- Do not regenerate accepted Mixed samples or cell fractions.
- Do not change the fixed GEP-filtering feature set or acceptance behavior.
- Do not silently reuse an accepted H5AD if the fixed gene order changed.
- Do not silently regenerate data when cached identity validation fails.
- Preserve existing behavior for fresh simulations and exact-identity cache
  hits.

## Validation

Tests must verify:

- Differences limited to generation provenance and output-marker retention
  with an unchanged ordered G are reusable.
- Any other filtering identity difference fails before candidate generation;
  generation differences are ignored for this post-GEP operation.
- Removing the filtered H5AD permits the current quantile range to be applied;
  leaving it in place skips the post-filter step without overwriting it.
- All 83 requested output markers are checked against the accepted H5AD and
  fixed gene list; missing markers produce an explicit failure.
- The cached rebuild retains sample IDs, order, observation metadata, and
  cell fractions, while leaving the accepted H5AD bytes unchanged.
- Newly protected markers are included in the post-filter gene list even when
  they fail the quantile criterion, and no gene outside G is included.
- The filtered H5AD is renormalized over its output genes and has the expected
  `log2(TPM + 1)` values.
- An existing filtered H5AD is skipped and not overwritten; removing it causes
  stale post-filter derivatives to be archived and the filter to rerun.
- Exact-identity completed runs and fresh generation retain their current
  behavior.
- The nine supplied fixed gene-list artifacts each contain 14,224 genes and
  all 83 configured output markers.

The nine persisted gene-list CSVs are available for local verification. The
corresponding accepted H5ADs are not present in this workspace, so end-to-end
reuse will be tested with synthetic accepted H5AD fixtures and must also be
verified on the simulation host.
