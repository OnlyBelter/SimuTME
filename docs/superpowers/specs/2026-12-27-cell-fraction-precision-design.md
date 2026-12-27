# Preserve normalized cell-fraction precision

Mixed QC rejects some pan-cancer outputs because sampled cell fractions are
rounded to four decimal places after normalization. Remove that rounding so
the generated mixtures and persisted fractions retain valid compositions. Keep
the QC sum-to-one tolerance unchanged.

## Evidence and cause

Each fraction sampler normalizes its output and then rounds each component to
four decimal places. For continuous Dirichlet and sparse samples, independent
rounding changes row totals. The failed H20 files contain 16 fraction columns
with row sums from `0.9996` to `1.0004`; QC allows only `1e-4`.

The completed LGG, LIHC, and HNSC targets use segment sampling. That method
divides integer fragments totaling 10,000, so each fraction is already a
multiple of `0.0001`; rounding preserves its row sum. Their persisted sums are
within floating-point precision of one.

## Change

Remove four-decimal rounding from the DataFrame return points in segment,
seg-random, uniform-random, Dirichlet, and sparse fraction samplers. Do not
change the random draws, sampling seeds, or other sampling rules. Keep
`QC_FRACTION_TOLERANCE` at `1e-4`.

The existing CSV writer uses six significant digits. A 50,000-row probe with
16 cell types stayed within `2.2e-6` of one after writing and reading the
fractions, which remains inside the QC tolerance.

Rounding to six decimal places would also pass for 16 cell types: its
worst-case row-sum error is `8e-6`. However, that bound grows with the number
of cell types and still perturbs the composition. Keep full precision instead.

## Regression coverage

Test all five sampling methods with 16 cell types. Assert that generated row
sums remain one within the QC tolerance after CSV serialization and reload.
Retain the existing deterministic-seed and sampler-specific tests.

## Existing outputs

The failed 50K sparse and 200K Dirichlet outputs contain fractions rounded by
the old code. Rerunning QC alone will continue to fail on those sidecars.
Regenerate those targets with the fix to produce consistent expression and
fraction artifacts. Existing segment-based LGG, LIHC, and HNSC outputs do not
need regeneration for this issue.
