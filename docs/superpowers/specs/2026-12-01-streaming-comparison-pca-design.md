# Stream large comparison PCA analyses

Large Mixed-versus-TCGA comparison plots use a streamed randomized PCA to
reduce the cost of computing a small number of components. This affects
comparison plots only, not the PCA used for GEP filtering or the simulated
dataset.

## Behavior

For comparison fits with more than 50,000 simulated samples, the default uses
all selected simulated samples and the complete comparison reference. It
reads input in batches, computes a centered randomized low-rank approximation
with a fixed seed and power iterations, and projects every selected sample.
The approximation can change components and explained variances, especially
when eigenvalues are close. Smaller fits retain their current behavior.

The native numerical thread count defaults to four during comparison PCA and
is configurable. Log the selected solver, thread count, pass, and progress.
An explicit solver setting retains the existing IncrementalPCA option.

Use distinct artifact directories and metadata identities for the randomized
solver. Preserve prior artifacts and their cache validation, sample IDs,
gene order, reference labels, model loadings, and summary links.

## Verification

Compare the randomized subspace, explained variances, and projections with
exact PCA on reproducible synthetic data, accounting for component signs.
Test clustered spectra without claiming identical individual axes. Verify
reproducibility, bounded batch reads, all-sample coverage, thread limits,
configuration validation, cache isolation, and both pre- and post-quantile
comparison paths. Benchmark a representative matrix against the existing
incremental implementation and report the dimensions and thread counts.
