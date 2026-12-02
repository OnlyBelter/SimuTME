# Independent sampling seeds

## Goal

Give each newly generated SCT or serial Mixed dataset fresh, recorded random
streams for the sampling stages that currently use NumPy's global state. Let
users set a seed explicitly when they want to reproduce a dataset. This change
must not promise unique profiles or biologically independent datasets.

The affected stages are:

1. Segment cell-proportion generation in serial Mixed simulations.
2. Neighbor-anchor selection when creating SCT GEPs.
3. Selection of existing SCT GEPs for serial Mixed samples, including Mixed datasets using Dirichlet proportions.

## Seed configuration

Add two optional, nonnegative integer settings, each supported in `parameters`
and as a dataset-level override:

- `sct_sampling_seed`: master seed for generating new SCT samples.
- `mixed_serial_seed`: master seed for serial Mixed sampling.

Both default to `null`. For a new dataset, resolve `null` to a fresh seed
obtained from operating-system entropy. Record the effective seed and whether it
was automatic or configured before generating any profiles. An explicit value
must reproduce the same streams under the same inputs, settings, software, and
execution contract. Dataset-level values, including `null`, override global
values.

Derive distinct, versioned random streams from the applicable master seed:

- SCT neighbor selection, including anchor, subtype, and other choices made as
  part of neighbor sampling.
- Serial Mixed segment proportions.
- Serial Mixed selection of SCT GEPs.

The two Mixed streams must not consume one another's random state. The SCT
stream must not change existing `n_base_seed` semantics: it still controls only
the per-profile averaging-depth assignments when `n_base_values` is used.

Existing `dirichlet_sampling_seed` behavior remains unchanged. In particular,
an explicitly configured Dirichlet seed continues to reproduce fraction draws;
`mixed_serial_seed` controls SCT selection, not those fractions. The existing
parallel `mixed_candidate_seed`, parallel batch streams, and parallel checkpoint
format remain unchanged.

## Reproducibility and resume

Persist seed provenance atomically in dataset-local metadata before producing
new sample artifacts. Record the master seed, whether it was generated or
configured, the stream derivation version, and the settings needed to validate
resume compatibility. Include effective seeds in the SCT metadata and Mixed
summary when new datasets finish, and report them in logs.

Serial Mixed streams must be derived independently for each committed candidate
batch from the master seed, batch index, and a stable stream identifier.
For segment sampling, resuming at the next committed batch must reproduce the
same samples as an uninterrupted run under the same inputs and settings.
Existing consistency checks must reject incomplete or mismatched intermediate
files rather than silently combine them.

For serial Dirichlet sampling with an explicit `dirichlet_sampling_seed`,
advance or restore its separate fraction generator through already committed
batches on resume, without changing the draws from an uninterrupted run. When
the Dirichlet seed is `null`, its existing global-state behavior remains
unchanged; only SCT selection is controlled by `mixed_serial_seed`, and a full
interrupted run is not guaranteed to reproduce an uninterrupted run.

SCT neighbor randomness must be derived from stable per-profile task identities
and the SCT master seed, not from process scheduling or Python's randomized
`hash()`. Identical configured seeds and inputs must produce the same SCT
choices across supported chunking and worker counts. Use identities that don't
depend on the dataset name so an explicitly seeded run can be reproduced under
a fresh name. Resume must preserve choices for remaining tasks and agree with
an uninterrupted run at completed chunk boundaries.

The implementation must cover both the all-cell neighbor path and the
precomputed-neighbor worker path, including supported subtype restrictions and
the two-half-anchor scheme. Preserve the existing selection rules and thread
control; only the source of randomness changes.

## Existing outputs and failures

A completed existing dataset is reused under the current workflow rules. Do not
generate a new seed, modify its artifacts, or claim a seed was used for that
historical run. A new name or output location is required for a fresh run.

For an incomplete legacy dataset with sample artifacts but no seed provenance,
stop with a clear error and retain all existing files. Instruct the user to use
a fresh target or explicitly manage the old artifacts. Likewise, reject an
explicit seed or input setting that conflicts with recorded partial-run
metadata. Do not silently delete or overwrite output.

Seed metadata alone does not guarantee reproducibility if inputs, code,
dependencies, or numerical execution change. Different seeds can still select
the same SCT profiles or generate overlapping samples.

## Verification

Add focused tests that verify:

- Fresh serial Mixed datasets get recorded, distinct automatic seeds.
- Explicit serial seeds reproduce segment proportions and selected SCT GEPs
  across fresh dataset names; different seeds change the generated streams.
- Dirichlet fraction seeds retain their existing behavior while Mixed SCT
  selection uses its separate stream; explicitly seeded Dirichlet runs also
  resume with the same fraction sequence as an uninterrupted run.
- Explicit SCT seeds reproduce neighbor selections across supported worker
  counts, chunk boundaries, and neighbor implementations.
- Resuming from completed Mixed batches or SCT chunks matches an uninterrupted
  run, and mismatched or seedless legacy partial artifacts fail without deletion.
- Completed legacy outputs remain reusable without fabricated seed metadata.
- Existing parallel seeded-generation behavior remains unchanged.

Update the configuration reference, SCT and Mixed workflow documentation, and
example configuration to describe the new settings, automatic seed recording,
resume rules, and the distinction between fresh and reused outputs.
