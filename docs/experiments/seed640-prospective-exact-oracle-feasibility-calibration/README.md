# Seed 640 exact-oracle feasibility calibration

This registration authorizes only a 20-state feasibility calibration after the
registration PR is independently reviewed and merged by `useruby`. It does not
authorize the complete 512-state exact-oracle workload.

## Frozen cohort and provenance

`docs/data/seed640-prospective-exact-oracle-feasibility-calibration/calibration-cohort.json`
contains the 20 selected Seed 636 population rows, including canonical state,
identities, provenance, legal actions, and the specified zero-based population
index. Selection is model- and oracle-independent. The indices are fixed in both
the registration and runner; the runner reconstructs the cohort from the
authenticated Seed 636 archive before opening the native probe. Seed 636's
primary population and all Seed 639 records are inputs only and remain
unchanged.

`preparation-readiness-v2.json` records the local provenance and operational
checks performed without launching the native probe or querying a tablebase.
The independent preliminary C++/canonical-Python rules audit was accepted before
this registration preparation. The calibration implementation still checks
source, executable, tablebase, upstream evidence, and cohort identities before
any native query.

## Execution after owner merge

After merge, prepare an immutable freeze specification from the merge commit.
Bind the exact runtime, compiler, device/platform, command, output paths, one
worker, 24-hour wall and CPU limits, a 16-GiB address-space limit, and minimum
free disk space from the registration. Measured peak RSS must also remain below
the registered 16-GiB hardware limit. Freeze only through the domain entry
point, which verifies that the source is the owner-merged registration commit:

```text
python -m ml.alphazero_lite.seed640_exact_oracle_calibration freeze \
  --worktree <experiment-worktree> --spec <frozen-attempt-spec.json>
```

Then pass its returned attempt path and manifest digest to
`experiment_lifecycle run`. Declare both `authorization.json` and the
`calibration-output` directory as outputs, publishing the authorization receipt
and `calibration-output/results.json`. The frozen command is:

```text
python -m ml.alphazero_lite.seed640_exact_oracle_calibration run \
  --attempt-dir <lifecycle-attempt-directory>
```

Launch it only through `experiment_lifecycle run`. The entry point independently
checks owner-merged GitHub PR metadata and protocol blobs before compiling or
querying. It queries each legal root action for the 20 registered roots with the
Seed 559 executable, then repeats them with a separately rebuilt binary. The
independent verifier rebuilds and re-queries those same 20 roots, reconstructs
selection from the Seed 636 archive, and checks complete action maps, integer
margins, exact optimal-action ties, deterministic agreement, and resource gates.
Run `experiment_lifecycle verify` before the domain verifier. Write the verifier
report and rebuilt binary under the attempt root, outside the declared
`calibration-output` directory, so lifecycle output hashes remain stable.

The native interface returns all legal root-action margins for a root request.
The report records each root request latency and its amortized per-action
latency. The full-workload projection is one cold startup and one tablebase
prewarm plus 512 times the sampled root-query p95 with a 25% reserve. Peak RSS
uses the native process high-water measurement and the supervising process
high-water mark. Seed 559's recorded prewarm is 3,877.884 milliseconds.

Any identity mismatch, incomplete legal-action map, nondeterminism, rebuilt
solver disagreement, resource breach, or projection above 24 hours stops the
calibration. No automatic retry, state replacement, or full-population solving
is authorized.
