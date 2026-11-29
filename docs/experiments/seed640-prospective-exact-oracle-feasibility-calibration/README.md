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

`independent-build-audit-v3.json`, `freeze-spec-template-v3.json`, and
`preparation-readiness-v6.json` record the fresh native rebuild, exact runtime
and lifecycle freeze template, and local provenance/operational checks. The
rebuild was completed without launching the executable or querying the
tablebase.
The independent preliminary C++/canonical-Python rules audit was accepted before
this registration preparation. The calibration implementation still checks
source, executable, tablebase, upstream evidence, and cohort identities before
any native query.

## Execution after owner merge

After merge, regenerate an immutable freeze specification from the merge
commit with `prepare-freeze-spec` (the checked-in template is a pre-review
readiness record, not an attempt freeze).

```text
python -m ml.alphazero_lite.seed640_exact_oracle_calibration prepare-freeze-spec \
  --worktree <experiment-worktree> \
  --output <experiment-worktree>/.experiment/runtime/attempt-0001-freeze.json
```

Bind the exact runtime, compiler, device/platform, command, output paths, one
worker, 24-hour wall and CPU limits, a 16-GiB address-space limit, and minimum
free disk space from the registration. Measured peak RSS must also remain below
the registered 16-GiB hardware limit. Freeze only through the domain entry
point, which verifies that the source is the owner-merged registration commit:

```text
python -m ml.alphazero_lite.seed640_exact_oracle_calibration freeze \
  --worktree <experiment-worktree> --spec <frozen-attempt-spec.json>
```

The compile-only pre-merge audit was run with:

```text
python -m ml.alphazero_lite.seed640_exact_oracle_calibration record-independent-build \
  --worktree <experiment-worktree> \
  --output docs/data/seed640-prospective-exact-oracle-feasibility-calibration/independent-build-audit-v3.json
```

It records `/usr/bin/g++`, exact argv, source SHA-256, output SHA-256, exit
status, and explicit no-probe/no-tablebase-open markers. The rebuilt binary hash
matches the registered historical #559 binary. A complete dry freeze
specification is prepared with `prepare-freeze-spec`; neither preparation
command starts a solver process.

Then pass its returned attempt path and manifest digest to
`experiment_lifecycle run`. Declare `authorization.json`, the result and timing
JSONL files, and the independently rebuilt binary as separate `output_paths`.
Declare the authorization, result JSON, and timing JSONL files as
`publication_outputs`, each exactly matching an `output_paths` entry.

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
The verifier reconstructs the full population's 2,003 legal state-action pairs
and the resource projection from persisted per-root timing/action-margin records,
including the registered 25% reserve.

The native interface returns all legal root-action margins for a root request.
The report records each root request latency and its amortized per-action
latency. The full-workload projection is `(cold startup + tablebase prewarm +
512 × sampled root-query p95) × 1.25`. Peak RSS
uses the native process high-water measurement and the supervising process
high-water mark. Seed 559's recorded prewarm is 3,877.884 milliseconds.

Any identity mismatch, incomplete legal-action map, nondeterminism, rebuilt
solver disagreement, resource breach, or projection above 24 hours stops the
calibration. No automatic retry, state replacement, or full-population solving
is authorized.
