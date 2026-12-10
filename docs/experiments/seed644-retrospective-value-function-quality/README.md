# Seed 644 — Retrospective value-function quality

This registration proposes one archive-only retrospective diagnostic of B512
and S615 on the immutable Seed 636 roots. No Seed 644 scientific analysis has
been run. The dedicated worktree was created from current `main` commit
`a2932355f5af4b24860630ae2b321ffaca9581e6`.

## Feasibility findings

Fresh repeatable development readiness is recorded in
[`feasibility/readiness-dev-018.json`](feasibility/readiness-dev-018.json). It
passed through the shared `experiment_readiness.check_readiness` routine and the
same production artifact consumers used by execution. It supersedes
`readiness-015.json`, which predates the review corrections. The report is
explicitly development readiness (`source_clean: false`), not clean-source
candidate readiness or authorization.

- 65 direct registered inputs authenticated; inherited Seed 643/recovery
  inventory comprised 54 unique registered artifacts.
- Seed 643 recovery-0002 archive and all 127 members authenticated; no
  original-path fallback occurred.
- 1,536 search records and 161,637 expansion records parsed. Initial root
  predictions cover all 512 states in A, B and C (1,536 root expansions).
  State identity, routing and side-to-move scalar range checks passed. C's
  B512-routed root output matched A with maximum absolute difference `0.0`
  (tolerance `1e-6`, zero relative tolerance).
- Seed 641 exact labels contain exactly 512 unique root states and 2,003
  complete legal-action margins, joined one-to-one to all search roots.
- The unchanged Seed 639 high-TV membership contains 64 states. Recorded B/C
  action-divergence identities contain exactly 12 states.
- No error contrasts, error summaries, calibration statistics or scientific
  classification were computed during readiness. No model inference, replay,
  oracle query, search, training, self-play or evaluation game was performed.

### Historical protocol binding correction

The upstream Seed 643 registration retains the original protocol digest
`69a77cdc24e2828f92d8d9eb96c75f619aa594240910c1684835fc1245519d6b` at its
historical path. Current `main` has a newer protocol at that path. The exact
historical bytes were recovered from
`physical-copy/registered-source-inputs/input-019-experiment-execution-protocol.md`
in the authenticated recovery-0002 archive (archive SHA-256
`64061ad09febe3e9d2870ae2770ab98ede04e98405b07eab161991fd8671d260`, sidecar
SHA-256
`37f77347cf2675f50a57b531e271d6e103aff0e1c8df1f376b7f3e040ccb62c6`). The
registered historical digest and upstream evidence were not modified. The
exact bytes are committed as
[`inputs/seed643-experiment-execution-protocol.md`](inputs/seed643-experiment-execution-protocol.md)
and listed in Seed 644's own input inventory under that snapshot path.

The audit also found 13 other historical paths across the two Seed 643
worktrees: attempt manifests/failed receipts, the source registration, and
historical source modules. Their unchanged digest bindings now resolve to
authenticated members of that same recovery-0002 archive. The immutable
`inputs/seed643-historical-worktree-inputs/` bundle includes a mapping manifest
from each original logical path/digest to its verified archive member and
snapshot path. Seed 644's frozen direct inventory contains the bundle digest
and archive bindings, not the old worktree paths. Neither historical worktree
was modified or removed. Readiness verified the production input consumer
against those snapshots. It also checks the archived evaluator's terminal
handling, exact terminal outcome sign convention, and current-player-aware
recursive backup semantics. These support interpreting the primary result as
finite-cohort **signed heuristic agreement** with common exact W/D/L outcomes,
not historical-target accuracy, calibrated probability, or playing strength.

The narrow binding adapter verifies the recovery archive and sidecar with the
shared lifecycle archive verifier, checks the exact member path/size/digest,
extracts to fresh scratch, byte-compares the extraction with the committed
snapshot, then supplies that snapshot as a source override to the shared
production registered-input copier. The unchanged Seed 643 registration still
uses the original path and hash. The lifecycle's Seed 644 prelaunch inventory
uses snapshot paths and their unchanged historical digests, so it remains
rehashable at freeze and execution without retaining either original
worktree.

Earlier development readiness attempts failed closed while the adapter and
inventory corrections were being made; they performed no scientific workload.
The final passing report includes the corrected historical binding, complete
exact-label coverage, and parameter-lineage evidence.

## Training/value lineage finding

The authenticated B512 and S615 runs each used 512 policy-only updates with no
value loss and froze the value head. Both descend from the exact P-E4 parent.
Readiness compared all model tensors without inference: all 14 shared input and
residual trunk tensors changed from P-E4 in each model; all four value hidden
and value-head tensors remained identical to P-E4 and to each other. The
recorded root route is side-to-move and scalar outputs are bounded to `[-1,+1]`.

The Seed 622 provenance audit identifies missing P-E4 training-state ancestry,
so the historical P-E4 value-target recipe/transform history is incomplete.
The diagnostic therefore compares outcomes to common exact W/D/L labels only,
reports this limitation, and makes no attribution to a training update or
claim of historical-target accuracy. The registered Seed 615 evaluation freeze
records `normalize_values: false` and binds its `self_play.py` source; Seed 643's
frozen search also records `normalize_values: false` and initial expansion
values identify `side_to_move`. The historical source-closure audit and current
`value_transforms.py` implementation are included in the input inventory; no
custom transform was registered for these recorded outputs.

## Registered method and limits

The scientific decision criteria remain exactly those in the approved proposal:
fixed one-fifth-bin standardized paired MAE difference (S615−B512), threshold
`±0.02`, unchanged 64-state high-TV secondary set, 12 fixed exploratory B/C
divergences, and conditional paired exact-labeled leaves. The full bootstrap,
metrics, cohort joins, input semantics, and stop rules are frozen in
[`protocol.md`](protocol.md) and hashed in `registration.json`.

Budgets are one worker; expected 600 seconds; 3,600-second wall limit; 1,800
CPU-second limit; 8 GiB `RLIMIT_AS` virtual-address-space cap (not an RSS cap);
16 GiB minimum free-disk reserve and a separate 16 GiB maximum scratch-storage
cap; 1 GiB diagnostic output cap; 20,000 valid bootstrap replicates, with at
most 2,000,000 resampling attempts. Readiness estimates input copies and archive
member extraction separately for execution authentication and independent
verification; the verifier reports wall, CPU, RSS-observation, and scratch
telemetry. Lifecycle CPU deltas include child processes; child RSS is identified
as a process-wide high-water mark, not an attempt-only measurement. The command performs no inference,
network-forward replay, solver/oracle query, MCTS, self-play, training, or game
evaluation.

## Readiness and execution workflow

Repeatable development readiness uses a new scratch and report path each time:

```sh
python -m ml.alphazero_lite.seed644_readiness \
  --repo . \
  --scratch .tmp/seed644-readiness-NNNN \
  --report docs/experiments/seed644-retrospective-value-function-quality/feasibility/readiness-NNNN.json
```

No scientific diagnostic may run while this registration PR is open. After
independent review and owner merge, update to the exact merge commit and pass
real-input readiness again, then clean-source readiness on that exact commit.
Freeze through `experiment_lifecycle` with the full registered input inventory,
the exact source commit, one worker, and the registered resource controls. The
frozen command is:

```text
/usr/bin/python3.14 -m ml.alphazero_lite.seed644_execution
  --repo <worktree>
  --attempt-dir <frozen-attempt-directory>
  --source-commit <owner-merge-commit>
  --registration-pr-number <owner-merged-registration-PR>
  --scratch-root <fresh-worktree-local-scratch-path>
```

The command authenticates the explicit owner-merged PR before input
authentication or analysis. The independent verifier authenticates the same
registered inputs, reconstructs the keyed rows and all registered primary
statistics/bootstrap results independently, and runs shared lifecycle hash
verification. Synthetic integration freezes and runs this same CLI through the
shared lifecycle, verifies synthetic outputs, archives and verifies them, and
prepares publication. Synthetic test outputs are not scientific results.

The registration author must not merge the PR. Stop for independent review
before freezing or executing any scientific attempt.
