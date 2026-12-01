# Seed 642 — prospective raw-policy exact-quality diagnostic

## Registered question and scope

Seed 642 compares already-recorded B512 and S615 legal-masked raw policy
vectors against accepted Seed 641 exact legal-action labels. Its cohorts are
the immutable 512-state Seed 636 selected population and the unchanged 64-state
Seed 639 high-TV subset. It performs no model inference, oracle queries, MCTS,
training, evaluation games, or candidate promotion.

The scientific interpretation is limited to descriptive raw-policy exact
decision quality on these selected states. The Seed 623 post-search primary
decision threshold does not apply. This diagnostic cannot establish playing
strength improvement, clean historical non-exposure, or candidate
qualification. The inherited exposure classification remains
`known-exposure-screened; inherited P-E4 exposure unresolved`.
screened; inherited P-E4 exposure unresolved`.

## Metrics and paired classifications

For each model and state, the verifier derives the deterministic first-index
top-prior action, while retaining every exact-optimal tie. It reports:

1. Top-prior exact-optimality indicator.
2. Prior probability mass over all exact-optimal actions.
3. Exact regret of the top-prior action.
4. Policy-weighted expected regret, `sum_a prior[a] * exact_regret[a]` over
   every legal action.
5. Top-prior action indicator for being in a strictly inferior WDL class to
   the best legal action.
6. Prior probability mass on all actions in a strictly inferior WDL class.

For every metric, the report includes per-bin values for all five stone bins,
raw pooled values, fixed one-fifth-per-bin standardized values, and
S615-minus-B512 paired differences. Top-action disagreements are classified by
exact-regret direction, WDL-class direction, and transitions into/out of the
exact-optimal action set.

The high-TV analysis uses the exact frozen Seed 639 membership and ordering.
No subset resampling or replacement is performed.

## Stability intervals

Each cohort uses 20,000 valid Seed 623 opening-cluster bootstrap replicates
with fixed analysis seed `64220261130`. The observed number of opening
clusters is sampled with replacement; each sampled opening cluster and all its
selected states remain together. A draw omitting any of the five stone bins is
rejected, and the fixed-seed stream continues until 20,000 valid replicates.
The interval endpoints are Type-7 linearly interpolated 2.5th and 97.5th
percentiles of the fixed one-fifth standardized paired differences. These are
descriptive stability intervals, not confidence intervals.

## Authentication and independent verification

The execution entry point first validates the owner-merged Seed 642
registration, the exact lifecycle freeze, clean source tree, inputs, and
resource limits. It then verifies every registered input hash and every file
member in the Seed 636, Seed 639, Seed 641, and Seed 641 recovery archives
against their archive sidecars. It checks accepted owner-authorization and
verification receipts before loading source records.

The analysis joins all three sources by canonical identity, production float32
identity, and population index. It independently re-derives canonical and
float32 identities, legality, quotas, policy normalization and illegal-action
mass, action-margin labels, and recorded top-action tie choices.

The independent verifier copies authenticated source records and the attempt
outputs to a new physical-copy directory, then reconstructs the keyed join,
per-state metrics, aggregates, disagreement classifications, and bootstrap
intervals with separate implementations. It requires exact row coverage and
reproduction of the submitted results within the registered wall, CPU, RSS,
disk, and output-storage limits.

After the registration PR is merged by `useruby`, update the experiment
worktree to the merge commit and prepare/freeze the exact registered
configuration:

```sh
python -m ml.alphazero_lite.seed642_authorization prepare-freeze-spec \
  --worktree "$WORKTREE" \
  --output "$WORKTREE/.tmp/attempt-0001-freeze.json"
python -m ml.alphazero_lite.seed642_authorization freeze \
  --worktree "$WORKTREE" \
  --spec "$WORKTREE/.tmp/attempt-0001-freeze.json"
```

Execute only through `experiment_lifecycle run`. After lifecycle completion,
run independent verification with a new physical-copy directory:

```sh
python -m ml.alphazero_lite.verify_seed642_raw_policy_exact_quality \
  --attempt-dir "$ATTEMPT_DIR" \
  --output "$PUBLICATION_DIR/verification.json" \
  --physical-copy-root "$PHYSICAL_COPY_ROOT"
```

Results publication and archival remain a separately reviewed stage under the
mandatory experiment lifecycle.
