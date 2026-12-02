# Seed 643 — Prospective controlled MCTS attribution

## Registered question and estimands

The immutable Seed 636 population contains 512 reachable states in five fixed
stone-count bins. Seed 639 supplies the accepted B512/S615 policy records and
unchanged 64-state high-TV subset; Seed 641 supplies complete exact legal-action
margins; Seed 642 supplies the accepted raw-policy diagnostic. The inherited
P-E4 exposure classification remains unresolved.

The three unique arms are A=B512 prior/B512 value, B=S615 prior/S615 value, and
C=S615 prior/B512 value. Every state/arm gets a fresh deterministic 128-simulation
PUCT search (196,608 simulations total), one worker, c_puct 1.25, zero FPU, the
registered maximum-visit/lowest-action root tie rule, no root noise, no exact
root/leaf solver, no subtree reuse, and no evaluator cache reuse. Values remain
side-to-move values. Search inputs and code contain no oracle action labels;
exact labels are materialized only after all search records, per-expansion
routing evidence, and per-simulation selection/leaf traces are durably written.

The primary is paired selected-action regret B−A standardized with fixed equal
one-fifth weights over the five bins. The positive descriptive label requires
both regret difference <= −0.25 seeds and WDL-inferior-rate difference <= +1
percentage point. C−A is the key secondary prior-function contrast. Bootstrap
intervals resample complete opening clusters with replacement, continue through
draws missing a stone bin until 20,000 valid replicates, and are descriptive
stability intervals, not confidence intervals. The 64 high-TV states are
analyzed unchanged. Seed 642 raw-policy regressions are an exploratory
correct/preserve diagnostic only; they do not influence cohort membership.

## Lifecycle commands

Run the non-search authentication preflight from the Seed 643 worktree before
publishing or reviewing the registration PR:

```sh
/usr/bin/python -m ml.alphazero_lite.seed643_mcts_attribution preflight \
  --registration docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json
```

It rehashes the registered archives, publication receipts, model artifacts,
runtime binaries, NumPy dependency lock, and exact 512/64 membership while
explicitly leaving exact action rows unloaded and model inference/search unused.

The attempt-0001 failure is published at
[`docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0001/`](../../data/seed643-prospective-controlled-mcts-attribution/attempt-0001/).
It is classified as an implementation failure; its scientific outputs are
missing and no scientific conclusion is available. The retained archive has 15
verified members and is bound by the published reference and sidecar.

The corrective registration amendment authorizes exactly one corrected
attempt-0002 and binds that authorization to attempt-0001's manifest, failed
receipt, archive digest, sidecar digest and complete member inventory. It
preserves PR #652 and merge `5497500133b6c6ab23d23fdd104006327891e07a` as
historical evidence, and PR #653 and merge
`0bc8e5926e5f563e943797df5253f0a6831a046c` as the authorization used for the
failed attempt. Before attempt-0002 can be frozen or run, this corrective PR
must be independently reviewed and merged by `useruby`.

Pass the merged corrective PR number as a lookup parameter; the entry point
fetches that PR directly and authenticates the repository, `main` target, owner
merge, exact source commit, ancestry, registration amendment and digest, and all
registered protocol blobs. The number itself grants no authority. Execution is
bound to the exact corrective owner-merge commit. Use the repository's existing
lifecycle with `ATTEMPT_ID=attempt-0002`:

```sh
WORKTREE="$PWD/.worktrees/seed643-prospective-controlled-mcts-attribution"
CORRECTIVE_PR_NUMBER="<merged corrective PR number>"
export PATH="/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin:/usr/bin:/bin"
/usr/bin/python -m ml.alphazero_lite.seed643_authorization prepare-freeze-spec \
  --worktree "$WORKTREE" \
  --registration-pr-number "$CORRECTIVE_PR_NUMBER" \
  --output "$WORKTREE/.experiment/runtime/attempt-0002-freeze.json"
FROZEN=$(/usr/bin/python -m ml.alphazero_lite.seed643_authorization freeze \
  --worktree "$WORKTREE" \
  --registration-pr-number "$CORRECTIVE_PR_NUMBER" \
  --spec "$WORKTREE/.experiment/runtime/attempt-0002-freeze.json")
ATTEMPT_DIR=$(/usr/bin/python -c 'import json,sys; print(json.loads(sys.argv[1][sys.argv[1].find("{"):])["attempt_dir"])' "$FROZEN")
MANIFEST_SHA256=$(/usr/bin/python -c 'import json,sys; print(json.loads(sys.argv[1][sys.argv[1].find("{"):])["manifest_sha256"])' "$FROZEN")
PUBLICATION_DIR="$WORKTREE/docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0002"
/usr/bin/python -m ml.alphazero_lite.experiment_lifecycle run \
  "$ATTEMPT_DIR" --manifest-sha256 "$MANIFEST_SHA256"
/usr/bin/python -m ml.alphazero_lite.verify_seed643_mcts_attribution \
  --attempt-dir "$ATTEMPT_DIR" \
  --output "$PUBLICATION_DIR/independent-verification.json" \
  --physical-copy-root "$WORKTREE/.tmp/seed643-independent-copy"
```

The domain runner fails closed unless the freeze source is the unique owner-
merged registration commit and the full runtime, input hashes, resource limits,
and accepted receipts match. It authenticates archives before search without
retaining Seed 641's action-margin member. The exact member is reauthenticated
and loaded only after search completion. The independent verifier copies all
registered inputs and attempt outputs to a new physical directory, replays every
network expansion through the authenticated models, reconstructs every PUCT
path/backup without rerunning simulations, independently reconstructs selected
actions and finite-cohort results, and verifies the execution receipt.
The search process and independent verifier each enforce the separately
registered CPU, address-space, wall-time, disk, and storage caps.

## Pre-merge synthetic verification

The test suite invokes the real module `run` subcommand with explicitly
synthetic-only fixtures through both a subprocess and the common lifecycle
runner. It exercises contradictory source outputs, direct-vs-composed B512
equivalence, extra-turn value perspective, lifecycle authorization, count and
evidence corruption, no-label search interfaces, and independent metric and
bootstrap reconstruction. Synthetic mode accepts no cohort or model input and
cannot launch production search.
