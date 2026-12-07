# Seed 643 — Post-search analysis and verification recovery

This registration authorizes **exactly one** recovery execution,
`recovery-0002`, for retrospective authentication and reconstruction of the
immutable Seed 643 `attempt-0002` evidence. It does not authorize another
production search or any new scientific workload. Attempt `attempt-0002` and
the failed `recovery-0001` remain unchanged authenticated inputs.

## Scope and evidence path

The recovery copies and rehashes the original Seed 643 registered inputs plus
the attempt-0002 archive and sidecar, failed terminal, model bundle, and accepted
Seed 642 archive. The existing Seed 643 archive, routing, PUCT replay, and
scientific analysis implementations then consume those verified copies. Exact
labels are loaded only after the archived search records are complete. Seed 642
`joined-results.jsonl` is loaded from its authenticated accepted archive; the
Git publication copy is not the scientific join source.

The independent verifier replays the model forwards recorded in network
expansions and reconstructs every recorded PUCT selection, terminal result,
backup, root visit/Q/action, registered metric, opening-cluster bootstrap, and
threshold evaluation. It performs no new search simulations. The report marks
domain resource receipt measurements unavailable because the source terminal
is failed and no successful domain execution receipt exists; lifecycle resource
measurements remain separately identified.

## Authorization and bounded execution

Do not run recovery before this registration PR is owner-merged. After merge,
use the exact owner-merge commit as the clean worktree source. The recovery CLI
requires the merged PR number and independently checks the PR metadata, owner,
base branch/repository, merge commit, and committed registration blob.

Run only through the common experiment lifecycle. After owner merge, update this
worktree to the exact merge commit and generate/freeze the registered command:

```sh
WORKTREE="$PWD"
RECOVERY_PR_NUMBER="<owner-merged-recovery-PR-number>"
SPEC="$WORKTREE/.experiment/runtime/recovery-0002-freeze.json"
FROZEN=$(/usr/bin/python -m ml.alphazero_lite.seed643_post_search_recovery \
  prepare-freeze-spec --worktree "$WORKTREE" \
  --recovery-pr-number "$RECOVERY_PR_NUMBER" --output "$SPEC")
FROZEN=$(/usr/bin/python -m ml.alphazero_lite.seed643_post_search_recovery \
  freeze --worktree "$WORKTREE" --recovery-pr-number "$RECOVERY_PR_NUMBER" \
  --spec "$SPEC")
ATTEMPT_DIR=$(/usr/bin/python -c 'import json,sys; print(json.loads(sys.argv[1])["attempt_dir"])' "$FROZEN")
MANIFEST_SHA256=$(/usr/bin/python -c 'import json,sys; print(json.loads(sys.argv[1])["manifest_sha256"])' "$FROZEN")
/usr/bin/python -m ml.alphazero_lite.experiment_lifecycle run \
  "$ATTEMPT_DIR" --manifest-sha256 "$MANIFEST_SHA256"
/usr/bin/python -m ml.alphazero_lite.experiment_lifecycle verify "$ATTEMPT_DIR"
export MANCALA_EXPERIMENT_ARCHIVE_ROOT="$HOME/mancala-ai-experiment-archives"
/usr/bin/python -m ml.alphazero_lite.experiment_lifecycle archive "$ATTEMPT_DIR" \
  --archive-root "$MANCALA_EXPERIMENT_ARCHIVE_ROOT"
/usr/bin/python -m ml.alphazero_lite.experiment_lifecycle prepare-publication \
  "$ATTEMPT_DIR" "$WORKTREE/docs/data/seed643-post-search-recovery/recovery-0002"
```

The freeze specification is a create-only file at
`.experiment/runtime/recovery-0002-freeze.json`. The lifecycle runtime and
publication paths are distinct: the runtime attempt directory is
`.experiment/runtime/attempts/recovery-0002/`, and the create-only Git
publication destination is `docs/data/seed643-post-search-recovery/recovery-0002/`.
The generated frozen command invokes the recovery module with the source
registration, merged recovery PR number, and exact lifecycle attempt directory.
It writes only under that attempt directory:

```text
.experiment/runtime/attempts/recovery-0002/physical-copy/
.experiment/runtime/attempts/recovery-0002/recovery-output/
```

The freeze binds one worker, 14,400 CPU seconds, 14,400 wall seconds, 8 GiB
address space, 12 GiB combined physical-copy/output storage, and at least 20 GiB
free disk before copying. The common lifecycle terminal records lifecycle
resource use; the domain report separately labels the original failed attempt's
unavailable domain receipt measurements. `archive` preserves all physical copies
and raw replay data externally; `prepare-publication` copies only the small
recovery reports and the lifecycle/archive references into Git. Preserve every
failed or partial recovery attempt and stop on any mismatch; no retry is
authorized.

## Prohibited work

No Seed 643 attempt-0003, recovery-0003, new MCTS simulations, oracle queries,
training, evaluation games, population changes, scientific threshold changes,
or candidate promotion. Model inference is allowed only as the independent
replay of persisted network expansions.
