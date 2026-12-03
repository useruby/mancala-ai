# Seed 643 — Post-search analysis and verification recovery

This registration authorizes **only** retrospective authentication and
reconstruction of the immutable Seed 643 `attempt-0002` evidence. It does not
authorize another production search or any new scientific workload. Attempt
`attempt-0002` remains failed; its manifest, failed terminal, archive, and
sidecar are authenticated inputs and are never modified.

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

Run only through the common experiment lifecycle (`freeze` then `run`) using
these registered limits: one worker, 14,400 CPU seconds, 14,400 wall seconds,
8 GiB address space, 12 GiB combined physical-copy/output storage, and at least
20 GiB free disk before copying. Use a unique lifecycle recovery attempt ID and
a create-only output directory, for example:

```text
docs/data/seed643-post-search-recovery/recovery-0001/
```

The frozen command is:

```text
/usr/bin/python -m ml.alphazero_lite.seed643_post_search_recovery
  --registration docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json
  --recovery-pr-number <owner-merged-recovery-PR-number>
  --physical-copy-root .tmp/seed643-post-search-recovery/physical-copy
  --output docs/data/seed643-post-search-recovery/recovery-0001
```

Do not use the CLI directly outside `experiment_lifecycle run`. Preserve every
failed or partial recovery output. If authentication, reconstruction, or any
registered criterion fails, stop and publish that limitation; do not retry
under a new recovery ID without new owner-merged authorization.

## Prohibited work

No attempt-0003, new MCTS simulations, oracle queries, training, evaluation
games, population changes, scientific threshold changes, or candidate promotion.
Model inference is allowed only as the independent replay of persisted network
expansions.
