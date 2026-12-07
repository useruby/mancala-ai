# Seed 643 post-search recovery — recovery-0001

## Outcome

The registered recovery attempt failed before reconstruction began. The common
lifecycle ran the frozen command at owner-merge source commit
`2b6574a77c45a3319973a0dc6e9dbf48d51f457e`, but the domain command exited 1
while authenticating the physical copy of accepted Seed 642 receipts:

```text
ValueError: seed642_receipt_physical_copy_missing:ml/alphazero_lite/input_encodings.py
```

No recovery verifier completed. The attempt remains `failed`; its lifecycle
integrity verification passed with all frozen inputs verified and zero declared
outputs verified. The registration permits no retry, so no rerun or repair was
attempted.

## Registered scientific questions and unavailable observations

The source experiment registered 512 frozen states, three arms (A=B512/B512,
B=S615/S615, C=S615/B512), 128 simulations per state/arm, and the Seed 642
frozen high-TV subset of 64 states. It requires reconstruction of the complete
search evidence and post-search label join before scientific estimates can be
reported.

| Registered quantity | Recovery observation |
|---|---|
| State-arm searches | 0 / 1,536 reconstructed |
| Recorded simulation traces | 0 / 196,608 reconstructed |
| Model-forward replay, routing, PUCT selections, terminal outcomes, backups, root visits/Q/actions | Not reconstructed |
| B−A exact-regret difference | Unavailable |
| C−A exact-regret difference | Unavailable |
| Exact-optimality rates and differences | Unavailable |
| WDL-inferior rates and differences | Unavailable |
| Frozen 64-state high-TV subset | Unavailable; no subset estimates reconstructed |
| Seed 642 raw-policy regression correction by MCTS | Undetermined |
| Opening-cluster bootstrap intervals (20,000 registered replicates) | Unavailable |

The registered descriptive positive label requires the fixed equal-one-fifth-bin
B−A regret difference to be at most −0.25 seeds **and** the WDL-inferior-rate
difference to be at most +1 percentage point. C−A is the registered key
secondary contrast; bootstrap intervals describe stability and do not replace
the finite-cohort thresholds. Neither threshold can be evaluated from this
failed recovery.

## Authentication, preservation, and resources

The pre-freeze authentication accepted the owner-merged PR #656 authorization,
the registered input hashes, both original Seed 643 failure records and their
archives/sidecars, the model bundle, and the accepted Seed 642 archive. The
original attempts remain failed and unchanged; their manifest and failed-terminal
digests match their registered values.

The recovery archive was created and independently verified, including safe
extraction and complete member inventory:

- Archive: `/home/alex/mancala-ai-experiment-archives/seed643-post-search-recovery--recovery-0001.tar.zst`
- Archive SHA-256: `8d5a560538dcd0afd2f04abba56068053d3a836deab9aad025209bbc5216ca18`
- Sidecar: `/home/alex/mancala-ai-experiment-archives/seed643-post-search-recovery--recovery-0001.archive-manifest.json`
- Sidecar SHA-256: `ac535a4bcd5e25e465bea2c87cb793e74c6d398ccd6f00dd6cfd782a19b6fa5f`
- Verified members: 112; required-artifact inventory SHA-256:
  `62a0bcb44077181bbfe33bf437e82da6f3296d3413156632ea6c322be817f719`
- Frozen attempt-manifest SHA-256:
  `37aed8661cde85e3ab59f4483ba51373142e7dc3878d0b40c24c1b1ee759affe`

The lifecycle recorded 4.2584 seconds wall time, 4.0843 seconds combined child
CPU time (2.4390 user + 1.6454 system), and a child-process maximum RSS high-water
of 203,524 platform units. That RSS is process-wide and may include prior
children; it is not an attempt-specific peak or kernel-enforced limit. The
original Seed 643 domain resource receipt is unavailable because its production
attempt failed, and this recovery failed before producing a domain receipt.
Lifecycle measurements therefore describe only this short failed recovery.

## Acceptance status and classification

The recovery's authentication and preservation checks passed, and the recovery
attempt's lifecycle and archive integrity checks passed. The central
reconstruction and metric acceptance criteria were not met and are unavailable,
not inferred. The source Seed 643 `attempt-0002` remains failed; this recovery is
also failed. No positive scientific conclusion, threshold qualification, or
claim that MCTS corrects Seed 642 raw-policy regressions is supported.

The concrete limitation is a missing physical-copy input required by the Seed
642 accepted-receipt verifier (`ml/alphazero_lite/input_encodings.py`). Resolving
it would require a separately authorized registration amendment and attempt;
this report makes no retry request or parameter change.
