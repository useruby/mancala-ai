# Seed 643 attempt-0002 failure report

## Classification

Attempt `attempt-0002` was authorized by owner-merged PR #654 and frozen at
source commit `46ff1f1904dd2c0e068132b587e8fc0c4160968b`. It reached the
post-search analysis stage and failed because the Seed 642 `joined-results.jsonl`
was sought in the published attempt directory, where it is not present. The
registered Seed 642 archive contains that member, but the path used by the
analysis loader does not resolve it from the authenticated publication.

The common lifecycle terminal record is `failed.json` with exit status 1 and
reason `nonzero_exit_status`. The stderr traceback identifies
`FileNotFoundError` at `_load_seed642_joined_after_search` for:

```text
/home/alex/Mancala/ai/docs/data/seed642-prospective-raw-policy-exact-quality-diagnostic/attempt-0001/joined-results.jsonl
```

No retry, resume, or additional workload was launched. No source code, frozen
configuration, input, or attempt artifact was changed after execution.

## Execution evidence

The failed process wrote syntactically valid streams with 1,536 search records,
161,637 network-expansion records, and 196,608 simulation traces. These counts
show that the registered searches ran before the post-search input-loading
failure. They are retained as execution evidence only; no independent scientific
reconstruction, result aggregation, estimand analysis, or acceptance decision
was completed. The attempt is therefore classified as **failed; scientific
result unavailable**.

## Verification and archive

- Frozen manifest SHA-256: `e548eca16b3cccccf67a311760e83d8ac144890bde8f126c90a5608897cd61b7`
- Lifecycle verification: `verified: true`, `integrity_verified: true`, input mismatches: none, terminal status: `failed`.
- Verified external archive: `/home/alex/mancala-ai-experiment-archives/seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst`
- Archive SHA-256: `30b41a0a1bfaa7b2379585f902683478534ea141b135f666f68c4082bc03c041`
- Archive sidecar: `/home/alex/mancala-ai-experiment-archives/seed643-prospective-controlled-mcts-attribution--attempt-0002.archive-manifest.json`
- Sidecar SHA-256: `e6bc60ae64eac513f80c558b7eecc6b9911289e60e864533879208e93659deee`
- Verified archive inventory: 15 members; inventory SHA-256 `cef10b309ba141456df0a99a9642403771b6c07dcfe2d69a57bf2e7ffb1cc90e`.
- `attempt-0001` remains preserved with its originally registered manifest, failure receipt, archive, and sidecar hashes.

The independent scientific physical-copy verifier requires a completed lifecycle
terminal and result artifacts; it cannot certify this failed attempt. Archive
verification establishes byte integrity and safe extraction, not scientific
validity. The search traces remain available in the verified archive for any
future separately authorized work.

## Registered criteria and final decision

The run did not produce `results.json` or `execution-receipt.json`; consequently
the required independent reconstruction, exact-label join, primary and
secondary estimands, bootstrap intervals, acceptance thresholds, and scientific
results publication are unavailable. No positive or negative scientific
conclusion is drawn.

**Final classification:** failed attempt; no scientific conclusion; no further
attempt is authorized by the registration. The observed missing joined-results
path is failure evidence only and does not authorize a retry or corrective
workload.
