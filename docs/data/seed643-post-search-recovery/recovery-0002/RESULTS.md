# Seed 643 post-search recovery — recovery-0002

## Scope and classification

Recovery-0002 was authorized by owner-merged PR [#658](https://github.com/useruby/mancala-ai/pull/658), merged by `useruby` at `763de02820732121dac61844834564dfa168f277`. The recovery reconstructed the recorded Seed 643 attempt-0002 evidence only; it ran no new MCTS search, oracle query, training, or evaluation game. The original attempt-0002 and recovery-0001 failed classifications remain unchanged.

**Recovery outcome:** complete scientific reconstruction with one unavailable criterion. **Original Seed 643 attempt-0002 outcome:** failed. The fixed-cohort primary regret threshold was not met, so no positive descriptive label, playing-strength claim, non-exposure claim, or candidate promotion follows.

## Authentication and reconstruction

- Fresh production-readiness authentication passed for all 54 registered artifacts and the historical encoder dependency (55 physical copies); original-path fallback was false.
- Authenticated immutable recovery-0001's failed manifest, terminal, archive, reference, and sidecar; its archive inventory contains 112 members.
- Loaded Seed 642 `joined-results.jsonl` from its accepted archive.
- Reconstructed all **1,536 / 1,536 state-arm searches**, **196,608 / 196,608 simulation traces**, **161,637 routing expansions**, and replayed **215,501 network forwards**. Search population order and root identity were verified.
- Independently reproduced all registered aggregates, the primary and secondary contrasts, bootstrap summaries, the unchanged 64-state high-TV subset, and the threshold classification.

## Registered scientific results

The cohort has 512 fixed states in five equally weighted stone bins (17–21), clustered into opening groups. A is B512/B512, B is S615/S615, and C is S615 prior with B512 value fixed. Regret contrasts are in seeds; negative B−A favors S615. Bootstrap intervals below are descriptive opening-cluster stability intervals, not confidence intervals.

**Raw pooled arm summaries** (unweighted across the 512 states; not the registered fixed one-fifth-bin-standardized contrasts):

| Arm | Exact optimal (count; raw pooled %) | WDL-inferior (count; raw pooled %) | Mean selected-action regret (raw pooled) |
|---|---:|---:|---:|
| A | 380/512 (74.22%) | 28/512 (5.47%) | 1.2617 |
| B | 379/512 (74.02%) | 30/512 (5.86%) | 1.2969 |
| C | 380/512 (74.22%) | 27/512 (5.27%) | 1.2227 |

| Registered contrast (fixed one-fifth-bin standardized) | Regret difference | Exact-optimality difference | WDL-inferior difference | Regret bootstrap 95% interval | Exact-optimality bootstrap interval | WDL-inferior bootstrap interval |
|---|---:|---:|---:|---:|---:|---:|
| B−A (primary) | **+0.03545** | −0.20 pp | +0.392 pp | [−0.05754, +0.14530] | [−1.479, +1.085] pp | [0, +1.013] pp |
| C−A (secondary) | **−0.038758804492670856** | −0.005711022272986838 pp | −0.1941747572815534 pp | [−0.11989, +0.03195] | [−1.231, +1.227] pp | [−0.659, 0] pp |

The registered primary acceptance threshold requires B−A regret **≤ −0.25 seeds** and WDL-inferior difference **≤ +1 percentage point**. The observed regret is +0.03545, so the regret criterion **failed**; the WDL-inferior criterion **passed**. Overall primary positive-label threshold: **not met**. The bootstrap replicates were 20,000, seed `64320261202`, percentile type 7.

## High-TV subset (unchanged membership)

The registered 64-state subset spans 57 opening clusters (largest cluster 2). Fixed one-fifth-bin standardized B−A regret was **−0.08627**, exact-optimality difference **+2.157 pp**, and WDL-inferior difference **0 pp**. C−A was **−0.05294** regret, **+0.490 pp** exact optimality, and **0 pp** WDL-inferior. Descriptive 20,000-replicate opening-cluster bootstrap regret intervals:

- B−A: **[−0.34191, +0.10297]**
- C−A: **[−0.30000, +0.12313]**

For high-TV exact-optimality-rate differences, intervals were B−A **[−2.462, +7.917] pp** and C−A **[−3.158, +4.771] pp**; for WDL-inferior-rate differences they were both **[0, 0] pp**. All intervals are the registered 20,000-replicate, seed `64320261202`, type-7 opening-cluster bootstrap stability intervals.

The high-TV membership hash and registered subset membership were retained unchanged. These are descriptive subset findings and do not replace the primary whole-cohort threshold.

## Seed 642 regression correction

The exploratory Seed 642 raw-policy diagnosis was reproduced without changing state selection: 23 raw-policy top-action disagreements; 10 states where raw S615 regret exceeded B512; search was not worse than B512 on 9 of those states; **one search regression remains**. This does not alter the registered cohort or primary analysis.

## Resource measurements and unavailable criterion

Recovery lifecycle execution completed successfully in **180.219 s** with 174.114 user CPU seconds and 5.521 system CPU seconds (supervisor-child deltas). Supervisor `RUSAGE_CHILDREN` maximum RSS was 3,423,956 platform units and is a process-wide high-water mark including prior children, not an isolated attempt peak. The independent scientific replay measured 166.575 s, 165.242 user CPU seconds, 0.977 system CPU seconds, and a 3,506,130,944-byte process high-water mark; this is also not an isolated recovery peak. Lifecycle resource measurements describe recovery-0002, not the failed source attempt.

**Unavailable acceptance criterion:** attempt-specific domain resource receipt measurements for Seed 643 attempt-0002 cannot be reconstructed because its original terminal is failed and no successful domain execution receipt exists. No receipt was fabricated. This limitation does not change the original failed classification.

## Evidence and archive

- Owner-merged recovery registration: [PR #658](https://github.com/useruby/mancala-ai/pull/658)
- Freeze source commit: `763de02820732121dac61844834564dfa168f277`
- Attempt: `recovery-0002`; manifest SHA-256: `47dea48dec1f75af1d82843c01dfbab613732d78022d01659cd8deecaa3a1a6c`
- Lifecycle verification: passed; all 4 declared outputs verified, no input mismatches.
- Archive: `$HOME/mancala-ai-experiment-archives/seed643-post-search-recovery--recovery-0002.tar.zst`
- Archive size: 1,128,189,106 bytes; SHA-256: `64061ad09febe3e9d2870ae2770ab98ede04e98405b07eab161991fd8671d260`
- Archive sidecar SHA-256: `37f77347cf2675f50a57b531e271d6e103aff0e1c8df1f376b7f3e040ccb62c6`; verified member inventory: 127 files.
- Required-artifact inventory SHA-256: `26f75d7d8a3188aeb49c6fe6eb7822b20231015f2fd3cb96bc2d1ebe17074710`.

The archive was verified against its sidecar, including compressed archive digest and all 127 member hashes. Full lifecycle receipts, authentication inventory, reconstructed metrics, and limitation record accompany this report.
