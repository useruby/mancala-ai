# Seed 642 attempt-0001 results

## Scope and authorization

This retrospective diagnostic characterizes raw B512 and S615 policy exact-decision quality using only the already-authenticated Seed 636 population, Seed 639 policy records, and Seed 641 exact labels. No new model inference, oracle query, search, training, or evaluation game was performed.

Attempt `attempt-0001` was frozen and executed from the exact Seed 649 owner-merge source commit `5c4ccce32eb8535c430fb72c3e73f9e8355ba57b`. PR #649 was merged into `main` by `useruby`. The execution used one worker, analysis seed `64220261130`, and the registered 20,000 opening-cluster bootstrap replicates.

## Cohort and verification

- Primary cohort: all 512 frozen Seed 636 states, with 2,003 legal state-action labels.
- Secondary diagnostic: the unchanged 64-state Seed 639 high-TV subset.
- The primary cohort's registered stone-bin quotas and all population, policy, subset, model, and exact-label identities authenticated successfully.
- All 23 observed B512/S615 top-action disagreements were classified.
- All 20,000 bootstrap replicates were valid; zero draws were rejected for missing a stone bin. Intervals use intact opening-cluster resampling, fixed equal one-fifth bin weighting, and Type-7 percentiles. They are descriptive stability intervals, not confidence intervals.
- Lifecycle verification and the independent physical-copy verifier passed. The independent verifier reconstructed all 512 joined states, metrics, aggregates, disagreement classifications, and bootstrap intervals; peak RSS was 109,559,808 bytes. No result or input mismatch was found.
- Execution completed successfully in 11.98 seconds; worker peak RSS was 112,201,728 bytes. No registered resource limit was exceeded.

## Primary results

Paired differences below are S615 minus B512, standardized with fixed equal one-fifth weights across the five stone bins:

| Metric | Difference | 2.5–97.5% descriptive stability interval |
|---|---:|---:|
| Raw-prior top-action exact optimality rate | -0.005901 | [-0.020782, 0.008777] |
| Exact-optimal-action probability mass | -0.000010 | [-0.002352, 0.002254] |
| Exact regret of top-prior action | 0.113611 | [-0.006683, 0.254195] |
| Policy-weighted expected regret | 0.007543 | [-0.010535, 0.025478] |
| Top-prior action rate in a WDL-inferior class | 0.003922 | [-0.005392, 0.013674] |
| Prior mass on WDL-inferior actions | 0.000112 | [-0.001200, 0.001445] |

Of the 23 top-action disagreements, S615 reduced exact regret in 7, increased it in 10, and left it unchanged in 6. WDL class improved in 2, worsened in 4, and was unchanged in 17. S615 entered the exact-optimal set in 6 disagreements and left it in 9.

On the frozen high-TV subset, the fixed-bin standardized differences were: top-action optimality +0.008522; optimal-action probability mass +0.011269; top-action regret +0.194540; weighted expected regret -0.060912; WDL-inferior top-action rate -0.011855; and WDL-inferior probability mass -0.005176. This subset had 10 top-action disagreements (3 lower-regret, 2 higher-regret, 5 unchanged; WDL class 2 improved, 2 worsened, 6 unchanged).

## Acceptance and classification

| Registered criterion | Observed result |
|---|---|
| Authenticate accepted Seed 636/639/641 artifacts, receipts, models, and subset | Passed; all registered hashes and receipts matched. |
| One-to-one join of population, policies, and exact labels by both identities and index | Passed; 512/512 rows, no duplicates or omissions. |
| Recompute six metrics, paired differences, pooled/bin/standardized summaries | Passed; all present in `results.json` and independently reproduced. |
| Classify top-action disagreements | Passed; 23/23 classified by exact regret, WDL class, and optimal-set transition. |
| Analyze unchanged Seed 639 high-TV subset | Passed; exactly 64 registered members analyzed. |
| Produce fixed-seed opening-cluster bootstrap | Passed; 20,000 valid replicates, no rejected draws, Type-7 interval calculation. |
| Independently reconstruct from physical copies | Passed; all rows, metrics, aggregates, disagreement classes, and intervals reproduced. |
| Meet registered resource limits | Passed; execution and verification were below wall, CPU, RSS, and storage limits. |
| Limit claims to descriptive raw-policy exact quality | Passed; no strength, clean-exposure, or candidate-qualification claim. |

The observations are descriptive and mixed: small changes in different metrics point in different directions, and the standardized bootstrap stability intervals include zero for every metric. This does not establish a general policy-quality or playing-strength advantage.

Final classification: **completed, independently verified descriptive diagnostic**. Historical exposure remains `known-exposure-screened; inherited P-E4 exposure unresolved`. The post-search decision threshold is inapplicable; no playing-strength improvement, clean historical non-exposure, or candidate-qualification claim is made. No follow-up work is authorized by this registration; any subsequent study requires its own applicable preregistration.

## Evidence

- Registration: `docs/experiments/seed642-prospective-raw-policy-exact-quality-diagnostic/registration.json`
- Freeze source: `5c4ccce32eb8535c430fb72c3e73f9e8355ba57b`
- Attempt manifest SHA-256: `7a3139a407a6a2eac59257408b8da502edd4594c70a9a3e70d6d263597aeb680`
- Primary results SHA-256: `4e166fb0209f155f02c6c24525b9d772dcc53156e1a0611077582e28c2fca3d4`
- Independent verification: `independent-verification.json` in this directory; status `passed`.
- Verified external archive: `/home/alex/mancala-ai-experiment-archives/seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst`
- Archive size: 213,500 bytes; SHA-256: `73ce7f1aa0dcc80f441a1d82bd1f49ed02a377771c7655f732590dece0dd6c0b`.
- Archive sidecar SHA-256: `ad606670e9e6d328cfbb2ef43af48f5bf0c9821f52f5d34396debbc777c33d53`.
- Archive member inventory SHA-256: `24ab82d8e5a74cd935c26b702cb0ff6dea7a0d8033cdfdc274278341cb6443b6` (9 files; all hashes and safe extraction verified).
