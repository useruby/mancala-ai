# Seed 644 retrospective value-function quality protocol

**Version:** 1.0, registration PR scope only. This document fixes the estimand,
cohort, methods, resource bounds, and stop conditions. It does not authorize an
attempt until the explicit registration PR is independently reviewed and merged
by `useruby`.

## Question and interpretation

On the immutable Seed 636 512-state cohort, compare authenticated B512 and S615
root value predictions against a common exact optimal-play root outcome. The
primary hypothesis is directional: S615 has higher paired absolute error than
B512. The estimand is outcome agreement on this finite exact-labeled cohort, not
accuracy against either model's historical training labels, broader-population
performance, or playing strength. A root prediction's sign and the exact label
both use the root side-to-move perspective.

## Inputs and feasibility disposition

- Seed 636 contributes exactly 512 frozen reachable states in five fixed
  stone-count bins (17–21) and frozen opening-cluster identities.
- Seed 639 contributes the unchanged 64-state high-TV subset and the fixed set
  of 12 B/C action-divergent root identities. Membership is authenticated, not
  recomputed or selected by this analysis.
- Seed 641 contributes complete exact legal-action margins on all 512 roots.
  The best exact legal margin is converted to the common outcome label
  `z ∈ {-1, 0, +1}` by its sign. Raw integer score margins are never used as
  value targets.
- Seed 643 recovery-0002 contributes recorded A/B/C search expansion values.
  Feasibility authenticates 512 initial root expansions for each arm (1,536
  total), identical root states across arms, route identities, model bindings,
  side-to-move perspective, and finite outputs in `[-1,+1]`. C routes the
  B512 value; its initial root value matches A within absolute tolerance
  `1e-6`, zero relative tolerance. No missing prediction is regenerated.
- The recovery-0002 archive is authenticated at SHA-256
  `64061ad09febe3e9d2870ae2770ab98ede04e98405b07eab161991fd8671d260`, with
  all 127 members verified. Its historical protocol member
  `physical-copy/registered-source-inputs/input-019-experiment-execution-protocol.md`
  has the unchanged registered digest `69a77cdc24e2828f92d8d9eb96c75f619aa594240910c1684835fc1245519d6b`.
  The exact bytes are committed as an immutable Seed 644 input snapshot and
  mapped only while copying Seed 643's unchanged historical registration. The
  shared lifecycle rehashes the committed snapshot as a direct Seed 644 input.
- B512 and S615 share authenticated P-E4 parent checkpoint
  `2ecc98ac7e7cd3968d08b599be96da883387b62f9c47b134b9ff11b2ac3edbad`.
  Both 512-update runs used policy cross-entropy only and froze the value head.
  Authenticated checkpoint tensor comparison confirms all 14 shared input and
  residual trunk tensors changed from the parent in both models, while all four
  value hidden/head tensors are byte-identical between B512, S615, and P-E4.
  Thus later value predictions can differ through the shared trunk even though
  no value-head tensor was updated in these runs.
- The Seed 622 provenance audit records missing P-E4 training-state ancestry.
  The original P-E4 value-target recipe/transform history is therefore
  incomplete. This limitation is reported; no value-error difference will be
  attributed to a particular update or described as historical-target
  accuracy. It does not change the primary comparison's common exact outcome
  target. Recorded Seed 643 values are side-to-move scalars in `[-1,+1]`; no
  integer-margin-to-value conversion is used. The authenticated Seed 615
  evaluation freeze records `normalize_values: false` and binds its source
  `self_play.py`; the authenticated Seed 643 attempt-0002 freeze also records
  `normalize_values: false`, and its expansions record `value_perspective`.
  No custom value transform is registered for these recorded search outputs.
  The value-transform implementation and historical source-closure report are
  registered inputs. A missing P-E4 training ancestry is not repaired by
  inferring a target from the model name or scalar range.
- If any artifact, label coverage, state identity, source routing, perspective,
  or scalar outcome semantics fail authentication, the root comparison is
  unavailable and stops without new inference or replay.

Readiness performs only authentication, completeness, routing, and parameter
identity checks. It does not compute prediction errors, error contrasts,
calibration summaries, or diagnostic classifications.

## Primary finite-cohort estimand

For every one of the 512 states, compute absolute error
`|prediction - z|`. Within each of the five frozen stone bins, average the
paired difference `S615 absolute error - B512 absolute error`; average those
five bin means with exactly weight `1/5` each. Positive values favor B512.
Also report the unstandardized pooled difference and the five bin summaries.

The prespecified practical threshold is `δ = 0.02` absolute outcome-value
units. Classify the finite-cohort point estimate as:

- `S615_practically_worse` when the difference is strictly greater than `+0.02`;
- `S615_practically_better` when it is strictly less than `-0.02`;
- `no_practically_meaningful_difference` on the closed interval `[-0.02,+0.02]`.

The descriptive bootstrap interval does not determine this classification.

## Secondary root summaries

Report paired MSE difference, per-model signed bias and paired bias difference;
per-stone-bin results; exact outcome class; absolute exact best-margin bands
`0`, `1`, `2–3`, `4+`; and the unchanged high-TV 64-state subset. Margin bands
are position descriptors, never value targets. Report scalar reliability in
five fixed prediction bins with edges `[-1,-0.6,-0.2,0.2,0.6,1]`, left-closed
and right-open except the last bin includes `+1`; report bin counts, mean
prediction and mean observed outcome. Report descriptive OLS intercept and
slope for `z ~ prediction` when estimable. Do not infer class probabilities
from a scalar or report multiclass Brier scores without authenticated class
probabilities.

### Opening-cluster stability bootstrap

Resample the observed 218 opening clusters with replacement, sampling exactly
218 cluster indices per replicate and retaining every state in each sampled
cluster (including multiplicity). Sort cluster IDs lexicographically before
sampling. Use a version-independent SplitMix64 unsigned 64-bit generator seeded
with `64320261202`: increment state by `0x9E3779B97F4A7C15` modulo `2^64`, then
apply the standard SplitMix64 xor-shift/multiply constants
`0xBF58476D1CE4E5B9` and `0x94D049BB133111EB`. For a draw in `[0,n)`, let
`limit = floor(2^64/n) * n`; reject 64-bit values at or above `limit` and use
`value mod n`. Reject a replicate if its sampled states omit any stone bin.
Continue until 20,000 valid replicates, with a hard maximum of 2,000,000
resampling attempts. Stop if that maximum is reached. Recompute the same fixed
one-fifth-bin paired MAE difference in every valid replicate. Report percentile
endpoints 2.5% and 97.5% using Hyndman–Fan Type 7 linear interpolation. These
are descriptive stability intervals, not confidence intervals and not a
classification gate. Do not bootstrap or reselect the frozen high-TV subset.

## Fixed exploratory and conditional analyses

- Review only the 12 frozen B/C action-divergent states. Report each B512/S615
  root-error pair and the exact legal-action labels. Do not compare with a
  concordant group, test enrichment, or make a causal-mediation claim.
- Conditional leaf analysis pairs only S615-routed B-arm values with B512-routed
  C-arm values for identical canonical and production-float32 leaf identities,
  equal player perspective, and exact labels present in the Seed 641 map. Do
  not assign root labels to other leaves. Verify repeated predictions for a
  state are consistent, deduplicate to one observation per unique state, and
  report expansion occurrence counts separately. Account for candidate,
  matched, unmatched, terminal, and exact-label-covered counts by arm. Never
  treat arm-selected unpaired leaf populations as paired. Missing/inadequate
  leaf coverage omits only this secondary analysis.

## Determinism, resource bounds, and retention

- One CPU worker; no model inference, network-forward replay, oracle calls,
  MCTS, self-play, training, or evaluation games. Expected wall time 600
  seconds; expected working memory below 4 GiB; hard wall limit 3,600 seconds;
  hard CPU limit 1,800 seconds; `RLIMIT_AS` address-space cap 8 GiB; minimum
  free disk 16 GiB.
- Maximum analysis inputs: 512 roots, 1,536 initial root-arm predictions, the
  authenticated 127-member Seed 643 recovery archive, and 20,000 valid
  bootstrap replicates / 2,000,000 bootstrap attempts.
- The analysis command caps additional diagnostic/publication output at 1 GiB.
  Input-copy and archive-extraction scratch are separately bounded by 16 GiB;
  do not retain extracted duplicate archives in publication. Final readiness
  records 2,128,429,547 bytes of registered input copies (including duplicate
  path coverage), 5,910,099,474 bytes of authenticated archive-member content,
  and a conservative `2 × copied inputs + expanded members` scratch estimate
  of 10,166,958,568 bytes. Lifecycle archive and publication remain shared
  production operations.
- Use one create-only attempt identity. Any input, identity, coverage, semantic,
  independent-verification, or resource failure stops the attempt; no retries,
  resumes, altered thresholds, or replacement inputs are permitted.

## Acceptance and stop conditions

The primary output must contain exactly 512 paired root rows, identity-bound
predictions and exact outcomes, all five bins, the unchanged 64-state subset,
the 12 fixed exploratory cases, the prespecified primary point estimate and
classification, secondary summaries, deterministic bootstrap evidence, and
the historical-target limitation above. An independent verifier must reproduce
the input joins, root rows, all summaries, bootstrap intervals, and classification
from the archived authenticated evidence. Missing criteria are reported as
unavailable; they are never inferred from successful lifecycle execution.

No diagnostic calculation may run before this registration PR receives
independent review, is merged by `useruby` into `main`, and passes repeatable
real-input readiness followed by clean-source readiness on the exact merge
commit. That merge commit is the sole source identity for the authorized attempt.
