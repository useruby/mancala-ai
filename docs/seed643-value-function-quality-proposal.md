# Retrospective value-function quality diagnostic for B512 and S615

**Status:** proposal only; no diagnostic execution is authorized. Any registered
follow-on must use the consolidated experiment lifecycle, a dedicated worktree,
and a registration PR independently reviewed and merged by the project owner
before execution.

## Recommendation and research question

**Recommend a bounded retrospective diagnostic, conditional on a successful
semantics-and-coverage preflight.** Ask whether S615's value predictions agree
less with exact optimal-play root outcomes than B512's on the accepted Seed 641
cohort. Also inspect the 12 known B/C search-action divergences as exploratory
cases. This can test a plausible mechanism, but cannot establish that value
errors caused the lack of search improvement.

The falsifiable directional hypothesis is that, on the frozen Seed 636
population, S615 has higher paired mean absolute error than B512 against a
common, semantically aligned exact optimal-play outcome target. The B/C
action-divergent cases are exploratory examples only and are not part of the
primary decision rule. No directional hypothesis is made for bias or scalar
calibration; these are secondary descriptions.

## Existing evidence and feasibility

- **Cohort:** Seed 636 is a frozen population of 512 reachable states in five
  fixed stone-count bins. Seed 639 defines the unchanged 64-state high-TV
  subset. Its inherited classification remains
  `known-exposure-screened; inherited P-E4 exposure unresolved`.
- **Labels:** accepted Seed 641 contains complete exact legal-action margins
  for the 512 states (2,003 state/action pairs). Margins are integer final-score
  differences from the root side-to-move perspective, with ties retained. The
  best legal margin yields the exact optimal final-score margin at each root;
  its sign yields an exact win/draw/loss outcome.
- **Models:** B512 and S615 artifacts have authenticated bundle membership and
  Git blob identities documented in the Seed 643 production-input audit. Any
  registered run must reauthenticate exact model member digests and receipts
  through the prescribed input authentication path.
- **Search evidence:** Seed 643's frozen three-arm design is A=B512 prior/B512
  value, B=S615 prior/S615 value, C=S615 prior/B512 value; 128 simulations per
  state/arm and one worker. Owner-authorized recovery-0002 independently
  reconstructed all 1,536 state-arm searches and 161,637 expansion records;
  its verified 127-member archive and publication are available. The archive
  contains the original recorded expansions and reconstructed search evidence.
  Before registration, an archive-only feasibility check must establish that
  each of the 512 roots has its expansion record semantically identified as
  the initial root expansion in A and B (not inferred from file order), keyed
  to the same canonical and float32 state identities. C's root value must also
  be available as a B512-routing consistency check against A. The check must
  authenticate expansion index/order, model identity, player perspective,
  value semantics and routing. No inference or replay is in scope. Recovery-0001
  remains failed and preserved.
- **Historical semantics:** the production search records side-to-move network
  values, with perspective changes governed by turn transitions (including
  extra turns). Historical value targets and any configured value transforms
  must be traced from the authenticated B512/S615 manifests, training data
  recipes, `self_play` target construction, `value_transforms` configuration,
  and value-head inference/routing. A transform may be identity, affine-tanh,
  isotonic, or other registered configuration; checkpoint names or a shared
  nominal range do not prove equal semantics. Trace the full B512/S615 lineage:
  parent/checkpoint identities and update schedule; value-target construction
  and transformations; which shared-trunk and value-head tensors were trainable
  at each update; and authenticated pre/post parameter identities or deltas for
  the shared trunk and value head. Where aligned checkpoints exist, compare
  corresponding tensor hashes and parameter deltas; attribute changes to a
  specific update only when its before/after checkpoints or update record are
  authenticated. Report whether the observed comparison is
  agreement with optimal-play outcomes, not accuracy against either model's
  historical training targets. If lineage is incomplete, report that gap and
  do not attribute any error difference to particular training updates. If
  common outcome semantics cannot be authenticated, stop the paired numeric
  comparison.

### Comparability and availability gate (mandatory stop condition)

Do not treat integer exact margins as network value targets. Establish the
following separately for each model and each proposed location (root and
search leaf):

1. Establish whether the output represents expected optimal-play outcome,
   terminal score margin, W/D/L outcome, or another target; whether it is
   bounded/normalized and what transform is applied; and whether its
   perspective is the current player, root player, or another player.
2. Verify exact action-margin sign and root-player convention against Seed 641,
   then derive a clearly named common optimal-play outcome target
   `z ∈ {-1,0,+1}` from the sign of the best exact root margin. Do not compare
   the raw scalar prediction numerically to the integer margin. This measures
   outcome agreement under optimal play; it does not measure historical
   training-target accuracy.
3. Use B512 and S615 predictions only on identical state identities and inputs.
   Validate complete root-pair coverage from the first/initial expansion in A
   and B: exactly one canonical identity, float32 identity, root/expansion
   position and model binding per expected state/arm. Use C's B512-routed root
   value as an additional consistency check against A with absolute tolerance
   `1e-6` and zero relative tolerance. If coverage, model identity, perspective,
   or value semantics do not match, stop the root contrast; do not fill gaps
   with new inference.
4. For leaf values, identify each exact leaf state and the player to move there;
   derive that state's exact outcome label from the Seed 641 map only if its
   exact state identity and complete exact coverage are present. Root labels
   cannot be assigned to arbitrary leaves. For the value-source contrast, pair
   the S615-routed B-arm prediction with the B512-routed C-arm prediction only
   for identical leaf states with authenticated outputs. Report unique matched
   leaf-state coverage separately from repeated expansion occurrences. Any
   mismatch or missing label excludes that leaf pair, not the complete root
   analysis. No replay or inference may fill missing observations.

If the exact root margin magnitude is considered a target, a separate
margin-regression analysis is permissible only if both models' historical
training target is demonstrably that same margin quantity and scale. Otherwise
margin magnitude is a position descriptor/stratum, not the value target.

## Proposed estimand and cohort

Primary estimand: paired finite-cohort difference
`mean_bin(S615 absolute error - B512 absolute error)`, with each of the five
Seed 636 stone-count bins weighted exactly 1/5 over the complete frozen 512-state
cohort. Error is `prediction - exact outcome z`, where `z` is the exact
optimal-play outcome from the root side-to-move perspective and paired
predictions have passed the semantics and coverage gate. Positive favors B512;
negative favors S615. This is optimal-play outcome agreement on the frozen
cohort, not accuracy against historical training targets, a broader population
effect or a playing-strength effect.

Define the practical effect threshold before inspecting any prediction errors:
`δ = 0.02` absolute outcome-value units for the standardized MAE difference.
On the `[-1,+1]` signed outcome scale, 0.02 is 1% of the full signed span; if
interpreted as a calibrated binary win/loss expectation (`2p-1`), it corresponds
to a one-percentage-point win-probability shift. It is a minimum practically
meaningful contrast, not an estimate derived from observed errors. Classify the
finite-cohort point estimate as `S615_practically_worse` if it is greater than
`+δ`, `S615_practically_better` if below `-δ`, and `no_practically_meaningful_difference`
within `[-δ,+δ]`. The bootstrap interval does not determine this classification.

Primary cohort is all 512 Seed 636 states with exact labels and authenticated
paired root predictions. Report the frozen 64-state Seed 639 high-TV subset
unchanged as a secondary descriptive cohort, not resampled or reselected.
Preserve state-level pairing and opening clusters. Also show per-bin and
unstandardized pooled results. As a secondary stability description, resample
the observed 218 opening clusters with replacement and retain all states in
each sampled cluster;
reject and continue any replicate missing a stone-count bin until 20,000 valid
replicates. Use fixed RNG seed `64320261202`, percentile endpoints at 2.5% and
97.5% with Type-7 linear interpolation. Recompute the same fixed-bin paired MAE
contrast in every replicate. These are descriptive stability
intervals, not confidence intervals, and do not gate the finite-cohort point
estimate classification.

Search case diagnostics: the 12 known B/C action-divergent states are a fixed,
exploratory case set. Summarize their root-error pairs and exact action labels;
do not test enrichment against concordant states or use these cases in primary
acceptance/classification. Do not compare these cases with a concordant-state
group or claim subgroup enrichment. Divergence is a post-search outcome and
supports no causal mediation claim.

## Metrics

1. **Primary:** paired absolute error MAE difference (S615−B512) against exact
   W/D/L outcome `z`.
2. **Secondary:** paired squared error/MSE difference and signed bias
   (`prediction - z`) for each model and their paired difference.
3. **Scalar calibration:** reliability summaries using five fixed equal-width
   prediction bins on `[-1,+1]`, edges `[-1,-0.6,-0.2,0.2,0.6,1]` (left-closed,
   right-open except the last bin, which includes `+1`); report counts, mean
   prediction and mean observed `z` in each bin, plus descriptive
   OLS calibration intercept and slope for `z ~ prediction` if estimable.
   Omit multiclass W/D/L Brier scoring unless authenticated class probabilities
   are available; do not infer class probabilities from a scalar value.
4. **Position dependence:** paired errors by five frozen stone bins, exact root
   outcome class, absolute exact best-margin bands `0`, `1`, `2–3`, `4+` score
   points, and the unchanged high-TV subset. Margin bands are descriptors, not
   value targets. Treat small subgroups as descriptive.
5. **Search leaves (conditional secondary):** compare only identical leaf
   states with paired authenticated predictions, exact labels, and aligned
   player perspective. Deduplicate to one observation per unique state for the
   paired metric; verify repeated predictions for a state are consistent and
   report expansion-occurrence counts separately. Account for candidate,
   matched, unmatched, terminal and exact-label-covered states per arm. Unpaired
   arm-selected leaf populations are never treated as paired. Inadequate leaf
   coverage omits this secondary analysis without invalidating the root result.
6. **B/C divergence cases:** descriptive review of the 12 fixed cases only.

## Decision criteria and interpretation

- **Feasibility pass:** all provenance, state-key, perspective, target-scale,
  transform, routing, and paired-coverage checks pass; all required inputs are
  authenticated and independently reproducible. Any failure blocks that
  contrast and is reported as unavailable, not repaired by new predictions.
- **Finite-cohort classification:** apply the predeclared `±0.02` practical
  threshold to the fixed one-fifth-bin standardized MAE point estimate. Do not
  require a bootstrap interval to exclude zero, MSE direction, or subgroup
  enrichment. Report bootstrap stability, secondary metrics and 12 divergence
  cases separately; none overrides the primary classification.
- **Blocked root analysis:** incomplete paired root coverage, failed A/B/C
  identity or routing checks, or unresolved semantics means the primary is
  unavailable, not repaired with new inference. No expansion of the cohort or
  post-result threshold changes.

Calibration metrics and subgroup patterns are secondary and cannot override
the primary criterion. No metric result alone qualifies a model or establishes
playing-strength improvement.

## Limitations

The exact labels are solver outcomes under optimal play for the exact endgame
domain, not stochastic targets drawn from the historical self-play distribution
or the models' historical training-target labels.
The 512-state cohort and high-TV subset are finite and exposure-screened, with
unresolved P-E4 ancestry. Root exact outcome quality and leaf quality answer
different questions: search leaves are selected by model-dependent paths, so
their distribution differs by arm. Seed 643 attempt-0002 and recovery-0001
remain failed, while separately authorized recovery-0002 completed the
scientific reconstruction and verified its archive. The original attempt still
lacks a successful attempt-specific domain resource receipt. Reuse of expansion
predictions for this new estimand must be registered and independently verified;
prior reconstruction does not authorize it. Associating errors with B/C action
divergence is post-search and descriptive, not causal.

## Resource cost and recommended scope

Archive-only analysis: no training, self-play, new MCTS, evaluation games,
oracle queries, model inference, or replay of the 215,501 network forwards. If
the existing initial root predictions are absent or unusable, stop and request
a separately reviewed scope amendment; do not fill them by inference.

The recovery-0002 archive is 1,128,189,106 compressed bytes with 127 verified
members and 2,803,072,715 declared uncompressed bytes (including a 1,643,761,792
byte simulation-trace member not needed by this diagnostic). The earlier
recovery measured 180.219 seconds wall and 3,506,130,944-byte process high-water
RSS while doing model replay and full reconstruction, which is an upper-context
reference, not the expected cost of this smaller archive-only analysis. For the
registered diagnostic, budget an expected 10 minutes wall, 5 minutes CPU, under
4 GiB working memory, at most 16 GiB scratch/free-disk requirement to authenticate
and safely unpack the archive and upstream evidence, one worker, and at most
1 GiB published outputs. Freeze hard limits of 3,600 wall seconds, 1,800 CPU
seconds, 8 GiB address space/RSS cap, 16 GiB minimum free disk and 1 GiB output
storage; use the shared lifecycle and existing archive/input consumers. Confirm
these conservative bounds with synthetic-only implementation checks and archive
inventory sizes before registration. Store no extracted duplicate evidence in
the publication; publish concise results and required receipts only.

Recommended registration scope is one retrospective, archive-only diagnostic
with: (a) complete paired root-outcome-value comparison as the sole primary,
(b) MSE, bias, scalar calibration, descriptive cluster stability, margin
strata, and unchanged 64-state high-TV subset as secondaries, and (c) the 12
B/C divergence cases and exact-key-matched leaf analysis as exploratory and
conditional. Keep margin prediction out of the primary unless historical target
semantics prove direct comparability. Use the consolidated lifecycle for
worktree creation, registration review/owner merge, freeze, execution,
independent verification, archive, and publication. Registration PR #662 review status does not itself
authorize this new scientific question; it needs its own registration and owner
merge. No execution should begin before that gate.
