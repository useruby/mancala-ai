# Retrospective value-function quality diagnostic for B512 and S615

**Status:** proposal only; no diagnostic execution is authorized. Any registered
follow-on must use the consolidated experiment lifecycle, a dedicated worktree,
and a registration PR independently reviewed and merged by the project owner
before execution.

## Recommendation and research question

**Recommend a bounded retrospective diagnostic, conditional on a successful
semantics-and-coverage preflight.** Ask whether S615's value predictions are
less accurate than B512's on the accepted Seed 641 exact-value cohort, and
whether those errors are descriptively associated with B/C search-action
divergences in the recorded Seed 643 search. This can test a plausible
mechanism, but cannot establish that value errors caused the lack of search
improvement.

The falsifiable directional hypothesis is that, on the frozen Seed 636
population, S615 has higher paired mean absolute and squared error than B512
against a common, semantically aligned exact outcome target; the difference is
larger in positions where the Seed 643 B and C selected actions diverge than
where they agree. No directional hypothesis is made for calibration slope or
bias. These remain descriptive diagnostics.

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
  reconstructed all 1,536 state-arm searches and 161,637 expansion records,
  replaying 215,501 network forwards. Its verified 127-member archive and
  publication are available; recovery-0001 remains failed and preserved.
  Recovery-0002 publishes search aggregates rather than this value-error
  estimand. Its reconstructed predictions may support a leaf analysis after
  verifying which per-expansion outputs and exact state identities are retained.
- **Historical semantics:** the production search records side-to-move network
  values, with perspective changes governed by turn transitions (including
  extra turns). Historical value targets and any configured value transforms
  must be traced from the authenticated B512/S615 manifests, training data
  recipes, `self_play` target construction, `value_transforms` configuration,
  and value-head inference/routing. A transform may be identity, affine-tanh,
  isotonic, or other registered configuration; checkpoint names or a shared
  nominal range do not prove equal semantics.

### Comparability gate (mandatory stop condition)

Do not treat integer exact margins as network value targets. Establish the
following separately for each model and each proposed location (root and
search leaf):

1. Establish whether the output represents expected terminal score margin,
   W/D/L outcome, or another target; whether it is bounded/normalized and what
   transform is applied; and whether its perspective is the current player,
   root player, or another player.
2. Verify exact action-margin sign and root-player convention against Seed 641,
   then derive a clearly named common outcome target `z ∈ {-1,0,+1}` from the
   best exact root margin for root-state outcome metrics. Do not compare the
   raw scalar prediction numerically to the integer margin.
3. Use B512 and S615 predictions only on identical state identities and inputs.
   If their value semantics differ or cannot be authenticated, report raw
   outputs separately and stop the cross-model error/calibration contrast.
4. For leaf values, identify each exact leaf state and the player to move there;
   derive that state's exact outcome label from the Seed 641 map only if its
   exact state identity and complete exact coverage are present. Root labels
   cannot be assigned to arbitrary leaves. Exclude nonmatching/unlabeled leaves
   and report exact coverage by arm, state, depth/expansion, and terminal status.
5. Reconcile recorded expansion values to model source, routed value, and
   perspective using the authenticated Seed 643 replay contract. Do not run
   model inference or simulations to fill missing observations in this
   retrospective scope.

If the exact root margin magnitude is considered a target, a separate
margin-regression analysis is permissible only if both models' historical
training target is demonstrably that same margin quantity and scale. Otherwise
margin magnitude is a position descriptor/stratum, not the value target.

## Proposed estimand and cohort

Primary estimand: paired finite-cohort difference
`mean_bin(S615 absolute error - B512 absolute error)`, with each of the five
Seed 636 stone-count bins weighted exactly 1/5. Error is `prediction - exact
outcome z`, where predictions have been authenticated as the same current-player
outcome-value semantics and any declared transforms are applied identically.
Negative favors S615. This estimand is on the frozen cohort only, not a
design-unbiased population or playing-strength effect.

Primary cohort is all 512 Seed 636 states with exact labels and authenticated
paired root predictions. Report the frozen 64-state Seed 639 high-TV subset
unchanged as a secondary descriptive cohort, not resampled or reselected.
Preserve state-level pairing and opening clusters. Use the same fixed-bin
standardization for pooled primary summaries; additionally show per-bin and
unstandardized pooled results. Report cluster bootstrap stability intervals
only if the authentic opening-cluster mapping is available and validated;
label them descriptive stability intervals, not confidence intervals.

Search association cohort: states with reconstructed B and C selected actions
and paired search evidence. Classify B/C selected-action divergence before
joining the exact labels. Compare paired value-error contrasts between
divergent and concordant state groups, with counts and cluster-aware summaries.
This is selected, descriptive association: divergence is an outcome of the
search and cannot support causal mediation claims.

## Metrics

1. **Primary:** paired absolute error MAE difference (S615−B512) against exact
   W/D/L outcome `z`.
2. **Secondary:** paired squared error/MSE difference and signed bias
   (`prediction - z`) for each model and their paired difference.
3. **Calibration:** reliability tables by predeclared prediction bins and
   outcome class, Brier score, calibration-in-the-large, and calibration slope
   where sample support permits. Report bin counts; do not make flexible
   recalibration a model-selection step.
4. **Position dependence:** model error contrasts by five frozen stone bins,
   root exact outcome class, absolute exact best-margin bands (descriptors, not
   targets), and high-TV membership. Treat small subgroups as descriptive.
5. **Search-leaf secondary:** same error metrics against exact labels only for
   exact-key-matched leaves. Report coverage/selection mechanism prominently;
   leaf observations are clustered within states and search paths.
6. **B/C divergence:** compare root-error and, where available, matched
   leaf-error differences for B/C action-divergent versus action-concordant
   states. Do not infer the direction of a causal pathway from this association.

## Decision criteria and interpretation

- **Feasibility pass:** all provenance, state-key, perspective, target-scale,
  transform, routing, and paired-coverage checks pass; all required inputs are
  authenticated and independently reproducible. Any failure blocks that
  contrast and is reported as unavailable, not repaired by new predictions.
- **Evidence consistent with the hypothesis:** primary standardized MAE and
  MSE differences both favor B512 (strictly positive S615−B512), the cluster
  stability interval for MAE excludes zero in that direction, and the
  divergence-enriched group shows a larger S615 disadvantage than the
  concordant group. The result remains descriptive and does not establish
  causality or explain all of Seed 643's outcome.
- **No support:** the primary MAE contrast is zero or favors S615, or its
  stability interval spans zero. Report other metrics without reclassifying the
  primary conclusion based on a favorable subgroup.
- **Inconclusive:** insufficient authenticated pairing/leaf exact coverage,
  semantics mismatch, or unstable subgroup support. Do not expand the cohort
  after seeing results.

Calibration metrics and subgroup patterns are secondary and cannot override
the primary criterion. No metric result alone qualifies a model or establishes
playing-strength improvement.

## Limitations

The exact labels are solver outcomes under optimal play for the exact endgame
domain, not stochastic targets drawn from the historical self-play distribution.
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

No training, self-play, new MCTS, evaluation games, or oracle queries. Reuse
only authenticated Seed 641 labels, frozen Seed 636/639 membership, authenticated
model artifacts, and immutable Seed 643 recorded outputs. Expected incremental
compute is low: deterministic joins, validation, arithmetic, and cluster
summaries over hundreds of roots and at most 161,637 recorded expansions; the
actual work is I/O and verification. If existing reconstructed output is
insufficient, budget replay of the 215,501 already-recorded network forwards
(not new simulations) as an explicit upper bound. Quantify concrete
wall/CPU/RAM/disk limits from a synthetic-only implementation dry-run before registration; bind
all limits and source/archive identities in the registration and freeze. Do not
run production inference as a feasibility shortcut.

Recommended registration scope is one retrospective diagnostic with: (a) root
outcome-value comparison as the sole primary analysis, (b) the unchanged 64
high-TV subset as a declared secondary, and (c) search-leaf and B/C divergence
analyses as explicitly secondary and conditional on exact-key coverage. Keep
margin prediction out of the primary unless historical target semantics prove
direct comparability. Use the consolidated lifecycle for worktree creation,
registration review/owner merge, freeze, execution, independent verification,
archive, and publication. Registration PR #662 review status does not itself
authorize this new scientific question; it needs its own registration and owner
merge. No execution should begin before that gate.
