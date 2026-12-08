# Experiment execution checklist

Use this checklist together with the mandatory
[execution protocol](experiment-execution-protocol.md). A failed gate stops
progress; it does not authorize a retry or scope change.

## Before registration PR

- [ ] Work in a dedicated linked experiment worktree; record experiment ID and
      exact `main` base.
- [ ] Register scientific question, estimand, cohort/exclusions, seeds,
      acceptance and stop criteria, resource limits, and retention class.
- [ ] Inventory every direct and transitive command input in
      `input_artifacts`; include format, provenance, and completeness
      validation in the experiment adapter.
- [ ] Use shared lifecycle authorization, artifact inventory, attempt,
      archive, and publication functions. Use the same production input
      consumers for readiness and execution.
- [ ] Run ordinary unit/static checks and synthetic integration. Synthetic
      integration freezes and runs the actual intended command through terminal
      verification, archive verification, and publication preparation.
- [ ] Publish one focused registration PR; obtain independent review and wait
      for explicit owner merge into `main`. The shared lifecycle authorization
      must authenticate the PR and committed registration/protocol objects.
      Freeze attempts from that exact owner-merge commit; any source change
      requires a new owner-merged registration PR and exact merge commit.

## Before each scientific attempt

- [ ] Run repeatable readiness against real inputs using fresh scratch and
      report paths. Confirm complete dependencies, production parsing,
      authentication, and adapter-level input checks.
- [ ] Select the exact execution candidate; require clean-source readiness on
      its exact commit/tree. Any source change requires readiness again.
- [ ] Freeze a create-only attempt manifest binding the exact command,
      configuration, source, inputs, seeds, resources, outputs, and stop rules.
- [ ] Confirm readiness callbacks raise on failed validation and perform no
      scientific workload or modification of existing artifacts. Readiness is
      trusted development code, not a sandbox or execution authorization.
- [ ] Execute only through the shared lifecycle runner. Do not edit frozen
      parameters after observing results.

## After execution

- [ ] Preserve every outcome, including failed/partial attempts; attempt
      records and external archives are create-only.
- [ ] Run shared lifecycle verification and an independent scientific
      verifier for scope, format, completeness, cohort, estimand, and criteria.
- [ ] Archive all required artifacts externally; verify archive hashes and
      inventory. Prepare publication without overwriting prior artifacts.
- [ ] Publish evidence and limitations in a focused results PR; obtain
      independent review and authorized maintainer merge.
- [ ] Remove a worktree only after merged publication, terminal/accounted
      attempts, and complete verified archive/publication evidence.

## Recovery

- [ ] Never automatically retry or resume. A scientific retry requires a
      separate owner-merged registration PR defining its scope and bounds. A
      mechanical recovery requires separate owner-merged authorization naming
      permitted actions, attempt/evidence bounds, resource limits, and stop
      conditions; it cannot broaden scientific scope.
- [ ] Preserve the failed attempt and create a new attempt identity for every
      authorized recovery. If authorization or bounds are unclear, stop.
