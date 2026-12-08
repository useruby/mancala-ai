# AGENTS

## Mandatory experiment execution protocol

All research experiments MUST follow
[`docs/experiment-execution-protocol.md`](docs/experiment-execution-protocol.md).
Before planning, implementing, executing, resuming, verifying, publishing, or
cleaning up an experiment, agents MUST read and follow that document.

This requirement applies to all experiments, including training, self-play,
evaluation, benchmark generation, exact solving, retrospective diagnostics,
ablations, and feasibility studies.

Agents MUST NOT:

- Execute experiments directly from the main checkout.
- Execute an experiment without its registration PR being merged by the project
  owner.
- Modify frozen experiment parameters after observing results.
- Overwrite previous attempt artifacts.
- Perform unauthorized retries.
- Delete worktrees containing unpublished or unarchived experiment artifacts.
- Merge their own experiment PRs.
- Bypass the protocol for small or inexpensive experiments.
- Treat readiness as a security sandbox or use it to run scientific workloads.
- Replace shared lifecycle authorization, artifact inventory, input consumers,
  readiness, attempt-record, archive, or publication mechanisms with
  experiment-specific duplicates.

An experiment-specific instruction may add scientific requirements but MUST NOT
weaken the standard execution protocol. If the protocol cannot be followed,
stop and report the concrete blocker. Do not silently bypass it or invent
alternative infrastructure.

Ordinary unit tests and synthetic implementation regression tests are not
research experiments and do not require experiment registration.

Every experiment MUST use the shared explicit-PR owner-merge authorization and
freeze its attempt from the exact owner-merge commit. It MUST register a
complete artifact/dependency inventory; authorization registrations MUST
include `execution_scope` and hashed `protocol_documents`. Experiments MUST use
shared production input consumers for readiness and execution, pass repeatable
real-input readiness before freezing, and pass clean-source readiness on the
exact execution candidate. Synthetic integration MUST exercise the actual
frozen command and lifecycle through verification, archive, and publication.
Attempt records and external archives are create-only. Preserve failed
attempts; a mechanical
recovery requires separate explicit authorization and MUST be bounded by that
authorization. Keep repeatable development validation distinct from authorized
scientific execution. Experiment-specific adapters own scientific scope and
input-format validation, completeness checks, and independent scientific
verification; they MUST call the shared production consumers rather than
reimplement lifecycle mechanics. Readiness authentication callbacks MUST raise
on failed validation, MUST NOT perform scientific workloads, and MUST NOT
modify existing artifacts.

## Arena Execution

- Run arena opening pairs with 18-way pair-level parallelism by default, using the registered CPU and memory limits for the experiment. Keep the search worker count inside each game at the preregistered value (normally one); pair-level concurrency must not silently change per-game search semantics.
- Bind the concurrency level and runtime limits into the execution freeze before launching games. Do not change the concurrency of an active frozen run; stop and preserve it, then prepare a new frozen run if resource settings must change.

## PR Creation

- When a user asks to create a PR, first inspect `git status --short`, `git diff` for intended files, and `git log --oneline -10`.
- Stage only the intended files for the task. Do not include unrelated untracked paths or user work.
- Create a focused commit with a concise message that matches recent repo style.
- Push the working branch and open the PR with `gh pr create` against `main` unless the user says otherwise.

## Waiting For Review

- After requesting review, wait for review comments before making follow-up changes unless the user asks for more work immediately.
- To check review state, inspect both the PR view and the requested-reviewers API when needed:

```bash
gh pr view PR_NUMBER --json reviewRequests,reviews,latestReviews
gh api repos/useruby/mancala-ai/pulls/PR_NUMBER/requested_reviewers
```

## Addressing Review Comments

- When review comments appear, automatically address them unless the user asks to review them first or a comment is ambiguous.
- Before editing, read the exact review comments and inspect the referenced code carefully.
- Make the smallest correct fix that resolves the feedback.
- Run the relevant verification for the changed code.
- Commit the fixes, push the branch, and reply on the PR with a concise summary of what was addressed when appropriate.
- If a review comment is unclear, conflicting, or would require a product decision, stop and ask the user one short clarifying question.

## Temp Files and Scratch Space

- NEVER write experiment artifacts, venvs, datasets, or model outputs to `/tmp`.
  `/tmp` is a tmpfs mount with a per-user quota — filling it breaks developer tools
  (opencode/Bun fails to start with `Failed to open library ... libopentui-*.so`
  because it cannot extract its native lib).
- Use the repo-local `./.tmp/` directory (gitignored) for run artifacts instead.
- If a tool needs temp space outside the repo, use `~/tmp` and export
  `TMPDIR=$HOME/tmp` and `BUN_TMPDIR=$HOME/tmp`.
- When tools start failing with "Disk quota exceeded", check `du -sh /tmp/*`
  and delete stale run dirs whose results are already recorded elsewhere.
  Orphaned `/tmp/.9adb*.so` extracts and `pyright-*`/`pymp-*` caches are always safe to delete.
