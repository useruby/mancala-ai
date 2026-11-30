# Seed 641 attempt-0001 results and recovery verification

## Classification

The registered complete exact-oracle benchmark passed. This is an exact-label
benchmark for the frozen Seed 636 population, not a playing-strength result.
Attempt `attempt-0001` remains the sole execution attempt. The verification
recovery authorized only independent verification; it authorized neither
execution nor attempt-0002.

## Source and attempt identities

| Identity | Commit / digest |
|---|---|
| Registration PR | [#646](https://github.com/useruby/mancala-ai/pull/646), merged by `useruby` |
| Original execution source commit | `e96e4d75559bfcd3776a3ddd5e8c518a1f815704` |
| Original attempt manifest SHA-256 | `d283313f576788ef3a66645025f39f62809c62cdd4747ffe2eb1e91e226fb70d` |
| Original attempt terminal receipt SHA-256 | `7340193e363d2a2f005567b5a07712dc018a16ef793dc8c33575d086de6f5175` |
| Corrective verifier PR | [#647](https://github.com/useruby/mancala-ai/pull/647), merged by `useruby` |
| Verification source commit | `a27e8c506c1a1213615b12e221991d326c97b585` |
| Verification source tree | `a48c207ce43b3eb8b20dfb1aeb40d452cef599ab` |
| Recovery authorization SHA-256 | `6fdb0addb8185f173ed40eb3158ecb4c21e90bdaf2ab376a2b8d33efe29187cd` |

The original execution worktree remains at its frozen source commit. The
physical-copy verifier ran from the exact owner-merged corrective commit in the
separate verification worktree. Recovery authorization authenticated all
registered attempt artifacts, the preserved prior verification-failure
evidence, and the original verified archive and sidecar before any independent
oracle queries.

## Acceptance criteria

| Registered criterion | Observation | Result |
|---|---|---|
| Complete ordered frozen population | 512 states; stone-bin counts 103/103/102/102/102 | Pass |
| Complete legal-action coverage | 2,003 legal-action margins | Pass |
| Independent physical-copy reconstruction | 18 registered input artifacts hash-verified; legality, state identities, order, quotas, regret, WDL, and optimal-action ties reconstructed | Pass |
| Independent native rebuild | Registered GCC recipe; rebuilt binary SHA-256 `d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48`, matching the required native executable identity before queries | Pass |
| Independent margin reproduction | 512 independent root queries; every complete action-margin map and optimal-action tie set matched | Pass |
| Seed 640 overlap | 20 calibration roots and all 82 action margins matched, including optimal-action ties | Pass |
| Resource acceptance | Verifier 10.39 wall seconds, 8.92 CPU seconds, 1,581,346,816 peak RSS bytes, 721,774,852 physical-copy bytes; below 86,400-second wall/CPU, 17,179,869,184-byte RSS, and 5,368,709,120-byte storage limits | Pass |

The original execution receipts independently report 13.47 seconds domain wall
time, 11.21 CPU seconds, 2,155,716,608 peak RSS bytes, and 1,018,168 output
bytes, also within registered limits. The verifier report and the dedicated
Seed 640 overlap record are in `verification-recovery/`.

## Evidence and archive

The original execution evidence is published in this directory, including its
manifest, completed receipt, authorization, execution receipt, result summary,
archive reference, and original archive sidecar. The original verified archive
is retained separately and was not replaced.

The successful physical-copy verification report, 80-member recovery evidence
inventory, separate recovery archive reference, and exact 82-margin Seed 640
overlap check are in `verification-recovery/`. The separate recovery archive
was safely extracted and verified against its member inventory and hashes.

- Original attempt archive SHA-256:
  `75d25f0398e6a69ff153b03b882042b44da951c362b0abd90cc536350a732340`
- Recovery archive: `/home/alex/mancala-ai-experiment-archives/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.tar.zst`
- Recovery archive size: `283031912` bytes
- Recovery archive SHA-256:
  `46452dc82eb54419f3b338e4080862111c65995ebec198ca92a91652da34e11f`
- Recovery archive manifest SHA-256:
  `f7b1e87200864e2b010772fa4ae9d4d60cbb01c2747c29da5343b6d8fddc7bcc`

## Limits and next step

Seed 641 establishes exact labels and their independent reproduction for this
registered population. It does not resolve inherited P-E4 exposure and does not
support a strength or promotion claim. No downstream experiment is initiated by
this result. The original execution and verification worktrees remain retained
pending results acceptance.
