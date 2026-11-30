# Seed 641 attempt-0001 verification-only recovery

This recovery authorizes only the outstanding physical-copy verification of
completed `attempt-0001`. It does not authorize execution, resumption, retries,
attempt-0002, or tablebase queries outside verification of the frozen 512-state
population.

The original execution worktree remains at frozen source commit
`e96e4d75559bfcd3776a3ddd5e8c518a1f815704`, with its original registration,
manifest, completed receipt, output hashes, and verified archive. The corrected
verifier is maintained in this separate source tree. Recovery authorization is
mandatory whenever the verifier source commit or tree differs from the frozen
execution commit/tree, or when the verifier source tree is dirty. The verifier
reauthenticates the frozen execution tree through `validate_attempt`; its recovery
entry point also requires this correction to be present at its exact owner-merged
GitHub PR merge commit and verifies the committed recovery authorization object.
The verification report records both execution and verifier commit/tree
identities.

The authorization binds attempt-0001's manifest and output hashes, the existing
verified archive/sidecar identities, and the preserved failed-verification
receipt. The authorization explicitly sets both `execution_authorized` and
`attempt_0002_authorized` to false.

After independent review and owner merge of the corrective PR, run the verifier
from the corrective worktree checked out at the PR merge commit, using fresh
create-only output paths:

```sh
python -m ml.alphazero_lite.verify_seed641_exact_oracle_benchmark \
  --attempt-dir /home/alex/Mancala/ai/.worktrees/seed641-prospective-complete-exact-oracle-benchmark/.experiment/runtime/attempts/attempt-0001 \
  --output /home/alex/Mancala/ai/.tmp/seed641-attempt-0001-recovery-verification.json \
  --physical-copy-root /home/alex/Mancala/ai/.tmp/seed641-attempt-0001-recovery-physical-copy \
  --recovery-authorization docs/data/seed641-prospective-complete-exact-oracle-benchmark/attempt-0001-verification-recovery-authorization.json
```

The independent build copies the authenticated source into
`native/kalah_v1_tablebase/kalah_v1_tablebase.cc` under the physical-copy root
and compiles that relative path with the unchanged registered GCC recipe. The
registered executable SHA-256 check remains mandatory. The recovery verifier
does not invoke the attempt runner or alter any attempt/archive files.

See `attempt-0001-verifier-rebuild-diagnosis.json` for preserved source and
binary identities, `readelf`/`objdump` diagnosis, and the compile-only physical
copy result. No executable was launched and no tablebase was opened during that
diagnosis.
