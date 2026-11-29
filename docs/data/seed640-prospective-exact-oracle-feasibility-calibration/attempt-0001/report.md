# Seed 640 exact-oracle calibration — attempt 0001

## Outcome

The registered calibration completed from owner-merged source commit
`a97eb478f7ff903b9dfb66ad3e0452084ad6a5e8` (PR #644, merged by `useruby`).
The non-solving readiness check passed before freezing. The lifecycle completed
with exit status 0, and both lifecycle integrity verification and the independent
domain verifier passed.

## Registered scope and observations

The run used exactly the 20 preregistered Seed 636 roots (four roots in each
active-pit-stone bin 17–21), queried every legal root action twice, and did not
query any other state. Independent reconstruction verified all 20 complete
integer action-margin maps, including exact optimal-action ties, against a
separately rebuilt native solver. The independent rebuild matched the registered
binary SHA-256.

The 20 roots contained 82 legal action margins in total; all 82 agree exactly
with the independent solver, including every tied optimum.

The verifier reconstructed all 512 population roots and their 2,003 legal-action
pairs. The projected complete-population runtime was 4.8986302386 seconds,
within the registered 86,400-second limit. Reconstructed measured peak RSS was
2,194,690,048 bytes, within the registered 17,179,869,184-byte limit. The
lifecycle terminal record reports 12.0346067 seconds elapsed; its process-wide
child high-water RSS interpretation is 1,423,216,640 bytes. The independent
verifier reports 10.297566 CPU seconds from the preserved attempt evidence.

## Acceptance and classification

All registered scientific criteria passed: exact coverage, deterministic
repetition, exact independent margin/tie agreement, projected runtime, memory
budget, and no out-of-cohort queries. The result supports the registered
feasibility hypothesis for the measured projection; it does not authorize
full-population oracle execution, MCTS, training, evaluation games, or candidate
promotion. The result is a feasibility calibration, not a qualification claim.

## Reproducibility and archive

- Freeze manifest SHA-256: `07b76e6c3c025ab1fba14bf4191f180355f9b279df47f40063866a4a7f300ec4`
- Domain verification: `independent-verification.json`
- Lifecycle receipts, small outputs, and archive metadata: this directory
- Verified archive: `/home/alex/mancala-ai-experiment-archives/seed640-prospective-exact-oracle-feasibility-calibration--attempt-0001.tar.zst`
- Archive size: 59,590 bytes
- Archive SHA-256: `43f10e7d05a1f775be21e15034ac9de573c1ebadadfe69dcc81a67b83afe1c18`
- Archive member manifest SHA-256:
  `d8bee452cbacaa715ae9df1d7ff6fff80410ec49a5f44c5c4bbf9cf3e4cfb1d1`

The archive integrity check passed for all 11 members. Preparation artifacts,
including the non-query independent build audit, are retained separately under
the main checkout's ignored `.tmp/seed640-attempt-0001-preparation/` directory.

## Next step

Independent review and owner merge of this results PR. No further oracle
workload is authorized by this registration.
