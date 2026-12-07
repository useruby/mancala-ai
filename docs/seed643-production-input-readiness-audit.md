# Seed 643 production-input readiness audit

## Scope and repeatable command

The readiness entry point calls `authenticate_registered_inputs`, the same
production authentication implementation used by recovery-0002. It copies all
registered inputs and the historical source blob into a fresh scratch directory,
then resolves all production input paths exclusively through those copies.
It authenticates receipts and archives and parses the already-recorded JSONL
formats. It does not call recovery reconstruction, model inference, PUCT replay,
scientific metric code, oracle code, training, or game execution.

From the recovery worktree, use a fresh ignored path each time:

```sh
python -m ml.alphazero_lite.seed643_recovery_readiness \
  --repo . --scratch /path/to/ignored/seed643-recovery-0002-readiness-NNNN
```

The command is create-only for its scratch root and fails closed on identity,
digest, archive inventory, receipt, path-rebinding, or JSONL shape mismatches.

## Complete dependency inventory

The registered artifact inventory is the union of the 44
`input_artifacts` entries in
[`seed643-prospective-controlled-mcts-attribution/registration.json`](experiments/seed643-prospective-controlled-mcts-attribution/registration.json)
and the 13 entries in the recovery registration in this PR. Three paths are
shared, giving **54 unique registered artifacts**. The registration maps retain
the exact path and SHA-256 for each input. In addition, the historical encoder
Git object below is authenticated and copied as a source dependency, yielding
55 disposable physical copies. The readiness result prints the complete
path/digest inventory and a canonical inventory SHA-256.

The recovery authentication import closure contains 25 Python source modules.
Their historical blob identities are pinned to the authenticated PR #657
source commit `af445dac7094d0be7adaba112f01561179a1badc`. Seven are individually
listed in the Seed 643 attribution registration; the rest are bound by that
source commit's Git tree.

| Source file | Git blob at `af445dac7094d0be7adaba112f01561179a1badc` | Individually listed by Seed 643 attribution registration |
|---|---|---|
| `arena.py` | `0a49da4fa1f0df800c9e65a96c5638b3e1d3c03c` | yes |
| `classic_mcts.py` | `374e11c429360f6342f2984431635068c6ead892` | no |
| `endgame_tablebase.py` | `d5a83847db20a509735de5dec755463ab7b8dce8` | no |
| `eval_cache.py` | `1537e758d0047fc6f36e03f4121129a60e8b3372` | no |
| `exact_root_decision.py` | `15780731e7f7148ea6f53ea248e3d33f1ecaed01` | no |
| `exact_root_policy_targets.py` | `439fb2b3af0b4abbaa10399659f95312ce91a2a5` | no |
| `experiment_lifecycle.py` | `675e25dcb9817f8fb8abc173ad8e2e7511d8edef` | yes |
| `input_encodings.py` | `067f2f2f49ac950e6a183b98adc6bbef525d6f06` | no |
| `kalah_rules.py` | `3aa2c275ad24bed9660c835d77cdfe9a7fbc506b` | yes |
| `native_exact_root_tablebase.py` | `da6e2c9a324006aea53fafb88ca4ef75917ad012` | no |
| `opening_cache.py` | `229feeb9f46a7af15a0364b23332036bc146a568` | no |
| `opponent_pool.py` | `478ed63cf1e85f14d7c47722d44bd1525049d38c` | no |
| `runtime_search_policy.py` | `d14366af985155d8040a7ccffb475889594e0e32` | no |
| `search_ablation.py` | `7c68caed213e5f56df15a26f5edbd4e4973c44b8` | no |
| `seed639_policy_prior_classification.py` | `a70f27c45263b679c148dd0a09b0c710b3b6149f` | yes |
| `seed641_authorization.py` | `730490a26b026a0600b26ddd7838d530b89dae94` | yes |
| `seed641_exact_oracle_benchmark.py` | `c84d2c06dc0e0969800afc91ae6c948f071a7591` | no |
| `seed642_authorization.py` | `fefe2eb4bc8bc6badac2248506d98b26b304b457` | no |
| `seed642_raw_policy_exact_quality.py` | `4381f1142f7f6e60867d1702ebf5f3397f4d6d1a` | yes |
| `seed643_authorization.py` | `2c651895715399c57a331b9745e06f4232766a1e` | no |
| `seed643_mcts_attribution.py` | `198f0367500d3354bbba37b8cd33c3a251f79466` | no |
| `seed643_post_search_recovery.py` | `1320a952af3999978f6e092560f72e0d6a1e2c00` | no |
| `self_play.py` | `ed39fe07b15de905f5bcce02a9c10966b764727e` | yes |
| `value_transforms.py` | `05bb64dae71c98b7ce2904a28464a1d1f690773d` | no |
| `verify_seed643_mcts_attribution.py` | `874bf4dd4228a8f800cb3b58baf458cc37eeea4f` | no |

Model authentication additionally consumes six archive members, bound to Git
commit `036e45d3a037cd6791addf94e47a86e6741abf73` and the registered member
SHA-256 values:

| Member | Git blob |
|---|---|
| `B512/model.npz` | `23f51a08ffdca48110ff2cb90136be4b227633fd` |
| `B512/weights.json` | `74805b2c55b7f58a17e34229634038f9c415690a` |
| `B512/metadata.json` | `0aff58b4b5041df8248ddbe17f3e065c497f6d6a` |
| `S615/model.npz` | `56b910bda7f8bcab80ef6ed614860d6dfcb2fd4f` |
| `S615/weights.json` | `b11e876a02f1b0394f0a88a663fcffec95325f34` |
| `S615/metadata.json` | `161d761d1f2c549c38f4a3d6c784de0b18dbb301` |

The additional historical dependency is registered explicitly as
`git_commit=0708e381c9ba55f6f1dcdc26ea2fd29ae2377580`,
`path=ml/alphazero_lite/input_encodings.py`,
`sha256=0a4f56ed60f0c2ed6b93a673dbc0850a966a907912dc26edd092bfd1ac209dbe`.
The helper confirms that commit is ancestral to the source registration base,
verifies the Git-extracted bytes against the SHA-256, then maps the production
receipt consumer to the copied historical file.

The recovery registration also binds recovery-0001's immutable failed manifest,
failed terminal, archive reference, archive, and sidecar:

| Recovery-0001 input | SHA-256 |
|---|---|
| `recovery-0001/manifest.json` | `37aed8661cde85e3ab59f4483ba51373142e7dc3878d0b40c24c1b1ee759affe` |
| `recovery-0001/failed.json` | `13d779531181633bf46d369465ee4be3b63707e2bd4b5a20b73e8e007b3b0512` |
| `recovery-0001/archive-reference.json` | `bc10955ab850331e3050418f8c9ed674cbc1b07a16aa0101920666f7f59096bf` |
| Recovery archive | `8d5a560538dcd0afd2f04abba56068053d3a836deab9aad025209bbc5216ca18` |
| Recovery archive sidecar | `ac535a4bcd5e25e465bea2c87cb793e74c6d398ccd6f00dd6cfd782a19b6fa5f` |

## Readiness validation evidence

The final candidate check records its source commit, authenticated input
inventory and inventory digest in the readiness result. The authenticated
archive member counts were:

- Candidate source commit: `a840ef92f85f646ddb9e1556fd66fd30eb7dd3ea`
- Registered artifact inputs: 54
- Physical copies including the historical encoder source: 55
- Canonical authenticated path/digest inventory SHA-256:
  `fdc81f9bb818f8aee082f35ffa883f8c7b1dd3048d40ab3e5c7c26d1b8da7735`
- Result: `passed`; original-path fallback: `false`

| Archive group | Members |
|---|---:|
| Seed 636 | 22 |
| Seed 639 | 526 |
| Seed 641 | 12 |
| Seed 641 verification recovery | 80 |
| Seed 642 | 9 |
| Seed 643 attempt-0002 | 15 |
| recovery-0001 (failed, preserved) | 112 |
| Seed 615 model bundle | 6 |

Successful production consumers: Seed 636, Seed 639, Seed 641, Seed 641
verification recovery, Seed 642, Seed 615 model-bundle authentication, and
the Seed 642 results-publication binding. Recovery-0001's failure binding and
complete archive extraction/inventory also passed.

The input-format check parsed 1,536 search records, 161,637 network expansions,
196,608 simulation traces, and 512 Seed 642 `joined-results.jsonl` rows. All
registered inputs resolved beneath disposable scratch storage;
`original_path_fallback` was false. The source attempt remains failed. No
scientific reconstruction or other prohibited workload was performed.
