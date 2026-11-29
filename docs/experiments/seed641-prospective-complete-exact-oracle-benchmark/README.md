# Seed 641: complete exact-oracle benchmark

## Scope

This registration authorizes a single 512-state exact-oracle workload after
independent review and owner merge. The immutable Seed 636 population contains
2,003 legal state-action pairs with bin quotas 103/103/102/102/102. The existing
Seed 639 primary population and frozen 64-state high-TV subset are authenticated
inputs and remain unchanged.
The inherited exposure classification is `known-exposure-screened; inherited
P-E4 exposure unresolved`; this exact-label benchmark makes no strength claim.

For each legal action, Seed 641 will retain the exact integer final-score margin
from the root side-to-move perspective, regret from the best legal margin, and
win/draw/loss class by the sign of that margin. Every complete exact-optimal tie
is retained. An independently rebuilt solver will reproduce all margins; the
20 Seed 640 calibration roots provide an additional overlap check.

## Resource justification

Seed 640 measured 82 legal actions and independently projected the complete
population at 4.8986302386 seconds and 2,194,690,048 bytes peak RSS. Seed 641
registers a conservative 600-second expected runtime and a 24-hour hard wall
ceiling, with 86,400 CPU seconds, 17,179,869,184 bytes RSS, 5 GiB output and
temporary storage, and one solver worker. The same resource ceiling applies to
independent verification.

## Preparation status

`docs/data/seed641-prospective-complete-exact-oracle-benchmark/readiness-v10.json`
records a successful non-solving check of all frozen source inputs, all 512
states, 2,003 legal action pairs, quotas, the Seed 639 subset, and accepted Seed
640 calibration evidence. `docs/data/seed641-prospective-complete-exact-oracle-benchmark/independent-build-audit-v2.json`
records the registered compiler recipe and exact binary hash; the binary was not
launched and no production oracle queries were made. The independently built
binary and freeze-spec preparation file are retained outside lifecycle runtime
under the main checkout's ignored `.tmp/` directory. Synthetic exact-label,
physical-row verification, and end-to-end lifecycle regressions pass.

After owner merge, prepare the freeze specification with
`ml.alphazero_lite.seed641_exact_oracle_benchmark prepare-freeze-spec`, freeze
using the domain-specific `freeze` command, and launch only with
`ml.alphazero_lite.experiment_lifecycle run`. Verification uses
`ml.alphazero_lite.verify_seed641_exact_oracle_benchmark` on a physical copy of
inputs and outputs. The registration does not authorize MCTS, training,
evaluation games, candidate promotion, or downstream experiments.
