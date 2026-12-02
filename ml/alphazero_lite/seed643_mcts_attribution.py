"""Deterministic three-arm MCTS attribution for the immutable Seed 636 cohort.

This module contains decision-blind search and pure post-search analysis.  Exact
labels are accepted only by ``analyze_search_records`` after all search records
have been produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import shutil
import signal
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ml.alphazero_lite.arena import ArtifactEvaluator
from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import PUCT
from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
    authenticate_accepted_receipts,
    authenticate_archive,
    frozen_subset_indices,
    join_records,
)
from ml.alphazero_lite.seed643_authorization import (
    EXPECTED_MODEL_MEMBERS,
    authenticate_model_artifact_bundle,
    authenticate_seed642_results_publication,
    authenticate_runtime_identity,
    validate_attempt,
    validate_registration,
)

EXPERIMENT_ID = "seed643-prospective-controlled-mcts-attribution"
ATTEMPT_ID = "attempt-0001"
MASTER_SEED = 64320261201
SIMULATIONS = 128
ARMS = {
    "A": ("B512", "B512"),
    "B": ("S615", "S615"),
    "C": ("S615", "B512"),
}
EXPECTED_STATES = 512
STONE_BINS = (17, 18, 19, 20, 21)
BIN_WEIGHTS = {bin_size: 0.2 for bin_size in STONE_BINS}
REGRET_THRESHOLD = -0.25
WDL_INFERIOR_RATE_THRESHOLD = 0.01
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 64320261202
CPU_LIMIT_SECONDS = 14_400
ADDRESS_SPACE_LIMIT_BYTES = 8_589_934_592
OUTPUT_LIMIT_BYTES = 5_368_709_120
WALL_LIMIT_SECONDS = 14_400
MIN_FREE_DISK_BYTES = 10_737_418_240
ORACLE_LABEL_FIELDS = frozenset(
    {
        "action_margins",
        "best_margin",
        "optimal_actions",
        "action_regrets",
        "action_wdl",
        "oracle_labels",
    }
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def registered_input_path(registration: dict[str, Any], suffix: str) -> Path:
    paths = [
        Path(path) for path in registration["input_artifacts"] if path.endswith(suffix)
    ]
    if len(paths) != 1:
        raise ValueError(f"seed643_registered_path_not_unique:{suffix}")
    return paths[0]


def authenticate_inputs(
    registration: dict[str, Any],
    *,
    source_commit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate accepted archives while withholding exact action rows."""
    for raw, expected in registration["input_artifacts"].items():
        if experiment_lifecycle.artifact_sha256(Path(raw)) != expected:
            raise ValueError(f"seed643_input_hash_mismatch:{raw}")
    archives = {
        "seed636": (
            "seed636-prospective-population--attempt-0001.tar.zst",
            "seed636-prospective-population--attempt-0001.archive-manifest.json",
            "seed636-prospective-population",
            "attempt-0001",
            {"population/population.json"},
        ),
        "seed639": (
            "seed639-prospective-policy-prior-classification--attempt-0002.tar.zst",
            "seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json",
            "seed639-prospective-policy-prior-classification",
            "attempt-0002",
            {
                f"seed639-output/state-records/state-{index:04d}.json"
                for index in range(512)
            }
            | {
                "seed639-output/preflight-receipt.json",
                "seed639-output/runtime.json",
                "seed639-output/diagnostic-subset.json",
                "seed639-output/authentication.json",
                "seed639-output/summary.json",
                "seed639-output/subset-relationship.json",
                "seed639-output/results.json",
                "completed.json",
            },
        ),
        "seed641": (
            "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
            "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
            "seed641-prospective-complete-exact-oracle-benchmark",
            "attempt-0001",
            {
                "authorization.json",
                "manifest.json",
                "completed.json",
                "execution-receipt.json",
                "results.json",
            },
        ),
        "seed641_recovery": (
            "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.tar.zst",
            "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json",
            "seed641-prospective-complete-exact-oracle-benchmark",
            "attempt-0001-verification-recovery",
            set(),
        ),
        "seed642": (
            "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst",
            "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json",
            "seed642-prospective-raw-policy-exact-quality-diagnostic",
            "attempt-0001",
            set(),
        ),
    }
    members: dict[str, Any] = {}
    sidecars: dict[str, Any] = {}
    for label, (
        archive_name,
        sidecar_name,
        exp_id,
        attempt_id,
        required,
    ) in archives.items():
        archive = registered_input_path(registration, archive_name)
        sidecar = registered_input_path(registration, sidecar_name)
        members[label] = authenticate_archive(
            archive,
            sidecar,
            expected_archive_sha256=registration["input_artifacts"][str(archive)],
            expected_sidecar_sha256=registration["input_artifacts"][str(sidecar)],
            expected_experiment_id=exp_id,
            expected_attempt_id=attempt_id,
            retained_members=required,
        )
        sidecars[label] = json.loads(sidecar.read_bytes())
    receipts = authenticate_accepted_receipts(registration, members)
    receipts["seed642_results_publication"] = authenticate_seed642_results_publication(
        registration, source_commit
    )
    model_bundle = authenticate_model_artifact_bundle(registration)
    seed639_model_identity = receipts["seed639"]["model_identity"]
    bundle_spec = registration["model_artifact_bundle"]
    if (
        seed639_model_identity.get("B512")
        != registration["checkpoint_identity"]["B512"]
        or seed639_model_identity.get("S615")
        != registration["checkpoint_identity"]["S615"]
        or seed639_model_identity.get("historical_seed615_evaluation_freeze_sha256")
        != bundle_spec["seed615_evaluation_freeze_sha256"]
    ):
        raise ValueError("seed643_model_bundle_seed639_receipt_mismatch")
    seed639_authentication = json.loads(
        members["seed639"]["seed639-output/authentication.json"]
    )
    for model in ("B512", "S615"):
        expected_files = bundle_spec["members"][model]
        artifact_bindings = seed639_authentication.get(
            "numpy_artifact_bindings", {}
        ).get(model, {})
        if any(
            hashlib.sha256(model_bundle[model][filename]).hexdigest() != expected
            or artifact_bindings.get(filename) != expected
            for filename, expected in expected_files.items()
        ):
            raise ValueError(
                f"seed643_model_bundle_seed639_artifact_binding_mismatch:{model}"
            )
    members["seed615_model_artifacts"] = model_bundle
    receipts["seed615_model_artifact_bundle"] = {
        "source_git_commit": bundle_spec["source_git_commit"],
        "archive_sha256": bundle_spec["archive_sha256"],
        "seed615_evaluation_freeze_sha256": bundle_spec[
            "seed615_evaluation_freeze_sha256"
        ],
        "member_sha256": bundle_spec["members"],
    }
    seed642_dir = registered_input_path(
        registration,
        "seed642-prospective-raw-policy-exact-quality-diagnostic/attempt-0001",
    )
    seed642_manifest = json.loads((seed642_dir / "manifest.json").read_bytes())
    seed642_authorization = seed642_manifest.get("configuration", {}).get(
        "registration_pr_authorization", {}
    )
    seed642_verification = json.loads(
        (seed642_dir / "independent-verification.json").read_bytes()
    )
    seed642_completed = json.loads((seed642_dir / "completed.json").read_bytes())
    if (
        seed642_verification.get(
            "all_per_state_metrics_aggregates_classifications_and_bootstraps_reproduced"
        )
        is not True
        or seed642_verification.get("exact_records_joined") != 512
        or seed642_verification.get("high_tv_subset_records") != 64
        or seed642_completed.get("status") != "completed"
        or seed642_completed.get("exit_status") != 0
        or seed642_authorization.get("pull_number") != 649
        or seed642_authorization.get("merged_by") != "useruby"
        or seed642_authorization.get("merge_commit")
        != "5c4ccce32eb8535c430fb72c3e73f9e8355ba57b"
        or sidecars["seed642"].get("attempt_verification", {}).get("verified")
        is not True
    ):
        raise ValueError("seed643_seed642_acceptance_receipt_invalid")
    receipts["seed642"] = {
        "independent_verification": seed642_verification,
        "completed": seed642_completed,
        "archive_sidecar": sidecars["seed642"],
    }
    return members, receipts


def _apply_resource_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT_SECONDS, CPU_LIMIT_SECONDS))
    resource.setrlimit(
        resource.RLIMIT_AS, (ADDRESS_SPACE_LIMIT_BYTES, ADDRESS_SPACE_LIMIT_BYTES)
    )
    if resource.getrlimit(resource.RLIMIT_CPU) != (
        CPU_LIMIT_SECONDS,
        CPU_LIMIT_SECONDS,
    ):
        raise RuntimeError("seed643_cpu_limit_not_enforced")
    if resource.getrlimit(resource.RLIMIT_AS) != (
        ADDRESS_SPACE_LIMIT_BYTES,
        ADDRESS_SPACE_LIMIT_BYTES,
    ):
        raise RuntimeError("seed643_address_space_limit_not_enforced")


def _output_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def identity_seed(state_id: str, arm: str) -> int:
    """Derive a stable per-state/arm RNG seed without cross-run mutable state."""
    payload = f"{EXPERIMENT_ID}:v1:{MASTER_SEED}:{state_id}:{arm}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_models(artifact_dirs: dict[str, Path]) -> dict[str, Any]:
    """Load authenticated policy/value artifacts and bind their checkpoint IDs."""
    models: dict[str, Any] = {}
    for name in ("B512", "S615"):
        root = artifact_dirs[name]
        checkpoint = root / "model.npz"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        evaluator = ArtifactEvaluator(root)
        evaluator.artifact_sha256 = digest
        models[name] = evaluator
    return models


class _AllActionsView:
    """Only supplies the legal-action interface needed by ArtifactEvaluator."""

    @staticmethod
    def possible_moves() -> list[int]:
        return list(range(6))


def _network_outputs(
    evaluator: Any, game: KalahGame
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return raw softmax, legal-masked prior, and value from one trunk pass."""
    if isinstance(evaluator, ArtifactEvaluator):
        trunk = evaluator.extract_trunk(game)
        raw_policy, raw_value = evaluator.apply_heads_to_trunk(trunk, _AllActionsView())
        legal_policy, value = evaluator.apply_heads_to_trunk(trunk, game)
        if raw_value != value:
            raise ValueError("seed643_artifact_value_head_replay_mismatch")
        return (
            np.asarray(raw_policy, dtype=np.float32),
            np.asarray(legal_policy, dtype=np.float32),
            float(value),
        )
    policy, value = evaluator.evaluate(game)
    vector = np.asarray(policy, dtype=np.float32)
    return vector, vector.copy(), float(value)


class AuditedRouter:
    """Compose selected source outputs and retain evidence for every expansion."""

    def __init__(
        self,
        models: dict[str, Any],
        prior_source: str,
        value_source: str,
        routing_trace: list[dict[str, Any]],
    ) -> None:
        if prior_source not in models or value_source not in models:
            raise ValueError("seed643_unknown_source")
        self.models = models
        self.prior_source = prior_source
        self.value_source = value_source
        self.routing_trace = routing_trace
        self.expansion_index = 0

    def evaluate(self, game: KalahGame) -> tuple[np.ndarray, float]:
        # Evaluate both sources once at each expansion, then route independently.
        used_sources = sorted({self.prior_source, self.value_source})
        source_outputs = {
            name: _network_outputs(self.models[name], game) for name in used_sources
        }
        raw_prior = np.asarray(source_outputs[self.prior_source][0], dtype=np.float32)
        prior = np.asarray(source_outputs[self.prior_source][1], dtype=np.float32)
        value = float(source_outputs[self.value_source][2])
        legal = sorted(game.possible_moves())
        if (
            not legal
            or prior.shape != (6,)
            or np.any(~np.isfinite(prior))
            or not np.isfinite(value)
            or not -1.0 <= value <= 1.0
        ):
            raise ValueError("seed643_invalid_network_expansion")
        if any(float(prior[action]) < 0 for action in legal):
            raise ValueError("seed643_negative_legal_prior")
        if any(
            float(prior[action]) != 0.0
            for action in range(len(prior))
            if action not in legal
        ):
            raise ValueError("seed643_illegal_prior_mass")
        total = float(prior.sum())
        if not np.isclose(total, 1.0, atol=1e-6, rtol=0.0):
            raise ValueError("seed643_prior_not_normalized")
        self.routing_trace.append(
            {
                "expansion_index": self.expansion_index,
                "state_sha256": hashlib.sha256(
                    canonical_json(game.to_state())
                ).hexdigest(),
                "state": game.to_state(),
                "side_to_move": int(game.current_player),
                "value_perspective": "side_to_move",
                "legal_actions": legal,
                "prior_source": self.prior_source,
                "value_source": self.value_source,
                "prior_source_sha256": getattr(
                    self.models[self.prior_source], "artifact_sha256", None
                ),
                "value_source_sha256": getattr(
                    self.models[self.value_source], "artifact_sha256", None
                ),
                "legal_prior": [float(prior[action]) for action in legal],
                "raw_prior_vector": [float(value) for value in raw_prior],
                "masked_prior_vector": [float(value) for value in prior],
                "value": value,
            }
        )
        self.expansion_index += 1
        return prior, value


def run_one_search(
    state: dict[str, Any],
    state_id: str,
    arm: str,
    models: dict[str, Any],
    expected_policy_vectors: dict[str, list[float]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one fresh fixed-budget search; labels are deliberately not accepted."""
    if arm not in ARMS:
        raise ValueError("seed643_unknown_arm")
    prior_source, value_source = ARMS[arm]
    trace: list[dict[str, Any]] = []
    evaluator = AuditedRouter(models, prior_source, value_source, trace)
    game = KalahGame.from_state(state)
    # Raw-policy baseline is explicitly pre-search.  It is not a PUCT
    # expansion and is kept out of the expansion-routing evidence.
    raw_prior, initial_prior, _initial_value = _network_outputs(
        models[prior_source], game
    )
    legal = sorted(game.possible_moves())
    if (
        initial_prior.shape != (6,)
        or np.any(~np.isfinite(initial_prior))
        or any(
            float(initial_prior[action]) != 0.0 for action in set(range(6)) - set(legal)
        )
        or not np.isclose(float(initial_prior.sum()), 1.0, atol=1e-6, rtol=0.0)
    ):
        raise ValueError("seed643_pre_search_prior_invalid")
    if expected_policy_vectors is not None:
        expected = np.asarray(expected_policy_vectors[prior_source], dtype=np.float32)
        if expected.shape != (6,) or not np.array_equal(initial_prior, expected):
            raise ValueError("seed643_seed639_prior_reproduction_mismatch")
    raw_action = min(legal, key=lambda move: (-float(initial_prior[move]), move))
    simulation_trace: list[dict[str, Any]] = []
    search = PUCT(
        evaluator=evaluator,
        simulations=SIMULATIONS,
        c_puct=1.25,
        rng=random.Random(identity_seed(state_id, arm)),
        reuse_subtree=False,
        fpu_mode="zero",
        root_fpu_mode=None,
        normalize_values=False,
        root_policy_mode="visit_count",
        tactical_root_bias=0.0,
        root_temperature=0.0,
        selection_trace=simulation_trace,
    )
    visits, root = search.run(game, dirichlet_alpha=None, dirichlet_epsilon=0.0)
    if len(simulation_trace) != SIMULATIONS:
        raise ValueError("seed643_simulation_trace_count_mismatch")
    if (
        root.visit_count != SIMULATIONS
        or sum(child.visit_count for child in root.children.values()) != SIMULATIONS
    ):
        raise ValueError("seed643_simulation_or_visit_count_mismatch")
    selected = search.select_root_move(root, legal)
    if set(root.children) != set(legal):
        raise ValueError("seed643_root_legal_action_coverage_mismatch")
    record = {
        "state_id": state_id,
        "arm": arm,
        "prior_source": prior_source,
        "value_source": value_source,
        "simulation_count": SIMULATIONS,
        "visit_total": int(sum(child.visit_count for child in root.children.values())),
        "raw_policy_action": int(raw_action),
        "pre_search_prior_source": prior_source,
        "pre_search_prior_source_sha256": models[prior_source].artifact_sha256,
        "pre_search_raw_prior": [float(value) for value in raw_prior],
        "pre_search_legal_prior": [float(initial_prior[action]) for action in legal],
        "root_state": game.to_state(),
        "selected_action": int(selected),
        "legal_actions": legal,
        "visit_counts": {str(move): int(visits[move]) for move in legal},
        "root_children": {
            str(move): {
                "visit_count": int(root.children[move].visit_count),
                "q_value": float(root.children[move].q_value),
                "prior": float(root.children[move].prior),
            }
            for move in legal
        },
        "exact_root_solving": False,
        "exact_leaf_solving": False,
        "root_noise": False,
        "subtree_reuse": False,
        "evaluation_cache_reuse": False,
        "value_perspective": "side_to_move",
        "routing_expansions": len(trace),
        "simulation_trace_count": len(simulation_trace),
        "_simulation_trace": simulation_trace,
    }
    return record, trace


def run_searches(
    states: list[dict[str, Any]],
    models: dict[str, Any],
    *,
    record_stream: Any | None = None,
    expansion_stream: Any | None = None,
    simulation_stream: Any | None = None,
    output_root: Path | None = None,
    expected_policy_records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Search all states/arms before any exact label is passed to analysis."""
    if len(states) != EXPECTED_STATES:
        raise ValueError("seed643_primary_population_count_mismatch")
    records: list[dict[str, Any]] = []
    routing: list[dict[str, Any]] = []
    if expected_policy_records is not None and len(expected_policy_records) != len(
        states
    ):
        raise ValueError("seed643_policy_record_count_mismatch")
    for index, state in enumerate(states):
        state_id = str(state["state_id"])
        game_state = state["state"]
        expected_vectors = None
        if expected_policy_records is not None:
            row = expected_policy_records[index]
            if row.get("population_index") != state.get("population_index"):
                raise ValueError("seed643_policy_record_order_mismatch")
            expected_vectors = {
                name: row[f"{name}_legal_probabilities"] for name in ("B512", "S615")
            }
        for arm in ARMS:
            row, trace = run_one_search(
                game_state, state_id, arm, models, expected_vectors
            )
            row["stone_bin"] = int(state["active_pit_stones"])
            simulation_trace = row.pop("_simulation_trace")
            if row["simulation_trace_count"] != len(simulation_trace):
                raise ValueError("seed643_simulation_trace_count_binding_mismatch")
            for field in (
                "population_index",
                "canonical_identity",
                "production_float32_identity",
                "opening_identity",
                "opening_index",
                "game_id",
                "continuation_ply",
            ):
                if field in state:
                    row[field] = state[field]
            records.append(row)
            if record_stream is not None:
                record_stream.write(
                    json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                )
            for expansion in trace:
                evidence = {"state_id": state_id, "arm": arm, **expansion}
                routing.append(evidence)
                if expansion_stream is not None:
                    expansion_stream.write(
                        json.dumps(evidence, sort_keys=True, separators=(",", ":"))
                        + "\n"
                    )
            for trace_record in simulation_trace:
                evidence = {"state_id": state_id, "arm": arm, **trace_record}
                if simulation_stream is not None:
                    simulation_stream.write(
                        json.dumps(evidence, sort_keys=True, separators=(",", ":"))
                        + "\n"
                    )
            for stream in (record_stream, expansion_stream, simulation_stream):
                if stream is not None:
                    stream.flush()
                    os.fsync(stream.fileno())
            if (
                output_root is not None
                and _output_bytes(output_root) > OUTPUT_LIMIT_BYTES
            ):
                raise OSError("seed643_output_storage_limit_exceeded_during_search")
    if len(records) != 1536:
        raise ValueError("seed643_state_arm_coverage_mismatch")
    if sum(int(row["simulation_count"]) for row in records) != 196608:
        raise ValueError("seed643_total_simulation_count_mismatch")
    return records, routing


def _read_jsonl_bytes(raw: bytes, label: str) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"seed643_invalid_jsonl:{label}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"seed643_jsonl_row_not_object:{label}")
    return rows


def _load_population_policy(
    members: dict[str, Any],
    registration: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[int]]:
    """Strictly join model-independent cohort and policy evidence, without labels."""
    from ml.alphazero_lite.self_play import encode_state

    population_doc = json.loads(members["seed636"]["population/population.json"])
    population = population_doc.get("selection", {}).get("states")
    policy_records = [
        json.loads(
            members["seed639"][f"seed639-output/state-records/state-{i:04d}.json"]
        )
        for i in range(EXPECTED_STATES)
    ]
    if not isinstance(population, list) or len(population) != EXPECTED_STATES:
        raise ValueError("seed643_seed636_population_size_invalid")
    if (
        hashlib.sha256(canonical_json(population)).hexdigest()
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed643_seed636_inventory_hash_mismatch")
    joined: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()
    seen_float32: set[str] = set()
    for index, (pop, policy) in enumerate(zip(population, policy_records, strict=True)):
        state = pop.get("state")
        if not isinstance(state, dict):
            raise ValueError(f"seed643_population_state_missing:{index}")
        canonical = hashlib.sha256(canonical_json(state)).hexdigest()
        encoded = np.asarray(
            encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
        )
        float32 = hashlib.sha256(encoded.tobytes()).hexdigest()
        game = KalahGame.from_state(state)
        legal = game.possible_moves()
        if (
            canonical != pop.get("canonical_identity")
            or float32 != pop.get("production_float32_identity")
            or canonical in seen_canonical
            or float32 in seen_float32
            or policy.get("population_index") != index
            or policy.get("canonical_identity") != canonical
            or policy.get("production_float32_identity") != float32
            or policy.get("state") != state
            or policy.get("legal_actions") != legal
            or policy.get("active_pit_stones") != pop.get("active_pit_stones")
            or policy.get("opening_identity") != pop.get("opening_identity")
            or policy.get("game_id") != pop.get("game_id")
        ):
            raise ValueError(f"seed643_population_policy_join_mismatch:{index}")
        seen_canonical.add(canonical)
        seen_float32.add(float32)
        for model in ("B512", "S615"):
            vector = policy.get(f"{model}_legal_probabilities")
            if not isinstance(vector, list) or len(vector) != 6:
                raise ValueError(f"seed643_policy_vector_missing:{index}:{model}")
            if any(
                type(value) not in {int, float} or not np.isfinite(value) or value < 0
                for value in vector
            ):
                raise ValueError(f"seed643_policy_vector_invalid:{index}:{model}")
            if any(vector[action] != 0 for action in set(range(6)) - set(legal)):
                raise ValueError(f"seed643_policy_illegal_mass:{index}:{model}")
            if not np.isclose(sum(vector), 1.0, atol=1e-12, rtol=0.0):
                raise ValueError(
                    f"seed643_policy_normalization_invalid:{index}:{model}"
                )
            expected_top = min(
                legal, key=lambda action: (-float(vector[action]), action)
            )
            if policy.get(f"{model}_top_action") != expected_top:
                raise ValueError(f"seed643_policy_top_action_mismatch:{index}:{model}")
        joined.append(
            {
                "state_id": canonical,
                "state": state,
                "population_index": index,
                "active_pit_stones": int(pop["active_pit_stones"]),
                "canonical_identity": canonical,
                "production_float32_identity": float32,
                "opening_identity": pop["opening_identity"],
                "opening_index": pop["opening_index"],
                "game_id": pop["game_id"],
                "continuation_ply": pop["continuation_ply"],
                "legal_actions": legal,
            }
        )
    bins = {
        str(size): sum(row["active_pit_stones"] == size for row in joined)
        for size in STONE_BINS
    }
    if bins != registration["population_identity"]["stone_bin_quotas"]:
        raise ValueError("seed643_population_bin_quotas_invalid")
    raw_disagreements = sum(
        row["B512_top_action"] != row["S615_top_action"] for row in policy_records
    )
    if raw_disagreements != 23:
        raise ValueError("seed643_seed642_registered_raw_disagreement_count_mismatch")
    subset = json.loads(members["seed639"]["seed639-output/diagnostic-subset.json"])
    subset_indices = frozen_subset_indices(policy_records, subset)
    expected_subset_ids = {joined[index]["state_id"] for index in subset_indices}
    if len(expected_subset_ids) != 64:
        raise ValueError("seed643_high_tv_subset_duplicate_identity")
    return joined, policy_records, subset, subset_indices


def _load_exact_after_search(registration: dict[str, Any]) -> list[dict[str, Any]]:
    """Only called after completed searches; reauthenticate then parse exact labels."""
    archive = registered_input_path(
        registration,
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
    )
    sidecar = registered_input_path(
        registration,
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
    )
    members = authenticate_archive(
        archive,
        sidecar,
        expected_archive_sha256=registration["input_artifacts"][str(archive)],
        expected_sidecar_sha256=registration["input_artifacts"][str(sidecar)],
        expected_experiment_id="seed641-prospective-complete-exact-oracle-benchmark",
        expected_attempt_id="attempt-0001",
        retained_members={"primary-results.jsonl"},
    )
    return _read_jsonl_bytes(
        members["primary-results.jsonl"], "seed641-primary-results"
    )


def materialize_model_bundle(
    model_members: dict[str, dict[str, bytes]], destination: Path
) -> dict[str, Any]:
    """Materialize Git-verified model bytes at a create-only artifact directory."""
    if set(model_members) != set(EXPECTED_MODEL_MEMBERS):
        raise ValueError("seed643_model_bundle_model_inventory_mismatch")
    for model, expected_files in EXPECTED_MODEL_MEMBERS.items():
        members = model_members[model]
        if set(members) != set(expected_files):
            raise ValueError(f"seed643_model_bundle_member_inventory_mismatch:{model}")
        for filename, expected_sha256 in expected_files.items():
            if hashlib.sha256(members[filename]).hexdigest() != expected_sha256:
                raise ValueError(
                    f"seed643_model_bundle_member_hash_mismatch:{model}:{filename}"
                )
        metadata = json.loads(members["metadata.json"])
        if (
            metadata.get("framework") != "numpy"
            or metadata.get("input_encoding") != "kalah_v3"
            or metadata.get("artifacts", {}).get("weights_sha256")
            != expected_files["model.npz"]
            or metadata.get("artifacts", {}).get("weights_json_sha256")
            != expected_files["weights.json"]
        ):
            raise ValueError(f"seed643_model_bundle_metadata_binding_mismatch:{model}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("seed643_model_output_directory_already_exists")
    destination.mkdir(parents=True, exist_ok=False)
    artifact_dirs: dict[str, Path] = {}
    for model in ("B512", "S615"):
        directory = destination / model
        directory.mkdir()
        artifact_dirs[model] = directory
        for filename, raw in model_members[model].items():
            path = directory / filename
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
    return load_models(artifact_dirs)


def load_preflight_models(
    model_members: dict[str, dict[str, bytes]],
) -> dict[str, str]:
    """Load the real evaluator without forwarding any state or making decisions."""
    scratch_root = Path.cwd() / ".tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="seed643-model-preflight-", dir=scratch_root
    ) as scratch:
        models = materialize_model_bundle(
            model_members, Path(scratch) / "authenticated-model-artifacts"
        )
        return {name: model.artifact_sha256 for name, model in models.items()}


def _process_peak_rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("seed643_process_peak_rss_missing")


def _authenticate_runtime(registration: dict[str, Any]) -> dict[str, Any]:

    runtime_identity = authenticate_runtime_identity(registration)
    thread_env = {
        name: os.environ.get(name)
        for name in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES",
        )
    }
    if thread_env != {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }:
        raise ValueError("seed643_thread_or_device_environment_mismatch")
    return {
        **runtime_identity,
        "device": "cpu",
        "thread_environment": thread_env,
        "runtime_inputs": {
            name: digest
            for path, digest in registration["input_artifacts"].items()
            for name in (Path(path).name,)
            if name in {"requirements-seed643-mcts.txt", "git", "zstd", "gh"}
        },
    }


def execute_benchmark(
    attempt_dir: Path, *, synthetic_fixture: bool = False
) -> dict[str, Any]:
    """Domain entrypoint; production is reachable only from authorized lifecycle run."""
    started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    if synthetic_fixture:
        return _execute_synthetic_attempt(attempt_dir)
    _apply_resource_limits()
    signal.signal(
        signal.SIGALRM,
        lambda _s, _f: (_ for _ in ()).throw(
            TimeoutError("seed643_wall_time_limit_exceeded")
        ),
    )
    signal.setitimer(signal.ITIMER_REAL, WALL_LIMIT_SECONDS)
    authorization = validate_attempt(attempt_dir, purpose="execute")
    registration = authorization["registration"]
    budgets = registration["resource_budgets"]
    if (
        budgets.get("simulations") != 196608
        or budgets.get("state_arm_pairs") != 1536
        or budgets.get("worker_count") != 1
        or budgets.get("execution_concurrency") != 1
    ):
        raise ValueError("seed643_domain_resource_contract_invalid")
    available = shutil.disk_usage(attempt_dir).free
    if available < MIN_FREE_DISK_BYTES:
        raise OSError("seed643_minimum_free_disk_preflight_failed")
    authentication: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": ATTEMPT_ID,
        "registration_pr_authorization": authorization["authorization"],
        "runtime": _authenticate_runtime(registration),
        "accepted_archive_receipts": None,
        "population_identity": registration["population_identity"],
        "model_identity": registration["checkpoint_identity"],
        "exact_labels_loaded_before_search": False,
    }
    members, accepted_receipts = authenticate_inputs(
        registration, source_commit=authorization["manifest"]["source_commit"]
    )
    authentication["accepted_archive_receipts"] = accepted_receipts
    states, policy_records, subset_artifact, subset_indices = _load_population_policy(
        members, registration
    )
    models = materialize_model_bundle(
        members["seed615_model_artifacts"],
        attempt_dir / "authenticated-model-artifacts",
    )
    authentication["model_evaluator"] = {
        "implementation": "ml.alphazero_lite.arena.ArtifactEvaluator",
        "artifact_sha256": {
            name: model.artifact_sha256 for name, model in models.items()
        },
        "input_encoding": "kalah_v3",
        "inference_cache": False,
        "authenticated_bundle": accepted_receipts["seed615_model_artifact_bundle"],
    }
    authentication_path = attempt_dir / "authentication.json"
    _write_json_exclusive(authentication_path, authentication)
    records_path = attempt_dir / "search-records.jsonl"
    expansions_path = attempt_dir / "network-expansions.jsonl"
    simulation_path = attempt_dir / "simulation-traces.jsonl"
    with (
        records_path.open("xb") as records_stream,
        expansions_path.open("xb") as expansions_stream,
        simulation_path.open("xb") as simulation_stream,
    ):
        search_records, routing_evidence = run_searches(
            states,
            models,
            record_stream=records_stream,
            expansion_stream=expansions_stream,
            simulation_stream=simulation_stream,
            output_root=attempt_dir,
            expected_policy_records=policy_records,
        )
    if _output_bytes(attempt_dir) > OUTPUT_LIMIT_BYTES:
        raise OSError("seed643_output_storage_limit_exceeded_before_exact_analysis")

    # Oracle labels are first materialized here, after the complete 196608-simulation
    # search and durable routing/search evidence have closed successfully.
    exact_records = _load_exact_after_search(registration)
    population_rows = json.loads(members["seed636"]["population/population.json"])[
        "selection"
    ]["states"]
    joined = join_records(
        population_rows,
        policy_records,
        exact_records,
        expected_count=512,
    )
    exact_labels = {
        row["canonical_identity"]: {
            "population_index": row["population_index"],
            "best_margin": max(row["action_margins"].values()),
            "optimal_actions": row["optimal_actions"],
            "action_regrets": row["action_regrets"],
            "action_wdl": row["action_wdl"],
            "opening_identity": row["opening_identity"],
        }
        for row in joined
    }
    high_tv_ids = {joined[index]["canonical_identity"] for index in subset_indices}
    high_tv_order = [joined[index]["canonical_identity"] for index in subset_indices]
    report = analyze_search_records(
        search_records, exact_labels, high_tv_ids, high_tv_order
    )
    report.update(
        {
            "search_contract": {
                "arms": ARMS,
                "simulations_per_state_arm": SIMULATIONS,
                "total_simulations": 196608,
                "state_arm_pairs": 1536,
                "c_puct": 1.25,
                "fpu_mode": "zero",
                "root_fpu_mode": None,
                "root_policy_mode": "visit_count",
                "exact_root_solving": False,
                "exact_leaf_solving": False,
                "root_noise": False,
                "subtree_reuse": False,
                "evaluation_cache_reuse": False,
                "simulation_workers": 1,
                "selection_trace_capture": True,
                "oracle_labels_loaded_before_search": False,
            },
            "routing_expansion_count": len(routing_evidence),
            "simulation_trace_count": sum(
                row["simulation_trace_count"] for row in search_records
            ),
            "analysis_scope": "finite selected population descriptive comparison only",
            "exposure_classification": "known-exposure-screened; inherited P-E4 exposure unresolved",
        }
    )
    _write_json_exclusive(attempt_dir / "results.json", report)
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    receipt = {
        "status": "completed",
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": ATTEMPT_ID,
        "search_records": len(search_records),
        "network_expansions": len(routing_evidence),
        "simulations": sum(row["simulation_count"] for row in search_records),
        "simulation_trace_records": sum(
            row["simulation_trace_count"] for row in search_records
        ),
        "elapsed_seconds": time.monotonic() - started,
        "cpu_seconds": (cpu_after.ru_utime + cpu_after.ru_stime)
        - (cpu_before.ru_utime + cpu_before.ru_stime),
        "peak_rss_bytes": _process_peak_rss_bytes(),
        "output_storage_bytes": _output_bytes(attempt_dir),
        "resource_limits": {
            "wall_seconds": WALL_LIMIT_SECONDS,
            "cpu_seconds": CPU_LIMIT_SECONDS,
            "address_space_bytes": ADDRESS_SPACE_LIMIT_BYTES,
            "output_storage_bytes": OUTPUT_LIMIT_BYTES,
        },
        "sha256": {
            name: hashlib.sha256((attempt_dir / name).read_bytes()).hexdigest()
            for name in (
                "authentication.json",
                "search-records.jsonl",
                "network-expansions.jsonl",
                "simulation-traces.jsonl",
                "results.json",
            )
        },
    }
    if (
        receipt["simulations"] != 196608
        or receipt["simulation_trace_records"] != 196608
        or receipt["peak_rss_bytes"] > ADDRESS_SPACE_LIMIT_BYTES
        or receipt["output_storage_bytes"] > OUTPUT_LIMIT_BYTES
    ):
        raise RuntimeError("seed643_resource_or_simulation_postflight_failed")
    _write_json_exclusive(attempt_dir / "execution-receipt.json", receipt)
    signal.setitimer(signal.ITIMER_REAL, 0)
    return receipt


def authenticate_preflight(registration_path: Path) -> dict[str, Any]:
    """Authenticate the actual registered runtime and all inputs without searching."""
    if registration_path.is_symlink() or not registration_path.is_file():
        raise ValueError("seed643_preflight_registration_file_invalid")
    registration_path = registration_path.resolve(strict=True)
    registration = json.loads(registration_path.read_bytes())
    validate_registration(registration)
    repository_root = Path.cwd().resolve(strict=True)
    if registration_path.relative_to(repository_root).as_posix() != (
        f"docs/experiments/{EXPERIMENT_ID}/registration.json"
    ):
        raise ValueError("seed643_preflight_registration_path_invalid")
    members, accepted_receipts = authenticate_inputs(
        registration, source_commit=registration["base_commit"]
    )
    states, policy_records, _subset, subset_indices = _load_population_policy(
        members, registration
    )
    model_ids = load_preflight_models(members["seed615_model_artifacts"])
    runtime = _authenticate_runtime(registration)
    return {
        "schema": "seed643-runtime-input-preflight-v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "passed",
        "registration_sha256": hashlib.sha256(
            registration_path.read_bytes()
        ).hexdigest(),
        "source_base_commit": registration["base_commit"],
        "registered_input_count": len(registration["input_artifacts"]),
        "authenticated_archive_ids": sorted(members),
        "accepted_receipts": accepted_receipts,
        "population_count": len(states),
        "policy_record_count": len(policy_records),
        "high_tv_subset_count": len(subset_indices),
        "checkpoint_identity": model_ids,
        "model_artifact_bundle": accepted_receipts["seed615_model_artifact_bundle"],
        "runtime_identity": runtime,
        "exact_action_labels_loaded": False,
        "model_inference_performed": False,
        "production_search_performed": False,
    }


def _execute_synthetic_attempt(attempt_dir: Path) -> dict[str, Any]:
    """Synthetic-only CLI mode: verify the same per-arm PUCT path with no inputs."""

    class FixtureModel:
        def __init__(self, identity: str, prior: list[float], value: float):
            self.artifact_sha256 = identity
            self.prior = np.asarray(prior, dtype=np.float32)
            self.value = value

        def evaluate(self, game: KalahGame) -> tuple[np.ndarray, float]:
            legal = game.possible_moves()
            output = np.zeros(6, dtype=np.float32)
            output[legal] = self.prior[legal]
            output[legal] /= output[legal].sum()
            return output, self.value

    models = {
        "B512": FixtureModel("b" * 64, [0.8, 0.1, 0.04, 0.03, 0.02, 0.01], 0.75),
        "S615": FixtureModel("s" * 64, [0.01, 0.02, 0.03, 0.04, 0.1, 0.8], -0.75),
    }
    state = KalahGame(pits=[4] * 12, captured_seeds=[0, 0], current_player=0).to_state()
    state_id = hashlib.sha256(canonical_json(state)).hexdigest()
    attempt_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {}
    for arm in ARMS:
        row, trace = run_one_search(state, state_id, arm, models)
        if row["simulation_count"] != SIMULATIONS or row["visit_total"] != SIMULATIONS:
            raise AssertionError("seed643_synthetic_simulation_count_mismatch")
        expected_prior, expected_value = ARMS[arm]
        if any(
            event["prior_source"] != expected_prior
            or event["value_source"] != expected_value
            for event in trace
        ):
            raise AssertionError("seed643_synthetic_router_source_mismatch")
        if any(event["value"] != models[expected_value].value for event in trace):
            raise AssertionError("seed643_synthetic_value_route_mismatch")
        for event in trace:
            expected_policy, _ = models[expected_prior].evaluate(
                KalahGame.from_state(event["state"])
            )
            if event["masked_prior_vector"] != [
                float(value) for value in expected_policy
            ]:
                raise AssertionError("seed643_synthetic_prior_route_mismatch")
        evidence[arm] = {"record": row, "routing": trace}
        from ml.alphazero_lite.verify_seed643_mcts_attribution import (
            verify_routing_evidence,
        )

        verify_routing_evidence(
            [row],
            [{"state_id": state_id, "arm": arm, **event} for event in trace],
            models,
        )
        from ml.alphazero_lite.verify_seed643_mcts_attribution import (
            verify_selection_trace_replay,
        )

        verify_selection_trace_replay(
            [row],
            [{"state_id": state_id, "arm": arm, **event} for event in trace],
            [
                {"state_id": state_id, "arm": arm, **event}
                for event in row["_simulation_trace"]
            ],
        )
    # A and explicit B512/B512 composed control must reproduce bitwise evidence.
    a_again, trace_again = run_one_search(state, state_id, "A", models)
    if evidence["A"]["record"] != a_again or evidence["A"]["routing"] != trace_again:
        raise AssertionError("seed643_synthetic_b512_composed_control_mismatch")
    direct_game = KalahGame.from_state(state)
    direct = PUCT(
        evaluator=models["B512"],
        simulations=SIMULATIONS,
        c_puct=1.25,
        rng=random.Random(identity_seed(state_id, "A")),
        reuse_subtree=False,
        fpu_mode="zero",
        root_fpu_mode=None,
        normalize_values=False,
        root_policy_mode="visit_count",
        tactical_root_bias=0.0,
        root_temperature=0.0,
    )
    direct_visits, direct_root = direct.run(
        direct_game, dirichlet_alpha=None, dirichlet_epsilon=0.0
    )
    direct_action = direct.select_root_move(direct_root, direct_game.possible_moves())
    if (
        direct_action != evidence["A"]["record"]["selected_action"]
        or {
            str(move): int(direct_visits[move]) for move in direct_game.possible_moves()
        }
        != evidence["A"]["record"]["visit_counts"]
    ):
        raise AssertionError("seed643_synthetic_direct_vs_composed_A_mismatch")
    _write_json_exclusive(attempt_dir / "synthetic-evidence.json", evidence)
    return {
        "status": "passed",
        "fixture": "three_arm_registered_search_entrypoint",
        "simulation_count_per_arm": 128,
    }


def analyze_search_records(
    search_records: list[dict[str, Any]],
    exact_labels: dict[str, dict[str, Any]],
    high_tv_state_ids: set[str] | None = None,
    high_tv_state_order: list[str] | None = None,
) -> dict[str, Any]:
    """Attach accepted exact labels after search and compute registered endpoints."""
    if len(search_records) != 1536:
        raise ValueError("seed643_search_records_incomplete")
    if any(ORACLE_LABEL_FIELDS.intersection(row) for row in search_records):
        raise ValueError("seed643_oracle_label_leakage_in_search_records")
    by_state: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in search_records:
        state_id, arm = row["state_id"], row["arm"]
        if arm not in ARMS or arm in by_state[state_id]:
            raise ValueError("seed643_duplicate_or_unknown_search_row")
        expected_prior, expected_value = ARMS[arm]
        if (
            row.get("prior_source") != expected_prior
            or row.get("value_source") != expected_value
            or row.get("simulation_count") != SIMULATIONS
            or row.get("simulation_trace_count") != SIMULATIONS
            or row.get("visit_total") != SIMULATIONS
            or row.get("exact_root_solving") is not False
            or row.get("exact_leaf_solving") is not False
            or row.get("root_noise") is not False
            or row.get("subtree_reuse") is not False
            or row.get("evaluation_cache_reuse") is not False
            or row.get("value_perspective") != "side_to_move"
            or set(map(int, row.get("legal_actions", [])))
            != set(map(int, row.get("visit_counts", {})))
            or sum(row.get("visit_counts", {}).values()) != SIMULATIONS
        ):
            raise ValueError("seed643_search_evidence_contract_mismatch")
        children = row.get("root_children", {})
        if set(children) != set(row["visit_counts"]):
            raise ValueError("seed643_root_child_evidence_mismatch")
        selection = max(
            map(int, row["legal_actions"]),
            key=lambda move: (
                children[str(move)]["visit_count"],
                -move,
            ),
        )
        if selection != row.get("selected_action"):
            raise ValueError("seed643_root_selection_reconstruction_mismatch")
        by_state[state_id][arm] = row
    if set(by_state) != set(exact_labels):
        raise ValueError("seed643_exact_label_population_mismatch")
    state_rows: list[dict[str, Any]] = []
    for state_id, arms in by_state.items():
        if set(arms) != set(ARMS):
            raise ValueError("seed643_missing_arm")
        labels = exact_labels[state_id]
        if set(labels["action_regrets"]) != {
            str(a) for a in arms["A"]["legal_actions"]
        }:
            raise ValueError("seed643_exact_action_coverage_mismatch")
        regrets: dict[str, int] = {}
        inferior: dict[str, int] = {}
        optimal: dict[str, int] = {}
        for arm, row in arms.items():
            action = int(row["selected_action"])
            action_regret = labels["action_regrets"][str(action)]
            action_wdl = labels["action_wdl"][str(action)]
            best_class = (
                "win"
                if labels["best_margin"] > 0
                else "draw"
                if labels["best_margin"] == 0
                else "loss"
            )
            rank = {"loss": 0, "draw": 1, "win": 2}
            regrets[arm] = int(action_regret)
            inferior[arm] = int(rank[action_wdl] < rank[best_class])
            optimal[arm] = int(action in set(labels["optimal_actions"]))
        a = arms["A"]["selected_action"]
        b = arms["B"]["selected_action"]
        c = arms["C"]["selected_action"]
        state_rows.append(
            {
                "state_id": state_id,
                "population_index": labels.get("population_index"),
                "stone_bin": arms["A"]["stone_bin"],
                "opening_cluster": labels.get("opening_identity"),
                "regrets": regrets,
                "wdl_inferior": inferior,
                "exact_optimal": optimal,
                "selected_actions": {
                    arm: int(row["selected_action"]) for arm, row in arms.items()
                },
                "raw_policy_actions": {
                    arm: int(row["raw_policy_action"]) for arm, row in arms.items()
                },
                "disagreement_B_A": int(a != b),
                "disagreement_C_A": int(a != c),
                "pre_search_regrets": {
                    arm: int(labels["action_regrets"][str(row["raw_policy_action"])])
                    for arm, row in arms.items()
                },
                "seed642_raw_regression": (
                    int(labels["action_regrets"][str(arms["B"]["raw_policy_action"])])
                    > int(labels["action_regrets"][str(arms["A"]["raw_policy_action"])])
                ),
            }
        )

    def summarize(rows_for_summary: list[dict[str, Any]]) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for contrast, left, right in (("B_minus_A", "B", "A"), ("C_minus_A", "C", "A")):
            bin_values: dict[str, dict[str, float]] = {}
            for stone_bin in STONE_BINS:
                rows = [
                    row for row in rows_for_summary if row["stone_bin"] == stone_bin
                ]
                if not rows:
                    raise ValueError("seed643_stone_bin_missing")
                bin_values[str(stone_bin)] = {
                    "state_count": len(rows),
                    "regret_difference": float(
                        np.mean(
                            [
                                row["regrets"][left] - row["regrets"][right]
                                for row in rows
                            ]
                        )
                    ),
                    "wdl_inferior_rate_difference": float(
                        np.mean(
                            [
                                row["wdl_inferior"][left] - row["wdl_inferior"][right]
                                for row in rows
                            ]
                        )
                    ),
                    "exact_optimality_rate_difference": float(
                        np.mean(
                            [
                                row["exact_optimal"][left] - row["exact_optimal"][right]
                                for row in rows
                            ]
                        )
                    ),
                    "selected_action_disagreement_rate": float(
                        np.mean([row[f"disagreement_{left}_{right}"] for row in rows])
                    ),
                    "pre_search_regret_difference": float(
                        np.mean(
                            [
                                row["pre_search_regrets"][left]
                                - row["pre_search_regrets"][right]
                                for row in rows
                            ]
                        )
                    ),
                }
            standardized = {
                name: sum(
                    BIN_WEIGHTS[int(bin_name)] * values[name]
                    for bin_name, values in bin_values.items()
                )
                for name in (
                    "regret_difference",
                    "wdl_inferior_rate_difference",
                    "exact_optimality_rate_difference",
                    "selected_action_disagreement_rate",
                    "pre_search_regret_difference",
                )
            }
            post = standardized["regret_difference"]
            pre = standardized["pre_search_regret_difference"]
            metrics[contrast] = {
                "by_stone_bin": bin_values,
                "fixed_one_fifth_standardized": standardized,
                "raw_pooled_sensitivity": {
                    "regret_difference": float(
                        np.mean(
                            [
                                row["regrets"][left] - row["regrets"][right]
                                for row in rows_for_summary
                            ]
                        )
                    ),
                    "wdl_inferior_rate_difference": float(
                        np.mean(
                            [
                                row["wdl_inferior"][left] - row["wdl_inferior"][right]
                                for row in rows_for_summary
                            ]
                        )
                    ),
                    "exact_optimality_rate_difference": float(
                        np.mean(
                            [
                                row["exact_optimal"][left] - row["exact_optimal"][right]
                                for row in rows_for_summary
                            ]
                        )
                    ),
                    "selected_action_disagreement_rate": float(
                        np.mean(
                            [
                                row[f"disagreement_{left}_{right}"]
                                for row in rows_for_summary
                            ]
                        )
                    ),
                    "pre_search_regret_difference": float(
                        np.mean(
                            [
                                row["pre_search_regrets"][left]
                                - row["pre_search_regrets"][right]
                                for row in rows_for_summary
                            ]
                        )
                    ),
                    "interpretation": "unweighted raw pooled sensitivity summary; primary remains fixed one-fifth-bin standardized",
                },
                "post_search_regret_difference": post,
                "pre_search_regret_difference": pre,
                "mean_search_regret_change_difference": post - pre,
            }
        return metrics

    metrics = summarize(state_rows)

    def cluster_bootstrap(rows_for_bootstrap: list[dict[str, Any]]) -> dict[str, Any]:
        clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows_for_bootstrap:
            cluster = row["opening_cluster"]
            if not isinstance(cluster, str) or not cluster:
                raise ValueError("seed643_opening_cluster_missing")
            clusters[cluster].append(row)
        if not clusters:
            raise ValueError("seed643_opening_clusters_missing")
        rng = random.Random(BOOTSTRAP_SEED)
        samples: dict[str, list[float]] = {"B_minus_A": [], "C_minus_A": []}
        attempts = 0
        while (
            min(map(len, samples.values())) < BOOTSTRAP_REPLICATES
            and attempts < 100 * BOOTSTRAP_REPLICATES
        ):
            attempts += 1
            cluster_ids = sorted(clusters)
            picked = [rng.choice(cluster_ids) for _ in range(len(cluster_ids))]
            draw = [row for cluster in picked for row in clusters[cluster]]
            if any(
                not any(row["stone_bin"] == stone_bin for row in draw)
                for stone_bin in STONE_BINS
            ):
                continue
            for contrast, left, right in (
                ("B_minus_A", "B", "A"),
                ("C_minus_A", "C", "A"),
            ):
                by_bin = {
                    stone_bin: np.mean(
                        [
                            row["regrets"][left] - row["regrets"][right]
                            for row in draw
                            if row["stone_bin"] == stone_bin
                        ]
                    )
                    for stone_bin in STONE_BINS
                }
                samples[contrast].append(
                    float(sum(BIN_WEIGHTS[b] * by_bin[b] for b in STONE_BINS))
                )
        if any(len(values) != BOOTSTRAP_REPLICATES for values in samples.values()):
            raise ValueError("seed643_bootstrap_valid_replicates_shortfall")
        return {
            contrast: {
                "valid_replicates": len(values),
                "attempts": attempts,
                "seed": BOOTSTRAP_SEED,
                "interpretation": "descriptive opening-cluster stability interval; not a confidence interval",
                "percentile_2_5_97_5_type7": [
                    float(np.percentile(values, 2.5, method="linear")),
                    float(np.percentile(values, 97.5, method="linear")),
                ],
            }
            for contrast, values in samples.items()
        }

    full_bootstrap = cluster_bootstrap(state_rows)
    state_rows_by_id = {row["state_id"]: row for row in state_rows}
    if high_tv_state_ids is not None and high_tv_state_order is not None:
        if (
            len(high_tv_state_order) != 64
            or len(set(high_tv_state_order)) != 64
            or set(high_tv_state_order) != high_tv_state_ids
        ):
            raise ValueError("seed643_high_tv_subset_order_invalid")
        high_tv_rows = [state_rows_by_id[state_id] for state_id in high_tv_state_order]
    else:
        high_tv_rows = (
            [row for row in state_rows if row["state_id"] in high_tv_state_ids]
            if high_tv_state_ids is not None
            else []
        )
    if high_tv_state_ids is not None and (
        len(high_tv_state_ids) != 64 or len(high_tv_rows) != 64
    ):
        raise ValueError("seed643_high_tv_subset_membership_mismatch")
    high_tv_summary = summarize(high_tv_rows) if high_tv_rows else None
    high_tv_bootstrap = cluster_bootstrap(high_tv_rows) if high_tv_rows else None

    def cohort_structure(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cluster_sizes: dict[str, int] = defaultdict(int)
        for row in rows:
            cluster_sizes[row["opening_cluster"]] += 1
        return {
            "state_count": len(rows),
            "stone_bin_counts": {
                str(stone): sum(row["stone_bin"] == stone for row in rows)
                for stone in STONE_BINS
            },
            "opening_cluster_count": len(cluster_sizes),
            "largest_opening_cluster_size": max(cluster_sizes.values(), default=0),
        }

    def per_arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            arm: {
                "exact_optimality_rate": float(
                    np.mean([row["exact_optimal"][arm] for row in rows])
                ),
                "wdl_inferior_rate": float(
                    np.mean([row["wdl_inferior"][arm] for row in rows])
                ),
                "mean_selected_action_regret": float(
                    np.mean([row["regrets"][arm] for row in rows])
                ),
                "mean_pre_search_regret": float(
                    np.mean([row["pre_search_regrets"][arm] for row in rows])
                ),
                "by_stone_bin": {
                    str(stone): {
                        "state_count": sum(row["stone_bin"] == stone for row in rows),
                        "exact_optimality_rate": float(
                            np.mean(
                                [
                                    row["exact_optimal"][arm]
                                    for row in rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "wdl_inferior_rate": float(
                            np.mean(
                                [
                                    row["wdl_inferior"][arm]
                                    for row in rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "mean_selected_action_regret": float(
                            np.mean(
                                [
                                    row["regrets"][arm]
                                    for row in rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "mean_pre_search_regret": float(
                            np.mean(
                                [
                                    row["pre_search_regrets"][arm]
                                    for row in rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                    }
                    for stone in STONE_BINS
                },
            }
            for arm in ARMS
        }

    primary = metrics["B_minus_A"]["fixed_one_fifth_standardized"]
    met = (
        primary["regret_difference"] <= REGRET_THRESHOLD
        and primary["wdl_inferior_rate_difference"] <= WDL_INFERIOR_RATE_THRESHOLD
    )
    raw_regressions = [row for row in state_rows if row["seed642_raw_regression"]]
    raw_disagreements = sum(
        row["raw_policy_actions"]["A"] != row["raw_policy_actions"]["B"]
        for row in state_rows
    )
    if len(raw_regressions) != 10 or raw_disagreements != 23:
        raise ValueError(
            "seed643_seed642_raw_policy_diagnostic_reconstruction_mismatch"
        )
    corrected = sum(
        row["regrets"]["B"] <= row["regrets"]["A"] for row in raw_regressions
    )
    preserved = len(raw_regressions) - corrected
    return {
        "experiment_id": EXPERIMENT_ID,
        "state_count": len(state_rows),
        "search_record_count": len(search_records),
        "simulation_count": 196608,
        "primary": metrics["B_minus_A"],
        "secondary_C_minus_A": metrics["C_minus_A"],
        "estimand_interpretation": {
            "B_minus_A": "S615 minus B512 selected-action exact regret; negative values favor S615.",
            "C_minus_A": "S615-sourced prior function minus B512 prior, with B512 value fixed; secondary descriptive contrast.",
            "uncertainty": "Opening-cluster bootstrap intervals are descriptive stability intervals, not confidence intervals.",
            "scope": "Fixed finite selected population only; no playing-strength, historical non-exposure, or candidate-promotion claim.",
        },
        "per_arm_descriptives": {
            arm: {
                "exact_optimality_rate": float(
                    np.mean([row["exact_optimal"][arm] for row in state_rows])
                ),
                "wdl_inferior_rate": float(
                    np.mean([row["wdl_inferior"][arm] for row in state_rows])
                ),
                "mean_selected_action_regret": float(
                    np.mean([row["regrets"][arm] for row in state_rows])
                ),
                "mean_pre_search_regret": float(
                    np.mean([row["pre_search_regrets"][arm] for row in state_rows])
                ),
                "by_stone_bin": {
                    str(stone): {
                        "state_count": sum(
                            row["stone_bin"] == stone for row in state_rows
                        ),
                        "exact_optimality_rate": float(
                            np.mean(
                                [
                                    row["exact_optimal"][arm]
                                    for row in state_rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "wdl_inferior_rate": float(
                            np.mean(
                                [
                                    row["wdl_inferior"][arm]
                                    for row in state_rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "mean_selected_action_regret": float(
                            np.mean(
                                [
                                    row["regrets"][arm]
                                    for row in state_rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                        "mean_pre_search_regret": float(
                            np.mean(
                                [
                                    row["pre_search_regrets"][arm]
                                    for row in state_rows
                                    if row["stone_bin"] == stone
                                ]
                            )
                        ),
                    }
                    for stone in STONE_BINS
                },
            }
            for arm in ARMS
        },
        "selected_action_disagreements": {
            "B_minus_A_count": sum(row["disagreement_B_A"] for row in state_rows),
            "C_minus_A_count": sum(row["disagreement_C_A"] for row in state_rows),
        },
        "opening_cluster_bootstrap": full_bootstrap,
        "cohort_structure": cohort_structure(state_rows),
        "high_tv_subset": {
            "state_count": len(high_tv_rows),
            "summary": high_tv_summary,
            "population_indices_in_seed639_subset_order": [
                int(row["population_index"]) for row in high_tv_rows
            ],
            "cohort_structure": cohort_structure(high_tv_rows),
            "per_arm_descriptives": per_arm_summary(high_tv_rows)
            if high_tv_rows
            else None,
            "selected_action_disagreements": {
                "B_minus_A_count": sum(row["disagreement_B_A"] for row in high_tv_rows),
                "C_minus_A_count": sum(row["disagreement_C_A"] for row in high_tv_rows),
            },
            "opening_cluster_bootstrap": high_tv_bootstrap,
            "membership_unchanged": True,
        },
        "exploratory_seed642_raw_policy_regressions": {
            "raw_policy_top_action_disagreements": raw_disagreements,
            "states_with_raw_S615_regret_above_B512": len(raw_regressions),
            "search_not_worse_than_B512": corrected,
            "search_regression_remains": preserved,
            "interpretation": "Exploratory only; no states selected, excluded, or replaced.",
        },
        "positive_descriptive_label": met,
        "wdl_inferior_rate_threshold_exceeded": (
            primary["wdl_inferior_rate_difference"] > WDL_INFERIOR_RATE_THRESHOLD
        ),
        "classification": "observed selected-population regret threshold met"
        if met
        else "observed selected-population regret threshold not met",
        "interpretation_limits": [
            "The estimand is conditional on the immutable known-exposure-screened Seed 636 selected cohort.",
            "Inherited P-E4 exposure remains unresolved; no clean non-exposure claim is made.",
            "The benchmark is descriptive decision quality, not playing strength or candidate qualification.",
        ],
        "state_rows": state_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    preflight_parser = commands.add_parser(
        "preflight", help="Authenticate accepted inputs/runtime; do not search."
    )
    preflight_parser.add_argument(
        "--registration",
        type=Path,
        default=Path("docs/experiments") / EXPERIMENT_ID / "registration.json",
    )
    preflight_parser.add_argument("--output", type=Path)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--attempt-dir", type=Path, required=True)
    run_parser.add_argument("--synthetic-fixture", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "preflight":
        result = authenticate_preflight(args.registration)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as stream:
                stream.write(
                    (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
                )
    else:
        result = execute_benchmark(
            args.attempt_dir, synthetic_fixture=args.synthetic_fixture
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
