"""Synthetic regression tests for Seed 643 search and primary classification."""

from __future__ import annotations

import hashlib
import json
import inspect
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import PUCT
from ml.alphazero_lite import seed643_mcts_attribution as benchmark
from ml.alphazero_lite.seed643_mcts_attribution import (
    AuditedRouter,
    analyze_search_records,
    materialize_model_bundle,
    run_one_search,
    run_searches,
    authenticate_seed642_resource_receipt,
)
from ml.alphazero_lite.seed643_authorization import (
    EXPECTED_MODEL_MEMBERS,
    authenticate_model_artifact_bundle,
)
from ml.alphazero_lite.verify_seed643_mcts_attribution import (
    _metrics_from_labels,
    verify_routing_evidence,
    verify_search_evidence_files,
)
from ml.alphazero_lite import verify_seed643_mcts_attribution as independent_verifier
from ml.alphazero_lite.seed642_raw_policy_exact_quality import state_metrics


ROOT = Path(__file__).resolve().parents[2]
REGISTRATION_PATH = (
    ROOT
    / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
)


@pytest.fixture(autouse=True)
def use_small_synthetic_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark, "BOOTSTRAP_REPLICATES", 128)
    monkeypatch.setattr(independent_verifier, "BOOTSTRAP_REPLICATES", 128)


def _authenticated_model_bundle() -> dict[str, dict[str, bytes]]:
    registration = json.loads(REGISTRATION_PATH.read_bytes())
    return authenticate_model_artifact_bundle(registration)


def test_authenticated_model_bundle_materializes_exact_copied_artifacts(
    tmp_path: Path,
) -> None:
    members = _authenticated_model_bundle()
    models = materialize_model_bundle(members, tmp_path / "models")
    registration = json.loads(REGISTRATION_PATH.read_bytes())

    assert set(models) == {"B512", "S615"}
    for model_name, expected_files in EXPECTED_MODEL_MEMBERS.items():
        model_directory = tmp_path / "models" / model_name
        for filename, expected_sha256 in expected_files.items():
            copied = model_directory / filename
            assert hashlib.sha256(copied.read_bytes()).hexdigest() == expected_sha256
            assert copied.read_bytes() == members[model_name][filename]
        assert (
            models[model_name].artifact_sha256
            == registration["checkpoint_identity"][model_name]
        )
        metadata = json.loads((model_directory / "metadata.json").read_bytes())
        assert metadata["artifacts"]["weights_sha256"] == expected_files["model.npz"]
        assert (
            metadata["artifacts"]["weights_json_sha256"]
            == expected_files["weights.json"]
        )


@pytest.mark.parametrize(
    ("filename", "error"),
    [
        ("weights.json", "weights.json"),
        ("metadata.json", "metadata.json"),
        ("model.npz", "model.npz"),
    ],
)
def test_model_bundle_rejects_substituted_artifact_bytes(
    tmp_path: Path, filename: str, error: str
) -> None:
    members = _authenticated_model_bundle()
    substituted = {name: dict(files) for name, files in members.items()}
    original = substituted["B512"][filename]
    substituted["B512"][filename] = original + b"\nsubstituted"

    with pytest.raises(
        ValueError,
        match=f"seed643_model_bundle_member_hash_mismatch:B512:{error}",
    ):
        materialize_model_bundle(substituted, tmp_path / "must-not-be-created")
    assert not (tmp_path / "must-not-be-created").exists()


def test_seed639_float64_renormalization_reproduces_evidence_without_changing_puct_prior() -> (
    None
):
    evaluator_prior = np.asarray(
        [
            0.2016245722770691,
            0.11433295160531998,
            0.22367475926876068,
            0.18167249858379364,
            0.02453429624438286,
            0.25416100025177,
        ],
        dtype=np.float32,
    )
    unmodified_prior = evaluator_prior.copy()
    archived_historical = benchmark.reproduce_seed639_legal_probabilities(
        evaluator_prior, list(range(6))
    )
    assert np.array_equal(evaluator_prior, unmodified_prior)
    assert not np.array_equal(evaluator_prior, archived_historical.astype(np.float32))
    assert np.array_equal(
        benchmark._historical_prior_matches(
            evaluator_prior, list(range(6)), archived_historical.tolist()
        ),
        archived_historical,
    )
    assert int(np.argmax(archived_historical)) == int(np.argmax(evaluator_prior))

    altered_archived = evaluator_prior.astype(np.float64).tolist()
    with pytest.raises(ValueError, match="seed643_seed639_prior_reproduction_mismatch"):
        benchmark._historical_prior_matches(
            evaluator_prior, list(range(6)), altered_archived
        )


def test_search_consumes_unmodified_float32_prior_after_historical_comparison() -> None:
    class FixedPrior:
        artifact_sha256 = "p" * 64

        def __init__(self) -> None:
            self.prior = np.asarray(
                [
                    0.2016245722770691,
                    0.11433295160531998,
                    0.22367475926876068,
                    0.18167249858379364,
                    0.02453429624438286,
                    0.25416100025177,
                ],
                dtype=np.float32,
            )

        def evaluate(self, _game: KalahGame) -> tuple[np.ndarray, float]:
            legal = _game.possible_moves()
            policy = np.zeros(6, dtype=np.float32)
            policy[legal] = self.prior[legal]
            policy[legal] /= policy[legal].sum()
            return policy, 0.0

    model = FixedPrior()
    models = {"B512": model, "S615": model}
    game = KalahGame(pits=[4] * 12, captured_seeds=[0, 0], current_player=0)
    state_id = hashlib.sha256(benchmark.canonical_json(game.to_state())).hexdigest()
    historical = benchmark.reproduce_seed639_legal_probabilities(
        model.prior, game.possible_moves()
    )
    record, _ = run_one_search(
        game.to_state(),
        state_id,
        "A",
        models,
        expected_policy_vectors={
            "B512": historical.tolist(),
            "S615": historical.tolist(),
        },
    )

    assert record["pre_search_legal_prior"] == [
        float(model.prior[action]) for action in game.possible_moves()
    ]
    assert record["pre_search_historical_legal_prior"] == historical.tolist()
    assert record["raw_policy_action"] == int(np.argmax(historical))
    assert record["root_children"]["0"]["prior"] == float(model.prior[0])
    assert record["root_children"]["0"]["prior"] != historical[0]


def test_seed642_primary_resource_reconstruction_is_reused_and_within_registered_limits() -> (
    None
):
    registration = json.loads(REGISTRATION_PATH.read_bytes())
    receipt = authenticate_seed642_resource_receipt(registration)

    assert receipt["independent_resource_reconstruction_reused"] is True
    assert (
        receipt["worker_cpu_seconds_including_children"]
        <= receipt["registered_limits"]["cpu_time_seconds"]
    )
    assert (
        receipt["lifecycle_cpu_seconds"]
        <= receipt["registered_limits"]["cpu_time_seconds"]
    )
    assert receipt["declared_output_storage_bytes"] == 2_233_446
    assert receipt["complete_attempt_storage_bytes"] == 2_247_082


def test_worker_cpu_measurement_includes_spawned_child_processes() -> None:
    before = benchmark._cpu_usage_snapshot()
    subprocess.run(
        [sys.executable, "-c", "sum(i * i for i in range(2_000_000))"],
        check=True,
        capture_output=True,
        text=True,
    )
    usage = benchmark._cpu_usage_delta(before)

    assert usage["child_process_cpu_seconds"] > 0.0
    assert usage["cpu_seconds"] == pytest.approx(
        usage["worker_process_cpu_seconds"] + usage["child_process_cpu_seconds"]
    )


def test_seed642_historical_top_and_prior_metrics_must_match_seed639_evidence() -> None:
    raw = np.asarray(
        [
            0.2016245722770691,
            0.11433295160531998,
            0.22367475926876068,
            0.18167249858379364,
            0.02453429624438286,
            0.25416100025177,
        ],
        dtype=np.float32,
    )
    historical = benchmark.reproduce_seed639_legal_probabilities(raw, list(range(6)))
    top = int(np.argmax(historical))
    labels = {
        "best_margin": 1,
        "optimal_actions": [5],
        "action_regrets": {str(action): 5 - action for action in range(6)},
        "action_wdl": {
            str(action): "win" if action >= 5 else "loss" for action in range(6)
        },
    }
    metrics = state_metrics(dict(enumerate(historical.tolist())), labels)
    policy = {
        "population_index": 0,
        "canonical_identity": "synthetic-state",
        "legal_actions": list(range(6)),
        "B512_legal_probabilities": historical.tolist(),
        "S615_legal_probabilities": historical.tolist(),
        "B512_top_action": top,
        "S615_top_action": top,
    }
    accepted = {
        "population_index": 0,
        "canonical_identity": "synthetic-state",
        "legal_actions": list(range(6)),
        "optimal_actions": labels["optimal_actions"],
        "action_regrets": labels["action_regrets"],
        "action_wdl": labels["action_wdl"],
        "B512_top_action": top,
        "S615_top_action": top,
        "metrics": {"B512": metrics, "S615": metrics},
    }
    benchmark.validate_seed642_policy_consistency(
        [policy], {"synthetic-state": labels}, [accepted]
    )

    accepted["S615_top_action"] = (top + 1) % 6
    with pytest.raises(ValueError, match="seed643_seed642_prior_top_action_mismatch"):
        benchmark.validate_seed642_policy_consistency(
            [policy], {"synthetic-state": labels}, [accepted]
        )


def test_registration_retains_frozen_population_arms_budgets_and_bootstrap_count() -> (
    None
):
    registration = json.loads(REGISTRATION_PATH.read_bytes())

    assert registration["population_identity"]["population_size"] == 512
    assert registration["population_identity"]["seed639_high_tv_subset_count"] == 64
    assert registration["resource_budgets"]["simulations"] == 196608
    assert registration["resource_budgets"]["opening_bootstrap_replicates"] == 20_000
    assert benchmark.ARMS == {
        "A": ("B512", "B512"),
        "B": ("S615", "S615"),
        "C": ("S615", "B512"),
    }


def _run_lifecycle_resource_attempt(
    root: Path,
    *,
    cpu_limit_seconds: int = 60,
    corrupt_started_binding: bool = False,
    corrupt_output_binding: bool = False,
) -> tuple[Path, dict[str, Any]]:
    repository = root / "repository"
    repository.mkdir(parents=True)

    def git(cwd: Path, *args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(cwd), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    git(repository, "init", "-b", "main")
    git(repository, "config", "user.name", "Seed 643 lifecycle receipt test")
    git(repository, "config", "user.email", "seed643-lifecycle@example.invalid")
    (repository / "README.md").write_text("synthetic lifecycle fixture\n")
    git(repository, "add", "README.md")
    git(repository, "commit", "-m", "initialize resource fixture")
    base_commit = git(repository, "rev-parse", "HEAD")
    worktree = experiment_lifecycle.create_worktree(
        repository,
        "seed643-resource-fixture",
        "experiment/seed643-resource-fixture",
        base_commit,
        hypothesis="Synthetic resource receipts are accepted and verified.",
        objective="Exercise lifecycle and output resource receipt validation.",
        experiment_type="synthetic_lifecycle_test",
        random_seeds=[17],
        input_artifacts={},
        checkpoint_identity=None,
        acceptance_criteria=[
            "Lifecycle receipts and declared output inventory verify."
        ],
        worktree_root=root / "worktrees",
    )
    registration_path = worktree / experiment_lifecycle.registration_repository_path(
        "seed643-resource-fixture"
    )
    git(
        worktree,
        "add",
        ".experiment/.gitignore",
        str(registration_path.relative_to(worktree)),
    )
    git(worktree, "commit", "-m", "register synthetic resource fixture")
    attempt = worktree / ".experiment/runtime/attempts/attempt-0001"
    output_paths = ["resource-fixture.json", "execution-receipt.json"]
    limits = {
        "wall_seconds": 60,
        "cpu_seconds": cpu_limit_seconds,
        "address_space_bytes": 1_000_000_000,
        "output_storage_bytes": 1_000_000,
    }
    worker = """
import hashlib, json, sys, time
from pathlib import Path
from ml.alphazero_lite.seed643_mcts_attribution import (
    _cpu_usage_delta, _cpu_usage_snapshot, _process_peak_rss_bytes,
    write_execution_receipt,
)
attempt = Path(sys.argv[1])
output_paths = json.loads(sys.argv[2])
limits = json.loads(sys.argv[3])
started = time.monotonic()
before = _cpu_usage_snapshot()
(attempt / "resource-fixture.json").write_text(json.dumps({"synthetic": True}) + "\\n")
sum(i * i for i in range(500000))
cpu = _cpu_usage_delta(before)
receipt = {
    "status": "completed",
    "experiment_id": "seed643-resource-fixture",
    "attempt_id": "attempt-0001",
    "synthetic_resource_fixture": True,
    "elapsed_seconds": time.monotonic() - started,
    **cpu,
    "peak_rss_bytes": _process_peak_rss_bytes(),
    "resource_limits": limits,
    "sha256": {
        "resource-fixture.json": hashlib.sha256(
            (attempt / "resource-fixture.json").read_bytes()
        ).hexdigest()
    },
}
write_execution_receipt(attempt, receipt, output_paths)
"""
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(Path.home())),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONPATH": str(ROOT),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    attempt = experiment_lifecycle.freeze_attempt(
        worktree,
        attempt_id="attempt-0001",
        command=[
            sys.executable,
            "-c",
            worker,
            str(attempt),
            json.dumps(output_paths),
            json.dumps(limits),
        ],
        configuration={"synthetic_resource_receipt": True},
        runtime_versions={"python": sys.version},
        device={"kind": "cpu"},
        worker_count=1,
        expected_runtime_seconds=1,
        wall_time_limit_seconds=60,
        minimum_free_disk_bytes=0,
        additional_resource_limits={
            "cpu_time_seconds": cpu_limit_seconds,
            "address_space_bytes": 1_000_000_000,
            "output_storage_bytes": 1_000_000,
        },
        outputs=output_paths,
        publication_outputs=["resource-fixture.json"],
        input_artifacts={},
        random_seeds=[17],
        environment=environment,
    )
    experiment_lifecycle.execute_attempt(
        attempt,
        expected_manifest_sha256=experiment_lifecycle.sha256_file(
            attempt / "manifest.json"
        ),
    )
    if corrupt_started_binding:
        started_path = attempt / "started.json"
        started = json.loads(started_path.read_bytes())
        started["monotonic_ns"] += 1
        started_path.write_text(json.dumps(started, sort_keys=True) + "\n")
    if corrupt_output_binding:
        completed_path = attempt / "completed.json"
        completed = json.loads(completed_path.read_bytes())
        completed["output_sha256"].pop("resource-fixture.json")
        completed_path.write_text(json.dumps(completed, sort_keys=True) + "\n")
    registration = {
        "experiment_id": "seed643-resource-fixture",
        "resource_budgets": {
            "wall_time_limit_seconds": 60,
            "cpu_time_limit_seconds": cpu_limit_seconds,
            "process_rss_limit_bytes": 1_000_000_000,
            "output_and_temporary_storage_limit_bytes": 1_000_000,
            "minimum_free_disk_bytes": 0,
        },
    }
    return attempt, registration


def test_independent_resource_verifier_uses_common_lifecycle_and_receipt_serializers() -> (
    None
):
    scratch_root = ROOT / ".tmp"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=scratch_root, prefix="seed643-resource-lifecycle-"
    ) as temporary:
        temp_root = Path(temporary)
        attempt, registration = _run_lifecycle_resource_attempt(temp_root / "valid")
        started = json.loads((attempt / "started.json").read_bytes())
        completed = json.loads((attempt / "completed.json").read_bytes())
        receipt = json.loads((attempt / "execution-receipt.json").read_bytes())
        assert set(started) == {"started_at", "monotonic_ns"}
        assert type(started["monotonic_ns"]) is int and started["monotonic_ns"] > 0
        assert completed["started_at"] == started["started_at"]
        assert "resource_usage" not in receipt
        assert "worker_process_cpu_seconds" in receipt
        assert "child_process_cpu_seconds" in receipt

        reconstructed = independent_verifier._verify_primary_resource_receipts(
            attempt, registration
        )
        assert reconstructed["child_process_cpu_seconds"] >= 0.0
        assert reconstructed["worker_plus_child_cpu_seconds"] == pytest.approx(
            reconstructed["worker_process_cpu_seconds"]
            + reconstructed["child_process_cpu_seconds"]
        )
        assert reconstructed["lifecycle_terminal_validated"] is True

        over_budget_attempt, over_budget_registration = _run_lifecycle_resource_attempt(
            temp_root / "over-budget", cpu_limit_seconds=0
        )
        assert (
            json.loads((over_budget_attempt / "execution-receipt.json").read_bytes())[
                "cpu_seconds"
            ]
            > over_budget_registration["resource_budgets"]["cpu_time_limit_seconds"]
        )
        with pytest.raises(
            ValueError, match="seed643_verifier_primary_resource_receipt_invalid"
        ):
            independent_verifier._verify_primary_resource_receipts(
                over_budget_attempt, over_budget_registration
            )

        corrupt_attempt, corrupt_registration = _run_lifecycle_resource_attempt(
            temp_root / "corrupt-binding", corrupt_started_binding=True
        )
        with pytest.raises(
            ValueError, match="seed643_verifier_primary_resource_receipt_invalid"
        ):
            independent_verifier._verify_primary_resource_receipts(
                corrupt_attempt, corrupt_registration
            )

        corrupt_output_attempt, corrupt_output_registration = (
            _run_lifecycle_resource_attempt(
                temp_root / "corrupt-output-binding", corrupt_output_binding=True
            )
        )
        with pytest.raises(
            ValueError, match="seed643_verifier_primary_resource_receipt_invalid"
        ):
            independent_verifier._verify_primary_resource_receipts(
                corrupt_output_attempt, corrupt_output_registration
            )


def _records(*, improvement: bool) -> tuple[list[dict], dict[str, dict]]:
    search: list[dict] = []
    labels: dict[str, dict] = {}
    for index in range(512):
        state_id = f"state-{index:04d}"
        bin_size = 17 + (index % 5)
        exact_regrets = {"0": 1, "1": 0, "2": 2, "3": 3, "4": 4, "5": 5}
        labels[state_id] = {
            "population_index": index,
            "best_margin": 5,
            "optimal_actions": [1],
            "action_regrets": exact_regrets,
            "action_wdl": {
                str(action): (
                    "win"
                    if 5 - exact_regrets[str(action)] > 0
                    else "draw"
                    if 5 - exact_regrets[str(action)] == 0
                    else "loss"
                )
                for action in range(6)
            },
            "opening_identity": f"opening-{index // 4}",
        }
        for arm, action in (("A", 0), ("B", 1 if improvement else 0), ("C", 2)):
            visits = {
                str(candidate): int(candidate == action) * 128 for candidate in range(6)
            }
            raw_action = 0 if arm != "B" or index >= 23 else (2 if index < 10 else 1)
            search.append(
                {
                    "state_id": state_id,
                    "arm": arm,
                    "stone_bin": bin_size,
                    "selected_action": action,
                    "raw_policy_action": raw_action,
                    "pre_search_prior_source": {"A": "B512", "B": "S615", "C": "S615"}[
                        arm
                    ],
                    "pre_search_prior_source_sha256": {
                        "A": "b" * 64,
                        "B": "s" * 64,
                        "C": "s" * 64,
                    }[arm],
                    "pre_search_raw_prior": [0.1] * 6,
                    "pre_search_legal_prior": [1.0 / 6.0] * 6,
                    "pre_search_historical_legal_prior": [
                        float(candidate == raw_action) for candidate in range(6)
                    ],
                    "actual_evaluator_prior_action": 0,
                    "root_state": {
                        "player_pits": [1] * 6,
                        "opponent_pits": [1] * 6,
                        "player_store": 0,
                        "opponent_store": 0,
                        "current_player": 0,
                    },
                    "simulation_count": 128,
                    "simulation_trace_count": 128,
                    "visit_total": 128,
                    "visit_counts": visits,
                    "root_children": {
                        str(candidate): {
                            "visit_count": visits[str(candidate)],
                            "q_value": 0.0,
                            "prior": 0.1,
                        }
                        for candidate in range(6)
                    },
                    "legal_actions": list(range(6)),
                    "prior_source": {"A": "B512", "B": "S615", "C": "S615"}[arm],
                    "value_source": {"A": "B512", "B": "S615", "C": "B512"}[arm],
                    "exact_root_solving": False,
                    "exact_leaf_solving": False,
                    "root_noise": False,
                    "subtree_reuse": False,
                    "evaluation_cache_reuse": False,
                    "value_perspective": "side_to_move",
                }
            )
    return search, labels


def test_actual_command_line_fixture_path_checks_conflicting_sources(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed643_mcts_attribution",
            "run",
            "--attempt-dir",
            str(tmp_path / "attempt-0002"),
            "--synthetic-fixture",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "passed"
    assert receipt["simulation_count_per_arm"] == 128
    assert (tmp_path / "attempt-0002/synthetic-evidence.json").is_file()
    evidence = json.loads(
        (tmp_path / "attempt-0002/synthetic-evidence.json").read_bytes()
    )
    assert evidence["independent_stream_verification"]["search_groups"] == 3
    assert (
        evidence["independent_stream_verification"]["simulations_reconstructed"] == 384
    )
    for name in (
        "search-records.jsonl",
        "network-expansions.jsonl",
        "simulation-traces.jsonl",
    ):
        assert (tmp_path / "attempt-0002" / name).stat().st_size > 0
    analysis = json.loads(
        (tmp_path / "attempt-0002/synthetic-analysis.json").read_bytes()
    )
    assert analysis["exact_labels_loaded_after_search"] is True
    assert analysis["search_streams_independently_verified"] is True


def test_registered_finite_cohort_primary_threshold_is_joint() -> None:
    search, labels = _records(improvement=True)
    high_tv = {f"state-{index:04d}" for index in range(64)}
    high_tv_order = [f"state-{index:04d}" for index in range(64)]
    result = analyze_search_records(search, labels, high_tv, high_tv_order)
    assert result["positive_descriptive_label"] is True
    assert result["per_arm_descriptives"]["B"]["exact_optimal_count"] == 512
    assert result["per_arm_descriptives"]["B"]["wdl_inferior_count"] == 0
    assert result["prior_policy_descriptives"]["B512"]["state_count"] == 512
    assert (
        result["high_tv_subset"]["prior_policy_descriptives"]["S615"]["state_count"]
        == 64
    )
    stability = result["opening_cluster_bootstrap"]["descriptive_stability"]
    assert (
        stability["B_minus_A/exact_optimality_rate_difference"]["valid_replicates"]
        == 128
    )
    assert (
        len(
            stability["B512_vs_S615/prior_total_variation"]["percentile_2_5_97_5_type7"]
        )
        == 2
    )
    assert (
        result["primary"]["fixed_one_fifth_standardized"]["regret_difference"] == -1.0
    )
    assert (
        result["primary"]["fixed_one_fifth_standardized"][
            "wdl_inferior_rate_difference"
        ]
        == 0.0
    )


def test_joint_primary_threshold_accepts_exact_wdl_boundary_and_flags_exceedance() -> (
    None
):
    def boundary_case(rare_indices: list[int]) -> dict:
        records, labels = _records(improvement=True)
        by_key = {(row["state_id"], row["arm"]): row for row in records}
        for index in rare_indices:
            state_id = f"state-{index:04d}"
            labels[state_id]["action_regrets"] = {
                "0": 0,
                "1": 1,
                "2": 6,
                "3": 3,
                "4": 4,
                "5": 5,
            }
            labels[state_id]["optimal_actions"] = [0]
            labels[state_id]["action_wdl"] = {
                str(action): (
                    "win"
                    if 5 - labels[state_id]["action_regrets"][str(action)] > 0
                    else "draw"
                    if 5 - labels[state_id]["action_regrets"][str(action)] == 0
                    else "loss"
                )
                for action in range(6)
            }
            row = by_key[(state_id, "B")]
            row["selected_action"] = 2
            row["visit_counts"] = {
                str(action): int(action == 2) * 128 for action in range(6)
            }
            row["root_children"] = {
                str(action): {
                    "visit_count": row["visit_counts"][str(action)],
                    "q_value": 0.0,
                    "prior": 0.1,
                }
                for action in range(6)
            }
        return analyze_search_records(records, labels)

    at_boundary = boundary_case([0, 1, 2, 3, 4])
    assert at_boundary["positive_descriptive_label"] is True
    assert (
        at_boundary["primary"]["fixed_one_fifth_standardized"][
            "wdl_inferior_rate_difference"
        ]
        <= 0.01
    )
    exceeded = boundary_case([0, 5, 1, 2, 3, 4])
    assert exceeded["positive_descriptive_label"] is False
    assert exceeded["wdl_inferior_rate_threshold_exceeded"] is True


def test_raw_policy_regressions_remain_exploratory_and_nonselecting() -> None:
    search, labels = _records(improvement=False)
    result = analyze_search_records(search, labels)
    diagnostic = result["exploratory_seed642_raw_policy_regressions"]
    assert diagnostic["raw_policy_top_action_disagreements"] == 23
    assert diagnostic["states_with_raw_S615_regret_above_B512"] == 10
    assert diagnostic["search_not_worse_than_B512"] == 10
    assert "no states selected" in diagnostic["interpretation"]
    assert result["positive_descriptive_label"] is False


def test_extra_turn_keeps_the_evaluator_value_in_current_player_perspective() -> None:
    class PerspectiveModel:
        def __init__(self, identity: str, sign: float):
            self.artifact_sha256 = identity
            self.sign = sign

        def evaluate(self, game: KalahGame):
            legal = game.possible_moves()
            policy = [0.0] * 6
            for action in legal:
                policy[action] = 1.0 / len(legal)
            return policy, self.sign * (0.4 if game.current_player == 0 else -0.4)

    def selected_child_q(action: int) -> tuple[float, dict]:
        pits = [0] * 12
        pits[0] = 1
        pits[5] = 1
        pits[6:] = [1] * 6
        state = KalahGame(pits, [0, 0], 0).to_state()

        class ActionPriorModel(PerspectiveModel):
            def evaluate(self, game: KalahGame):
                legal = game.possible_moves()
                policy = [0.0] * 6
                if action not in legal or len(legal) == 1:
                    for move in legal:
                        policy[move] = 1.0 / len(legal)
                else:
                    policy[action] = 0.99
                    for move in legal:
                        if move != action:
                            policy[move] = 0.01 / (len(legal) - 1)
                return policy, self.sign * (0.4 if game.current_player == 0 else -0.4)

        models = {
            "B512": ActionPriorModel("b" * 64, 1.0),
            "S615": ActionPriorModel("s" * 64, -1.0),
        }
        trace: list[dict] = []
        router = AuditedRouter(models, "S615", "B512", trace)
        game = KalahGame.from_state(state)
        search = PUCT(
            evaluator=router,
            simulations=1,
            c_puct=1.25,
            rng=random.Random(3),
            fpu_mode="zero",
            root_policy_mode="visit_count",
        )
        _visits, root_node = search.run(
            game, dirichlet_alpha=None, dirichlet_epsilon=0.0
        )
        assert root_node.children[action].visit_count == 1
        return root_node.children[action].q_value, trace[1]

    extra_turn_q, extra_turn_evidence = selected_child_q(5)
    normal_turn_q, normal_turn_evidence = selected_child_q(0)
    assert extra_turn_evidence["side_to_move"] == 0
    assert extra_turn_evidence["value"] == 0.4
    assert normal_turn_evidence["side_to_move"] == 1
    assert normal_turn_evidence["value"] == -0.4
    assert extra_turn_q == 0.4  # Same player; the backup must not invert.
    assert normal_turn_q == 0.4  # Other player; the backup must invert once.


def test_search_api_cannot_receive_oracle_labels_and_rejects_mismatched_counts() -> (
    None
):
    assert "exact_labels" not in inspect.signature(run_one_search).parameters
    records, labels = _records(improvement=True)
    records[0]["visit_total"] -= 1
    with pytest.raises(ValueError, match="search_evidence_contract"):
        analyze_search_records(records, labels)


def test_search_worker_rejects_wrong_puct_simulation_count(monkeypatch) -> None:
    class FixtureModel:
        artifact_sha256 = "a" * 64

        def evaluate(self, game: KalahGame):
            policy = np.zeros(6, dtype=np.float32)
            legal = game.possible_moves()
            policy[legal] = 1.0 / len(legal)
            return policy, 0.0

    class BrokenPUCT:
        def __init__(self, **kwargs):
            self.selection_trace = kwargs["selection_trace"]

        def run(self, game, **_kwargs):
            self.selection_trace.extend(
                {"simulation_index": index} for index in range(1, 129)
            )
            children = {
                move: SimpleNamespace(visit_count=0, q_value=0.0, prior=1.0 / 6)
                for move in game.possible_moves()
            }
            children[game.possible_moves()[0]].visit_count = 127
            root = SimpleNamespace(visit_count=127, children=children)
            return np.zeros(6, dtype=np.float32), root

    monkeypatch.setattr(benchmark, "PUCT", BrokenPUCT)
    state = KalahGame([4] * 12, [0, 0], 0).to_state()
    with pytest.raises(ValueError, match="simulation_or_visit_count"):
        benchmark.run_one_search(
            state,
            "synthetic-root",
            "A",
            {"B512": FixtureModel(), "S615": FixtureModel()},
        )


def test_oracle_labels_are_loaded_only_after_complete_search() -> None:
    source = inspect.getsource(benchmark.execute_benchmark)
    assert source.index("run_searches(") < source.index("_load_exact_after_search(")
    assert "exact_labels" not in inspect.signature(benchmark.run_searches).parameters
    records, labels = _records(improvement=True)
    records[0]["action_regrets"] = labels[records[0]["state_id"]]["action_regrets"]
    with pytest.raises(ValueError, match="oracle_label_leakage"):
        analyze_search_records(records, labels)


def test_corrupted_selected_action_evidence_is_rejected() -> None:
    records, labels = _records(improvement=True)
    records[0]["selected_action"] = 1
    with pytest.raises(ValueError, match="root_selection_reconstruction"):
        analyze_search_records(records, labels)


def test_independent_router_verifier_rejects_corrupted_expansion_evidence() -> None:
    class FixtureModel:
        def __init__(self, identity: str, value: float):
            self.artifact_sha256 = identity
            self.value = value

        def evaluate(self, game: KalahGame):
            policy = np.zeros(6, dtype=np.float32)
            legal = game.possible_moves()
            policy[legal] = 1.0 / len(legal)
            return policy, self.value

    models = {
        "B512": FixtureModel("b" * 64, 0.25),
        "S615": FixtureModel("s" * 64, -0.75),
    }
    state = KalahGame([4] * 12, [0, 0], 0).to_state()
    state_id = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    row, trace = run_one_search(state, state_id, "C", models)
    wrapped = [{"state_id": state_id, "arm": "C", **event} for event in trace]
    assert verify_routing_evidence([row], wrapped, models)["routing_expansions"] == len(
        trace
    )
    corrupted = [dict(event) for event in wrapped]
    corrupted[0]["value"] += 0.1
    with pytest.raises(ValueError, match="network_output_mismatch"):
        verify_routing_evidence([row], corrupted, models)


def test_streaming_selection_replay_reconstructs_and_rejects_trace_corruption(
    tmp_path: Path,
) -> None:
    class FixtureModel:
        def __init__(self, identity: str, value: float):
            self.artifact_sha256 = identity
            self.value = value

        def evaluate(self, game: KalahGame):
            policy = np.zeros(6, dtype=np.float32)
            legal = game.possible_moves()
            policy[legal] = 1.0 / len(legal)
            return policy, self.value

    models = {
        "B512": FixtureModel("b" * 64, 0.25),
        "S615": FixtureModel("s" * 64, -0.75),
    }
    state = KalahGame([4] * 12, [0, 0], 0).to_state()
    state_id = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    state_rows = [
        {
            "state_id": state_id,
            "state": state,
            "population_index": 0,
            "active_pit_stones": 48,
        }
    ]
    with benchmark._open_search_evidence_streams(tmp_path) as streams:
        run_searches(
            state_rows,
            models,
            record_stream=streams[0],
            expansion_stream=streams[1],
            simulation_stream=streams[2],
            expected_state_count=1,
        )
    search_path = tmp_path / "search-records.jsonl"
    expansion_path = tmp_path / "network-expansions.jsonl"
    simulation_path = tmp_path / "simulation-traces.jsonl"
    search_records = [
        json.loads(line)
        for line in search_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(search_records) == 3
    assert all(
        path.stat().st_size > 0
        for path in (search_path, expansion_path, simulation_path)
    )
    verified = verify_search_evidence_files(
        search_records, expansion_path, simulation_path, models
    )
    assert verified["simulations_reconstructed"] == 3 * benchmark.SIMULATIONS
    with pytest.raises(FileExistsError):
        with benchmark._open_search_evidence_streams(tmp_path):
            pass
    simulation_records = [
        json.loads(line)
        for line in simulation_path.read_text(encoding="utf-8").splitlines()
    ]
    simulation_records[0]["backed_up_value"] += 0.1
    simulation_path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in simulation_records
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="backup_mismatch"):
        verify_search_evidence_files(
            search_records, expansion_path, simulation_path, models
        )


def test_independent_reconstruction_reproduces_aggregate_and_bootstrap() -> None:
    records, labels = _records(improvement=True)
    high_tv = {f"state-{index:04d}" for index in range(64)}
    submitted = analyze_search_records(records, labels, high_tv)
    rebuilt = _metrics_from_labels(records, labels, high_tv)
    assert rebuilt["primary"] == submitted["primary"]
    assert rebuilt["secondary_C_minus_A"] == submitted["secondary_C_minus_A"]
    assert (
        rebuilt["opening_cluster_bootstrap"] == submitted["opening_cluster_bootstrap"]
    )
    assert independent_verifier._nested_equal(
        rebuilt["high_tv_subset"], submitted["high_tv_subset"]
    )
