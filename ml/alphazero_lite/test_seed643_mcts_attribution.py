"""Synthetic regression tests for Seed 643 search and primary classification."""

from __future__ import annotations

import json
import hashlib
import inspect
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import PUCT
from ml.alphazero_lite import seed643_mcts_attribution as benchmark
from ml.alphazero_lite.seed643_mcts_attribution import (
    AuditedRouter,
    analyze_search_records,
    materialize_model_bundle,
    run_one_search,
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


ROOT = Path(__file__).resolve().parents[2]
REGISTRATION_PATH = (
    ROOT
    / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
)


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
                    "pre_search_legal_prior": [0.1] * 6,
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
            str(tmp_path / "attempt-0001"),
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
    assert (tmp_path / "attempt-0001/synthetic-evidence.json").is_file()


def test_registered_finite_cohort_primary_threshold_is_joint() -> None:
    search, labels = _records(improvement=True)
    result = analyze_search_records(search, labels)
    assert result["positive_descriptive_label"] is True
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
    row, expansions = run_one_search(state, state_id, "C", models)
    simulation_traces = row.pop("_simulation_trace")
    row["simulation_trace_count"] = len(simulation_traces)
    expansion_path = tmp_path / "network-expansions.jsonl"
    simulation_path = tmp_path / "simulation-traces.jsonl"
    expansion_path.write_text(
        "".join(
            json.dumps({"state_id": state_id, "arm": "C", **event}) + "\n"
            for event in expansions
        )
    )
    simulation_path.write_text(
        "".join(
            json.dumps({"state_id": state_id, "arm": "C", **event}) + "\n"
            for event in simulation_traces
        )
    )
    verified = verify_search_evidence_files(
        [row], expansion_path, simulation_path, models
    )
    assert verified["simulations_reconstructed"] == 128
    damaged = dict(simulation_traces[0])
    damaged["backed_up_value"] = damaged["backed_up_value"] + 0.1
    simulation_traces[0] = damaged
    simulation_path.write_text(
        "".join(
            json.dumps({"state_id": state_id, "arm": "C", **event}) + "\n"
            for event in simulation_traces
        )
    )
    with pytest.raises(ValueError, match="backup_mismatch"):
        verify_search_evidence_files([row], expansion_path, simulation_path, models)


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
    assert rebuilt["high_tv_subset"] == submitted["high_tv_subset"]
