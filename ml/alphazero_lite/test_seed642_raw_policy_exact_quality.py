"""Synthetic checks for Seed 642 raw-policy exact-quality aggregation."""

import pytest
import hashlib
import json
import numpy as np

from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
    METRICS,
    disagreement_report,
    paired_report,
    state_metrics,
    join_records,
    opening_cluster_bootstrap,
)
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import encode_state


def _labels():
    return {
        "best_margin": 2,
        "optimal_actions": [0, 1],
        "action_regrets": {"0": 0, "1": 0, "2": 1},
        "action_wdl": {"0": "win", "1": "win", "2": "win"},
    }


def test_state_metrics_preserve_optimal_ties_and_weight_all_actions():
    result = state_metrics({0: 0.2, 1: 0.3, 2: 0.5}, _labels())
    assert result["exact_optimal_action_probability_mass"] == pytest.approx(0.5)
    assert result["raw_prior_top_action_exact_optimality_rate"] == 0.0
    assert result["top_prior_action_exact_regret"] == 1
    assert result["policy_weighted_expected_regret"] == pytest.approx(0.5)
    assert result["top_prior_action_wdl_inferior_rate"] == 0.0
    assert result["wdl_inferior_action_probability_mass"] == 0.0
    assert result["top_prior_action_wdl_class"] == "win"


def test_nonzero_regret_within_best_wdl_class_is_not_wdl_inferior():
    labels = {
        "best_margin": 2,
        "optimal_actions": [0],
        "action_regrets": {"0": 0, "1": 1},
        "action_wdl": {"0": "win", "1": "win"},
    }
    result = state_metrics({0: 0.1, 1: 0.9}, labels)
    assert result["raw_prior_top_action_exact_optimality_rate"] == 0.0
    assert result["top_prior_action_exact_regret"] == 1
    assert result["top_prior_action_wdl_inferior_rate"] == 0.0
    assert result["top_prior_action_wdl_class"] == "win"


def test_paired_report_reports_pooled_and_equal_bin_means():
    rows = []
    for stone_bin in range(17, 22):
        for i in range(2):
            rows.append(
                {
                    "canonical_identity": f"{stone_bin}-{i}",
                    "opening_identity": f"opening-{stone_bin}-{i}",
                    "active_pit_stones": stone_bin,
                    "metrics": {
                        model: {metric: float(i + offset) for metric in METRICS}
                        for model, offset in (("B512", 0), ("S615", 1))
                    },
                }
            )
    report = paired_report(rows)
    assert report["state_count"] == 10
    assert report["raw_pooled"]["S615_minus_B512"] == {
        metric: 1.0 for metric in METRICS
    }
    assert report["fixed_one_fifth_standardized"]["S615_minus_B512"] == {
        metric: 1.0 for metric in METRICS
    }


def test_disagreement_report_classifies_regret_wdl_and_optimal_transitions():
    rows = [
        {
            "B512_top_action": 0,
            "S615_top_action": 2,
            "metrics": {
                "B512": {
                    "top_prior_action_exact_regret": 2,
                    "top_prior_action_wdl_inferior_rate": 1.0,
                    "raw_prior_top_action_exact_optimality_rate": 0.0,
                    "top_prior_action_wdl_class": "loss",
                },
                "S615": {
                    "top_prior_action_exact_regret": 0,
                    "top_prior_action_wdl_inferior_rate": 0.0,
                    "raw_prior_top_action_exact_optimality_rate": 1.0,
                    "top_prior_action_wdl_class": "win",
                },
            },
        }
    ]
    rows.append(
        {
            "B512_top_action": 2,
            "S615_top_action": 0,
            "metrics": {
                "B512": {
                    "top_prior_action_exact_regret": 0,
                    "top_prior_action_wdl_inferior_rate": 0.0,
                    "raw_prior_top_action_exact_optimality_rate": 1.0,
                    "top_prior_action_wdl_class": "win",
                },
                "S615": {
                    "top_prior_action_exact_regret": 1,
                    "top_prior_action_wdl_inferior_rate": 1.0,
                    "raw_prior_top_action_exact_optimality_rate": 0.0,
                    "top_prior_action_wdl_class": "draw",
                },
            },
        }
    )
    result = disagreement_report(rows)
    assert result["exact_regret"] == {"improved": 1, "worsened": 1, "unchanged": 0}
    assert result["wdl_class"] == {"improved": 1, "worsened": 1, "unchanged": 0}
    assert result["optimal_set_transitions"] == {
        "into_exact_optimal_set": 1,
        "out_of_exact_optimal_set": 1,
    }


def _synthetic_join_inputs(count=5):
    population, policy, exact = [], [], []
    for index in range(count):
        state = {
            "current_player": 1,
            "opponent_pits": [1, 1, 0, 0, 0, 0],
            "opponent_store": index,
            "player_pits": [1, 1, 0, 0, 0, 0],
            "player_store": 0,
        }
        canonical = json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
        canonical_id = hashlib.sha256(canonical).hexdigest()
        encoded = encode_state(state, input_encoding="kalah_v3")
        float32_id = hashlib.sha256(
            np.asarray(encoded, dtype="<f4").tobytes()
        ).hexdigest()
        game = KalahGame.from_state(state)
        legal = [int(action) for action in game.possible_moves()]
        row = {
            "state": state,
            "canonical_identity": canonical_id,
            "production_float32_identity": float32_id,
            "legal_actions": legal,
            "side_to_move": game.current_player,
            "active_pit_stones": sum(game.pits),
            "opening_identity": f"opening-{index}",
            "opening_index": index,
            "game_id": f"game-{index}",
            "continuation_ply": index,
        }
        population.append(row)
        record = {
            **row,
            "population_index": index,
            "B512_legal_probabilities": [0.0] * 6,
            "S615_legal_probabilities": [0.0] * 6,
            "B512_top_action": legal[0],
            "S615_top_action": legal[0],
            "top_action_disagreement": False,
        }
        for action in legal:
            record["B512_legal_probabilities"][action] = 1.0 / len(legal)
            record["S615_legal_probabilities"][action] = 1.0 / len(legal)
        policy.append(record)
        margins = {str(action): int(action == legal[0]) for action in legal}
        best = max(margins.values())
        regrets = {action: best - value for action, value in margins.items()}
        exact.append(
            {
                **row,
                "population_index": index,
                "action_margins": margins,
                "best_margin": best,
                "optimal_actions": [
                    int(action) for action, value in margins.items() if value == best
                ],
                "action_regrets": regrets,
                "action_wdl": {
                    action: "win" if int(margins[action]) > 0 else "draw"
                    for action in margins
                },
            }
        )
    return population, policy, exact


def test_complete_join_requires_all_identity_components_and_legal_actions():
    population, policy, exact = _synthetic_join_inputs()
    joined = join_records(population, policy, exact, expected_count=5)
    assert [row["population_index"] for row in joined] == list(range(5))
    assert len(joined[0]["optimal_actions"]) == 1

    with pytest.raises(ValueError, match="record_count"):
        join_records(population, policy[:-1], exact, expected_count=5)
    duplicated_policy = [*policy[:-1], dict(policy[0])]
    with pytest.raises(ValueError, match="duplicate_or_invalid"):
        join_records(population, duplicated_policy, exact, expected_count=5)
    mismatched_policy = [dict(row) for row in policy]
    mismatched_policy[1]["production_float32_identity"] = "0" * 64
    with pytest.raises(ValueError, match="coverage_mismatch"):
        join_records(population, mismatched_policy, exact, expected_count=5)
    illegal_policy = [dict(row) for row in policy]
    illegal_policy[0]["legal_actions"] = [0]
    with pytest.raises(ValueError, match="state_or_legal_set"):
        join_records(population, illegal_policy, exact, expected_count=5)
    illegal_mass_policy = [dict(row) for row in policy]
    illegal_index = next(
        action
        for action in range(6)
        if action not in illegal_mass_policy[0]["legal_actions"]
    )
    illegal_mass_policy[0]["B512_legal_probabilities"][illegal_index] = 0.1
    with pytest.raises(ValueError, match="illegal_mass"):
        join_records(population, illegal_mass_policy, exact, expected_count=5)


@pytest.mark.parametrize(
    "policy,match",
    [
        ({0: float("nan"), 1: 1.0}, "probability_invalid"),
        ({0: -0.1, 1: 1.1}, "probability_invalid"),
        ({0: 0.2, 1: 0.2}, "normalization_invalid"),
    ],
)
def test_invalid_probability_distribution_rejected(policy, match):
    labels = {
        "best_margin": 1,
        "optimal_actions": [0],
        "action_regrets": {"0": 0, "1": 1},
        "action_wdl": {"0": "win", "1": "win"},
    }
    with pytest.raises(ValueError, match=match):
        state_metrics(policy, labels)


def test_opening_cluster_bootstrap_is_deterministic_and_fixed_weighted():
    rows = []
    for stone_bin in range(17, 22):
        for pair in range(2):
            difference = float(2 * pair)
            metrics = {
                model: {
                    metric: (difference if model == "S615" else 0.0)
                    for metric in METRICS
                }
                for model in ("B512", "S615")
            }
            rows.append(
                {
                    "opening_identity": f"open-{stone_bin}-{pair}",
                    "active_pit_stones": stone_bin,
                    "metrics": metrics,
                }
            )
    first = opening_cluster_bootstrap(rows, replicates=100, seed=64220261130)
    second = opening_cluster_bootstrap(rows, replicates=100, seed=64220261130)
    assert first == second
    assert first["valid_replicates"] == 100
    assert first["opening_clusters"] == 10
    interval = first["S615_minus_B512_fixed_one_fifth_standardized"][METRICS[0]]
    assert interval == pytest.approx(
        {
            "lower_2_5_percentile": 0.2825,
            "upper_97_5_percentile": 1.7191666666666658,
        }
    )
