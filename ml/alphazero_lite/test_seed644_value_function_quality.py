"""Synthetic regression tests for Seed 644 registered estimands and bootstrap."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from ml.alphazero_lite.self_play import encode_state
from ml.alphazero_lite.seed644_value_function_quality import (
    _classify_primary,
    _paired_mae_difference,
    analyze_paired_exact_labeled_leaves,
    opening_cluster_bootstrap,
)
from ml.alphazero_lite.verify_seed644_value_function_quality import (
    _independent_leaf_summary,
)


def _row(state: int, stone_bin: int, cluster: str, *, s615: float = 0.0) -> dict:
    return {
        "state_id": f"state-{state}",
        "stone_bin": stone_bin,
        "opening_cluster_id": cluster,
        "exact_outcome": 0.0,
        "b512_prediction": 0.0,
        "s615_prediction": s615,
    }


def test_primary_estimand_uses_fixed_one_fifth_bin_weights() -> None:
    rows = [_row(0, 17, "opening-0", s615=0.2)]
    state = 1
    for stone_bin in (18, 19, 20, 21):
        for index in range(9):
            rows.append(_row(state, stone_bin, f"opening-{state}", s615=0.0))
            state += 1

    assert _paired_mae_difference(rows) == pytest.approx(0.04)


@pytest.mark.parametrize(
    ("estimate", "classification"),
    [
        (0.0200001, "S615_practically_worse"),
        (-0.0200001, "S615_practically_better"),
        (0.02, "no_practically_meaningful_difference"),
        (-0.02, "no_practically_meaningful_difference"),
        (0.0, "no_practically_meaningful_difference"),
    ],
)
def test_primary_threshold_uses_strict_outside_classification(
    estimate: float, classification: str
) -> None:
    assert _classify_primary(estimate) == classification


def test_cluster_bootstrap_is_reproducible_and_retains_whole_clusters() -> None:
    rows = [
        _row(
            cluster * 5 + stone_bin,
            17 + stone_bin,
            f"opening-{cluster:02d}",
            s615=(cluster + stone_bin) / 100.0,
        )
        for cluster in range(10)
        for stone_bin in range(5)
    ]
    first = opening_cluster_bootstrap(
        rows, seed=64320261202, valid_replicates=100, maximum_attempts=100
    )
    second = opening_cluster_bootstrap(
        rows, seed=64320261202, valid_replicates=100, maximum_attempts=100
    )

    assert first["cluster_order"] == [f"opening-{index:02d}" for index in range(10)]
    assert first["replicate_estimates"] == second["replicate_estimates"]
    assert first["interval_95"] == second["interval_95"]
    assert first["attempts"] == first["valid_replicates"] == 100
    assert first["rng"].startswith("SplitMix64")


def test_cluster_bootstrap_rejects_missing_stone_bin_data() -> None:
    rows = [_row(index, 17, f"opening-{index}") for index in range(8)]
    with pytest.raises(
        ValueError, match="seed644_bootstrap_valid_replicates_not_reached"
    ):
        opening_cluster_bootstrap(
            rows, seed=64320261202, valid_replicates=5, maximum_attempts=10
        )


def test_conditional_leaf_analysis_pairs_exact_keys_and_counts_occurrences() -> None:
    state = {
        "player_pits": [1, 2, 3, 4, 5, 6],
        "opponent_pits": [6, 5, 4, 3, 2, 1],
        "player_store": 7,
        "opponent_store": 8,
        "current_player": 0,
    }
    canonical = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    float32_identity = hashlib.sha256(
        np.asarray(
            encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
        ).tobytes()
    ).hexdigest()
    state_sha256 = hashlib.sha256(
        json.dumps(
            state,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
    ).hexdigest()

    def event(arm: str, value_source: str, value: float, expansion_index: int) -> dict:
        return {
            "arm": arm,
            "expansion_index": expansion_index,
            "state": state,
            "state_sha256": state_sha256,
            "side_to_move": 0,
            "canonical_identity": canonical,
            "production_float32_identity": float32_identity,
            "value_source": value_source,
            "value_perspective": "side_to_move",
            "value": value,
        }

    expansions = [
        event("B", "S615", 0.3, 1),
        event("B", "S615", 0.3, 2),
        event("C", "B512", 0.2, 1),
    ]
    traces = [
        {
            "arm": "B",
            "terminal_leaf": True,
            "selected_leaf_state_hash": state_sha256,
        },
        {
            "arm": "B",
            "terminal_leaf": True,
            "selected_leaf_state_hash": state_sha256,
        },
        {"arm": "C", "terminal_leaf": False, "selected_leaf_state_hash": "other"},
    ]
    labels = {
        (canonical, float32_identity): {
            "exact_outcome": 1,
            "player_perspective": "side_to_move",
        }
    }
    result = analyze_paired_exact_labeled_leaves(expansions, traces, labels)

    def raw_jsonl(rows: list[dict]) -> bytes:
        return b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for row in rows
        )

    independent = _independent_leaf_summary(
        {
            "search_members": {
                "network-expansions.jsonl": raw_jsonl(expansions),
                "simulation-traces.jsonl": raw_jsonl(traces),
            }
        },
        [
            {
                "canonical_identity": canonical,
                "production_float32_identity": float32_identity,
                "best_margin": 1,
            }
        ],
    )

    assert result["status"] == "available"
    assert result["paired_exact_labeled_unique_states"] == 1
    assert result["paired_expansion_occurrences"] == {"s615": 2, "b512": 1}
    assert result["by_arm"]["B"]["terminal_leaf_occurrences"] == 2
    assert result["by_arm"]["B"]["terminal_leaf_unique_states"] == 1
    assert result["by_arm"]["B"]["terminal_exact_label_covered_unique_states"] == 1
    assert independent == result
