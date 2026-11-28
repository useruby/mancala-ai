"""Synthetic regression tests for Seed 640 calibration preparation logic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed640_exact_oracle_calibration import (
    SELECTION_INDICES,
    _canonical_json,
    _optimal_actions,
    _selection_records,
    _validate_margins,
)
from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase
from ml.alphazero_lite.seed640_authorization import _validate_registration


def _state(stones: int, variant: int) -> dict[str, object]:
    pits = [stones - variant - 1, 1, variant, 0, 0, 0]
    return {
        "player_pits": pits,
        "opponent_pits": [0, 0, 0, 0, 0, 0],
        "player_store": 0,
        "opponent_store": 0,
        "current_player": 0,
    }


def _selection_fixture() -> tuple[dict, dict]:
    manifest_rows: list[dict[str, object]] = [{"i": index} for index in range(512)]
    population_rows: list[dict[str, object]] = [{} for _ in range(512)]
    for stones, indices in SELECTION_INDICES.items():
        for variant, index in enumerate(indices):
            state = _state(stones, variant)
            canonical = hashlib.sha256(_canonical_json(state)).hexdigest()
            row = {
                "active_pit_stones": stones,
                "canonical_identity": canonical,
                "production_float32_identity": f"float-{index}",
                "game_id": f"game-{index}",
                "opening_index": index,
                "opening_identity": f"opening-{index}",
                "continuation_ply": index,
                "state": state,
                "legal_actions": KalahGame.from_state(state).possible_moves(),
            }
            population_rows[index] = row
            manifest_rows[index] = {
                "i": index,
                "active_pit_stones": stones,
                "canonical_identity": canonical,
                "production_float32_identity": f"float-{index}",
                "game_id": f"game-{index}",
                "opening_index": index,
            }
    return {
        "states": manifest_rows,
        "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
    }, {"selection": {"states": population_rows}}


def test_selection_reconstructs_exact_registered_indices_and_bins() -> None:
    manifest, population = _selection_fixture()
    rows = _selection_records(manifest, population)

    assert [row["population_index"] for row in rows] == [
        index for indexes in SELECTION_INDICES.values() for index in indexes
    ]
    assert [row["active_pit_stones"] for row in rows] == [
        stones for stones, indexes in SELECTION_INDICES.items() for _ in indexes
    ]
    assert len({row["canonical_identity"] for row in rows}) == 20


def test_selection_rejects_population_bin_mismatch() -> None:
    manifest, population = _selection_fixture()
    index = SELECTION_INDICES[19][0]
    population["selection"]["states"][index]["active_pit_stones"] = 20

    with pytest.raises(ValueError, match="selection_binding_mismatch"):
        _selection_records(manifest, population)


def test_margin_validation_requires_exact_legal_coverage_and_integers() -> None:
    game = KalahGame.from_state(_state(17, 0))
    legal = game.possible_moves()
    _validate_margins(game, {action: action for action in legal})

    with pytest.raises(ValueError, match="incomplete_or_noninteger"):
        _validate_margins(game, {legal[0]: 1})
    with pytest.raises(ValueError, match="incomplete_or_noninteger"):
        _validate_margins(game, {action: 1.0 for action in legal})


def test_optimal_action_set_preserves_all_exact_ties() -> None:
    assert _optimal_actions({0: 4, 1: 7, 2: 7, 5: -1}) == [1, 2]


def test_empty_margin_map_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty_exact_action_margin_map"):
        _optimal_actions({})


def test_native_margin_adapter_converts_current_player_perspective() -> None:
    game = KalahGame.from_state(
        {
            "player_pits": [0, 0, 0, 0, 0, 0],
            "opponent_pits": [2, 1, 0, 0, 0, 0],
            "player_store": 14,
            "opponent_store": 17,
            "current_player": 1,
        }
    )
    probe = NativeExactRootTablebase.__new__(NativeExactRootTablebase)
    probe.calls = 0
    probe._probe = lambda _pits, _player: {0: 5, 1: -4}

    margins = probe.root_action_margins(game, perspective_player=1)

    assert margins == {0: -2, 1: 7}
    assert probe.calls == 1


def test_kalah_extra_turn_keeps_the_same_side_to_move() -> None:
    game = KalahGame.from_state(
        {
            "player_pits": [1, 0, 0, 0, 0, 1],
            "opponent_pits": [1, 1, 1, 1, 1, 1],
            "player_store": 0,
            "opponent_store": 0,
            "current_player": 0,
        }
    )

    assert game.move(5)
    assert game.current_player == 0


def test_permanent_registration_passes_execution_scope_guard() -> None:
    root = Path(__file__).resolve().parents[2]
    registration = json.loads(
        (
            root
            / "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
        ).read_bytes()
    )

    _validate_registration(registration)
