"""Independent physical-copy verification for the Seed 643 MCTS benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import resource
import shutil
import signal
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.arena import ArtifactEvaluator
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import encode_state
from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
    authenticate_archive,
)
from ml.alphazero_lite.seed643_authorization import (
    authenticate_model_artifact_bundle,
    authenticate_seed642_results_publication,
    validate_attempt,
)
from ml.alphazero_lite.seed643_mcts_attribution import (
    ARMS,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    EXPECTED_STATES,
    EXPERIMENT_ID,
    REGRET_THRESHOLD,
    SIMULATIONS,
    STONE_BINS,
)

VERIFY_CPU_LIMIT_SECONDS = 14_400
VERIFY_ADDRESS_SPACE_LIMIT_BYTES = 8_589_934_592
VERIFY_STORAGE_LIMIT_BYTES = 12_884_901_888
VERIFY_WALL_LIMIT_SECONDS = 14_400
VERIFY_MINIMUM_FREE_DISK_BYTES = 21_474_836_480


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("seed643_jsonl_object_required")
    return rows


def _directory_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _declared_outputs_bytes(attempt: Path, outputs: list[str]) -> int:
    total = 0
    for relative in outputs:
        path = attempt / relative
        if path.is_symlink():
            raise ValueError("seed643_verifier_declared_output_symlink")
        if path.is_file():
            total += path.stat().st_size
        elif path.is_dir():
            total += _directory_bytes(path)
        else:
            raise ValueError(f"seed643_verifier_declared_output_missing:{relative}")
    return total


def _verify_primary_resource_receipts(
    attempt: Path, registration: dict[str, Any]
) -> dict[str, Any]:
    """Independently bind worker resource totals to output bytes and lifecycle receipt."""
    manifest_path = attempt / "manifest.json"
    completed_path = attempt / "completed.json"
    started_path = attempt / "started.json"
    manifest = json.loads(manifest_path.read_bytes())
    completed = json.loads(completed_path.read_bytes())
    started = json.loads(started_path.read_bytes())
    receipt_path = attempt / "execution-receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    budgets = registration["resource_budgets"]
    output_paths = manifest.get("output_paths")
    if (
        not isinstance(output_paths, list)
        or not output_paths
        or any(not isinstance(path, str) or not path for path in output_paths)
        or len(set(output_paths)) != len(output_paths)
        or "execution-receipt.json" not in output_paths
    ):
        raise ValueError("seed643_verifier_frozen_output_inventory_invalid")
    for relative in output_paths:
        experiment_lifecycle._safe_member_path(relative)
    output_storage = _declared_outputs_bytes(attempt, output_paths)
    terminal = completed.get("resource_usage_delta", {})
    terminal_cpu = float(terminal.get("user_cpu_seconds", 0.0)) + float(
        terminal.get("system_cpu_seconds", 0.0)
    )
    max_rss_bytes = int(terminal.get("max_rss_platform_units", 2**63 - 1)) * 1024
    worker_cpu = float(receipt.get("worker_process_cpu_seconds", -1.0))
    child_cpu = float(receipt.get("child_process_cpu_seconds", -1.0))
    total_cpu = float(receipt.get("cpu_seconds", -1.0))
    started_at = started.get("started_at")
    started_monotonic_ns = started.get("monotonic_ns")
    terminal_started_at = completed.get("started_at")
    completed_at = completed.get("completed_at")
    try:
        started_timestamp = datetime.fromisoformat(started_at)
        terminal_timestamp = datetime.fromisoformat(completed_at)
        terminal_elapsed = float(completed["elapsed_seconds"])
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("seed643_verifier_lifecycle_timestamp_invalid") from error
    timestamp_elapsed = (terminal_timestamp - started_timestamp).total_seconds()
    terminal_output_hashes = completed.get("output_sha256", {})
    expected_limits = {
        "wall_seconds": budgets["wall_time_limit_seconds"],
        "cpu_seconds": budgets["cpu_time_limit_seconds"],
        "address_space_bytes": budgets["process_rss_limit_bytes"],
        "output_storage_bytes": budgets["output_and_temporary_storage_limit_bytes"],
    }
    if (
        manifest.get("status") != "frozen"
        or completed.get("status") != "completed"
        or completed.get("exit_status") != 0
        or completed.get("experiment_id") != registration["experiment_id"]
        or completed.get("attempt_id") != manifest.get("attempt_id")
        or completed.get("source_commit") != manifest.get("source_commit")
        or completed.get("manifest_sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or type(started_monotonic_ns) is not int
        or started_monotonic_ns <= 0
        or not isinstance(started_at, str)
        or started_timestamp.utcoffset() is None
        or not isinstance(completed_at, str)
        or terminal_timestamp.utcoffset() is None
        or terminal_started_at != started_at
        or completed.get("started_sha256")
        != hashlib.sha256(started_path.read_bytes()).hexdigest()
        or not math.isfinite(timestamp_elapsed)
        or not math.isfinite(terminal_elapsed)
        or not math.isfinite(float(receipt.get("elapsed_seconds", float("nan"))))
        or not math.isfinite(terminal_cpu)
        or timestamp_elapsed < 0.0
        or timestamp_elapsed + 0.1 < terminal_elapsed
        or timestamp_elapsed > budgets["wall_time_limit_seconds"]
        or receipt.get("status") != "completed"
        or receipt.get("experiment_id") != registration["experiment_id"]
        or receipt.get("attempt_id") != manifest.get("attempt_id")
        or receipt.get("resource_limits") != expected_limits
        or worker_cpu < 0.0
        or child_cpu < 0.0
        or not math.isclose(
            worker_cpu + child_cpu, total_cpu, rel_tol=0.0, abs_tol=1e-9
        )
        or type(receipt.get("peak_rss_bytes")) is not int
        or receipt.get("peak_rss_bytes", -1) < 0
        or receipt.get("elapsed_seconds", float("inf"))
        > budgets["wall_time_limit_seconds"]
        or total_cpu > budgets["cpu_time_limit_seconds"]
        or receipt.get("peak_rss_bytes", 2**63 - 1) > budgets["process_rss_limit_bytes"]
        or type(receipt.get("output_storage_bytes")) is not int
        or output_storage != receipt.get("output_storage_bytes")
        or output_storage > budgets["output_and_temporary_storage_limit_bytes"]
        or terminal_elapsed > budgets["wall_time_limit_seconds"]
        or terminal_cpu > budgets["cpu_time_limit_seconds"]
        or max_rss_bytes > budgets["process_rss_limit_bytes"]
        or max_rss_bytes < receipt.get("peak_rss_bytes", 2**63 - 1)
        or terminal.get("max_rss_scope")
        != "supervisor_children_high_water_including_prior_children"
        or completed.get("free_disk_bytes_before", 0)
        < budgets["minimum_free_disk_bytes"]
        or any(
            terminal_output_hashes.get(relative)
            != experiment_lifecycle.artifact_sha256(attempt / relative)
            for relative in output_paths
        )
        or set(terminal_output_hashes) != set(output_paths)
    ):
        raise ValueError("seed643_verifier_primary_resource_receipt_invalid")
    return {
        "worker_process_cpu_seconds": worker_cpu,
        "child_process_cpu_seconds": child_cpu,
        "worker_plus_child_cpu_seconds": total_cpu,
        "lifecycle_cpu_seconds": terminal_cpu,
        "worker_elapsed_seconds": receipt["elapsed_seconds"],
        "lifecycle_elapsed_seconds": terminal_elapsed,
        "lifecycle_started_at": started_at,
        "lifecycle_completed_at": completed_at,
        "lifecycle_monotonic_start_ns": started_monotonic_ns,
        "worker_peak_rss_bytes": receipt["peak_rss_bytes"],
        "lifecycle_peak_rss_bytes": max_rss_bytes,
        "actual_declared_output_storage_bytes": output_storage,
        "registered_limits": expected_limits
        | {"minimum_free_disk_bytes": budgets["minimum_free_disk_bytes"]},
        "lifecycle_terminal_validated": True,
    }


def _process_peak_rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("seed643_verifier_peak_rss_missing")


def _rebuild_selected_action(row: dict[str, Any]) -> int:
    legal = row["legal_actions"]
    children = row["root_children"]
    if set(children) != {str(move) for move in legal}:
        raise ValueError("seed643_verifier_root_child_coverage_mismatch")
    if sum(children[str(move)]["visit_count"] for move in legal) != SIMULATIONS:
        raise ValueError("seed643_verifier_visit_count_mismatch")
    return max(
        legal,
        key=lambda move: (
            children[str(move)]["visit_count"],
            -move,
        ),
    )


class _AllLegalActionsView:
    @staticmethod
    def possible_moves() -> list[int]:
        return list(range(6))


def _replay_model_outputs(
    evaluator: Any, game: KalahGame
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reconstruct the raw softmax and legal-masked outputs independently."""
    if isinstance(evaluator, ArtifactEvaluator):
        trunk = evaluator.extract_trunk(game)
        raw, raw_value = evaluator.apply_heads_to_trunk(trunk, _AllLegalActionsView())
        legal, value = evaluator.apply_heads_to_trunk(trunk, game)
        if raw_value != value:
            raise ValueError("seed643_verifier_artifact_value_replay_mismatch")
        return (
            np.asarray(raw, dtype=np.float32),
            np.asarray(legal, dtype=np.float32),
            float(value),
        )
    policy, value = evaluator.evaluate(game)
    vector = np.asarray(policy, dtype=np.float32)
    return vector, vector.copy(), float(value)


def verify_routing_evidence(
    search_records: list[dict[str, Any]],
    expansions: list[dict[str, Any]],
    models: dict[str, Any],
) -> dict[str, int]:
    """Independently replay every logged network expansion against both models."""
    oracle_fields = {
        "action_margins",
        "best_margin",
        "optimal_actions",
        "action_regrets",
        "action_wdl",
        "oracle_labels",
    }
    if any(oracle_fields.intersection(row) for row in search_records + expansions):
        raise ValueError("seed643_verifier_oracle_label_leakage")
    search: dict[tuple[str, str], dict[str, Any]] = {}
    for row in search_records:
        key = (row["state_id"], row["arm"])
        if key in search:
            raise ValueError("seed643_verifier_duplicate_search_row")
        if (
            row.get("simulation_count") != SIMULATIONS
            or row.get("visit_total") != SIMULATIONS
        ):
            raise ValueError("seed643_verifier_simulation_count_mismatch")
        if _rebuild_selected_action(row) != row.get("selected_action"):
            raise ValueError("seed643_verifier_selected_action_mismatch")
        prior_source = ARMS[row["arm"]][0]
        root_state = row.get("root_state")
        root_game = KalahGame.from_state(root_state)
        legal_root = root_game.possible_moves()
        raw_prior, legal_prior, _value = _replay_model_outputs(
            models[prior_source], root_game
        )
        raw_vector = [float(value) for value in raw_prior]
        legal_vector = [float(legal_prior[action]) for action in legal_root]
        raw_action = min(
            legal_root, key=lambda action: (-float(legal_prior[action]), action)
        )
        root_id = hashlib.sha256(
            json.dumps(root_state, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            root_id != row.get("state_id")
            or row.get("pre_search_prior_source") != prior_source
            or row.get("pre_search_prior_source_sha256")
            != models[prior_source].artifact_sha256
            or row.get("pre_search_raw_prior") != raw_vector
            or row.get("pre_search_legal_prior") != legal_vector
            or not math.isclose(sum(raw_vector), 1.0, rel_tol=0.0, abs_tol=1e-6)
            or row.get("raw_policy_action") != raw_action
        ):
            raise ValueError("seed643_verifier_pre_search_policy_mismatch")
        expected_prior, expected_value = ARMS[row["arm"]]
        if (
            row.get("prior_source") != expected_prior
            or row.get("value_source") != expected_value
            or row.get("exact_root_solving") is not False
            or row.get("exact_leaf_solving") is not False
            or row.get("root_noise") is not False
            or row.get("subtree_reuse") is not False
            or row.get("evaluation_cache_reuse") is not False
        ):
            raise ValueError("seed643_verifier_search_contract_mismatch")
        search[key] = row
    expansion_counts: dict[tuple[str, str], int] = defaultdict(int)
    first_expansions: dict[tuple[str, str], dict[str, Any]] = {}
    for event in expansions:
        key = (event["state_id"], event["arm"])
        row = search.get(key)
        if row is None:
            raise ValueError("seed643_verifier_orphan_expansion")
        if event.get("expansion_index") != expansion_counts[key]:
            raise ValueError("seed643_verifier_expansion_order_mismatch")
        if event.get("expansion_index") == 0:
            first_expansions[key] = event
        state = event.get("state")
        game = KalahGame.from_state(state)
        legal = game.possible_moves()
        state_sha = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        prior_source, value_source = ARMS[event["arm"]]
        if (
            state_sha != event.get("state_sha256")
            or event.get("side_to_move") != game.current_player
            or event.get("value_perspective") != "side_to_move"
            or event.get("legal_actions") != legal
            or event.get("prior_source") != prior_source
            or event.get("value_source") != value_source
            or event.get("prior_source_sha256") != models[prior_source].artifact_sha256
            or event.get("value_source_sha256") != models[value_source].artifact_sha256
        ):
            raise ValueError("seed643_verifier_route_identity_mismatch")
        used_sources = sorted({prior_source, value_source})
        source_outputs = {
            name: _replay_model_outputs(models[name], game) for name in used_sources
        }
        expected_prior = [
            float(source_outputs[prior_source][1][action]) for action in legal
        ]
        full_prior = [float(value) for value in source_outputs[prior_source][1]]
        raw_prior = [float(value) for value in source_outputs[prior_source][0]]
        expected_value = float(source_outputs[value_source][2])
        if (
            len(full_prior) != 6
            or event.get("legal_prior") != expected_prior
            or event.get("raw_prior_vector") != raw_prior
            or event.get("masked_prior_vector") != full_prior
            or event.get("value") != expected_value
            or not math.isclose(sum(raw_prior), 1.0, rel_tol=0.0, abs_tol=1e-6)
            or not math.isfinite(expected_value)
            or not -1.0 <= expected_value <= 1.0
            or any(full_prior[action] != 0.0 for action in set(range(6)) - set(legal))
            or not math.isclose(sum(full_prior), 1.0, rel_tol=0.0, abs_tol=1e-6)
        ):
            raise ValueError("seed643_verifier_network_output_mismatch")
        expansion_counts[key] += 1
    if set(expansion_counts) != set(search):
        raise ValueError("seed643_verifier_expansion_coverage_mismatch")
    if any(
        search[key]["routing_expansions"] != count
        for key, count in expansion_counts.items()
    ):
        raise ValueError("seed643_verifier_expansion_count_binding_mismatch")
    for key, row in search.items():
        first = first_expansions.get(key)
        if (
            first is None
            or first["state"] != row["root_state"]
            or first["prior_source"] != row["pre_search_prior_source"]
            or first["legal_prior"] != row["pre_search_legal_prior"]
        ):
            raise ValueError("seed643_verifier_root_expansion_mismatch")
    return {
        "search_records": len(search),
        "routing_expansions": len(expansions),
        "verified_network_forwards": sum(
            len(set(ARMS[event["arm"]])) for event in expansions
        ),
    }


def _state_hash(game: KalahGame) -> str:
    raw = json.dumps(
        game.to_state(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _expanded_children(
    game: KalahGame, expansion: dict[str, Any]
) -> dict[int, dict[str, Any]]:
    legal = game.possible_moves()
    prior = np.zeros(6, dtype=np.float32)
    prior[legal] = np.asarray(expansion["masked_prior_vector"], dtype=np.float32)[legal]
    total = float(np.sum(prior))
    if total <= 0.0:
        prior[legal] = 1.0 / len(legal)
    else:
        prior /= total
    return {
        move: {"visit_count": 0, "value_sum": 0.0, "prior": float(prior[move])}
        for move in legal
    }


def verify_selection_trace_replay(
    search_records: list[dict[str, Any]],
    expansions: list[dict[str, Any]],
    simulation_traces: list[dict[str, Any]],
) -> dict[str, int]:
    """Replay PUCT selection/backup from the recorded paths without rerunning searches."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in simulation_traces:
        groups[(event["state_id"], event["arm"])].append(event)
    network_by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in expansions:
        network_by_group[(event["state_id"], event["arm"])].append(event)
    records = {(row["state_id"], row["arm"]): row for row in search_records}
    if not records or set(groups) != set(records):
        raise ValueError("seed643_selection_trace_group_coverage_mismatch")
    for key, record in records.items():
        traces = sorted(groups[key], key=lambda row: row["simulation_index"])
        network = sorted(network_by_group[key], key=lambda row: row["expansion_index"])
        if (
            len(traces) != SIMULATIONS
            or record.get("simulation_trace_count") != SIMULATIONS
            or [row.get("simulation_index") for row in traces]
            != list(range(1, SIMULATIONS + 1))
            or not network
            or network[0].get("expansion_index") != 0
            or network[0].get("state") != record.get("root_state")
        ):
            raise ValueError("seed643_selection_trace_count_or_root_mismatch")
        root_game = KalahGame.from_state(record["root_state"])
        if _state_hash(root_game) != record["state_id"]:
            raise ValueError("seed643_selection_trace_root_hash_mismatch")
        # Node IDs are action paths, not state hashes; transposed states remain
        # distinct tree nodes because the registered PUCT has no transposition reuse.
        node_children: dict[tuple[int, ...], dict[int, dict[str, Any]]] = {
            (): _expanded_children(root_game, network[0])
        }
        next_expansion = 1
        for sim_index, simulation in enumerate(traces, start=1):
            game = root_game.clone()
            node_id: tuple[int, ...] = ()
            edges: list[tuple[tuple[int, ...], int, int, int]] = []
            path = simulation.get("selection_path")
            if not isinstance(path, list) or not path:
                raise ValueError("seed643_selection_trace_path_missing")
            for depth, step in enumerate(path):
                children = node_children.get(node_id)
                if children is None:
                    raise ValueError("seed643_selection_trace_unexpanded_parent")
                legal = sorted(children)
                total_visits = max(
                    1, sum(child["visit_count"] for child in children.values())
                )
                if (
                    step.get("tree_depth") != depth
                    or step.get("state_hash") != _state_hash(game)
                    or step.get("player_to_move") != game.current_player
                    or step.get("legal_moves") != legal
                    or step.get("parent_visit_count") != total_visits
                ):
                    raise ValueError("seed643_selection_trace_node_identity_mismatch")
                entries = step.get("children")
                if (
                    not isinstance(entries, list)
                    or [entry.get("move") for entry in entries] != legal
                ):
                    raise ValueError("seed643_selection_trace_child_order_mismatch")
                scores: dict[int, float] = {}
                for entry in entries:
                    move = entry["move"]
                    current = children[move]
                    visits = current["visit_count"]
                    q_value = current["value_sum"] / visits if visits else 0.0
                    fpu = 0.0 if visits == 0 else None
                    u_component = (
                        1.25 * current["prior"] * math.sqrt(total_visits) / (1 + visits)
                    )
                    expected_score = q_value + u_component
                    if (
                        entry.get("visit_count") != visits
                        or not math.isclose(
                            entry.get("prior"),
                            current["prior"],
                            rel_tol=0.0,
                            abs_tol=1e-7,
                        )
                        or not math.isclose(
                            entry.get("q_value"), q_value, rel_tol=0.0, abs_tol=1e-12
                        )
                        or not math.isclose(
                            entry.get("stored_q_value"),
                            q_value,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        or entry.get("used_fpu") is not (visits == 0)
                        or entry.get("fpu_value") != fpu
                        or entry.get("selection_q_overridden") is not False
                        or not math.isclose(
                            entry.get("selection_q_value"),
                            q_value,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        or not math.isclose(
                            entry.get("q_component"),
                            q_value,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        or not math.isclose(
                            entry.get("u_component"),
                            u_component,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        or not math.isclose(
                            entry.get("selection_score"),
                            expected_score,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                    ):
                        raise ValueError("seed643_selection_trace_child_stats_mismatch")
                    scores[move] = expected_score
                chosen = max(legal, key=lambda move: (scores[move], -move))
                if step.get("chosen_move") != chosen:
                    raise ValueError("seed643_selection_trace_choice_mismatch")
                parent_player = game.current_player
                if not game.move(game.pit_index(chosen)):
                    raise ValueError("seed643_selection_trace_illegal_move")
                child_player = game.current_player
                edges.append((node_id, chosen, parent_player, child_player))
                node_id = node_id + (chosen,)
            if (
                simulation.get("selected_leaf_state_hash") != _state_hash(game)
                or simulation.get("selected_leaf_player_to_move") != game.current_player
                or simulation.get("selected_leaf_legal_moves") != game.possible_moves()
                or simulation.get("root_visit_count_after") != sim_index
            ):
                raise ValueError("seed643_selection_trace_leaf_identity_mismatch")
            terminal = game.over()
            if simulation.get("terminal_leaf") is not terminal:
                raise ValueError("seed643_selection_trace_terminal_flag_mismatch")
            if terminal:
                leaf_value = (
                    0.0
                    if game.winner is None
                    else (1.0 if game.winner == game.current_player else -1.0)
                )
            else:
                if next_expansion >= len(network):
                    raise ValueError("seed643_selection_trace_leaf_expansion_missing")
                expansion = network[next_expansion]
                next_expansion += 1
                if (
                    expansion.get("state") != game.to_state()
                    or expansion.get("state_sha256") != _state_hash(game)
                    or expansion.get("side_to_move") != game.current_player
                ):
                    raise ValueError(
                        "seed643_selection_trace_leaf_expansion_binding_mismatch"
                    )
                leaf_value = float(expansion["value"])
                node_children[node_id] = _expanded_children(game, expansion)
            if not math.isclose(
                simulation.get("leaf_evaluator_value"),
                leaf_value,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("seed643_selection_trace_leaf_value_mismatch")
            propagated = leaf_value
            for parent_id, action, parent_player, child_player in reversed(edges):
                if child_player != parent_player:
                    propagated = -propagated
                edge = node_children[parent_id][action]
                edge["visit_count"] += 1
                edge["value_sum"] += propagated
            if not math.isclose(
                simulation.get("backed_up_value"),
                propagated,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("seed643_selection_trace_backup_mismatch")
        if next_expansion != len(network):
            raise ValueError("seed643_selection_trace_expansion_inventory_mismatch")
        root_children = node_children[()]
        final_visits = [
            root_children.get(move, {}).get("visit_count", 0) for move in range(6)
        ]
        final_action = max(
            sorted(root_children),
            key=lambda move: (root_children[move]["visit_count"], -move),
        )
        if (
            sum(final_visits) != SIMULATIONS
            or record.get("visit_counts")
            != {
                str(move): root_children[move]["visit_count"]
                for move in sorted(root_children)
            }
            or record.get("selected_action") != final_action
            or any(trace.get("final_root_visits") != final_visits for trace in traces)
            or any(
                trace.get("final_selected_root_move") != final_action
                for trace in traces
            )
            or record.get("root_children")
            != {
                str(move): {
                    "visit_count": root_children[move]["visit_count"],
                    "q_value": root_children[move]["value_sum"]
                    / root_children[move]["visit_count"]
                    if root_children[move]["visit_count"]
                    else 0.0,
                    "prior": root_children[move]["prior"],
                }
                for move in sorted(root_children)
            }
        ):
            raise ValueError(
                "seed643_selection_trace_final_root_reconstruction_mismatch"
            )
    return {
        "search_groups": len(records),
        "simulations_reconstructed": len(simulation_traces),
    }


def _iter_jsonl_groups(path: Path):
    """Yield ordered state/arm groups, retaining one search group at a time."""
    current: tuple[str, str] | None = None
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["state_id"], row["arm"])
            if current is not None and key != current:
                yield current, rows
                rows = []
            current = key
            rows.append(row)
    if current is not None:
        yield current, rows


def verify_search_evidence_files(
    search_records: list[dict[str, Any]],
    expansion_path: Path,
    simulation_path: Path,
    models: dict[str, Any],
    policy_records: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Stream routed forwards and simulation evidence, bounding replay memory."""
    expansion_groups = iter(_iter_jsonl_groups(expansion_path))
    simulation_groups = iter(_iter_jsonl_groups(simulation_path))
    expansion_total = 0
    simulation_total = 0
    verified_forwards = 0
    policies_by_index = (
        {row["population_index"]: row for row in policy_records}
        if policy_records is not None
        else None
    )
    for record in search_records:
        key = (record["state_id"], record["arm"])
        prior_source = ARMS[record["arm"]][0]
        root_game = KalahGame.from_state(record["root_state"])
        legal_root = root_game.possible_moves()
        _raw_prior, evaluator_prior, _value = _replay_model_outputs(
            models[prior_source], root_game
        )
        historical_prior = np.zeros(6, dtype=np.float64)
        historical_prior[legal_root] = np.asarray(evaluator_prior, dtype=np.float64)[
            legal_root
        ]
        legal_mass = float(historical_prior.sum())
        if not math.isfinite(legal_mass) or legal_mass <= 0.0:
            raise ValueError("seed643_verifier_historical_prior_legal_mass_invalid")
        historical_prior /= legal_mass
        historical_top = int(np.argmax(historical_prior))
        actual_prior_top = min(
            legal_root,
            key=lambda action: (-float(evaluator_prior[action]), action),
        )
        archived_policy = (
            policies_by_index.get(record.get("population_index"))
            if policies_by_index is not None
            else None
        )
        if (
            record.get("pre_search_historical_legal_prior")
            != [float(value) for value in historical_prior]
            or record.get("raw_policy_action") != historical_top
            or record.get("actual_evaluator_prior_action") != actual_prior_top
            or record.get("pre_search_legal_prior")
            != [float(evaluator_prior[action]) for action in legal_root]
            or (
                archived_policy is not None
                and not np.array_equal(
                    historical_prior,
                    np.asarray(
                        archived_policy[f"{prior_source}_legal_probabilities"],
                        dtype=np.float64,
                    ),
                )
            )
            or (
                archived_policy is not None
                and archived_policy.get(f"{prior_source}_top_action") != historical_top
            )
        ):
            raise ValueError("seed643_verifier_historical_prior_reproduction_mismatch")
        try:
            expansion_key, expansions = next(expansion_groups)
            simulation_key, simulations = next(simulation_groups)
        except StopIteration as error:
            raise ValueError(
                "seed643_verifier_search_evidence_group_missing"
            ) from error
        if expansion_key != key or simulation_key != key:
            raise ValueError("seed643_verifier_search_evidence_group_order_mismatch")
        route = verify_routing_evidence([record], expansions, models)
        replay = verify_selection_trace_replay([record], expansions, simulations)
        expansion_total += route["routing_expansions"]
        verified_forwards += route["verified_network_forwards"]
        simulation_total += replay["simulations_reconstructed"]
    for group_iter, error_name in (
        (expansion_groups, "seed643_verifier_extra_expansion_group"),
        (simulation_groups, "seed643_verifier_extra_simulation_group"),
    ):
        try:
            next(group_iter)
            raise ValueError(error_name)
        except StopIteration:
            pass
    if simulation_total != len(search_records) * SIMULATIONS:
        raise ValueError("seed643_verifier_simulation_replay_total_mismatch")
    return {
        "search_groups": len(search_records),
        "routing_expansions": expansion_total,
        "verified_network_forwards": verified_forwards,
        "simulations_reconstructed": simulation_total,
    }


def verify_search_population_identity(
    search_records: list[dict[str, Any]], joined_population: list[dict[str, Any]]
) -> dict[str, Any]:
    """Verify registered state/arm order and every root's population identity."""
    if len(search_records) != EXPECTED_STATES * len(ARMS):
        raise ValueError("seed643_verifier_search_row_count_mismatch")
    expected_order = [
        (row["canonical_identity"], arm)
        for row in joined_population
        for arm in ("A", "B", "C")
    ]
    if [
        (row.get("state_id"), row.get("arm")) for row in search_records
    ] != expected_order:
        raise ValueError("seed643_verifier_search_population_order_mismatch")
    population_by_id = {row["canonical_identity"]: row for row in joined_population}
    for row in search_records:
        source = population_by_id.get(row["state_id"])
        if source is None or any(
            row.get(search_field) != source.get(source_field)
            for search_field, source_field in (
                ("population_index", "population_index"),
                ("canonical_identity", "canonical_identity"),
                ("production_float32_identity", "production_float32_identity"),
                ("stone_bin", "active_pit_stones"),
                ("opening_identity", "opening_identity"),
                ("opening_index", "opening_index"),
                ("game_id", "game_id"),
                ("continuation_ply", "continuation_ply"),
                ("legal_actions", "legal_actions"),
                ("root_state", "state"),
            )
        ):
            raise ValueError("seed643_verifier_search_root_identity_mismatch")
        if any(
            row.get(flag) is not False
            for flag in (
                "exact_root_solving",
                "exact_leaf_solving",
                "root_noise",
                "subtree_reuse",
                "evaluation_cache_reuse",
            )
        ):
            raise ValueError("seed643_verifier_disabled_feature_enabled")
    return {
        "search_records": len(search_records),
        "population_order_verified": True,
        "search_root_identity_verified": True,
    }


def _metrics_from_labels(
    records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    high_tv_ids: set[str],
    high_tv_order: list[str] | None = None,
) -> dict[str, Any]:
    """Independent, standard-library reconstruction of registered finite-cohort metrics."""
    by_state: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        if row["arm"] in by_state[row["state_id"]]:
            raise ValueError("seed643_verifier_duplicate_arm")
        by_state[row["state_id"]][row["arm"]] = row
    if len(by_state) != EXPECTED_STATES or set(by_state) != set(labels):
        raise ValueError("seed643_verifier_label_join_coverage_mismatch")
    state_rows: list[dict[str, Any]] = []
    for state_id, arms in by_state.items():
        if set(arms) != set(ARMS):
            raise ValueError("seed643_verifier_missing_arm")
        exact = labels[state_id]
        prior_probabilities = {
            "B512": arms["A"]["pre_search_historical_legal_prior"],
            "S615": arms["B"]["pre_search_historical_legal_prior"],
        }
        top_regrets = {}
        inferior = {}
        optimal = {}
        pre_regrets = {}
        for arm, record in arms.items():
            selected = record["selected_action"]
            raw = record["raw_policy_action"]
            top_regrets[arm] = int(exact["action_regrets"][str(selected)])
            pre_regrets[arm] = int(exact["action_regrets"][str(raw)])
            action_wdl = exact["action_wdl"][str(selected)]
            best_wdl = (
                "win"
                if exact["best_margin"] > 0
                else "draw"
                if exact["best_margin"] == 0
                else "loss"
            )
            rank = {"loss": 0, "draw": 1, "win": 2}
            inferior[arm] = int(rank[action_wdl] < rank[best_wdl])
            optimal[arm] = int(selected in exact["optimal_actions"])
        best_wdl = (
            "win"
            if exact["best_margin"] > 0
            else "draw"
            if exact["best_margin"] == 0
            else "loss"
        )
        rank = {"loss": 0, "draw": 1, "win": 2}
        optimal_actions = set(exact["optimal_actions"])
        inferior_actions = {
            int(action)
            for action, outcome in exact["action_wdl"].items()
            if rank[outcome] < rank[best_wdl]
        }
        prior_top = {
            model: int(arms["A" if model == "B512" else "B"]["raw_policy_action"])
            for model in ("B512", "S615")
        }
        state_rows.append(
            {
                "state_id": state_id,
                "population_index": exact["population_index"],
                "stone_bin": arms["A"]["stone_bin"],
                "opening": exact["opening_identity"],
                "regrets": top_regrets,
                "pre_regrets": pre_regrets,
                "inferior": inferior,
                "optimal": optimal,
                "prior_probabilities": prior_probabilities,
                "prior_top": prior_top,
                "prior_top_optimal": {
                    model: int(prior_top[model] in optimal_actions)
                    for model in ("B512", "S615")
                },
                "prior_top_inferior": {
                    model: int(prior_top[model] in inferior_actions)
                    for model in ("B512", "S615")
                },
                "prior_optimal_mass": {
                    model: sum(
                        prior_probabilities[model][action]
                        for action in sorted(optimal_actions)
                    )
                    for model in ("B512", "S615")
                },
                "prior_inferior_mass": {
                    model: sum(
                        prior_probabilities[model][action]
                        for action in sorted(inferior_actions)
                    )
                    for model in ("B512", "S615")
                },
                "prior_tv": 0.5
                * sum(
                    abs(
                        prior_probabilities["B512"][action]
                        - prior_probabilities["S615"][action]
                    )
                    for action in range(6)
                ),
                "selected": {arm: row["selected_action"] for arm, row in arms.items()},
                "raw": {arm: row["raw_policy_action"] for arm, row in arms.items()},
            }
        )

    def group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        contrast_results: dict[str, Any] = {}
        for contrast, left, right in (("B_minus_A", "B", "A"), ("C_minus_A", "C", "A")):
            per_bin: dict[str, dict[str, float]] = {}
            for stone in STONE_BINS:
                subset = [row for row in rows if row["stone_bin"] == stone]
                if not subset:
                    raise ValueError("seed643_verifier_empty_stone_bin")
                n = len(subset)
                per_bin[str(stone)] = {
                    "state_count": n,
                    "regret_difference": sum(
                        row["regrets"][left] - row["regrets"][right] for row in subset
                    )
                    / n,
                    "wdl_inferior_rate_difference": sum(
                        row["inferior"][left] - row["inferior"][right] for row in subset
                    )
                    / n,
                    "exact_optimality_rate_difference": sum(
                        row["optimal"][left] - row["optimal"][right] for row in subset
                    )
                    / n,
                    "selected_action_disagreement_rate": sum(
                        row["selected"][left] != row["selected"][right]
                        for row in subset
                    )
                    / n,
                    "pre_search_regret_difference": sum(
                        row["pre_regrets"][left] - row["pre_regrets"][right]
                        for row in subset
                    )
                    / n,
                }
            standardized = {
                key: sum(0.2 * per_bin[str(stone)][key] for stone in STONE_BINS)
                for key in (
                    "regret_difference",
                    "wdl_inferior_rate_difference",
                    "exact_optimality_rate_difference",
                    "selected_action_disagreement_rate",
                    "pre_search_regret_difference",
                )
            }
            contrast_results[contrast] = {
                "by_stone_bin": per_bin,
                "fixed_one_fifth_standardized": standardized,
                "raw_pooled_sensitivity": {
                    "regret_difference": sum(
                        row["regrets"][left] - row["regrets"][right] for row in rows
                    )
                    / len(rows),
                    "wdl_inferior_rate_difference": sum(
                        row["inferior"][left] - row["inferior"][right] for row in rows
                    )
                    / len(rows),
                    "exact_optimality_rate_difference": sum(
                        row["optimal"][left] - row["optimal"][right] for row in rows
                    )
                    / len(rows),
                    "selected_action_disagreement_rate": sum(
                        row["selected"][left] != row["selected"][right] for row in rows
                    )
                    / len(rows),
                    "pre_search_regret_difference": sum(
                        row["pre_regrets"][left] - row["pre_regrets"][right]
                        for row in rows
                    )
                    / len(rows),
                    "interpretation": "unweighted raw pooled sensitivity summary; primary remains fixed one-fifth-bin standardized",
                },
                "post_search_regret_difference": standardized["regret_difference"],
                "pre_search_regret_difference": standardized[
                    "pre_search_regret_difference"
                ],
                "mean_search_regret_change_difference": standardized[
                    "regret_difference"
                ]
                - standardized["pre_search_regret_difference"],
            }
        return contrast_results

    def bootstrap(rows: list[dict[str, Any]]) -> dict[str, Any]:
        clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            clusters[row["opening"]].append(row)
        ids = sorted(clusters)
        rng = random.Random(BOOTSTRAP_SEED)
        values = {"B_minus_A": [], "C_minus_A": []}
        descriptive_values: dict[str, list[float]] = {}
        for contrast in ("B_minus_A", "C_minus_A"):
            for metric in (
                "exact_optimality_rate_difference",
                "wdl_inferior_rate_difference",
            ):
                descriptive_values[f"{contrast}/{metric}"] = []
        for arm in ARMS:
            for metric in ("exact_optimality_rate", "wdl_inferior_rate"):
                descriptive_values[f"arm_{arm}/{metric}"] = []
        for model in ("B512", "S615"):
            for metric in (
                "prior_top_exact_optimality_rate",
                "prior_top_wdl_inferior_rate",
                "prior_exact_optimal_action_probability_mass",
                "prior_wdl_inferior_action_probability_mass",
            ):
                descriptive_values[f"{model}/{metric}"] = []
        descriptive_values["B512_vs_S615/prior_total_variation"] = []
        attempts = 0
        while (
            len(values["B_minus_A"]) < BOOTSTRAP_REPLICATES
            and attempts < BOOTSTRAP_REPLICATES * 100
        ):
            attempts += 1
            sampled = [ids[rng.randrange(len(ids))] for _ in ids]
            draw = [row for key in sampled for row in clusters[key]]
            if any(
                not any(row["stone_bin"] == stone for row in draw)
                for stone in STONE_BINS
            ):
                continue
            for contrast, left, right in (
                ("B_minus_A", "B", "A"),
                ("C_minus_A", "C", "A"),
            ):
                for metric, getter in (
                    (
                        "regret_difference",
                        lambda row: row["regrets"][left] - row["regrets"][right],
                    ),
                    (
                        "exact_optimality_rate_difference",
                        lambda row: row["optimal"][left] - row["optimal"][right],
                    ),
                    (
                        "wdl_inferior_rate_difference",
                        lambda row: row["inferior"][left] - row["inferior"][right],
                    ),
                ):
                    mean = sum(
                        0.2
                        * (
                            sum(
                                getter(row) for row in draw if row["stone_bin"] == stone
                            )
                            / sum(row["stone_bin"] == stone for row in draw)
                        )
                        for stone in STONE_BINS
                    )
                    if metric == "regret_difference":
                        values[contrast].append(mean)
                    else:
                        descriptive_values[f"{contrast}/{metric}"].append(mean)
            for arm in ARMS:
                for metric, field in (
                    ("exact_optimality_rate", "optimal"),
                    ("wdl_inferior_rate", "inferior"),
                ):
                    mean = sum(
                        0.2
                        * (
                            sum(
                                row[field][arm]
                                for row in draw
                                if row["stone_bin"] == stone
                            )
                            / sum(row["stone_bin"] == stone for row in draw)
                        )
                        for stone in STONE_BINS
                    )
                    descriptive_values[f"arm_{arm}/{metric}"].append(mean)
            for model in ("B512", "S615"):
                for metric, field in (
                    ("prior_top_exact_optimality_rate", "prior_top_optimal"),
                    ("prior_top_wdl_inferior_rate", "prior_top_inferior"),
                    (
                        "prior_exact_optimal_action_probability_mass",
                        "prior_optimal_mass",
                    ),
                    (
                        "prior_wdl_inferior_action_probability_mass",
                        "prior_inferior_mass",
                    ),
                ):
                    mean = sum(
                        0.2
                        * (
                            sum(
                                row[field][model]
                                for row in draw
                                if row["stone_bin"] == stone
                            )
                            / sum(row["stone_bin"] == stone for row in draw)
                        )
                        for stone in STONE_BINS
                    )
                    descriptive_values[f"{model}/{metric}"].append(mean)
            tv_mean = sum(
                0.2
                * (
                    sum(row["prior_tv"] for row in draw if row["stone_bin"] == stone)
                    / sum(row["stone_bin"] == stone for row in draw)
                )
                for stone in STONE_BINS
            )
            descriptive_values["B512_vs_S615/prior_total_variation"].append(tv_mean)
        if any(len(sample) != BOOTSTRAP_REPLICATES for sample in values.values()):
            raise ValueError("seed643_verifier_bootstrap_shortfall")
        result = {}
        for contrast, sample in values.items():
            ordered = sorted(sample)
            percentiles = []
            for p in (0.025, 0.975):
                position = (len(ordered) - 1) * p
                lo = math.floor(position)
                hi = math.ceil(position)
                percentiles.append(
                    ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
                )
            result[contrast] = {
                "valid_replicates": BOOTSTRAP_REPLICATES,
                "attempts": attempts,
                "seed": BOOTSTRAP_SEED,
                "interpretation": "descriptive opening-cluster stability interval; not a confidence interval",
                "percentile_2_5_97_5_type7": percentiles,
            }
        descriptive_result = {}
        for metric, sample in descriptive_values.items():
            ordered = sorted(sample)
            percentiles = []
            for p in (0.025, 0.975):
                position = (len(ordered) - 1) * p
                low = math.floor(position)
                high = math.ceil(position)
                percentiles.append(
                    ordered[low] + (ordered[high] - ordered[low]) * (position - low)
                )
            descriptive_result[metric] = {
                "valid_replicates": BOOTSTRAP_REPLICATES,
                "attempts": attempts,
                "seed": BOOTSTRAP_SEED,
                "interpretation": "descriptive opening-cluster stability interval; not a confidence interval",
                "percentile_2_5_97_5_type7": percentiles,
            }
        result["descriptive_stability"] = descriptive_result
        return result

    primary = group_metrics(state_rows)
    state_rows_by_id = {row["state_id"]: row for row in state_rows}
    if high_tv_order is not None:
        if (
            len(high_tv_order) != 64
            or len(set(high_tv_order)) != 64
            or set(high_tv_order) != high_tv_ids
        ):
            raise ValueError("seed643_verifier_high_tv_order_invalid")
        high = [state_rows_by_id[state_id] for state_id in high_tv_order]
    else:
        high = [row for row in state_rows if row["state_id"] in high_tv_ids]
    if len(high) != 64:
        raise ValueError("seed643_verifier_high_tv_membership_invalid")
    diffs = primary["B_minus_A"]["fixed_one_fifth_standardized"]
    met = (
        diffs["regret_difference"] <= REGRET_THRESHOLD
        and diffs["wdl_inferior_rate_difference"] <= 0.01
    )
    regression_rows = [
        row for row in state_rows if row["pre_regrets"]["B"] > row["pre_regrets"]["A"]
    ]
    raw_disagreements = sum(row["raw"]["A"] != row["raw"]["B"] for row in state_rows)
    if len(regression_rows) != 10 or raw_disagreements != 23:
        raise ValueError("seed643_verifier_seed642_raw_diagnostic_mismatch")

    def per_arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            arm: {
                "state_count": len(rows),
                "exact_optimal_count": sum(row["optimal"][arm] for row in rows),
                "exact_optimality_rate": sum(row["optimal"][arm] for row in rows)
                / len(rows),
                "wdl_inferior_count": sum(row["inferior"][arm] for row in rows),
                "wdl_inferior_rate": sum(row["inferior"][arm] for row in rows)
                / len(rows),
                "mean_selected_action_regret": sum(row["regrets"][arm] for row in rows)
                / len(rows),
                "mean_pre_search_regret": sum(row["pre_regrets"][arm] for row in rows)
                / len(rows),
                "by_stone_bin": {
                    str(stone): {
                        "state_count": sum(row["stone_bin"] == stone for row in rows),
                        "exact_optimal_count": sum(
                            row["optimal"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        ),
                        "exact_optimality_rate": sum(
                            row["optimal"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        )
                        / sum(row["stone_bin"] == stone for row in rows),
                        "wdl_inferior_count": sum(
                            row["inferior"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        ),
                        "wdl_inferior_rate": sum(
                            row["inferior"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        )
                        / sum(row["stone_bin"] == stone for row in rows),
                        "mean_selected_action_regret": sum(
                            row["regrets"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        )
                        / sum(row["stone_bin"] == stone for row in rows),
                        "mean_pre_search_regret": sum(
                            row["pre_regrets"][arm]
                            for row in rows
                            if row["stone_bin"] == stone
                        )
                        / sum(row["stone_bin"] == stone for row in rows),
                    }
                    for stone in STONE_BINS
                },
            }
            for arm in ARMS
        }

    def prior_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for model in ("B512", "S615"):
            summary[model] = {
                "state_count": len(rows),
                "top_exact_optimal_count": sum(
                    row["prior_top_optimal"][model] for row in rows
                ),
                "top_exact_optimality_rate": sum(
                    row["prior_top_optimal"][model] for row in rows
                )
                / len(rows),
                "top_wdl_inferior_count": sum(
                    row["prior_top_inferior"][model] for row in rows
                ),
                "top_wdl_inferior_rate": sum(
                    row["prior_top_inferior"][model] for row in rows
                )
                / len(rows),
                "mean_exact_optimal_action_probability_mass": sum(
                    row["prior_optimal_mass"][model] for row in rows
                )
                / len(rows),
                "mean_wdl_inferior_action_probability_mass": sum(
                    row["prior_inferior_mass"][model] for row in rows
                )
                / len(rows),
                "by_stone_bin": {},
            }
            for stone in STONE_BINS:
                selected = [row for row in rows if row["stone_bin"] == stone]
                n = len(selected)
                summary[model]["by_stone_bin"][str(stone)] = {
                    "state_count": n,
                    "top_exact_optimal_count": sum(
                        row["prior_top_optimal"][model] for row in selected
                    ),
                    "top_exact_optimality_rate": sum(
                        row["prior_top_optimal"][model] for row in selected
                    )
                    / n,
                    "top_wdl_inferior_count": sum(
                        row["prior_top_inferior"][model] for row in selected
                    ),
                    "top_wdl_inferior_rate": sum(
                        row["prior_top_inferior"][model] for row in selected
                    )
                    / n,
                    "mean_exact_optimal_action_probability_mass": sum(
                        row["prior_optimal_mass"][model] for row in selected
                    )
                    / n,
                    "mean_wdl_inferior_action_probability_mass": sum(
                        row["prior_inferior_mass"][model] for row in selected
                    )
                    / n,
                }
        summary["B512_vs_S615_prior_total_variation"] = {
            "state_count": len(rows),
            "mean": sum(row["prior_tv"] for row in rows) / len(rows),
            "by_stone_bin": {
                str(stone): {
                    "state_count": sum(row["stone_bin"] == stone for row in rows),
                    "mean": sum(
                        row["prior_tv"] for row in rows if row["stone_bin"] == stone
                    )
                    / sum(row["stone_bin"] == stone for row in rows),
                }
                for stone in STONE_BINS
            },
        }
        return summary

    def cohort_structure(rows: list[dict[str, Any]]) -> dict[str, Any]:
        clusters: dict[str, int] = defaultdict(int)
        for row in rows:
            clusters[row["opening"]] += 1
        return {
            "state_count": len(rows),
            "stone_bin_counts": {
                str(stone): sum(row["stone_bin"] == stone for row in rows)
                for stone in STONE_BINS
            },
            "opening_cluster_count": len(clusters),
            "largest_opening_cluster_size": max(clusters.values(), default=0),
        }

    output = {
        "experiment_id": EXPERIMENT_ID,
        "state_count": len(state_rows),
        "search_record_count": len(records),
        "simulation_count": 196608,
        "primary": primary["B_minus_A"],
        "secondary_C_minus_A": primary["C_minus_A"],
        "estimand_interpretation": {
            "B_minus_A": "S615 minus B512 selected-action exact regret; negative values favor S615.",
            "C_minus_A": "S615-sourced prior function minus B512 prior, with B512 value fixed; secondary descriptive contrast.",
            "uncertainty": "Opening-cluster bootstrap intervals are descriptive stability intervals, not confidence intervals.",
            "scope": "Fixed finite selected population only; no playing-strength, historical non-exposure, or candidate-promotion claim.",
        },
        "opening_cluster_bootstrap": bootstrap(state_rows),
        "cohort_structure": cohort_structure(state_rows),
        "high_tv_subset": {
            "state_count": len(high),
            "summary": group_metrics(high),
            "population_indices_in_seed639_subset_order": [
                row["population_index"] for row in high
            ],
            "per_arm_descriptives": per_arm_summary(high),
            "prior_policy_descriptives": prior_summary(high),
            "cohort_structure": cohort_structure(high),
            "selected_action_disagreements": {
                "B_minus_A_count": sum(
                    row["selected"]["B"] != row["selected"]["A"] for row in high
                ),
                "C_minus_A_count": sum(
                    row["selected"]["C"] != row["selected"]["A"] for row in high
                ),
            },
            "opening_cluster_bootstrap": bootstrap(high),
            "membership_unchanged": True,
        },
        "per_arm_descriptives": per_arm_summary(state_rows),
        "prior_policy_descriptives": prior_summary(state_rows),
        "selected_action_disagreements": {
            "B_minus_A_count": sum(
                row["selected"]["B"] != row["selected"]["A"] for row in state_rows
            ),
            "C_minus_A_count": sum(
                row["selected"]["C"] != row["selected"]["A"] for row in state_rows
            ),
        },
        "positive_descriptive_label": met,
        "wdl_inferior_rate_threshold_exceeded": diffs["wdl_inferior_rate_difference"]
        > 0.01,
        "classification": "observed selected-population regret threshold met"
        if met
        else "observed selected-population regret threshold not met",
        "interpretation_limits": [
            "The estimand is conditional on the immutable known-exposure-screened Seed 636 selected cohort.",
            "Inherited P-E4 exposure remains unresolved; no clean non-exposure claim is made.",
            "The benchmark is descriptive decision quality, not playing strength or candidate qualification.",
        ],
        "exploratory_seed642_raw_policy_regressions": {
            "raw_policy_top_action_disagreements": raw_disagreements,
            "states_with_raw_S615_regret_above_B512": len(regression_rows),
            "search_not_worse_than_B512": sum(
                row["regrets"]["B"] <= row["regrets"]["A"] for row in regression_rows
            ),
            "search_regression_remains": sum(
                row["regrets"]["B"] > row["regrets"]["A"] for row in regression_rows
            ),
            "interpretation": "Exploratory only; no states selected, excluded, or replaced.",
        },
    }
    return output


def verify_reconstruction(
    search_records: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    high_tv_ids: set[str],
    high_tv_order: list[str],
    submitted: dict[str, Any],
    search_evidence_replay: dict[str, int],
) -> dict[str, Any]:
    rebuilt = _metrics_from_labels(search_records, labels, high_tv_ids, high_tv_order)
    for key in rebuilt:
        if key not in submitted or not _nested_equal(rebuilt[key], submitted[key]):
            raise ValueError(f"seed643_verifier_result_reconstruction_mismatch:{key}")
    return {
        "status": "passed",
        "search_evidence_replay": search_evidence_replay,
        "analysis_reconstructed": True,
    }


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _nested_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _nested_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    return left == right


def _copy_registered_inputs(
    registration: dict[str, Any], root: Path
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=False)
    copied: dict[str, Path] = {}
    for index, (raw, expected) in enumerate(registration["input_artifacts"].items()):
        source = Path(raw)
        destination = root / f"input-{index:03d}-{source.name}"
        if source.is_symlink():
            raise ValueError("seed643_physical_copy_source_symlink")
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=False)
        else:
            shutil.copy2(source, destination)
        if experiment_lifecycle.artifact_sha256(destination) != expected:
            raise ValueError(f"seed643_physical_input_copy_hash_mismatch:{raw}")
        copied[raw] = destination
    return copied


def _physical_path(copied: dict[str, Path], suffix: str) -> Path:
    matches = [
        destination
        for original, destination in copied.items()
        if original.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed643_physical_input_path_not_unique:{suffix}")
    return matches[0]


def _read_archive_copy(
    registration: dict[str, Any],
    copied: dict[str, Path],
    label: str,
    archive_suffix: str,
    sidecar_suffix: str,
    exp_id: str,
    attempt_id: str,
    retain: set[str],
    expected_status: str = "completed",
) -> dict[str, bytes]:
    archive = _physical_path(copied, archive_suffix)
    sidecar = _physical_path(copied, sidecar_suffix)
    original_archive = next(
        path
        for path in registration["input_artifacts"]
        if path.endswith(archive_suffix)
    )
    original_sidecar = next(
        path
        for path in registration["input_artifacts"]
        if path.endswith(sidecar_suffix)
    )
    return authenticate_archive(
        archive,
        sidecar,
        expected_archive_sha256=registration["input_artifacts"][original_archive],
        expected_sidecar_sha256=registration["input_artifacts"][original_sidecar],
        expected_experiment_id=exp_id,
        expected_attempt_id=attempt_id,
        retained_members=retain,
        expected_status=expected_status,
    )


def _independent_join(
    population: list[dict[str, Any]],
    policy_rows: list[dict[str, Any]],
    exact_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Independent keyed join and exact action-label derivation."""
    if not (len(population) == len(policy_rows) == len(exact_rows) == EXPECTED_STATES):
        raise ValueError("seed643_verifier_upstream_row_count_invalid")
    policy_by_index = {row.get("population_index"): row for row in policy_rows}
    exact_by_index = {row.get("population_index"): row for row in exact_rows}
    if (
        len(policy_by_index) != EXPECTED_STATES
        or len(exact_by_index) != EXPECTED_STATES
    ):
        raise ValueError("seed643_verifier_upstream_index_duplicate")
    labels: dict[str, dict[str, Any]] = {}
    joined: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()
    seen_float32: set[str] = set()
    bins: dict[int, int] = defaultdict(int)
    game_clusters: dict[str, int] = defaultdict(int)
    opening_clusters: dict[str, int] = defaultdict(int)
    legal_pair_count = 0
    policy_disagreements = 0
    for index, source in enumerate(population):
        policy = policy_by_index.get(index)
        exact = exact_by_index.get(index)
        if policy is None or exact is None:
            raise ValueError(f"seed643_verifier_missing_upstream_row:{index}")
        state = source.get("state")
        canonical = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        game = KalahGame.from_state(state)
        legal = game.possible_moves()
        float32_identity = source.get("production_float32_identity")
        encoded = np.asarray(
            encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
        )
        derived_float32_identity = hashlib.sha256(encoded.tobytes()).hexdigest()
        stone_count = sum(state["player_pits"]) + sum(state["opponent_pits"])
        if (
            source.get("canonical_identity") != canonical
            or canonical in seen_canonical
            or float32_identity in seen_float32
            or derived_float32_identity != float32_identity
            or policy.get("canonical_identity") != canonical
            or exact.get("canonical_identity") != canonical
            or policy.get("production_float32_identity") != float32_identity
            or exact.get("production_float32_identity") != float32_identity
            or policy.get("state") != state
            or exact.get("state") != state
            or policy.get("legal_actions") != legal
            or exact.get("legal_actions") != legal
            or source.get("legal_actions") != legal
            or policy.get("side_to_move") != state.get("current_player")
            or exact.get("side_to_move") != state.get("current_player")
            or source.get("side_to_move") != state.get("current_player")
            or source.get("active_pit_stones") != stone_count
            or any(
                row.get(field) != source.get(field)
                for row in (policy, exact)
                for field in (
                    "active_pit_stones",
                    "opening_identity",
                    "opening_index",
                    "game_id",
                    "continuation_ply",
                )
            )
        ):
            raise ValueError(f"seed643_verifier_upstream_join_mismatch:{index}")
        policy_top_actions: dict[str, int] = {}
        for model in ("B512", "S615"):
            vector = policy.get(f"{model}_legal_probabilities")
            if not isinstance(vector, list) or len(vector) != 6:
                raise ValueError(
                    f"seed643_verifier_policy_vector_invalid:{index}:{model}"
                )
            if (
                any(
                    type(value) not in {int, float}
                    or not math.isfinite(float(value))
                    or value < 0
                    for value in vector
                )
                or any(vector[action] != 0 for action in set(range(6)) - set(legal))
                or not math.isclose(sum(vector), 1.0, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise ValueError(
                    f"seed643_verifier_policy_distribution_invalid:{index}:{model}"
                )
            top = min(legal, key=lambda action: (-float(vector[action]), action))
            if policy.get(f"{model}_top_action") != top:
                raise ValueError(
                    f"seed643_verifier_policy_top_action_mismatch:{index}:{model}"
                )
            policy_top_actions[model] = top
        policy_disagreements += int(
            policy_top_actions["B512"] != policy_top_actions["S615"]
        )
        seen_canonical.add(canonical)
        seen_float32.add(float32_identity)
        bins[stone_count] += 1
        game_clusters[source["game_id"]] += 1
        opening_clusters[source["opening_identity"]] += 1
        legal_pair_count += len(legal)
        margins = exact.get("action_margins")
        if not isinstance(margins, dict) or set(margins) != {
            str(action) for action in legal
        }:
            raise ValueError(f"seed643_verifier_exact_action_coverage_mismatch:{index}")
        if any(type(margins[str(action)]) is not int for action in legal):
            raise ValueError(f"seed643_verifier_exact_margin_not_integer:{index}")
        best = max(margins.values())
        optimal = sorted(action for action in legal if margins[str(action)] == best)
        regrets = {str(action): best - margins[str(action)] for action in legal}
        wdl = {
            str(action): "win"
            if margins[str(action)] > 0
            else "draw"
            if margins[str(action)] == 0
            else "loss"
            for action in legal
        }
        if (
            exact.get("best_margin") != best
            or exact.get("optimal_actions") != optimal
            or exact.get("action_regrets") != regrets
            or exact.get("action_wdl") != wdl
        ):
            raise ValueError(
                f"seed643_verifier_exact_label_reconstruction_mismatch:{index}"
            )
        labels[canonical] = {
            "population_index": index,
            "best_margin": best,
            "optimal_actions": optimal,
            "action_regrets": regrets,
            "action_wdl": wdl,
            "opening_identity": source["opening_identity"],
        }
        joined.append(
            {
                **source,
                "population_index": index,
                "canonical_identity": canonical,
                "legal_actions": legal,
            }
        )
    if (
        dict(bins) != {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
        or legal_pair_count != 2003
        or len(opening_clusters) < 128
        or max(game_clusters.values()) > 2
        or max(opening_clusters.values()) > 4
        or policy_disagreements != 23
    ):
        raise ValueError("seed643_verifier_population_structure_invalid")
    return labels, joined


def verify_attempt_physical(
    attempt_dir: Path,
    *,
    output_path: Path,
    physical_copy_root: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (VERIFY_CPU_LIMIT_SECONDS, VERIFY_CPU_LIMIT_SECONDS),
    )
    resource.setrlimit(
        resource.RLIMIT_AS,
        (VERIFY_ADDRESS_SPACE_LIMIT_BYTES, VERIFY_ADDRESS_SPACE_LIMIT_BYTES),
    )
    signal.signal(
        signal.SIGALRM,
        lambda _s, _f: (_ for _ in ()).throw(
            TimeoutError("seed643_verifier_wall_time_limit_exceeded")
        ),
    )
    signal.setitimer(signal.ITIMER_REAL, VERIFY_WALL_LIMIT_SECONDS)
    bound = validate_attempt(attempt_dir, purpose="verify")
    registration = bound["registration"]
    budgets = registration["resource_budgets"]
    if (
        budgets.get("verification_wall_time_limit_seconds") != VERIFY_WALL_LIMIT_SECONDS
        or budgets.get("verification_cpu_time_limit_seconds")
        != VERIFY_CPU_LIMIT_SECONDS
        or budgets.get("verification_process_rss_limit_bytes")
        != VERIFY_ADDRESS_SPACE_LIMIT_BYTES
        or budgets.get("verification_output_storage_limit_bytes")
        != VERIFY_STORAGE_LIMIT_BYTES
        or budgets.get("verification_minimum_free_disk_bytes")
        != VERIFY_MINIMUM_FREE_DISK_BYTES
    ):
        raise ValueError("seed643_verifier_registered_resource_contract_invalid")
    attempt_dir = attempt_dir.resolve(strict=True)
    physical_copy_root.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(physical_copy_root.parent)
    if disk.free < VERIFY_MINIMUM_FREE_DISK_BYTES:
        raise OSError("seed643_verifier_minimum_disk_preflight_failed")
    estimated_copy_bytes = _directory_bytes(attempt_dir)
    for raw_path in registration["input_artifacts"]:
        source = Path(raw_path)
        if source.is_file():
            estimated_copy_bytes += source.stat().st_size
        else:
            estimated_copy_bytes += _directory_bytes(source)
    if estimated_copy_bytes > VERIFY_STORAGE_LIMIT_BYTES:
        raise OSError("seed643_verifier_physical_copy_storage_preflight_failed")
    copied = _copy_registered_inputs(registration, physical_copy_root)
    attempt_copy = physical_copy_root / "attempt-output"
    shutil.copytree(attempt_dir, attempt_copy, symlinks=False)
    if experiment_lifecycle.artifact_sha256(
        attempt_copy
    ) != experiment_lifecycle.artifact_sha256(attempt_dir):
        raise ValueError("seed643_physical_attempt_copy_hash_mismatch")
    if _directory_bytes(physical_copy_root) > VERIFY_STORAGE_LIMIT_BYTES:
        raise OSError("seed643_verifier_physical_copy_storage_limit_exceeded")
    seed636 = _read_archive_copy(
        registration,
        copied,
        "seed636",
        "seed636-prospective-population--attempt-0001.tar.zst",
        "seed636-prospective-population--attempt-0001.archive-manifest.json",
        "seed636-prospective-population",
        "attempt-0001",
        {"population/population.json"},
    )
    policy_members = _read_archive_copy(
        registration,
        copied,
        "seed639",
        "seed639-prospective-policy-prior-classification--attempt-0002.tar.zst",
        "seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json",
        "seed639-prospective-policy-prior-classification",
        "attempt-0002",
        {f"seed639-output/state-records/state-{i:04d}.json" for i in range(512)}
        | {
            "seed639-output/diagnostic-subset.json",
            "seed639-output/authentication.json",
            "seed639-output/preflight-receipt.json",
            "seed639-output/runtime.json",
            "seed639-output/summary.json",
            "seed639-output/results.json",
            "completed.json",
        },
    )
    exact_members = _read_archive_copy(
        registration,
        copied,
        "seed641",
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
        "seed641-prospective-complete-exact-oracle-benchmark",
        "attempt-0001",
        {
            "primary-results.jsonl",
            "authorization.json",
            "manifest.json",
            "completed.json",
            "execution-receipt.json",
            "results.json",
        },
    )
    recovery_members = _read_archive_copy(
        registration,
        copied,
        "seed641_recovery",
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.tar.zst",
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json",
        "seed641-prospective-complete-exact-oracle-benchmark",
        "attempt-0001-verification-recovery",
        {"seed641-attempt-0001-recovery-verification/verification.json"},
    )
    seed642_members = _read_archive_copy(
        registration,
        copied,
        "seed642",
        "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst",
        "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json",
        "seed642-prospective-raw-policy-exact-quality-diagnostic",
        "attempt-0001",
        {
            "authentication.json",
            "completed.json",
            "execution-receipt.json",
            "joined-results.jsonl",
            "manifest.json",
            "results.json",
        },
    )
    if not recovery_members or set(seed642_members) != {
        "authentication.json",
        "completed.json",
        "execution-receipt.json",
        "joined-results.jsonl",
        "manifest.json",
        "results.json",
    }:
        raise ValueError("seed643_verifier_upstream_archive_receipt_missing")
    seed636_dir = _physical_path(copied, "seed636-prospective-population/attempt-0001")
    seed636_manifest = json.loads(
        (seed636_dir / "selected-state-manifest.json").read_bytes()
    )
    seed636_verification = json.loads(
        (seed636_dir / "selected-state-manifest-verification.json").read_bytes()
    )
    seed636_sidecar = json.loads(
        _physical_path(
            copied,
            "seed636-prospective-population--attempt-0001.archive-manifest.json",
        ).read_bytes()
    )
    manifest_states = seed636_manifest.get("states")
    population_for_manifest = json.loads(seed636["population/population.json"])[
        "selection"
    ]["states"]
    seed636_population_raw = seed636["population/population.json"]
    if (
        seed636_manifest.get("selected_count") != 512
        or seed636_manifest.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
        or seed636_manifest.get("archive_sha256")
        != seed636_sidecar.get("archive_sha256")
        or seed636_manifest.get("population_member_sha256")
        != hashlib.sha256(seed636_population_raw).hexdigest()
        or seed636_verification.get("status") != "verified"
        or seed636_verification.get("selected_inventory_sha256")
        != seed636_manifest.get("selected_inventory_sha256")
        or seed636_verification.get("population_member_sha256")
        != hashlib.sha256(seed636_population_raw).hexdigest()
        or not isinstance(manifest_states, list)
        or len(manifest_states) != 512
        or any(
            manifest_row.get("i") != index
            or any(
                manifest_row.get(field) != source.get(field)
                for field in (
                    "canonical_identity",
                    "production_float32_identity",
                    "active_pit_stones",
                    "game_id",
                    "opening_identity",
                    "opening_index",
                    "continuation_ply",
                )
            )
            for index, (manifest_row, source) in enumerate(
                zip(manifest_states, population_for_manifest, strict=True)
            )
        )
    ):
        raise ValueError("seed643_verifier_seed636_acceptance_receipt_invalid")
    seed639_verification = json.loads(
        _physical_path(
            copied,
            "seed639-prospective-policy-prior-classification/attempt-0002/verification.json",
        ).read_bytes()
    )
    seed639_preflight = json.loads(
        policy_members["seed639-output/preflight-receipt.json"]
    )
    seed639_completed = json.loads(policy_members["completed.json"])
    seed639_registration = json.loads(
        _physical_path(
            copied,
            "docs/experiments/seed639-prospective-policy-prior-classification/registration.json",
        ).read_bytes()
    )
    subset_path = _physical_path(
        copied,
        "seed639-prospective-policy-prior-classification/attempt-0002/diagnostic-subset.json",
    )
    if (
        seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_verification.get("subset_verification", {}).get("selected_count")
        != 64
        or seed639_completed.get("status") != "completed"
        or seed639_completed.get("exit_status") != 0
        or seed639_preflight.get("authorization", {}).get("merged_by") != "useruby"
        or seed639_preflight.get("authorization", {}).get("pr_number") != 642
        or seed639_registration.get("checkpoint_identity")
        != registration["checkpoint_identity"]
        or hashlib.sha256(subset_path.read_bytes()).hexdigest()
        != registration["population_identity"]["seed639_high_tv_subset_sha256"]
    ):
        raise ValueError("seed643_verifier_seed639_acceptance_receipt_invalid")
    # Exact member is deliberately retained only after the benchmark execution.
    # Accepted authorization and recovery records are checked in their physical copies.
    seed641_attempt_auth = json.loads(
        _physical_path(
            copied,
            "seed641-prospective-complete-exact-oracle-benchmark/attempt-0001/authorization.json",
        ).read_bytes()
    )
    seed641_pr_auth = seed641_attempt_auth.get("registration_pr_authorization", {})
    recovery_raw = recovery_members[
        "seed641-attempt-0001-recovery-verification/verification.json"
    ]
    recovery_receipt = json.loads(recovery_raw)
    if (
        seed641_pr_auth.get("merged_by") != "useruby"
        or seed641_pr_auth.get("pull_number") != 646
        or recovery_receipt.get("status") != "passed"
        or recovery_receipt.get("verification_only_recovery", {}).get(
            "execution_authorized"
        )
        is not False
    ):
        raise ValueError("seed643_verifier_seed641_accepted_receipt_invalid")
    seed642_dir = _physical_path(
        copied,
        "seed642-prospective-raw-policy-exact-quality-diagnostic/attempt-0001",
    )
    seed642_manifest = json.loads((seed642_dir / "manifest.json").read_bytes())
    seed642_pr_auth = seed642_manifest.get("configuration", {}).get(
        "registration_pr_authorization", {}
    )
    seed642_verification = json.loads(
        (seed642_dir / "independent-verification.json").read_bytes()
    )
    seed642_manifest_doc = json.loads(seed642_members["manifest.json"])
    seed642_completed = json.loads(seed642_members["completed.json"])
    seed642_execution = json.loads(seed642_members["execution-receipt.json"])
    seed642_archive_sidecar = json.loads(
        _physical_path(
            copied,
            "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json",
        ).read_bytes()
    )
    seed642_specs = {
        entry["path"]: entry for entry in seed642_archive_sidecar.get("files", [])
    }
    seed642_actual_storage = sum(item["size_bytes"] for item in seed642_specs.values())
    seed642_primary_storage = sum(
        seed642_specs[name]["size_bytes"]
        for name in ("authentication.json", "joined-results.jsonl", "results.json")
    )
    seed642_declared_storage = (
        seed642_primary_storage + seed642_specs["execution-receipt.json"]["size_bytes"]
    )
    seed642_usage = seed642_execution.get("domain_resource_usage", {})
    seed642_terminal_cpu = seed642_completed.get("resource_usage_delta", {})
    seed642_reconstruction = seed642_verification.get(
        "primary_execution_resource_reconstruction", {}
    )
    seed642_limits = seed642_manifest_doc.get("resource_budget", {})
    seed642_additional = seed642_limits.get("additional_limits", {})
    seed642_lifecycle_cpu = float(
        seed642_terminal_cpu.get("user_cpu_seconds", 0.0)
    ) + float(seed642_terminal_cpu.get("system_cpu_seconds", 0.0))
    if (
        seed642_manifest_doc.get("status") != "frozen"
        or seed642_completed.get("status") != "completed"
        or seed642_completed.get("exit_status") != 0
        or seed642_execution.get("status") != "completed"
        or seed642_execution.get("state_count") != 512
        or seed642_execution.get("high_tv_state_count") != 64
        or seed642_execution.get("domain_resource_usage", {}).get("measurement_scope")
        != "worker process plus child CPU; three primary outputs; final receipt serialization excluded"
        or any(
            seed642_completed.get("output_sha256", {}).get(name)
            != seed642_specs[name]["sha256"]
            for name in (
                "authentication.json",
                "execution-receipt.json",
                "joined-results.jsonl",
                "results.json",
            )
        )
        or seed642_usage.get("elapsed_seconds")
        != seed642_reconstruction.get("worker_elapsed_seconds")
        or seed642_usage.get("cpu_seconds")
        != seed642_reconstruction.get("worker_cpu_seconds")
        or seed642_usage.get("peak_rss_bytes")
        != seed642_reconstruction.get("worker_peak_rss_bytes")
        or seed642_primary_storage
        != seed642_reconstruction.get("primary_output_storage_bytes")
        or seed642_declared_storage
        != seed642_execution.get("declared_output_storage_bytes")
        or seed642_declared_storage
        != seed642_reconstruction.get("declared_output_storage_bytes")
        or seed642_actual_storage
        != seed642_reconstruction.get("complete_attempt_storage_bytes")
        or seed642_usage.get("declared_primary_output_storage_bytes")
        != seed642_primary_storage
        or seed642_usage.get("wall_time_limit_seconds")
        != seed642_limits.get("wall_time_limit_seconds")
        or seed642_usage.get("cpu_time_limit_seconds")
        != seed642_additional.get("cpu_time_seconds")
        or seed642_usage.get("address_space_limit_bytes")
        != seed642_additional.get("address_space_bytes")
        or seed642_usage.get("output_storage_limit_bytes")
        != seed642_additional.get("output_storage_bytes")
        or seed642_usage.get("elapsed_seconds", float("inf"))
        > seed642_limits.get("wall_time_limit_seconds", -1)
        or seed642_lifecycle_cpu > seed642_additional.get("cpu_time_seconds", -1)
        or seed642_usage.get("cpu_seconds", float("inf"))
        > seed642_additional.get("cpu_time_seconds", -1)
        or seed642_usage.get("peak_rss_bytes", 2**63 - 1)
        > seed642_additional.get("address_space_bytes", -1)
        or seed642_reconstruction.get("lifecycle_peak_rss_bytes", 2**63 - 1)
        > seed642_additional.get("address_space_bytes", -1)
        or seed642_declared_storage > seed642_additional.get("output_storage_bytes", -1)
        or seed642_completed.get("free_disk_bytes_before", 0)
        < seed642_limits.get("minimum_free_disk_bytes", 0)
        or seed642_reconstruction.get("lifecycle_cpu_seconds") != seed642_lifecycle_cpu
        or seed642_reconstruction.get("lifecycle_elapsed_seconds")
        != seed642_completed.get("elapsed_seconds")
        or seed642_reconstruction.get("lifecycle_peak_rss_bytes")
        != seed642_terminal_cpu.get("max_rss_platform_units", 0) * 1024
    ):
        raise ValueError("seed643_verifier_seed642_resource_receipt_invalid")
    if (
        seed642_pr_auth.get("pull_number") != 649
        or seed642_pr_auth.get("merged_by") != "useruby"
        or seed642_verification.get(
            "all_per_state_metrics_aggregates_classifications_and_bootstraps_reproduced"
        )
        is not True
        or seed642_verification.get("exact_records_joined") != 512
        or seed642_verification.get("high_tv_subset_records") != 64
    ):
        raise ValueError("seed643_verifier_seed642_accepted_receipt_invalid")
    population = json.loads(seed636["population/population.json"])["selection"][
        "states"
    ]
    if (
        hashlib.sha256(
            json.dumps(
                population, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("ascii")
        ).hexdigest()
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed643_verifier_selected_inventory_hash_mismatch")
    seed639_runtime = policy_members["seed639-output/runtime.json"]
    seed639_summary = policy_members["seed639-output/summary.json"]
    seed639_result_summary = json.loads(policy_members["seed639-output/results.json"])
    seed639_sidecar = json.loads(
        _physical_path(
            copied,
            "seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json",
        ).read_bytes()
    )
    seed639_completed_hashes = seed639_completed.get("output_sha256", {})
    state_member_digest = hashlib.sha256()
    for member_path in sorted(
        path
        for path in policy_members
        if path.startswith("seed639-output/state-records/")
    ):
        relative = member_path.removeprefix("seed639-output/state-records/").encode()
        member_sha = hashlib.sha256(policy_members[member_path]).hexdigest().encode()
        state_member_digest.update(relative + b"\0" + member_sha + b"\n")
    if (
        seed639_completed_hashes.get("seed639-output/state-records")
        != state_member_digest.hexdigest()
        or seed639_completed_hashes.get("seed639-output/runtime.json")
        != hashlib.sha256(seed639_runtime).hexdigest()
        or seed639_completed_hashes.get("seed639-output/summary.json")
        != hashlib.sha256(seed639_summary).hexdigest()
        or seed639_completed_hashes.get("seed639-output/results.json")
        != hashlib.sha256(policy_members["seed639-output/results.json"]).hexdigest()
        or seed639_result_summary.get("state_count") != 512
        or seed639_sidecar.get("attempt_id") != "attempt-0002"
    ):
        raise ValueError("seed643_verifier_seed639_archive_receipt_binding_invalid")
    policy_rows = [
        json.loads(policy_members[f"seed639-output/state-records/state-{i:04d}.json"])
        for i in range(512)
    ]
    exact_rows = [
        json.loads(line)
        for line in exact_members["primary-results.jsonl"].splitlines()
        if line.strip()
    ]
    seed641_completed = json.loads(exact_members["completed.json"])
    seed641_result_summary = json.loads(exact_members["results.json"])
    if (
        seed641_completed.get("status") != "completed"
        or seed641_completed.get("exit_status") != 0
        or seed641_completed.get("output_sha256", {}).get("primary-results.jsonl")
        != hashlib.sha256(exact_members["primary-results.jsonl"]).hexdigest()
        or seed641_result_summary.get("complete_coverage") is not True
        or seed641_result_summary.get("state_count") != 512
        or seed641_result_summary.get("legal_action_margin_count") != 2003
    ):
        raise ValueError("seed643_verifier_seed641_exact_archive_receipt_invalid")
    labels, joined = _independent_join(population, policy_rows, exact_rows)
    seed642_joined_rows = [
        json.loads(line)
        for line in seed642_members["joined-results.jsonl"].splitlines()
        if line.strip()
    ]
    if len(seed642_joined_rows) != EXPECTED_STATES:
        raise ValueError("seed643_verifier_seed642_joined_coverage_invalid")
    rank = {"loss": 0, "draw": 1, "win": 2}
    for index, (policy_row, exact_row, accepted_row) in enumerate(
        zip(policy_rows, exact_rows, seed642_joined_rows, strict=True)
    ):
        identity = policy_row["canonical_identity"]
        best_wdl = (
            "win"
            if exact_row["best_margin"] > 0
            else "draw"
            if exact_row["best_margin"] == 0
            else "loss"
        )
        if (
            accepted_row.get("population_index") != index
            or accepted_row.get("canonical_identity") != identity
            or accepted_row.get("B512_top_action") != policy_row["B512_top_action"]
            or accepted_row.get("S615_top_action") != policy_row["S615_top_action"]
            or accepted_row.get("optimal_actions") != exact_row["optimal_actions"]
            or accepted_row.get("action_regrets") != exact_row["action_regrets"]
            or accepted_row.get("action_wdl") != exact_row["action_wdl"]
        ):
            raise ValueError(
                f"seed643_verifier_seed642_joined_identity_mismatch:{index}"
            )
        inferior_actions = {
            action
            for action in policy_row["legal_actions"]
            if rank[exact_row["action_wdl"][str(action)]] < rank[best_wdl]
        }
        for model in ("B512", "S615"):
            vector = [
                float(value) for value in policy_row[f"{model}_legal_probabilities"]
            ]
            top = int(policy_row[f"{model}_top_action"])
            optimal_actions = set(exact_row["optimal_actions"])
            expected_metrics = {
                "raw_prior_top_action_exact_optimality_rate": float(
                    top in optimal_actions
                ),
                "exact_optimal_action_probability_mass": sum(
                    vector[action] for action in sorted(optimal_actions)
                ),
                "top_prior_action_exact_regret": exact_row["action_regrets"][str(top)],
                "policy_weighted_expected_regret": sum(
                    vector[action] * exact_row["action_regrets"][str(action)]
                    for action in policy_row["legal_actions"]
                ),
                "top_prior_action_wdl_inferior_rate": float(top in inferior_actions),
                "wdl_inferior_action_probability_mass": sum(
                    vector[action] for action in sorted(inferior_actions)
                ),
                "top_prior_action_wdl_class": exact_row["action_wdl"][str(top)],
            }
            accepted_metrics = accepted_row.get("metrics", {}).get(model, {})
            if set(accepted_metrics) != set(expected_metrics) or any(
                (
                    accepted_metrics[key] != value
                    if isinstance(value, str)
                    else not math.isclose(
                        accepted_metrics[key], value, rel_tol=0.0, abs_tol=1e-12
                    )
                )
                for key, value in expected_metrics.items()
            ):
                raise ValueError(
                    f"seed643_verifier_seed642_prior_metric_mismatch:{index}:{model}"
                )
    subset_artifact = json.loads(
        policy_members["seed639-output/diagnostic-subset.json"]
    )
    subset_rows = subset_artifact.get("selected_rows")
    if (
        subset_artifact.get("available") is not True
        or subset_artifact.get("selected_count") != 64
        or not isinstance(subset_rows, list)
        or len(subset_rows) != 64
    ):
        raise ValueError("seed643_verifier_frozen_subset_receipt_invalid")
    policies_by_index = {row["population_index"]: row for row in policy_rows}
    subset_indices = []
    for selected in subset_rows:
        index = selected.get("population_index")
        source = policies_by_index.get(index)
        if (
            type(index) is not int
            or source is None
            or any(
                selected.get(field) != source.get(field)
                for field in (
                    "canonical_identity",
                    "production_float32_identity",
                    "legal_actions",
                    "state",
                    "opening_identity",
                    "opening_index",
                    "game_id",
                    "continuation_ply",
                    "active_pit_stones",
                )
            )
        ):
            raise ValueError("seed643_verifier_frozen_subset_membership_mismatch")
        subset_indices.append(index)
    if len(set(subset_indices)) != 64:
        raise ValueError("seed643_verifier_frozen_subset_duplicate_index")
    high_tv_ids = {joined[index]["canonical_identity"] for index in subset_indices}
    high_tv_order = [joined[index]["canonical_identity"] for index in subset_indices]
    search_path = attempt_copy / "search-records.jsonl"
    expansions_path = attempt_copy / "network-expansions.jsonl"
    simulation_path = attempt_copy / "simulation-traces.jsonl"
    search_records = _read_jsonl(search_path)
    verify_search_population_identity(search_records, joined)
    model_dirs = {}
    model_archive = _physical_path(
        copied,
        "seed615-authenticated-model-artifacts--036e45d3.tar",
    )
    model_bundle = authenticate_model_artifact_bundle(
        registration, archive_path_override=model_archive
    )
    for name in ("B512", "S615"):
        model_directory = attempt_copy / "authenticated-model-artifacts" / name
        for filename, raw in model_bundle[name].items():
            output_member = model_directory / filename
            if output_member.read_bytes() != raw:
                raise ValueError(
                    f"seed643_physical_model_output_mismatch:{name}:{filename}"
                )
        checkpoint = model_directory / "model.npz"
        if (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            != registration["checkpoint_identity"][name]
        ):
            raise ValueError(f"seed643_physical_model_checkpoint_mismatch:{name}")
        model = ArtifactEvaluator(model_directory)
        model.artifact_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model_dirs[name] = model
    submitted = json.loads((attempt_copy / "results.json").read_bytes())
    search_evidence_replay = verify_search_evidence_files(
        search_records,
        expansions_path,
        simulation_path,
        model_dirs,
        policy_records=policy_rows,
    )
    reconstruction = verify_reconstruction(
        search_records,
        labels,
        high_tv_ids,
        high_tv_order,
        submitted,
        search_evidence_replay,
    )
    authentication = json.loads((attempt_copy / "authentication.json").read_bytes())
    seed642_pr_receipt = authenticate_seed642_results_publication(
        registration, bound["manifest"]["source_commit"]
    )
    execution_receipt = json.loads(
        (attempt_copy / "execution-receipt.json").read_bytes()
    )
    if authentication.get("exact_labels_loaded_before_search") is not False:
        raise ValueError("seed643_verifier_oracle_leakage_flag_invalid")
    if (
        authentication.get("model_identity") != registration["checkpoint_identity"]
        or authentication.get("model_evaluator", {}).get("artifact_sha256")
        != registration["checkpoint_identity"]
        or authentication.get("model_evaluator", {}).get("authenticated_bundle")
        != authentication.get("accepted_archive_receipts", {}).get(
            "seed615_model_artifact_bundle"
        )
        or authentication.get("model_evaluator", {}).get("input_encoding") != "kalah_v3"
        or authentication.get("model_evaluator", {}).get("inference_cache") is not False
        or authentication.get("runtime", {}).get("numpy_version")
        != registration["runtime_identity"]["numpy_version"]
        or authentication.get("runtime", {}).get("dependency_lock_sha256")
        != registration["runtime_identity"]["dependency_lock_sha256"]
        or any(
            authentication.get("runtime", {}).get(key)
            != registration["runtime_identity"].get(key)
            for key in (
                "cpu_architecture",
                "cpu_model",
                "logical_cpu_count",
                "physical_memory_bytes",
            )
        )
        or authentication.get("accepted_archive_receipts", {}).get(
            "seed642_results_publication"
        )
        != seed642_pr_receipt
    ):
        raise ValueError("seed643_verifier_authentication_binding_invalid")
    if (
        execution_receipt.get("status") != "completed"
        or execution_receipt.get("search_records") != 1536
        or execution_receipt.get("simulations") != 196608
        or execution_receipt.get("simulation_trace_records") != 196608
        or execution_receipt.get("network_expansions")
        != search_evidence_replay["routing_expansions"]
        or execution_receipt.get("sha256", {}).get("results.json")
        != hashlib.sha256((attempt_copy / "results.json").read_bytes()).hexdigest()
        or execution_receipt.get("sha256", {}).get("search-records.jsonl")
        != hashlib.sha256(search_path.read_bytes()).hexdigest()
        or execution_receipt.get("sha256", {}).get("network-expansions.jsonl")
        != hashlib.sha256(expansions_path.read_bytes()).hexdigest()
        or execution_receipt.get("sha256", {}).get("simulation-traces.jsonl")
        != hashlib.sha256(simulation_path.read_bytes()).hexdigest()
    ):
        raise ValueError("seed643_verifier_execution_receipt_mismatch")
    primary_resource_reconstruction = _verify_primary_resource_receipts(
        attempt_copy, registration
    )
    verification_cpu = (
        resource.getrusage(resource.RUSAGE_SELF).ru_utime
        - cpu_before.ru_utime
        + resource.getrusage(resource.RUSAGE_SELF).ru_stime
        - cpu_before.ru_stime
    )
    verification_elapsed = time.monotonic() - started
    verification_peak = _process_peak_rss_bytes()
    verification_storage = _directory_bytes(physical_copy_root)
    if (
        verification_cpu > VERIFY_CPU_LIMIT_SECONDS
        or verification_elapsed > VERIFY_WALL_LIMIT_SECONDS
        or verification_peak > VERIFY_ADDRESS_SPACE_LIMIT_BYTES
        or verification_storage > VERIFY_STORAGE_LIMIT_BYTES
    ):
        raise RuntimeError("seed643_verifier_resource_limit_postflight_failed")
    result = {
        "schema": "seed643-independent-verification-v1",
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": attempt_dir.name,
        "status": "passed",
        "physical_copy_root": str(physical_copy_root.resolve()),
        "copied_input_count": len(copied),
        "joined_states": len(joined),
        "high_tv_subset_count": len(high_tv_ids),
        "search_record_count": len(search_records),
        "expansion_count": search_evidence_replay["routing_expansions"],
        "simulation_trace_count": search_evidence_replay["simulations_reconstructed"],
        "independent_reconstruction": reconstruction,
        "input_hashes_reverified": True,
        "oracle_data_read_after_search_only": True,
        "seed641_authorization": seed641_pr_auth,
        "seed641_recovery_receipt_sha256": hashlib.sha256(recovery_raw).hexdigest(),
        "seed642_registration_pr": seed642_pr_auth,
        "seed642_results_pr": seed642_pr_receipt,
        "seed642_primary_resource_reconstruction": seed642_reconstruction,
        "primary_execution_resource_reconstruction": primary_resource_reconstruction,
        "verification_resources": {
            "elapsed_seconds": verification_elapsed,
            "cpu_seconds": verification_cpu,
            "peak_rss_bytes": verification_peak,
            "physical_copy_storage_bytes": verification_storage,
            "limits": {
                "wall_seconds": VERIFY_WALL_LIMIT_SECONDS,
                "cpu_seconds": VERIFY_CPU_LIMIT_SECONDS,
                "address_space_bytes": VERIFY_ADDRESS_SPACE_LIMIT_BYTES,
                "storage_bytes": VERIFY_STORAGE_LIMIT_BYTES,
            },
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        stream.write((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
    signal.setitimer(signal.ITIMER_REAL, 0)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-copy-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            verify_attempt_physical(
                args.attempt_dir,
                output_path=args.output,
                physical_copy_root=args.physical_copy_root,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
