"""Independent verifier for the Seed 640 exact-oracle calibration."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.alphazero_lite.experiment_lifecycle import (
    load_worktree_registration,
)
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed640_authorization import validate_attempt

EXPECTED_NATIVE_SHA256 = (
    "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48"
)
EXPECTED_TABLEBASE_SHA256 = (
    "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7"
)
EXPECTED_SOURCE_SHA256 = (
    "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956"
)
MEMORY_LIMIT_BYTES = 17_179_869_184
WALL_LIMIT_SECONDS = 86_400
SELECTION_INDICES = {
    17: [44, 56, 55, 11],
    18: [148, 173, 110, 168],
    19: [223, 230, 275, 277],
    20: [359, 364, 314, 360],
    21: [419, 452, 493, 458],
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _exact_optima(action_margins: dict[int, int]) -> list[int]:
    if not action_margins:
        raise ValueError("independent_verifier_empty_action_map")
    best = max(action_margins.values())
    return sorted(move for move, margin in action_margins.items() if margin == best)


def _require_complete_action_map(
    game: KalahGame, action_margins: dict[int, int]
) -> None:
    if set(action_margins) != set(game.possible_moves()) or any(
        type(value) is not int for value in action_margins.values()
    ):
        raise ValueError("independent_verifier_action_coverage_or_type_error")


def _write_report_exclusive(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
        stream.flush()


def _load_population(archive: Path) -> dict[str, Any]:
    compressed = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(archive)],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:") as bundle:
        member = bundle.extractfile("population/population.json")
        if member is None:
            raise ValueError("seed636_population_member_missing")
        raw = member.read()
    if (
        _sha256(raw)
        != "689269182824d86d55261b8c89141bbc578867339cc1adce695f57da2c7fc6fc"
    ):
        raise ValueError("seed636_population_member_hash_mismatch")
    return json.loads(raw)


def _reconstruct_selection(
    cohort: dict[str, Any], manifest_path: Path, archive_path: Path
) -> int:
    manifest = json.loads(manifest_path.read_bytes())
    population = _load_population(archive_path)
    selected = population["selection"]["states"]
    manifest_states = manifest["states"]
    if len(selected) != 512 or len(manifest_states) != 512:
        raise ValueError("seed636_full_population_count_mismatch")
    legal_action_pairs = 0
    for index, source_row in enumerate(selected):
        game = KalahGame.from_state(source_row["state"])
        legal = game.possible_moves()
        if (
            manifest_states[index].get("i") != index
            or manifest_states[index].get("canonical_identity")
            != source_row.get("canonical_identity")
            or legal != source_row.get("legal_actions")
            or game.over()
        ):
            raise ValueError(f"seed636_full_population_legality_mismatch:{index}")
        legal_action_pairs += len(legal)
    if legal_action_pairs != 2003:
        raise ValueError("seed636_legal_state_action_pair_count_mismatch")
    observed_indices = []
    for stones, indexes in SELECTION_INDICES.items():
        for index in indexes:
            source = selected[index]
            binding = manifest_states[index]
            row = cohort["states"][len(observed_indices)]
            state = source["state"]
            game = KalahGame.from_state(state)
            canonical = _sha256(
                json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
            )
            if (
                row.get("population_index") != index
                or row.get("active_pit_stones") != stones
                or source.get("active_pit_stones") != stones
                or binding.get("i") != index
                or binding.get("canonical_identity") != source.get("canonical_identity")
                or canonical != source.get("canonical_identity")
                or row.get("canonical_identity") != canonical
                or row.get("state") != state
                or row.get("legal_actions") != game.possible_moves()
                or row.get("legal_actions") != source.get("legal_actions")
                or row.get("production_float32_identity")
                != source.get("production_float32_identity")
                or row.get("active_pit_stones") != sum(game.pits)
                or row.get("side_to_move") != game.current_player
                or game.over()
            ):
                raise ValueError(
                    f"independent_selection_reconstruction_mismatch:{index}"
                )
            observed_indices.append(index)
    if len(observed_indices) != 20 or len(set(observed_indices)) != 20:
        raise ValueError("independent_selection_size_or_uniqueness_mismatch")
    return legal_action_pairs


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _split_solver_records(
    path: Path, label: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = _read_jsonl(path)
    roots = [row for row in records if row.get("record_type") == "root_action_margins"]
    events = [row for row in records if row.get("record_type") != "root_action_margins"]
    if len(roots) != 20 or [event.get("record_type") for event in events] != [
        "process_started",
        "tablebase_prewarmed",
    ]:
        raise ValueError(f"seed640_incremental_solver_record_inventory_invalid:{label}")
    return roots, events


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"seed640_resource_value_not_numeric:{label}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"seed640_resource_value_invalid:{label}")
    return number


def _verify_timing_rows(
    rows: list[dict[str, Any]], label: str
) -> tuple[list[float], int]:
    if len(rows) != 20:
        raise ValueError(f"seed640_timing_record_count_mismatch:{label}")
    latencies = []
    total_actions = 0
    for row in rows:
        if (
            row.get("record_type") != "root_action_margins"
            or row.get("complete_legal_action_coverage") is not True
            or row.get("all_margins_integer") is not True
        ):
            raise ValueError(f"seed640_timing_root_completion_invalid:{label}")
        elapsed = _finite_nonnegative(
            row.get("query_elapsed_ms"), f"{label}.query_elapsed_ms"
        )
        _finite_nonnegative(
            row.get("native_peak_rss_bytes"), f"{label}.native_peak_rss_bytes"
        )
        _finite_nonnegative(
            row.get("combined_peak_rss_bytes"), f"{label}.combined_peak_rss_bytes"
        )
        legal_actions = row.get("legal_actions")
        if (
            not isinstance(legal_actions, list)
            or not legal_actions
            or len(set(legal_actions)) != len(legal_actions)
        ):
            raise ValueError(f"seed640_timing_legal_action_list_invalid:{label}")
        amortized = _finite_nonnegative(
            row.get("per_action_amortized_ms"), f"{label}.per_action_amortized_ms"
        )
        expected_amortized = elapsed / len(legal_actions)
        if not math.isclose(
            amortized, expected_amortized, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"seed640_amortized_action_latency_mismatch:{label}")
        margins = row.get("action_margins")
        if not isinstance(margins, dict) or {int(key) for key in margins} != set(
            legal_actions
        ):
            raise ValueError(f"seed640_timing_action_margin_coverage_invalid:{label}")
        if any(type(value) is not int for value in margins.values()):
            raise ValueError(f"seed640_timing_action_margin_type_invalid:{label}")
        latencies.append(elapsed)
        total_actions += len(legal_actions)
    return latencies, total_actions


def _percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * 0.95)]


def _fresh_solver_probe(
    binary: Path, tablebase: Path, cohort: dict[str, Any]
) -> list[dict[str, Any]]:
    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    output = []
    with NativeExactRootTablebase(binary, tablebase) as oracle:
        oracle.warm()
        for row in cohort["states"]:
            game = KalahGame.from_state(row["state"])
            observed = oracle.root_action_margins(game, game.current_player)
            _require_complete_action_map(game, observed)
            output.append(
                {
                    "population_index": row["population_index"],
                    "canonical_identity": row["canonical_identity"],
                    "action_margins": {
                        str(move): observed[move] for move in sorted(observed)
                    },
                    "optimal_actions": _exact_optima(observed),
                }
            )
    return output


def _build_verification_solver(
    source: Path, output: Path, compiler: Path, expected_sha256: str
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=False)
    command = [
        str(compiler),
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(source),
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("seed640_verifier_rebuild_identity_mismatch")
    return {"command": command, "binary_sha256": digest}


def verify(
    attempt_dir: Path,
    *,
    output_path: Path,
    tablebase: Path,
    historical_native: Path,
    archive: Path,
    selected_manifest: Path,
) -> dict[str, Any]:
    attempt_dir = attempt_dir.resolve(strict=True)
    worktree = attempt_dir.parents[3]
    registration, registration_path = load_worktree_registration(worktree)
    if (
        registration_path
        != "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
    ):
        raise PermissionError("seed640_verifier_registration_path_mismatch")
    attempt_binding = validate_attempt(attempt_dir, purpose="verify")
    authorization = attempt_binding["execution_binding"]
    source_commit = attempt_binding["manifest"]["source_commit"]
    lifecycle_verification = attempt_binding["lifecycle_verification"]

    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED_SOURCE_SHA256
        or hashlib.sha256(historical_native.read_bytes()).hexdigest()
        != EXPECTED_NATIVE_SHA256
        or hashlib.sha256(tablebase.read_bytes()).hexdigest()
        != EXPECTED_TABLEBASE_SHA256
    ):
        raise ValueError("seed640_verifier_native_identity_mismatch")
    cohort_path = (
        worktree
        / "docs/data/seed640-prospective-exact-oracle-feasibility-calibration/calibration-cohort.json"
    )
    cohort = json.loads(cohort_path.read_bytes())
    if (
        len(cohort.get("states", [])) != 20
        or _sha256(cohort_path.read_bytes())
        != registration["population_identity"]["calibration_cohort_sha256"]
    ):
        raise ValueError("seed640_verifier_cohort_binding_invalid")
    seed636_verification = json.loads(
        (
            worktree
            / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest-verification.json"
        ).read_bytes()
    )
    seed639_verification = json.loads(
        (
            worktree
            / "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/verification.json"
        ).read_bytes()
    )
    if (
        seed636_verification.get("status") != "verified"
        or seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed640_verifier_upstream_provenance_invalid")
    legal_action_pairs_512 = _reconstruct_selection(cohort, selected_manifest, archive)
    if (
        legal_action_pairs_512
        != registration["population_identity"]["full_population_legal_action_pairs"]
    ):
        raise ValueError("seed640_registered_full_population_action_count_mismatch")
    result_path = attempt_dir / "calibration-output/results.json"
    result = json.loads(result_path.read_bytes())
    authorization_record = json.loads((attempt_dir / "authorization.json").read_bytes())
    attempt_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    if (
        result.get("state_count") != 20
        or result.get("cohort_sha256") != _sha256(cohort_path.read_bytes())
        or result.get("deterministic_repeated_results") is not True
        or result.get("independent_solver_agreement") is not True
        or result.get("authorization") != authorization
        or authorization_record != authorization
        or attempt_manifest.get("source_commit") != source_commit
        or len(result.get("results", [])) != 20
    ):
        raise ValueError("seed640_result_identity_or_coverage_invalid")

    primary_timing_rows, primary_events = _split_solver_records(
        attempt_dir / "calibration-output/primary-results.jsonl", "primary"
    )
    rebuilt_timing_rows, rebuilt_events = _split_solver_records(
        attempt_dir / "calibration-output/rebuilt-results.jsonl", "rebuilt"
    )
    primary_latencies, calibration_action_pairs = _verify_timing_rows(
        primary_timing_rows, "primary"
    )
    rebuilt_latencies, rebuilt_action_pairs = _verify_timing_rows(
        rebuilt_timing_rows, "rebuilt"
    )
    if (
        primary_timing_rows != result["results"]
        or rebuilt_action_pairs != calibration_action_pairs
        or len(rebuilt_latencies) != len(primary_latencies)
        or result["primary_solver"].get("native_queries") != 20
        or result["primary_solver"].get("legal_action_queries")
        != calibration_action_pairs
        or result["independently_rebuilt_solver"].get("native_queries") != 20
        or result["independently_rebuilt_solver"].get("legal_action_queries")
        != rebuilt_action_pairs
    ):
        raise ValueError("seed640_persisted_timing_record_binding_mismatch")
    for primary_row, rebuilt_row in zip(
        primary_timing_rows, rebuilt_timing_rows, strict=True
    ):
        if (
            primary_row["population_index"] != rebuilt_row["population_index"]
            or primary_row["canonical_identity"] != rebuilt_row["canonical_identity"]
            or primary_row["action_margins"] != rebuilt_row["action_margins"]
            or primary_row["optimal_actions"] != rebuilt_row["optimal_actions"]
        ):
            raise ValueError("seed640_persisted_solver_timing_pair_mismatch")

    mean_query_ms = sum(primary_latencies) / len(primary_latencies)
    median_query_ms = sorted(primary_latencies)[(len(primary_latencies) - 1) // 2]
    p95_query_ms = _percentile95(primary_latencies)
    mean_action_ms = sum(
        row["per_action_amortized_ms"] for row in primary_timing_rows
    ) / len(primary_timing_rows)
    mean_legal_per_root = sum(
        len(row["legal_actions"]) for row in primary_timing_rows
    ) / len(primary_timing_rows)
    primary_runtime = result["primary_solver"]
    startup_ms = _finite_nonnegative(
        primary_runtime.get("process_startup_ms"), "process_startup_ms"
    )
    prewarm_ms = _finite_nonnegative(
        primary_runtime.get("tablebase_prewarm_ms"), "tablebase_prewarm_ms"
    )
    rebuilt_runtime = result.get("independently_rebuilt_solver", {})
    if (
        not math.isclose(
            _finite_nonnegative(
                primary_events[0].get("process_startup_ms"), "primary_startup_event_ms"
            ),
            _finite_nonnegative(
                primary_runtime.get("process_startup_ms"), "primary_startup_ms"
            ),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                primary_events[1].get("tablebase_prewarm_ms"),
                "primary_prewarm_event_ms",
            ),
            prewarm_ms,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                rebuilt_events[0].get("process_startup_ms"), "rebuilt_startup_event_ms"
            ),
            _finite_nonnegative(
                rebuilt_runtime.get("process_startup_ms"), "rebuilt_startup_ms"
            ),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                rebuilt_events[1].get("tablebase_prewarm_ms"),
                "rebuilt_prewarm_event_ms",
            ),
            _finite_nonnegative(
                rebuilt_runtime.get("tablebase_prewarm_ms"), "rebuilt_prewarm_ms"
            ),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("seed640_startup_prewarm_event_mismatch")
    expected_primary_native_peak = max(
        _finite_nonnegative(
            primary_events[1].get("native_peak_rss_bytes"), "primary_prewarm_native_rss"
        ),
        *[
            _finite_nonnegative(
                row.get("native_peak_rss_bytes"), "primary_root_native_rss"
            )
            for row in primary_timing_rows
        ],
    )
    expected_primary_combined_peak = max(
        _finite_nonnegative(
            primary_events[1].get("combined_peak_rss_bytes"),
            "primary_prewarm_combined_rss",
        ),
        *[
            _finite_nonnegative(
                row.get("combined_peak_rss_bytes"), "primary_root_combined_rss"
            )
            for row in primary_timing_rows
        ],
    )
    expected_rebuilt_native_peak = max(
        _finite_nonnegative(
            rebuilt_events[1].get("native_peak_rss_bytes"), "rebuilt_prewarm_native_rss"
        ),
        *[
            _finite_nonnegative(
                row.get("native_peak_rss_bytes"), "rebuilt_root_native_rss"
            )
            for row in rebuilt_timing_rows
        ],
    )
    expected_rebuilt_combined_peak = max(
        _finite_nonnegative(
            rebuilt_events[1].get("combined_peak_rss_bytes"),
            "rebuilt_prewarm_combined_rss",
        ),
        *[
            _finite_nonnegative(
                row.get("combined_peak_rss_bytes"), "rebuilt_root_combined_rss"
            )
            for row in rebuilt_timing_rows
        ],
    )
    if (
        primary_runtime.get("native_peak_rss_bytes") != expected_primary_native_peak
        or primary_runtime.get("combined_peak_rss_bytes")
        != expected_primary_combined_peak
        or rebuilt_runtime.get("native_peak_rss_bytes") != expected_rebuilt_native_peak
        or rebuilt_runtime.get("combined_peak_rss_bytes")
        != expected_rebuilt_combined_peak
    ):
        raise ValueError("seed640_solver_resource_record_binding_mismatch")
    projected_ms = (startup_ms + prewarm_ms + 512 * p95_query_ms) * 1.25
    projection = result.get("full_512_state_projection", {})
    projected_seconds_recorded = _finite_nonnegative(
        projection.get("projected_wall_seconds"), "projected_wall_seconds"
    )
    if (
        projection.get("legal_actions_in_population") != 2003
        or projection.get("registered_legal_state_action_pairs") != 2003
        or not math.isclose(
            _finite_nonnegative(
                projection.get("sample_mean_root_query_ms"), "sample_mean_root_query_ms"
            ),
            mean_query_ms,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                projection.get("sample_median_root_query_ms"),
                "sample_median_root_query_ms",
            ),
            median_query_ms,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                projection.get("sample_p95_root_query_ms"), "sample_p95_root_query_ms"
            ),
            p95_query_ms,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                projection.get("sample_mean_legal_actions_per_root"),
                "sample_mean_legal_actions_per_root",
            ),
            mean_legal_per_root,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(
            _finite_nonnegative(
                projection.get("sample_mean_amortized_per_action_ms"),
                "sample_mean_amortized_per_action_ms",
            ),
            mean_action_ms,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or projection.get("projection_formula")
        != "(startup + prewarm + 512 * sample_p95_root_query) * 1.25"
        or not math.isclose(
            projected_seconds_recorded,
            projected_ms / 1000.0,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("seed640_resource_projection_reconstruction_mismatch")

    resource_measurements = result.get("resource_measurements", {})
    measured_cpu_seconds = _finite_nonnegative(
        resource_measurements.get("cpu_seconds"), "cpu_seconds"
    )
    supervisor_peak = _finite_nonnegative(
        resource_measurements.get("supervisor_peak_rss_bytes"),
        "supervisor_peak_rss_bytes",
    )
    primary_native_peak = _finite_nonnegative(
        resource_measurements.get("primary_native_peak_rss_bytes"),
        "primary_native_peak_rss_bytes",
    )
    rebuilt_native_peak = _finite_nonnegative(
        resource_measurements.get("rebuilt_native_peak_rss_bytes"),
        "rebuilt_native_peak_rss_bytes",
    )
    primary_combined_peak = _finite_nonnegative(
        resource_measurements.get("primary_combined_peak_rss_bytes"),
        "primary_combined_peak_rss_bytes",
    )
    rebuilt_combined_peak = _finite_nonnegative(
        resource_measurements.get("rebuilt_combined_peak_rss_bytes"),
        "rebuilt_combined_peak_rss_bytes",
    )
    measured_peak = max(
        primary_combined_peak,
        rebuilt_combined_peak,
        supervisor_peak + max(primary_native_peak, rebuilt_native_peak),
    )
    if (
        _finite_nonnegative(
            result.get("total_execution_seconds"), "total_execution_seconds"
        )
        <= 0
        or measured_cpu_seconds
        > registration["resource_budgets"]["cpu_time_limit_seconds"]
        or resource_measurements.get("within_registered_cpu_limit")
        is not (
            measured_cpu_seconds
            <= registration["resource_budgets"]["cpu_time_limit_seconds"]
        )
        or not math.isclose(
            _finite_nonnegative(
                resource_measurements.get("measured_peak_rss_bytes"),
                "measured_peak_rss_bytes",
            ),
            measured_peak,
            rel_tol=0,
            abs_tol=0,
        )
        or result.get("peak_rss_bytes") != measured_peak
    ):
        raise ValueError("seed640_measured_resource_reconstruction_mismatch")
    pre_summary_paths = [
        attempt_dir / "authorization.json",
        attempt_dir / "calibration-output/primary-results.jsonl",
        attempt_dir / "calibration-output/rebuilt-results.jsonl",
        attempt_dir / "calibration-output/independent-build/kalah_v1_tablebase",
    ]
    measured_pre_summary_bytes = sum(path.stat().st_size for path in pre_summary_paths)
    if (
        resource_measurements.get("pre_summary_output_bytes")
        != measured_pre_summary_bytes
    ):
        raise ValueError("seed640_output_storage_measurement_mismatch")
    actual_output_bytes = sum(
        (attempt_dir / output).stat().st_size
        for output in attempt_manifest["output_paths"]
    )
    if (
        actual_output_bytes
        > registration["resource_budgets"]["output_and_temporary_storage_limit_bytes"]
    ):
        raise ValueError("seed640_registered_output_storage_limit_exceeded")

    rebuilt = attempt_dir / "verification-rebuild/kalah_v1_tablebase"
    compiler = Path(registration["runtime_identity"]["compiler_path"])
    rebuild_record = _build_verification_solver(
        source, rebuilt, compiler, EXPECTED_NATIVE_SHA256
    )
    compiler_version = subprocess.run(
        [str(compiler), "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    if (
        compiler_version != registration["oracle_identity"]["compiler"]
        or platform.platform() != registration["oracle_identity"]["platform"]
    ):
        raise ValueError("seed640_verifier_compiler_or_platform_identity_mismatch")
    independently_solved = _fresh_solver_probe(rebuilt, tablebase, cohort)
    for stored, checked in zip(result["results"], independently_solved, strict=True):
        if (
            stored["population_index"] != checked["population_index"]
            or stored["canonical_identity"] != checked["canonical_identity"]
            or stored["action_margins"] != checked["action_margins"]
            or stored["optimal_actions"] != checked["optimal_actions"]
            or stored["optimal_actions"]
            != _exact_optima(
                {int(k): int(v) for k, v in stored["action_margins"].items()}
            )
        ):
            raise ValueError("seed640_independent_solver_margin_or_tie_mismatch")
        legal = set(stored["legal_actions"])
        if {int(key) for key in stored["action_margins"]} != legal:
            raise ValueError("seed640_verifier_legal_action_coverage_mismatch")

    projection_within_budget = projected_ms <= WALL_LIMIT_SECONDS * 1000
    if (
        projection.get("within_24_hour_budget") is not projection_within_budget
        or projected_seconds_recorded > WALL_LIMIT_SECONDS
        or measured_peak > MEMORY_LIMIT_BYTES
        or projection.get("memory_projection_bytes") != measured_peak
        or projection.get("within_memory_budget")
        is not (measured_peak <= MEMORY_LIMIT_BYTES)
        or _finite_nonnegative(
            result.get("total_execution_seconds"), "total_execution_seconds"
        )
        > WALL_LIMIT_SECONDS
        or measured_cpu_seconds
        > registration["resource_budgets"]["cpu_time_limit_seconds"]
    ):
        raise ValueError("seed640_resource_acceptance_gate_failed")
    completed = json.loads((attempt_dir / "completed.json").read_bytes())
    terminal_elapsed = _finite_nonnegative(
        completed.get("elapsed_seconds"), "lifecycle_elapsed_seconds"
    )
    terminal_usage = completed.get("resource_usage_delta", {})
    terminal_user_cpu = _finite_nonnegative(
        terminal_usage.get("user_cpu_seconds"), "lifecycle_user_cpu_seconds"
    )
    terminal_system_cpu = _finite_nonnegative(
        terminal_usage.get("system_cpu_seconds"), "lifecycle_system_cpu_seconds"
    )
    terminal_rss_units = _finite_nonnegative(
        terminal_usage.get("max_rss_platform_units"), "lifecycle_max_rss_platform_units"
    )
    terminal_peak_rss = terminal_rss_units * 1024
    if (
        terminal_elapsed > registration["resource_budgets"]["wall_time_limit_seconds"]
        or _finite_nonnegative(
            result.get("total_execution_seconds"), "total_execution_seconds"
        )
        > terminal_elapsed
        or terminal_user_cpu + terminal_system_cpu
        > registration["resource_budgets"]["cpu_time_limit_seconds"]
        or terminal_peak_rss > MEMORY_LIMIT_BYTES
        or max(measured_peak, terminal_peak_rss) > MEMORY_LIMIT_BYTES
    ):
        raise ValueError("seed640_lifecycle_resource_measurement_gate_failed")
    report = {
        "schema": "seed640-independent-verification-v1",
        "status": "passed",
        "experiment_id": registration["experiment_id"],
        "attempt_id": attempt_dir.name,
        "source_commit": source_commit,
        "lifecycle_verification": lifecycle_verification,
        "states_verified": 20,
        "legal_action_margin_maps_verified": 20,
        "full_population_legal_action_pairs": legal_action_pairs_512,
        "reconstructed_root_query_mean_ms": mean_query_ms,
        "reconstructed_root_query_median_ms": median_query_ms,
        "reconstructed_root_query_p95_ms": p95_query_ms,
        "reconstructed_amortized_per_action_mean_ms": mean_action_ms,
        "reconstructed_projected_full_runtime_seconds": projected_ms / 1000.0,
        "reconstructed_measured_peak_rss_bytes": measured_peak,
        "reconstructed_cpu_seconds": measured_cpu_seconds,
        "lifecycle_terminal_resource_measurements": {
            "elapsed_seconds": terminal_elapsed,
            "user_cpu_seconds": terminal_user_cpu,
            "system_cpu_seconds": terminal_system_cpu,
            "max_rss_platform_units": terminal_rss_units,
            "max_rss_bytes_interpreted": terminal_peak_rss,
        },
        "independent_rebuild_sha256": hashlib.sha256(rebuilt.read_bytes()).hexdigest(),
        "independent_rebuild": rebuild_record,
        "selection_reconstructed_from_seed636_archive": True,
        "deterministic_results_and_optimal_ties_verified": True,
        "full_512_state_projection_within_24_hours": True,
        "peak_rss_within_registered_limit": True,
        "no_state_outside_registered_calibration_cohort_queried": True,
    }
    _write_report_exclusive(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tablebase", type=Path, required=True)
    parser.add_argument("--historical-native", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--selected-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = verify(
            args.attempt_dir,
            output_path=args.output,
            tablebase=args.tablebase,
            historical_native=args.historical_native,
            archive=args.archive,
            selected_manifest=args.selected_manifest,
        )
    except BaseException as error:
        failure_path = args.output.with_name("verification-failure.json")
        _write_report_exclusive(
            failure_path,
            {
                "schema": "seed640-verification-failure-v1",
                "attempt_id": args.attempt_dir.name,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "partial_timing_evidence_preserved": True,
                "verifier_native_queries_may_have_started": True,
            },
        )
        raise
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
