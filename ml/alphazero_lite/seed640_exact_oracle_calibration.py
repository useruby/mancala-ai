"""Seed 640 prospective exact-oracle feasibility calibration.

``prepare-selection`` is a non-solving provenance operation. ``run`` is an
owner-merged, lifecycle-launched research workload and is limited to the 20
state indices embedded in the permanent registration.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from ml.alphazero_lite.experiment_lifecycle import (
    artifact_sha256,
    load_worktree_registration,
)
from ml.alphazero_lite.kalah_rules import KalahGame

EXPERIMENT_ID = "seed640-prospective-exact-oracle-feasibility-calibration"
REGISTRATION_PATH = f"docs/experiments/{EXPERIMENT_ID}/registration.json"
SELECTION_INDICES = {
    17: [44, 56, 55, 11],
    18: [148, 173, 110, 168],
    19: [223, 230, 275, 277],
    20: [359, 364, 314, 360],
    21: [419, 452, 493, 458],
}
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


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _create_only_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def _read_seed636_population(archive_path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(archive_path)],
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive:
        member = archive.extractfile("population/population.json")
        if member is None:
            raise ValueError("seed636_population_member_missing")
        population_bytes = member.read()
    if (
        _sha256(population_bytes)
        != "689269182824d86d55261b8c89141bbc578867339cc1adce695f57da2c7fc6fc"
    ):
        raise ValueError("seed636_population_member_sha256_mismatch")
    return json.loads(population_bytes)


def _selection_records(
    selected_manifest: dict[str, Any], population: dict[str, Any]
) -> list[dict[str, Any]]:
    manifest_rows = selected_manifest.get("states")
    population_rows = population.get("selection", {}).get("states")
    if (
        not isinstance(manifest_rows, list)
        or not isinstance(population_rows, list)
        or len(manifest_rows) != 512
        or len(population_rows) != 512
        or selected_manifest.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
    ):
        raise ValueError("seed636_selected_population_identity_invalid")

    rows: list[dict[str, Any]] = []
    for stones, indexes in SELECTION_INDICES.items():
        for index in indexes:
            if not 0 <= index < 512:
                raise ValueError("calibration_population_index_out_of_range")
            manifest_row = manifest_rows[index]
            population_row = population_rows[index]
            if (
                manifest_row.get("i") != index
                or manifest_row.get("active_pit_stones") != stones
                or population_row.get("active_pit_stones") != stones
                or manifest_row.get("canonical_identity")
                != population_row.get("canonical_identity")
                or manifest_row.get("production_float32_identity")
                != population_row.get("production_float32_identity")
                or manifest_row.get("game_id") != population_row.get("game_id")
                or manifest_row.get("opening_index")
                != population_row.get("opening_index")
            ):
                raise ValueError(
                    f"calibration_selection_binding_mismatch:{stones}:{index}"
                )
            state = population_row.get("state")
            if not isinstance(state, dict):
                raise ValueError(f"calibration_state_missing:{index}")
            if _sha256(_canonical_json(state)) != population_row["canonical_identity"]:
                raise ValueError(f"calibration_canonical_state_hash_mismatch:{index}")
            game = KalahGame.from_state(state)
            legal_actions = game.possible_moves()
            if (
                game.over()
                or sum(game.pits) != stones
                or len(legal_actions) < 2
                or sorted(legal_actions)
                != sorted(population_row.get("legal_actions", []))
            ):
                raise ValueError(f"calibration_state_rules_mismatch:{index}")
            rows.append(
                {
                    "population_index": index,
                    "active_pit_stones": stones,
                    "canonical_identity": population_row["canonical_identity"],
                    "production_float32_identity": population_row[
                        "production_float32_identity"
                    ],
                    "game_id": population_row["game_id"],
                    "opening_index": population_row["opening_index"],
                    "opening_identity": population_row["opening_identity"],
                    "continuation_ply": population_row["continuation_ply"],
                    "side_to_move": game.current_player,
                    "legal_actions": legal_actions,
                    "state": state,
                }
            )
    if len(rows) != 20 or len({row["canonical_identity"] for row in rows}) != 20:
        raise ValueError("calibration_selection_count_or_uniqueness_mismatch")
    counts = {
        stones: sum(row["active_pit_stones"] == stones for row in rows)
        for stones in SELECTION_INDICES
    }
    if counts != {stones: 4 for stones in SELECTION_INDICES}:
        raise ValueError("calibration_selection_stone_bin_counts_mismatch")
    return rows


def prepare_selection(
    *,
    selected_manifest_path: Path,
    verification_path: Path,
    seed639_verification_path: Path,
    archive_path: Path,
    archive_manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Reconstruct the fixed cohort without starting a native solver."""
    verification = json.loads(verification_path.read_bytes())
    seed639_verification = json.loads(seed639_verification_path.read_bytes())
    manifest_bytes = selected_manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    archive_manifest = json.loads(archive_manifest_path.read_bytes())
    if (
        verification.get("status") != "verified"
        or verification.get("selected_count") != 512
        or verification.get("manifest_sha256") != _sha256(manifest_bytes)
        or manifest.get("archive_sha256") != _sha256(archive_path.read_bytes())
        or manifest.get("archive_manifest_sha256")
        != _sha256(archive_manifest_path.read_bytes())
        or archive_manifest.get("archive_sha256") != manifest.get("archive_sha256")
        or seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_verification.get("selected_inventory_sha256")
        != manifest.get("selected_inventory_sha256")
    ):
        raise ValueError("seed636_population_provenance_verification_failed")
    population = _read_seed636_population(archive_path)
    records = _selection_records(manifest, population)
    document = {
        "schema": "seed640-exact-oracle-calibration-cohort-v1",
        "experiment_id": EXPERIMENT_ID,
        "source_population": {
            "experiment_id": "seed636-prospective-population",
            "selected_inventory_sha256": manifest["selected_inventory_sha256"],
            "selected_state_manifest_sha256": _sha256(manifest_bytes),
            "population_member_sha256": manifest["population_member_sha256"],
            "archive_sha256": manifest["archive_sha256"],
            "seed639_independent_verification_sha256": _sha256(
                seed639_verification_path.read_bytes()
            ),
            "exposure_classification": manifest["exposure_classification"],
        },
        "selection_indices_by_active_pit_stones": {
            str(stones): indexes for stones, indexes in SELECTION_INDICES.items()
        },
        "selection_method": "fixed independent-review indices; zero-based indexes into the frozen Seed 636 selected-state order; no model- or oracle-dependent selection",
        "states": records,
    }
    _create_only_json(output_path, document)
    return {
        "status": "selection_reproduced",
        "states": len(records),
        "counts_by_stone_bin": {str(stones): 4 for stones in SELECTION_INDICES},
        "cohort_sha256": _sha256(output_path.read_bytes()),
        "output": str(output_path),
        "native_solver_started": False,
    }


def _validate_margins(game: KalahGame, margins: dict[int, int]) -> None:
    legal = set(game.possible_moves())
    if set(margins) != legal or any(
        type(value) is not int for value in margins.values()
    ):
        raise ValueError("incomplete_or_noninteger_legal_action_margins")


def _optimal_actions(margins: dict[int, int]) -> list[int]:
    if not margins:
        raise ValueError("empty_exact_action_margin_map")
    best = max(margins.values())
    return sorted(action for action, margin in margins.items() if margin == best)


def _root_tablebase_rows(
    binary: Path, tablebase: Path, states: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    start = time.perf_counter()
    oracle = NativeExactRootTablebase(binary, tablebase)
    process_startup_ms = (time.perf_counter() - start) * 1000.0
    prewarm_start = time.perf_counter()
    oracle.warm()
    prewarm_ms = (time.perf_counter() - prewarm_start) * 1000.0
    process = oracle.process
    high_water = _proc_high_water_bytes(process.pid)
    rows = []
    try:
        for item in states:
            game = KalahGame.from_state(item["state"])
            query_start = time.perf_counter()
            margins = oracle.root_action_margins(
                game, perspective_player=game.current_player
            )
            query_ms = (time.perf_counter() - query_start) * 1000.0
            _validate_margins(game, margins)
            rows.append(
                {
                    "population_index": item["population_index"],
                    "canonical_identity": item["canonical_identity"],
                    "active_pit_stones": item["active_pit_stones"],
                    "legal_actions": item["legal_actions"],
                    "action_margins": {str(k): margins[k] for k in sorted(margins)},
                    "optimal_actions": _optimal_actions(margins),
                    "best_margin": max(margins.values()),
                    "query_elapsed_ms": query_ms,
                    "per_action_amortized_ms": query_ms / len(margins),
                }
            )
            high_water = max(high_water, _proc_high_water_bytes(process.pid))
    finally:
        oracle.close()
    return (
        {
            "process_startup_ms": process_startup_ms,
            "tablebase_prewarm_ms": prewarm_ms,
            "native_peak_rss_bytes": high_water,
            "native_queries": len(rows),
            "legal_action_queries": sum(len(row["legal_actions"]) for row in rows),
        },
        rows,
    )


def _proc_high_water_bytes(pid: int) -> int:
    status = Path(f"/proc/{pid}/status").read_text()
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("native_process_peak_rss_unavailable")


def _build_independent_binary(
    source: Path, output: Path, expected_compiler: str
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=False)
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("registered_g++_compiler_missing")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    if compiler_version != expected_compiler:
        raise ValueError("registered_compiler_identity_mismatch")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    if digest != EXPECTED_NATIVE_SHA256:
        raise ValueError("independently_built_native_binary_identity_mismatch")
    return {"compiler": compiler_version, "sha256": digest}


def readiness_check(worktree: Path, output_path: Path) -> dict[str, Any]:
    """Complete non-solving provenance and operational checks before PR review."""
    registration, registration_path = load_worktree_registration(worktree)
    if registration_path != REGISTRATION_PATH:
        raise ValueError("seed640_readiness_registration_path_invalid")
    observed_inputs = {}
    for raw_path, expected in registration["input_artifacts"].items():
        actual = artifact_sha256(Path(raw_path))
        if actual != expected:
            raise ValueError(f"seed640_readiness_input_hash_mismatch:{raw_path}")
        observed_inputs[raw_path] = actual
    for relative, expected in registration["protocol_documents"].items():
        actual = hashlib.sha256((worktree / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"seed640_readiness_protocol_hash_mismatch:{relative}")

    evidence = (
        worktree / "docs/data/seed640-prospective-exact-oracle-feasibility-calibration"
    )
    cohort_path = evidence / "calibration-cohort.json"
    cohort = json.loads(cohort_path.read_bytes())
    if len(cohort.get("states", [])) != 20:
        raise ValueError("seed640_readiness_cohort_size_invalid")
    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    build_script = worktree / "native/kalah_v1_tablebase/build.sh"
    native = Path(
        "/home/alex/Mancala/ai/.tmp/kalah_v1_tablebase_build/kalah_v1_tablebase"
    )
    tablebase = Path("/home/alex/Mancala/ai/.tmp/kalah_v1_21.kvtb")
    identities = {
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "tablebase_sha256": hashlib.sha256(tablebase.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "build_script_sha256": hashlib.sha256(build_script.read_bytes()).hexdigest(),
    }
    if identities != {
        "native_sha256": EXPECTED_NATIVE_SHA256,
        "tablebase_sha256": EXPECTED_TABLEBASE_SHA256,
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "build_script_sha256": "0b79f212e32bbf687d9d0b43937c11839fc110d979ca69ff55ff47f4ed7923f8",
    }:
        raise ValueError("seed640_readiness_native_identity_mismatch")
    prewarm = json.loads(
        (
            worktree
            / "docs/data/seed559-fixed-position-feasibility/run-0003/native-startup-prewarm.json"
        ).read_bytes()
    )
    if abs(float(prewarm.get("prewarm_ms", -1)) - 3877.884216) > 1e-6:
        raise ValueError("seed640_seed559_prewarm_unit_or_value_mismatch")
    compiler = shutil.which("g++")
    zstd = shutil.which("zstd")
    if compiler is None or zstd is None:
        raise RuntimeError("seed640_required_compiler_or_zstd_missing")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    free_disk = shutil.disk_usage(output_path.parent).free
    required_disk = registration["resource_budgets"].get(
        "minimum_free_disk_bytes", 2_147_483_648
    )
    if free_disk < required_disk:
        raise RuntimeError("seed640_readiness_free_disk_below_budget")
    report = {
        "schema": "seed640-nonsolving-readiness-v1",
        "status": "passed",
        "experiment_id": EXPERIMENT_ID,
        "seed636_completed_population_authenticated": True,
        "seed639_independent_evidence_authenticated": True,
        "seed559_native_binary_and_tablebase_authenticated": True,
        "native_identities": identities,
        "compiler_version": compiler_version,
        "platform": platform.platform(),
        "zstd_available": True,
        "free_disk_bytes": free_disk,
        "minimum_free_disk_bytes": required_disk,
        "calibration_cohort_sha256": hashlib.sha256(
            cohort_path.read_bytes()
        ).hexdigest(),
        "registered_input_artifacts": observed_inputs,
        "preliminary_independent_rules_compatibility_audit": "reported complete and accepted by independent reviewer before this registration preparation",
        "seed559_historical_prewarm_ms": float(prewarm["prewarm_ms"]),
        "native_process_started": False,
        "production_oracle_queries": 0,
        "research_workload_executed": False,
    }
    _create_only_json(output_path, report)
    return report


def run_calibration(attempt_dir: Path) -> dict[str, Any]:
    """Execute only after owner-merge authorization and lifecycle prelaunch checks."""
    from ml.alphazero_lite.seed640_authorization import authorize_execution

    attempt_dir = attempt_dir.resolve(strict=True)
    worktree = attempt_dir.parents[3]
    registration, registration_path = load_worktree_registration(worktree)
    if (
        registration_path != REGISTRATION_PATH
        or registration["experiment_id"] != EXPERIMENT_ID
    ):
        raise PermissionError("seed640_registration_identity_mismatch")
    source_commit = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    authorization = authorize_execution(worktree / registration_path, source_commit)
    attempt_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    frozen_configuration = attempt_manifest.get("configuration", {})
    frozen_resource_budget = attempt_manifest.get("resource_budget", {})
    registered_resources = registration["resource_budgets"]
    expected_command = [
        sys.executable,
        "-m",
        "ml.alphazero_lite.seed640_exact_oracle_calibration",
        "run",
        "--attempt-dir",
        str(attempt_dir),
    ]
    if (
        attempt_dir.name != "attempt-0001"
        or attempt_manifest.get("source_commit") != source_commit
        or attempt_manifest.get("command") != expected_command
        or attempt_manifest.get("worker_count") != 1
        or attempt_manifest.get("resource_budget", {}).get("wall_time_limit_seconds")
        != WALL_LIMIT_SECONDS
        or frozen_resource_budget.get("minimum_free_disk_bytes")
        != registered_resources["minimum_free_disk_bytes"]
        or frozen_resource_budget.get("additional_limits", {}).get("cpu_time_seconds")
        != registered_resources["cpu_time_limit_seconds"]
        or frozen_resource_budget.get("additional_limits", {}).get(
            "address_space_bytes"
        )
        != registered_resources["process_rss_limit_bytes"]
        or frozen_resource_budget.get("additional_limits", {}).get(
            "output_storage_bytes"
        )
        != registered_resources["output_and_temporary_storage_limit_bytes"]
        or attempt_manifest.get("input_artifacts") != registration["input_artifacts"]
        or attempt_manifest.get("random_seeds") != []
        or attempt_manifest.get("output_paths")
        != ["authorization.json", "calibration-output"]
        or attempt_manifest.get("publication_outputs")
        != ["authorization.json", "calibration-output/results.json"]
        or attempt_manifest.get("device", {}).get("kind") != "cpu"
        or frozen_configuration.get("execution_scope")
        != registration["execution_scope"]
        or frozen_configuration.get("calibration_cohort_sha256")
        != registration["population_identity"]["calibration_cohort_sha256"]
        or frozen_configuration.get("native_sha256")
        != registration["oracle_identity"]["native_sha256"]
        or frozen_configuration.get("tablebase_sha256")
        != registration["oracle_identity"]["tablebase_sha256"]
        or frozen_configuration.get("tablebase_format") != "KVTB1"
        or frozen_configuration.get("compiler")
        != registration["oracle_identity"]["compiler"]
        or frozen_configuration.get("platform")
        != registration["oracle_identity"]["platform"]
        or frozen_configuration.get("exact_objective")
        != registration["oracle_identity"]["objective"]
    ):
        raise PermissionError("seed640_lifecycle_freeze_scope_mismatch")
    _create_only_json(attempt_dir / "authorization.json", authorization)

    budget = registration["resource_budgets"]
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (budget["cpu_time_limit_seconds"], budget["cpu_time_limit_seconds"]),
    )
    resource.setrlimit(
        resource.RLIMIT_AS,
        (budget["process_rss_limit_bytes"], budget["process_rss_limit_bytes"]),
    )
    started = time.perf_counter()
    inputs = registration["input_artifacts"]
    for raw_path, expected in inputs.items():
        if artifact_sha256(Path(raw_path)) != expected:
            raise ValueError(f"seed640_registered_input_mismatch:{raw_path}")

    root = worktree
    evidence = (
        root / "docs/data/seed640-prospective-exact-oracle-feasibility-calibration"
    )
    cohort_path = evidence / "calibration-cohort.json"
    cohort = json.loads(cohort_path.read_bytes())
    states = cohort.get("states")
    if (
        not isinstance(states, list)
        or len(states) != 20
        or hashlib.sha256(cohort_path.read_bytes()).hexdigest()
        != registration["population_identity"]["calibration_cohort_sha256"]
    ):
        raise ValueError("seed640_cohort_size_mismatch")
    selected_manifest_path = (
        root
        / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json"
    )
    selected_verification_path = (
        root
        / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest-verification.json"
    )
    seed639_verification_path = (
        root
        / "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/verification.json"
    )
    selected_manifest = json.loads(selected_manifest_path.read_bytes())
    selected_verification = json.loads(selected_verification_path.read_bytes())
    seed639_verification = json.loads(seed639_verification_path.read_bytes())
    if (
        selected_verification.get("status") != "verified"
        or selected_verification.get("selected_count") != 512
        or selected_verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
        or seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed640_upstream_population_evidence_invalid")
    archive = Path(
        "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.tar.zst"
    )
    if (
        _selection_records(selected_manifest, _read_seed636_population(archive))
        != states
    ):
        raise ValueError("seed640_cohort_reconstruction_mismatch")
    native = Path(
        "/home/alex/Mancala/ai/.tmp/kalah_v1_tablebase_build/kalah_v1_tablebase"
    )
    tablebase = Path("/home/alex/Mancala/ai/.tmp/kalah_v1_21.kvtb")
    source = root / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    oracle_identity = registration["oracle_identity"]
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("registered_g++_compiler_missing")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    if (
        hashlib.sha256(native.read_bytes()).hexdigest() != EXPECTED_NATIVE_SHA256
        or hashlib.sha256(tablebase.read_bytes()).hexdigest()
        != EXPECTED_TABLEBASE_SHA256
        or hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED_SOURCE_SHA256
        or compiler_version != oracle_identity["compiler"]
        or platform.platform() != oracle_identity["platform"]
    ):
        raise ValueError("seed640_native_oracle_identity_mismatch")

    output_dir = attempt_dir / "calibration-output"
    output_dir.mkdir(exist_ok=False)
    build = _build_independent_binary(
        source,
        output_dir / "independent-build/kalah_v1_tablebase",
        oracle_identity["compiler"],
    )
    primary_runtime, primary_rows = _root_tablebase_rows(native, tablebase, states)
    rebuilt_runtime, rebuilt_rows = _root_tablebase_rows(
        output_dir / "independent-build/kalah_v1_tablebase", tablebase, states
    )
    for primary, rebuilt in zip(primary_rows, rebuilt_rows, strict=True):
        if (
            primary["canonical_identity"] != rebuilt["canonical_identity"]
            or primary["action_margins"] != rebuilt["action_margins"]
            or primary["optimal_actions"] != rebuilt["optimal_actions"]
        ):
            raise ValueError("independently_rebuilt_solver_disagreement")

    legal_actions_all_512 = sum(
        len(row["legal_actions"])
        for row in _read_seed636_population(archive)["selection"]["states"]
    )
    root_latencies = sorted(row["query_elapsed_ms"] for row in primary_rows)
    mean_root_query_ms = sum(root_latencies) / len(root_latencies)
    p95_root_query_ms = root_latencies[int((len(root_latencies) - 1) * 0.95)]
    mean_root_actions = sum(len(row["legal_actions"]) for row in states) / len(states)
    # One root request returns every legal action margin. Project 512 such root
    # requests at the sample p95 and add a 25% runtime reserve plus one startup
    # and one tablebase prewarm.
    mean_action_ms = sum(row["per_action_amortized_ms"] for row in primary_rows) / len(
        primary_rows
    )
    projected_full_ms = (
        primary_runtime["process_startup_ms"]
        + primary_runtime["tablebase_prewarm_ms"]
        + 512 * p95_root_query_ms * 1.25
    )
    elapsed_seconds = time.perf_counter() - started
    peak_rss = max(
        primary_runtime["native_peak_rss_bytes"],
        rebuilt_runtime["native_peak_rss_bytes"],
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    result = {
        "schema": "seed640-exact-oracle-calibration-results-v1",
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": attempt_dir.name,
        "authorization": authorization,
        "cohort_sha256": hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        "state_count": len(states),
        "counts_by_stone_bin": {str(stones): 4 for stones in SELECTION_INDICES},
        "primary_solver": primary_runtime,
        "independently_rebuilt_solver": {**rebuilt_runtime, "build": build},
        "results": primary_rows,
        "deterministic_repeated_results": True,
        "independent_solver_agreement": True,
        "total_execution_seconds": elapsed_seconds,
        "peak_rss_bytes": peak_rss,
        "full_512_state_projection": {
            "registered_wall_budget_seconds": WALL_LIMIT_SECONDS,
            "legal_actions_in_population": legal_actions_all_512,
            "sample_mean_root_query_ms": mean_root_query_ms,
            "sample_p95_root_query_ms": p95_root_query_ms,
            "sample_mean_legal_actions_per_root": mean_root_actions,
            "sample_mean_amortized_per_action_ms": mean_action_ms,
            "projection_formula": "startup + prewarm + 512 * sample_p95_root_query * 1.25",
            "projected_wall_seconds": projected_full_ms / 1000.0,
            "within_24_hour_budget": projected_full_ms <= WALL_LIMIT_SECONDS * 1000,
            "memory_projection_bytes": peak_rss,
            "within_memory_budget": peak_rss <= MEMORY_LIMIT_BYTES,
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "compiler": build["compiler"],
        },
        "research_workload_scope": "only the 20 registered states; no other root queried",
    }
    _create_only_json(output_dir / "results.json", result)
    output_bytes = sum(
        path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
    )
    if output_bytes > budget["output_and_temporary_storage_limit_bytes"]:
        raise RuntimeError("calibration_output_exceeds_registered_storage_limit")
    if not result["full_512_state_projection"]["within_24_hour_budget"]:
        raise RuntimeError("projected_512_state_oracle_runtime_exceeds_24_hours")
    if not result["full_512_state_projection"]["within_memory_budget"]:
        raise RuntimeError("calibration_memory_exceeds_registered_limit")
    return result


def freeze_calibration(worktree: Path, spec_path: Path) -> dict[str, str]:
    """Freeze only the registered 20-state attempt from the owner merge commit."""
    from ml.alphazero_lite import experiment_lifecycle
    from ml.alphazero_lite.seed640_authorization import authorize_execution

    worktree = worktree.resolve(strict=True)
    registration, registration_path = load_worktree_registration(worktree)
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed640_freeze_registration_path_invalid")
    source_commit = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    authorization = authorize_execution(worktree / registration_path, source_commit)
    spec = json.loads(spec_path.read_bytes())
    expected_attempt = spec.get("attempt_id")
    expected_dir = worktree / ".experiment/runtime/attempts" / str(expected_attempt)
    expected_command = [
        sys.executable,
        "-m",
        "ml.alphazero_lite.seed640_exact_oracle_calibration",
        "run",
        "--attempt-dir",
        str(expected_dir),
    ]
    configuration = spec.get("configuration", {})
    budgets = registration["resource_budgets"]
    if (
        authorization.get("merge_commit") != source_commit
        or expected_attempt != "attempt-0001"
        or spec.get("command") != expected_command
        or spec.get("input_artifacts") != registration["input_artifacts"]
        or spec.get("random_seeds") != []
        or spec.get("worker_count") != 1
        or spec.get("wall_time_limit_seconds") != budgets["wall_time_limit_seconds"]
        or spec.get("minimum_free_disk_bytes") != budgets["minimum_free_disk_bytes"]
        or spec.get("expected_runtime_seconds", WALL_LIMIT_SECONDS + 1)
        > WALL_LIMIT_SECONDS
        or spec.get("device", {}).get("kind") != "cpu"
        or spec.get("outputs") != ["authorization.json", "calibration-output"]
        or spec.get("publication_outputs")
        != ["authorization.json", "calibration-output/results.json"]
        or configuration.get("calibration_cohort_sha256")
        != registration["population_identity"]["calibration_cohort_sha256"]
        or configuration.get("native_sha256")
        != registration["oracle_identity"]["native_sha256"]
        or configuration.get("tablebase_sha256")
        != registration["oracle_identity"]["tablebase_sha256"]
        or configuration.get("compiler") != registration["oracle_identity"]["compiler"]
        or configuration.get("platform") != registration["oracle_identity"]["platform"]
        or configuration.get("tablebase_format") != "KVTB1"
        or configuration.get("exact_objective")
        != registration["oracle_identity"]["objective"]
        or configuration.get("execution_scope") != registration["execution_scope"]
        or spec.get("additional_resource_limits", {}).get("cpu_time_seconds")
        != budgets["cpu_time_limit_seconds"]
        or spec.get("additional_resource_limits", {}).get("address_space_bytes")
        != budgets["process_rss_limit_bytes"]
        or spec.get("additional_resource_limits", {}).get("output_storage_bytes")
        != budgets["output_and_temporary_storage_limit_bytes"]
    ):
        raise PermissionError("seed640_freeze_spec_differs_from_registration")
    frozen = experiment_lifecycle.freeze_attempt(worktree, **spec)
    return {
        "attempt_dir": str(frozen),
        "manifest_sha256": experiment_lifecycle.sha256_file(frozen / "manifest.json"),
        "authorization": json.dumps(authorization, sort_keys=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    selection = subparsers.add_parser("prepare-selection")
    selection.add_argument("--selected-manifest", type=Path, required=True)
    selection.add_argument("--verification", type=Path, required=True)
    selection.add_argument("--seed639-verification", type=Path, required=True)
    selection.add_argument("--archive", type=Path, required=True)
    selection.add_argument("--archive-manifest", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--attempt-dir", type=Path, required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--worktree", type=Path, required=True)
    freeze.add_argument("--spec", type=Path, required=True)
    readiness = subparsers.add_parser("readiness")
    readiness.add_argument("--worktree", type=Path, required=True)
    readiness.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-selection":
        result = prepare_selection(
            selected_manifest_path=args.selected_manifest,
            verification_path=args.verification,
            seed639_verification_path=args.seed639_verification,
            archive_path=args.archive,
            archive_manifest_path=args.archive_manifest,
            output_path=args.output,
        )
    elif args.command == "freeze":
        result = freeze_calibration(args.worktree, args.spec)
    elif args.command == "run":
        result = run_calibration(args.attempt_dir)
    else:
        result = readiness_check(args.worktree, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
