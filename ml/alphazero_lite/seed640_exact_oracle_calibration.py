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
from datetime import datetime, timezone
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
LIFECYCLE_OUTPUTS = [
    "authorization.json",
    "calibration-output/results.json",
    "calibration-output/primary-results.jsonl",
    "calibration-output/rebuilt-results.jsonl",
    "calibration-output/independent-build/kalah_v1_tablebase",
]
LIFECYCLE_PUBLICATION_OUTPUTS = [
    "authorization.json",
    "calibration-output/results.json",
    "calibration-output/primary-results.jsonl",
    "calibration-output/rebuilt-results.jsonl",
]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _registered_path(input_artifacts: dict[str, str], suffix: str) -> Path:
    matches = [Path(path) for path in input_artifacts if path.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"seed640_registered_input_path_not_unique:{suffix}")
    return matches[0]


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
    binary: Path,
    tablebase: Path,
    states: list[dict[str, Any]],
    record_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    rows = []
    process_startup_ms = 0.0
    prewarm_ms = 0.0
    high_water = 0
    oracle = None
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with record_path.open("xb") as records_stream:
        started = time.perf_counter()
        try:
            oracle = NativeExactRootTablebase(binary, tablebase)
            process_startup_ms = (time.perf_counter() - started) * 1000.0
            records_stream.write(
                (
                    json.dumps(
                        {
                            "record_type": "process_started",
                            "process_startup_ms": process_startup_ms,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode()
            )
            records_stream.flush()
            os.fsync(records_stream.fileno())
            prewarm_start = time.perf_counter()
            oracle.warm()
            prewarm_ms = (time.perf_counter() - prewarm_start) * 1000.0
            process = oracle.process
            high_water = _proc_high_water_bytes(process.pid)
            combined_high_water = high_water + _proc_resident_bytes(os.getpid())
            records_stream.write(
                (
                    json.dumps(
                        {
                            "record_type": "tablebase_prewarmed",
                            "tablebase_prewarm_ms": prewarm_ms,
                            "native_peak_rss_bytes": high_water,
                            "combined_peak_rss_bytes": combined_high_water,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode()
            )
            records_stream.flush()
            os.fsync(records_stream.fileno())
            for item in states:
                game = KalahGame.from_state(item["state"])
                query_start = time.perf_counter()
                try:
                    margins = oracle.root_action_margins(
                        game, perspective_player=game.current_player
                    )
                except BaseException as error:
                    elapsed_ms = (time.perf_counter() - query_start) * 1000.0
                    records_stream.write(
                        (
                            json.dumps(
                                {
                                    "record_type": "query_failure",
                                    "population_index": item["population_index"],
                                    "canonical_identity": item["canonical_identity"],
                                    "query_elapsed_ms": elapsed_ms,
                                    "error_type": type(error).__name__,
                                    "error_message": str(error),
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode()
                    )
                    records_stream.flush()
                    os.fsync(records_stream.fileno())
                    raise
                query_ms = (time.perf_counter() - query_start) * 1000.0
                high_water = max(high_water, _proc_high_water_bytes(process.pid))
                combined_high_water = max(
                    combined_high_water,
                    high_water + _proc_resident_bytes(os.getpid()),
                )
                margin_values_are_exact_ints = all(
                    type(value) is int for value in margins.values()
                )
                row = {
                    "record_type": "root_action_margins",
                    "population_index": item["population_index"],
                    "canonical_identity": item["canonical_identity"],
                    "active_pit_stones": item["active_pit_stones"],
                    "legal_actions": item["legal_actions"],
                    "action_margins": {str(k): margins[k] for k in sorted(margins)},
                    "optimal_actions": _optimal_actions(margins)
                    if margins and margin_values_are_exact_ints
                    else [],
                    "best_margin": max(margins.values())
                    if margins and margin_values_are_exact_ints
                    else None,
                    "query_elapsed_ms": query_ms,
                    "per_action_amortized_ms": query_ms / len(margins)
                    if margins
                    else None,
                    "complete_legal_action_coverage": set(margins)
                    == set(game.possible_moves()),
                    "all_margins_integer": margin_values_are_exact_ints,
                    "native_peak_rss_bytes": high_water,
                    "combined_peak_rss_bytes": combined_high_water,
                }
                rows.append(row)
                records_stream.write(
                    (
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                    ).encode()
                )
                records_stream.flush()
                os.fsync(records_stream.fileno())
                _validate_margins(game, margins)
        finally:
            if oracle is not None:
                oracle.close()
    return (
        {
            "process_startup_ms": process_startup_ms,
            "tablebase_prewarm_ms": prewarm_ms,
            "native_peak_rss_bytes": high_water,
            "combined_peak_rss_bytes": combined_high_water,
            "native_queries": len(rows),
            "legal_action_queries": sum(len(row["legal_actions"]) for row in rows),
        },
        rows,
    )


def _proc_resident_bytes(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("supervisor_resident_memory_unavailable")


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
    native = _registered_path(
        registration["input_artifacts"], "/kalah_v1_tablebase_build/kalah_v1_tablebase"
    )
    tablebase = _registered_path(registration["input_artifacts"], "/kalah_v1_21.kvtb")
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
    runtime_identity = registration["runtime_identity"]
    compiler = shutil.which("g++")
    zstd = shutil.which("zstd")
    git = shutil.which("git")
    gh = shutil.which("gh")
    if compiler is None or zstd is None or git is None or gh is None:
        raise RuntimeError("seed640_registered_runtime_executable_missing")
    zstd_version = subprocess.run(
        [zstd, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    git_version = subprocess.run(
        [git, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    gh_version = subprocess.run(
        [gh, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    if (
        compiler != runtime_identity["compiler_path"]
        or zstd != runtime_identity["zstd_path"]
        or zstd_version != runtime_identity["zstd_version"]
        or git != runtime_identity["git_path"]
        or git_version != runtime_identity["git_version"]
        or gh != runtime_identity["gh_path"]
        or gh_version != runtime_identity["gh_version"]
        or sys.executable != runtime_identity["python_executable"]
        or platform.python_version() != runtime_identity["python_version"]
        or platform.platform() != runtime_identity["platform"]
    ):
        raise RuntimeError("seed640_registered_runtime_identity_mismatch")
    for required_path in (
        sys.executable,
        compiler,
        zstd,
        git,
        gh,
        str(native),
        str(tablebase),
    ):
        if not Path(required_path).is_file() or not os.access(required_path, os.X_OK):
            if required_path == str(tablebase):
                if not Path(required_path).is_file():
                    raise RuntimeError(
                        f"seed640_required_input_missing:{required_path}"
                    )
            else:
                raise RuntimeError(
                    f"seed640_required_executable_missing:{required_path}"
                )
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    build_audit_path = (
        worktree / registration["population_identity"]["independent_build_audit_path"]
    )
    build_audit = json.loads(build_audit_path.read_bytes())
    build_output = Path(build_audit["binary_path"])
    expected_build_command = [
        runtime_identity["compiler_path"],
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "native/kalah_v1_tablebase/kalah_v1_tablebase.cc",
        "-o",
        ".experiment/runtime/preparation/seed640-independent-build/kalah_v1_tablebase-audit",
    ]
    if (
        build_audit.get("build_result") != "passed"
        or build_audit.get("exit_status") != 0
        or build_audit.get("command") != expected_build_command
        or build_audit.get("working_directory") != str(worktree)
        or build_audit.get("source_sha256") != EXPECTED_SOURCE_SHA256
        or build_audit.get("binary_path")
        != str(
            worktree
            / ".experiment/runtime/preparation/seed640-independent-build/kalah_v1_tablebase-audit"
        )
        or build_audit.get("binary_sha256") != EXPECTED_NATIVE_SHA256
        or hashlib.sha256(build_output.read_bytes()).hexdigest()
        != EXPECTED_NATIVE_SHA256
        or build_audit.get("compiler") != runtime_identity["compiler_version"]
        or build_audit.get("compiler_path") != runtime_identity["compiler_path"]
        or build_audit.get("probe_started") is not False
        or build_audit.get("tablebase_opened") is not False
        or build_audit.get("production_queries") != 0
        or hashlib.sha256(build_audit_path.read_bytes()).hexdigest()
        != registration["population_identity"]["independent_build_audit_sha256"]
    ):
        raise ValueError("seed640_independent_build_audit_invalid")
    freeze_spec_path = (
        worktree / registration["population_identity"]["freeze_spec_template_path"]
    )
    recorded_freeze_spec = json.loads(freeze_spec_path.read_bytes())
    expected_freeze_spec = build_freeze_spec(worktree)
    if recorded_freeze_spec != expected_freeze_spec:
        raise ValueError("seed640_freeze_spec_template_mismatch")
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
        "zstd_version": zstd_version,
        "git_version": git_version,
        "gh_version": gh_version,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "zstd_available": True,
        "free_disk_bytes": free_disk,
        "minimum_free_disk_bytes": required_disk,
        "calibration_cohort_sha256": hashlib.sha256(
            cohort_path.read_bytes()
        ).hexdigest(),
        "freeze_spec_template_sha256": hashlib.sha256(
            freeze_spec_path.read_bytes()
        ).hexdigest(),
        "independent_build_audit_sha256": hashlib.sha256(
            build_audit_path.read_bytes()
        ).hexdigest(),
        "freeze_spec_template_validated": True,
        "lifecycle_environment_validated": registration["execution_environment"],
        "required_executables": {
            "python": sys.executable,
            "compiler": compiler,
            "zstd": zstd,
            "git": git,
            "gh": gh,
            "historical_native_probe": str(native),
            "tier21_tablebase": str(tablebase),
        },
        "registered_input_artifacts": observed_inputs,
        "preliminary_independent_rules_compatibility_audit": "reported complete and accepted by independent reviewer before this registration preparation",
        "seed559_historical_prewarm_ms": float(prewarm["prewarm_ms"]),
        "native_process_started": False,
        "production_oracle_queries": 0,
        "research_workload_executed": False,
    }
    _create_only_json(output_path, report)
    return report


def record_independent_build(worktree: Path, output_path: Path) -> dict[str, Any]:
    """Independently build/authenticate the executable without launching it."""
    worktree = worktree.resolve(strict=True)
    registration, registration_path = load_worktree_registration(worktree)
    if registration_path != REGISTRATION_PATH:
        raise ValueError("seed640_build_audit_registration_path_invalid")
    compiler = shutil.which("g++")
    if (
        compiler is None
        or compiler != registration["runtime_identity"]["compiler_path"]
    ):
        raise ValueError("seed640_build_audit_compiler_path_mismatch")
    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    relative_binary = Path(
        ".experiment/runtime/preparation/seed640-independent-build/kalah_v1_tablebase-audit"
    )
    binary = worktree / relative_binary
    if binary.exists() or binary.is_symlink():
        raise FileExistsError("seed640_independent_build_output_already_exists")
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "native/kalah_v1_tablebase/kalah_v1_tablebase.cc",
        "-o",
        relative_binary.as_posix(),
    ]
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=worktree, check=True, capture_output=True)
    binary_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    failure_reasons = []
    if source_digest != EXPECTED_SOURCE_SHA256:
        failure_reasons.append("registered_source_sha256_mismatch")
    if binary_digest != EXPECTED_NATIVE_SHA256:
        failure_reasons.append("rebuilt_binary_sha256_differs_from_historical_probe")
    if compiler_version != registration["runtime_identity"]["compiler_version"]:
        failure_reasons.append("registered_compiler_version_mismatch")
    report = {
        "schema": "seed640-independent-native-build-v1",
        "build_result": "passed" if not failure_reasons else "failed",
        "failure_reasons": failure_reasons,
        "exit_status": 0,
        "compiler_path": compiler,
        "compiler": compiler_version,
        "command": command,
        "working_directory": str(worktree),
        "source_path": str(source),
        "source_sha256": source_digest,
        "binary_path": str(binary),
        "binary_sha256": binary_digest,
        "expected_binary_sha256": EXPECTED_NATIVE_SHA256,
        "build_recipe": registration["oracle_identity"]["build_recipe"],
        "probe_started": False,
        "tablebase_opened": False,
        "production_queries": 0,
    }
    _create_only_json(output_path, report)
    if report["build_result"] != "passed":
        raise ValueError("seed640_independent_native_build_hash_or_compiler_mismatch")
    return report


def build_freeze_spec(worktree: Path) -> dict[str, Any]:
    """Build the exact post-merge lifecycle freeze configuration."""
    worktree = worktree.resolve(strict=True)
    registration, registration_path = load_worktree_registration(worktree)
    if registration_path != REGISTRATION_PATH:
        raise ValueError("seed640_freeze_template_registration_path_invalid")
    compiler = shutil.which("g++")
    zstd = shutil.which("zstd")
    git = shutil.which("git")
    gh = shutil.which("gh")
    if compiler is None or zstd is None or git is None or gh is None:
        raise RuntimeError("seed640_freeze_template_executable_missing")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    zstd_version = subprocess.run(
        [zstd, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    git_version = subprocess.run(
        [git, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    gh_version = subprocess.run(
        [gh, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    runtime = registration["runtime_identity"]
    if (
        sys.executable != runtime["python_executable"]
        or platform.python_version() != runtime["python_version"]
        or compiler != runtime["compiler_path"]
        or compiler_version != runtime["compiler_version"]
        or zstd != runtime["zstd_path"]
        or platform.platform() != runtime["platform"]
        or git != runtime["git_path"]
        or git_version != runtime["git_version"]
        or gh != runtime["gh_path"]
        or gh_version != runtime["gh_version"]
    ):
        raise ValueError("seed640_freeze_template_runtime_identity_mismatch")
    attempt_id = "attempt-0001"
    attempt_dir = worktree / ".experiment/runtime/attempts" / attempt_id
    return {
        "attempt_id": attempt_id,
        "command": [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed640_exact_oracle_calibration",
            "run",
            "--attempt-dir",
            str(attempt_dir),
        ],
        "configuration": {
            "execution_scope": registration["execution_scope"],
            "calibration_cohort_sha256": registration["population_identity"][
                "calibration_cohort_sha256"
            ],
            "native_sha256": registration["oracle_identity"]["native_sha256"],
            "tablebase_sha256": registration["oracle_identity"]["tablebase_sha256"],
            "tablebase_format": registration["oracle_identity"]["tablebase_format"],
            "compiler": compiler_version,
            "platform": platform.platform(),
            "exact_objective": registration["oracle_identity"]["objective"],
            "execution_environment": registration["execution_environment"],
        },
        "runtime_versions": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "git_path": git,
            "git_version": git_version,
            "gh_path": gh,
            "gh_version": gh_version,
            "compiler_path": compiler,
            "compiler": compiler_version,
            "zstd_path": zstd,
            "zstd_version": zstd_version,
        },
        "device": {
            "kind": "cpu",
            "architecture": platform.machine(),
            "platform": platform.platform(),
        },
        "worker_count": registration["resource_budgets"]["worker_count"],
        "expected_runtime_seconds": registration["resource_budgets"][
            "expected_runtime_seconds"
        ],
        "wall_time_limit_seconds": registration["resource_budgets"][
            "wall_time_limit_seconds"
        ],
        "minimum_free_disk_bytes": registration["resource_budgets"][
            "minimum_free_disk_bytes"
        ],
        "outputs": LIFECYCLE_OUTPUTS,
        "input_artifacts": registration["input_artifacts"],
        "random_seeds": registration["random_seeds"],
        "additional_resource_limits": {
            "cpu_time_seconds": registration["resource_budgets"][
                "cpu_time_limit_seconds"
            ],
            "address_space_bytes": registration["resource_budgets"][
                "process_rss_limit_bytes"
            ],
            "output_storage_bytes": registration["resource_budgets"][
                "output_and_temporary_storage_limit_bytes"
            ],
        },
        "publication_outputs": LIFECYCLE_PUBLICATION_OUTPUTS,
        "environment": registration["execution_environment"],
    }


def run_calibration(attempt_dir: Path) -> dict[str, Any]:
    """Execute only after owner-merge authorization and lifecycle prelaunch checks."""
    from ml.alphazero_lite.seed640_authorization import validate_attempt

    attempt_dir = attempt_dir.resolve(strict=True)
    binding = validate_attempt(attempt_dir, purpose="execute")
    registration = load_worktree_registration(attempt_dir.parents[3])[0]
    authorization = binding["execution_binding"]
    _create_only_json(attempt_dir / "authorization.json", authorization)

    try:
        return _execute_authorized_calibration(attempt_dir, registration, authorization)
    except BaseException as error:
        evidence = attempt_dir / "calibration-output"
        _create_only_json(
            attempt_dir / "failure.json",
            {
                "schema": "seed640-calibration-failure-v1",
                "experiment_id": EXPERIMENT_ID,
                "attempt_id": attempt_dir.name,
                "source_commit": binding["manifest"]["source_commit"],
                "authorization": authorization,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "primary_records_completed": _jsonl_count(
                    evidence / "primary-results.jsonl", "root_action_margins"
                ),
                "rebuilt_records_completed": _jsonl_count(
                    evidence / "rebuilt-results.jsonl", "root_action_margins"
                ),
                "primary_process_started": _jsonl_count(
                    evidence / "primary-results.jsonl", "process_started"
                )
                > 0,
                "primary_tablebase_prewarm_completed": _jsonl_count(
                    evidence / "primary-results.jsonl", "tablebase_prewarmed"
                )
                > 0,
                "production_state_queries_completed": _jsonl_count(
                    evidence / "primary-results.jsonl", "root_action_margins"
                ),
            },
        )
        raise


def _jsonl_count(path: Path, record_type: str) -> int:
    if not path.is_file():
        return 0
    return sum(
        json.loads(line).get("record_type") == record_type
        for line in path.read_text().splitlines()
        if line.strip()
    )


def _execute_authorized_calibration(
    attempt_dir: Path,
    registration: dict[str, Any],
    authorization: dict[str, Any],
) -> dict[str, Any]:
    root = attempt_dir.parents[3]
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
    self_usage_before = resource.getrusage(resource.RUSAGE_SELF)
    child_usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    inputs = registration["input_artifacts"]
    for raw_path, expected in inputs.items():
        if artifact_sha256(Path(raw_path)) != expected:
            raise ValueError(f"seed640_registered_input_mismatch:{raw_path}")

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
    archive = _registered_path(
        registration["input_artifacts"],
        "seed636-prospective-population--attempt-0001.tar.zst",
    )
    source_population = _read_seed636_population(archive)
    if _selection_records(selected_manifest, source_population) != states:
        raise ValueError("seed640_cohort_reconstruction_mismatch")
    legal_actions_all_512 = sum(
        len(row["legal_actions"]) for row in source_population["selection"]["states"]
    )
    if (
        legal_actions_all_512
        != registration["population_identity"]["full_population_legal_action_pairs"]
    ):
        raise ValueError("seed640_full_population_action_inventory_mismatch")
    native = _registered_path(
        registration["input_artifacts"], "/kalah_v1_tablebase_build/kalah_v1_tablebase"
    )
    tablebase = _registered_path(registration["input_artifacts"], "/kalah_v1_21.kvtb")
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
    primary_runtime, primary_rows = _root_tablebase_rows(
        native,
        tablebase,
        states,
        output_dir / "primary-results.jsonl",
    )
    rebuilt_runtime, rebuilt_rows = _root_tablebase_rows(
        output_dir / "independent-build/kalah_v1_tablebase",
        tablebase,
        states,
        output_dir / "rebuilt-results.jsonl",
    )
    for primary, rebuilt in zip(primary_rows, rebuilt_rows, strict=True):
        if (
            primary["canonical_identity"] != rebuilt["canonical_identity"]
            or primary["action_margins"] != rebuilt["action_margins"]
            or primary["optimal_actions"] != rebuilt["optimal_actions"]
        ):
            raise ValueError("independently_rebuilt_solver_disagreement")

    root_latencies = sorted(row["query_elapsed_ms"] for row in primary_rows)
    mean_root_query_ms = sum(root_latencies) / len(root_latencies)
    median_root_query_ms = root_latencies[(len(root_latencies) - 1) // 2]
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
        + 512 * p95_root_query_ms
    ) * 1.25
    elapsed_seconds = time.perf_counter() - started
    self_usage_after = resource.getrusage(resource.RUSAGE_SELF)
    child_usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    supervisor_peak_rss_bytes = self_usage_after.ru_maxrss * 1024
    peak_rss = max(
        primary_runtime["combined_peak_rss_bytes"],
        rebuilt_runtime["combined_peak_rss_bytes"],
        supervisor_peak_rss_bytes
        + max(
            primary_runtime["native_peak_rss_bytes"],
            rebuilt_runtime["native_peak_rss_bytes"],
        ),
    )
    cpu_seconds = (
        self_usage_after.ru_utime
        + self_usage_after.ru_stime
        - self_usage_before.ru_utime
        - self_usage_before.ru_stime
        + child_usage_after.ru_utime
        + child_usage_after.ru_stime
        - child_usage_before.ru_utime
        - child_usage_before.ru_stime
    )
    pre_summary_paths = [
        attempt_dir / "authorization.json",
        output_dir / "primary-results.jsonl",
        output_dir / "rebuilt-results.jsonl",
        output_dir / "independent-build/kalah_v1_tablebase",
    ]
    pre_summary_output_bytes = sum(path.stat().st_size for path in pre_summary_paths)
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
        "resource_measurements": {
            "cpu_seconds": cpu_seconds,
            "supervisor_peak_rss_bytes": supervisor_peak_rss_bytes,
            "primary_native_peak_rss_bytes": primary_runtime["native_peak_rss_bytes"],
            "rebuilt_native_peak_rss_bytes": rebuilt_runtime["native_peak_rss_bytes"],
            "primary_combined_peak_rss_bytes": primary_runtime[
                "combined_peak_rss_bytes"
            ],
            "rebuilt_combined_peak_rss_bytes": rebuilt_runtime[
                "combined_peak_rss_bytes"
            ],
            "measured_peak_rss_bytes": peak_rss,
            "pre_summary_output_bytes": pre_summary_output_bytes,
            "within_registered_cpu_limit": cpu_seconds
            <= budget["cpu_time_limit_seconds"],
        },
        "full_512_state_projection": {
            "registered_wall_budget_seconds": WALL_LIMIT_SECONDS,
            "registered_legal_state_action_pairs": 2003,
            "legal_actions_in_population": legal_actions_all_512,
            "sample_mean_root_query_ms": mean_root_query_ms,
            "sample_median_root_query_ms": median_root_query_ms,
            "sample_p95_root_query_ms": p95_root_query_ms,
            "sample_mean_legal_actions_per_root": mean_root_actions,
            "sample_mean_amortized_per_action_ms": mean_action_ms,
            "projection_formula": "(startup + prewarm + 512 * sample_p95_root_query) * 1.25",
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
    output_bytes = (
        sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
        + (attempt_dir / "authorization.json").stat().st_size
    )
    if output_bytes > budget["output_and_temporary_storage_limit_bytes"]:
        raise RuntimeError("calibration_output_exceeds_registered_storage_limit")
    if not result["full_512_state_projection"]["within_24_hour_budget"]:
        raise RuntimeError("projected_512_state_oracle_runtime_exceeds_24_hours")
    if not result["full_512_state_projection"]["within_memory_budget"]:
        raise RuntimeError("calibration_memory_exceeds_registered_limit")
    if not result["resource_measurements"]["within_registered_cpu_limit"]:
        raise RuntimeError("calibration_cpu_time_exceeds_registered_limit")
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
    expected_spec = build_freeze_spec(worktree)
    expected_spec["configuration"]["registration_pr_authorization"] = authorization
    if "registration_pr_authorization" not in spec.get("configuration", {}):
        spec.setdefault("configuration", {})["registration_pr_authorization"] = (
            authorization
        )
    if authorization.get("merge_commit") != source_commit or spec != expected_spec:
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
    freeze_spec = subparsers.add_parser("prepare-freeze-spec")
    freeze_spec.add_argument("--worktree", type=Path, required=True)
    freeze_spec.add_argument("--output", type=Path, required=True)
    build_audit = subparsers.add_parser("record-independent-build")
    build_audit.add_argument("--worktree", type=Path, required=True)
    build_audit.add_argument("--output", type=Path, required=True)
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
    elif args.command == "prepare-freeze-spec":
        result = build_freeze_spec(args.worktree)
        _create_only_json(args.output, result)
    elif args.command == "record-independent-build":
        result = record_independent_build(args.worktree, args.output)
    else:
        result = readiness_check(args.worktree, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
