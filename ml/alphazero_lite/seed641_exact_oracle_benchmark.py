"""Seed 641 complete exact-oracle benchmark.

Readiness and synthetic tests are non-solving. ``run`` is available only after
the registration is owner-merged and launched by experiment_lifecycle.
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

from ml.alphazero_lite.experiment_lifecycle import artifact_sha256
from ml.alphazero_lite.kalah_rules import KalahGame

EXPERIMENT_ID = "seed641-prospective-complete-exact-oracle-benchmark"
REGISTRATION_PATH = f"docs/experiments/{EXPERIMENT_ID}/registration.json"
ATTEMPT_ID = "attempt-0001"
NATIVE_SHA256 = "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48"
TABLEBASE_SHA256 = "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7"
SOURCE_SHA256 = "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956"
FULL_BIN_COUNTS = {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
FULL_ACTION_COUNT = 2003
POPULATION_SIZE = 512
CALIBRATION_OVERLAP_ROOTS = 20
MEMORY_LIMIT_BYTES = 17_179_869_184
WALL_LIMIT_SECONDS = 86_400
CPU_LIMIT_SECONDS = 86_400
ATTEMPT_OUTPUTS = [
    "authorization.json",
    "execution-receipt.json",
    "primary-results.jsonl",
    "rebuilt-results.jsonl",
    "results.json",
    "independent-build/build-receipt.json",
    "independent-build/kalah_v1_tablebase",
]
RESOURCE_TRACKED_OUTPUTS = [
    output for output in ATTEMPT_OUTPUTS if output != "execution-receipt.json"
]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def _append_jsonl_durable(stream: Any, value: Any) -> None:
    stream.write(_json_bytes(value) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def _proc_memory_bytes(pid: int, label: str) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(label):
            return int(line.split()[1]) * 1024
    raise RuntimeError(f"seed641_process_memory_field_missing:{label}")


def _apply_execution_limits(registration: dict[str, Any]) -> None:
    budgets = registration["resource_budgets"]
    memory = budgets["process_rss_limit_bytes"]
    cpu = budgets["cpu_time_limit_seconds"]
    if (
        memory != MEMORY_LIMIT_BYTES
        or cpu != CPU_LIMIT_SECONDS
        or budgets["wall_time_limit_seconds"] != WALL_LIMIT_SECONDS
        or budgets["worker_count"] != 1
        or budgets["execution_concurrency"] != 1
    ):
        raise ValueError("seed641_frozen_resource_budget_invalid")
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    if resource.getrlimit(resource.RLIMIT_AS) != (memory, memory):
        raise RuntimeError("seed641_address_space_limit_not_enforced")
    if resource.getrlimit(resource.RLIMIT_CPU) != (cpu, cpu):
        raise RuntimeError("seed641_cpu_limit_not_enforced")


def _registered_path(inputs: dict[str, str], suffix: str) -> Path:
    paths = [Path(path) for path in inputs if path.endswith(suffix)]
    if len(paths) != 1:
        raise ValueError(f"seed641_registered_path_not_unique:{suffix}")
    return paths[0]


def _population_from_archive(archive_path: Path) -> dict[str, Any]:
    decompressed = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(archive_path)],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(decompressed), mode="r:") as archive:
        member = archive.extractfile("population/population.json")
        if member is None:
            raise ValueError("seed641_population_member_missing")
        raw = member.read()
    if (
        _sha256(raw)
        != "689269182824d86d55261b8c89141bbc578867339cc1adce695f57da2c7fc6fc"
    ):
        raise ValueError("seed641_population_member_hash_mismatch")
    return json.loads(raw)


def _validate_population(
    registration: dict[str, Any], manifest: dict[str, Any], population: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = manifest.get("states")
    population_rows = population.get("selection", {}).get("states")
    expected_inventory = registration["population_identity"][
        "selected_inventory_sha256"
    ]
    if (
        not isinstance(rows, list)
        or not isinstance(population_rows, list)
        or len(rows) != 512
        or len(population_rows) != 512
        or manifest.get("selected_inventory_sha256") != expected_inventory
    ):
        raise ValueError("seed641_population_size_or_inventory_mismatch")

    selected: list[dict[str, Any]] = []
    bin_counts = dict.fromkeys(FULL_BIN_COUNTS, 0)
    seen_canonical: set[str] = set()
    seen_float32: set[str] = set()
    pair_count = 0
    for index, (manifest_row, source_row) in enumerate(
        zip(rows, population_rows, strict=True)
    ):
        if manifest_row.get("i") != index:
            raise ValueError(f"seed641_population_order_invalid:{index}")
        for key in (
            "canonical_identity",
            "production_float32_identity",
            "game_id",
            "opening_index",
            "opening_identity",
            "continuation_ply",
            "active_pit_stones",
        ):
            if manifest_row.get(key) != source_row.get(key):
                raise ValueError(
                    f"seed641_population_provenance_mismatch:{index}:{key}"
                )
        state = source_row.get("state")
        if not isinstance(state, dict) or _sha256(_json_bytes(state)) != source_row.get(
            "canonical_identity"
        ):
            raise ValueError(f"seed641_canonical_state_identity_mismatch:{index}")
        canonical = source_row["canonical_identity"]
        float32 = source_row.get("production_float32_identity")
        if canonical in seen_canonical or float32 in seen_float32:
            raise ValueError(f"seed641_duplicate_state_identity:{index}")
        seen_canonical.add(canonical)
        seen_float32.add(float32)
        game = KalahGame.from_state(state)
        actions = game.possible_moves()
        stones = sum(game.pits)
        if (
            game.over()
            or stones != source_row.get("active_pit_stones")
            or source_row.get("legal_actions") != actions
            or stones not in bin_counts
        ):
            raise ValueError(f"seed641_population_legality_or_bin_mismatch:{index}")
        bin_counts[stones] += 1
        pair_count += len(actions)
        selected.append(
            {
                "population_index": index,
                "active_pit_stones": stones,
                "canonical_identity": canonical,
                "production_float32_identity": float32,
                "game_id": source_row["game_id"],
                "opening_index": source_row["opening_index"],
                "opening_identity": source_row["opening_identity"],
                "continuation_ply": source_row["continuation_ply"],
                "side_to_move": game.current_player,
                "legal_actions": actions,
                "state": state,
            }
        )
    if bin_counts != FULL_BIN_COUNTS or pair_count != FULL_ACTION_COUNT:
        raise ValueError("seed641_population_quota_or_action_count_mismatch")
    return selected


def _check_upstream_evidence(
    worktree: Path, registration: dict[str, Any]
) -> dict[str, Any]:
    inputs = registration["input_artifacts"]
    for raw, expected in inputs.items():
        actual = artifact_sha256(Path(raw))
        if actual != expected:
            raise ValueError(f"seed641_registered_input_mismatch:{raw}")

    manifest_path = _registered_path(inputs, "/selected-state-manifest.json")
    verification_path = _registered_path(
        inputs, "/selected-state-manifest-verification.json"
    )
    manifest = json.loads(manifest_path.read_bytes())
    verification = json.loads(verification_path.read_bytes())
    archive_path = _registered_path(
        inputs, "seed636-prospective-population--attempt-0001.tar.zst"
    )
    archive_sidecar_path = _registered_path(
        inputs, "seed636-prospective-population--attempt-0001.archive-manifest.json"
    )
    archive_sidecar = json.loads(archive_sidecar_path.read_bytes())
    if (
        verification.get("status") != "verified"
        or verification.get("selected_count") != 512
        or verification.get("manifest_sha256") != _sha256(manifest_path.read_bytes())
        or verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
        or manifest.get("archive_sha256") != _sha256(archive_path.read_bytes())
        or manifest.get("archive_manifest_sha256")
        != _sha256(archive_sidecar_path.read_bytes())
        or archive_sidecar.get("archive_sha256") != manifest.get("archive_sha256")
    ):
        raise ValueError("seed641_seed636_verification_invalid")

    seed639 = json.loads(_registered_path(inputs, "/verification.json").read_bytes())
    subset = json.loads(
        _registered_path(inputs, "/diagnostic-subset.json").read_bytes()
    )
    if (
        seed639.get("passed") is not True
        or seed639.get("states_verified") != 512
        or seed639.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
        or subset.get("available") is not True
        or subset.get("selected_count") != 64
    ):
        raise ValueError("seed641_seed639_evidence_invalid")

    calibration_dir = _registered_path(
        inputs, "seed640-prospective-exact-oracle-feasibility-calibration/attempt-0001"
    )
    calibration = json.loads((calibration_dir / "results.json").read_bytes())
    calibration_verification = json.loads(
        (calibration_dir / "independent-verification.json").read_bytes()
    )
    calibration_auth = json.loads((calibration_dir / "authorization.json").read_bytes())
    if (
        calibration.get("state_count") != 20
        or calibration["independently_rebuilt_solver"].get("legal_action_queries") != 82
        or calibration_verification.get("status") != "passed"
        or calibration_verification.get("legal_action_margin_maps_verified") != 20
        or calibration_verification.get(
            "deterministic_results_and_optimal_ties_verified"
        )
        is not True
        or calibration_auth.get("registration_pr_authorization", {}).get("merged_by")
        != "useruby"
    ):
        raise ValueError("seed641_seed640_calibration_evidence_invalid")

    native = _registered_path(inputs, "/kalah_v1_tablebase_build/kalah_v1_tablebase")
    tablebase = _registered_path(inputs, "/kalah_v1_21.kvtb")
    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    if (
        _sha256(native.read_bytes()) != NATIVE_SHA256
        or _sha256(tablebase.read_bytes()) != TABLEBASE_SHA256
        or _sha256(source.read_bytes()) != SOURCE_SHA256
    ):
        raise ValueError("seed641_native_or_tablebase_identity_mismatch")

    population = _population_from_archive(archive_path)
    selected = _validate_population(registration, manifest, population)
    return {
        "manifest": manifest,
        "population": selected,
        "seed639_subset": subset,
        "seed640_results": calibration,
        "native": native,
        "tablebase": tablebase,
        "input_artifacts_verified": True,
        "legal_action_pairs": FULL_ACTION_COUNT,
    }


def readiness_check(worktree: Path, output_path: Path) -> dict[str, Any]:
    """Authenticate inputs, legality, environment, and independent build without queries."""
    from ml.alphazero_lite.experiment_lifecycle import load_worktree_registration

    registration, path = load_worktree_registration(worktree)
    if path != REGISTRATION_PATH:
        raise ValueError("seed641_registration_path_invalid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for key, expected in registration["execution_environment"].items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"seed641_execution_environment_mismatch:{key}")
    for relative, expected in registration["protocol_documents"].items():
        if _sha256((worktree / relative).read_bytes()) != expected:
            raise ValueError(f"seed641_protocol_document_hash_mismatch:{relative}")
    authenticated = _check_upstream_evidence(worktree, registration)
    build_audit_path = (
        worktree
        / "docs/data/seed641-prospective-complete-exact-oracle-benchmark/independent-build-audit-v2.json"
    )
    build_audit = json.loads(build_audit_path.read_bytes())
    build_binary = Path(build_audit["binary_path"])
    if (
        build_audit.get("build_result") != "passed"
        or build_audit.get("binary_sha256") != NATIVE_SHA256
        or build_audit.get("probe_started") is not False
        or build_audit.get("tablebase_opened") is not False
        or build_audit.get("production_queries") != 0
        or _sha256(build_binary.read_bytes()) != NATIVE_SHA256
    ):
        raise ValueError("seed641_non_solving_independent_build_audit_invalid")
    runtime = registration["runtime_identity"]
    if (
        sys.executable != runtime["python_executable"]
        or platform.python_version() != runtime["python_version"]
        or platform.platform() != runtime["platform"]
    ):
        raise RuntimeError("seed641_python_or_platform_identity_mismatch")
    for path_key, version_key, argv in (
        ("compiler_path", "compiler_version", ["--version"]),
        ("git_path", "git_version", ["--version"]),
        ("zstd_path", "zstd_version", ["--version"]),
        ("gh_path", "gh_version", ["--version"]),
    ):
        executable = runtime[path_key]
        output = subprocess.run(
            [executable, *argv], check=True, capture_output=True, text=True
        ).stdout
        version = output.splitlines()[0] if path_key != "git_path" else output.strip()
        if version != runtime[version_key]:
            raise RuntimeError(f"seed641_runtime_version_mismatch:{path_key}")
    if (
        shutil.disk_usage(output_path.parent).free
        < registration["resource_budgets"]["minimum_free_disk_bytes"]
    ):
        raise RuntimeError("seed641_free_disk_below_registered_minimum")
    report = {
        "schema": "seed641-nonsolving-readiness-v1",
        "status": "passed",
        "experiment_id": EXPERIMENT_ID,
        "seed636_rows_authenticated": len(authenticated["population"]),
        "seed636_legal_action_pairs": authenticated["legal_action_pairs"],
        "seed636_stone_bin_counts": {str(k): v for k, v in FULL_BIN_COUNTS.items()},
        "seed639_primary_and_frozen_high_tv_subset_authenticated": True,
        "seed639_subset_count": authenticated["seed639_subset"]["selected_count"],
        "seed640_calibration_authenticated": True,
        "seed640_calibration_action_margins": 82,
        "runtime_identity": runtime,
        "free_disk_bytes": shutil.disk_usage(output_path.parent).free,
        "native_process_started": False,
        "production_oracle_queries": 0,
    }
    _write_json_exclusive(output_path, report)
    return report


def record_independent_build(worktree: Path, output_path: Path) -> dict[str, Any]:
    """Build the exact historical native binary without starting it."""
    from ml.alphazero_lite.experiment_lifecycle import load_worktree_registration

    registration, path = load_worktree_registration(worktree)
    if path != REGISTRATION_PATH:
        raise ValueError("seed641_build_registration_invalid")
    compiler = registration["runtime_identity"]["compiler_path"]
    repository = worktree.resolve(strict=True).parents[1]
    output = repository / ".tmp/seed641-independent-build-v2/kalah_v1_tablebase"
    output.parent.mkdir(parents=True, exist_ok=False)
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "native/kalah_v1_tablebase/kalah_v1_tablebase.cc",
        "-o",
        str(output),
    ]
    built = subprocess.run(command, cwd=worktree, check=True, capture_output=True)
    del built
    digest = _sha256(output.read_bytes())
    record = {
        "schema": "seed641-independent-build-v1",
        "build_result": "passed" if digest == NATIVE_SHA256 else "failed",
        "command": command,
        "binary_path": str(output),
        "binary_sha256": digest,
        "expected_sha256": NATIVE_SHA256,
        "probe_started": False,
        "tablebase_opened": False,
        "production_queries": 0,
    }
    _write_json_exclusive(output_path, record)
    if digest != NATIVE_SHA256:
        raise ValueError("seed641_independent_build_hash_mismatch")
    return record


def build_freeze_spec(worktree: Path) -> dict[str, Any]:
    from ml.alphazero_lite.experiment_lifecycle import load_worktree_registration

    registration, path = load_worktree_registration(worktree)
    if path != REGISTRATION_PATH:
        raise ValueError("seed641_freeze_registration_invalid")
    inputs = registration["input_artifacts"]
    runtime = registration["runtime_identity"]
    for executable_key, version_key, args in (
        ("compiler_path", "compiler_version", ["--version"]),
        ("git_path", "git_version", ["--version"]),
        ("zstd_path", "zstd_version", ["--version"]),
        ("gh_path", "gh_version", ["--version"]),
    ):
        output = subprocess.run(
            [runtime[executable_key], *args], check=True, capture_output=True, text=True
        ).stdout
        observed = (
            output.splitlines()[0] if executable_key != "git_path" else output.strip()
        )
        if observed != runtime[version_key]:
            raise RuntimeError(f"seed641_runtime_mismatch:{executable_key}")
    attempt_dir = worktree / ".experiment/runtime/attempts" / ATTEMPT_ID
    return {
        "attempt_id": ATTEMPT_ID,
        "command": [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed641_exact_oracle_benchmark",
            "run",
            "--attempt-dir",
            str(attempt_dir),
        ],
        "configuration": {
            "execution_scope": registration["execution_scope"],
            "selected_inventory_sha256": registration["population_identity"][
                "selected_inventory_sha256"
            ],
            "seed639_subset_sha256": inputs[
                str(_registered_path(inputs, "/diagnostic-subset.json"))
            ],
            "seed640_attempt_sha256": inputs[
                str(
                    _registered_path(
                        inputs,
                        "seed640-prospective-exact-oracle-feasibility-calibration/attempt-0001",
                    )
                )
            ],
            "native_sha256": NATIVE_SHA256,
            "tablebase_sha256": TABLEBASE_SHA256,
            "compiler": runtime["compiler_version"],
            "platform": runtime["platform"],
            "worker_count": 1,
        },
        "runtime_versions": runtime,
        "device": {
            "kind": "cpu",
            "architecture": platform.machine(),
            "platform": platform.platform(),
        },
        "worker_count": 1,
        "expected_runtime_seconds": registration["resource_budgets"][
            "expected_runtime_seconds"
        ],
        "wall_time_limit_seconds": WALL_LIMIT_SECONDS,
        "minimum_free_disk_bytes": registration["resource_budgets"][
            "minimum_free_disk_bytes"
        ],
        "additional_resource_limits": {
            "cpu_time_seconds": registration["resource_budgets"][
                "cpu_time_limit_seconds"
            ],
            "address_space_bytes": MEMORY_LIMIT_BYTES,
            "output_storage_bytes": registration["resource_budgets"][
                "output_and_temporary_storage_limit_bytes"
            ],
        },
        "outputs": ATTEMPT_OUTPUTS,
        "publication_outputs": [
            "authorization.json",
            "execution-receipt.json",
            "results.json",
        ],
        "input_artifacts": registration["input_artifacts"],
        "random_seeds": [],
        "environment": registration["execution_environment"],
    }


def _action_labels(margins: dict[int, int]) -> dict[str, Any]:
    if not margins or any(type(value) is not int for value in margins.values()):
        raise ValueError("seed641_margins_must_be_nonempty_exact_integers")
    best = max(margins.values())
    return {
        "best_margin": best,
        "optimal_actions": sorted(
            action for action, value in margins.items() if value == best
        ),
        "action_regrets": {
            str(action): best - value for action, value in sorted(margins.items())
        },
        "action_wdl": {
            str(action): "win" if value > 0 else "draw" if value == 0 else "loss"
            for action, value in sorted(margins.items())
        },
    }


def _load_authorized_attempt(
    attempt_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ml.alphazero_lite import experiment_lifecycle
    from ml.alphazero_lite.seed641_authorization import (
        authorize_execution,
        validate_attempt,
    )

    manifest_path = attempt_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    worktree = Path(manifest["worktree_path"]).resolve(strict=True)
    registration, registration_path = experiment_lifecycle.load_worktree_registration(
        worktree
    )
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed641_attempt_registration_invalid")
    auth = authorize_execution(worktree / registration_path, manifest["source_commit"])
    validate_attempt(attempt_dir, purpose="execute")
    return registration, auth


def _run_benchmark(attempt_dir: Path) -> dict[str, Any]:
    """Execute the registered 512-root workload; caller must be lifecycle run."""
    started_monotonic = time.monotonic()
    attempt_dir = attempt_dir.resolve(strict=True)
    if attempt_dir.name != ATTEMPT_ID:
        raise PermissionError("seed641_attempt_identity_invalid")
    from ml.alphazero_lite.experiment_lifecycle import load_worktree_registration

    preliminary_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    worktree = Path(preliminary_manifest["worktree_path"]).resolve(strict=True)
    registration, _registration_path = load_worktree_registration(worktree)
    _apply_execution_limits(registration)
    resource_before_self = resource.getrusage(resource.RUSAGE_SELF)
    resource_before_children = resource.getrusage(resource.RUSAGE_CHILDREN)
    registration, authorization = _load_authorized_attempt(attempt_dir)
    authenticated = _check_upstream_evidence(worktree, registration)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    output_dir = attempt_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    started_path = attempt_dir / "started.json"
    started = json.loads(started_path.read_bytes())
    execution_authorization = {
        "schema": "seed641-execution-authorization-v1",
        "registration_pr_authorization": authorization,
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": ATTEMPT_ID,
        "registration_path": REGISTRATION_PATH,
        "registration_sha256": authorization["registration_sha256"],
        "source_commit": manifest["source_commit"],
        "source_tree": manifest["execution_source_identity"],
        "worktree_path": str(worktree),
        "lifecycle_start_receipt_sha256": _sha256(started_path.read_bytes()),
        "lifecycle_start_receipt": started,
    }
    _write_json_exclusive(attempt_dir / "authorization.json", execution_authorization)
    primary_path = output_dir / "primary-results.jsonl"
    rebuilt_path = output_dir / "rebuilt-results.jsonl"
    primary_rows: list[dict[str, Any]] = []
    rebuilt_rows: list[dict[str, Any]] = []
    peak_rss_bytes = 0
    output_dir.joinpath("independent-build").mkdir()
    independent_binary = output_dir / "independent-build/kalah_v1_tablebase"
    compiler = registration["runtime_identity"]["compiler_path"]
    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    build_started = time.monotonic()
    build_command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(source),
        "-o",
        str(independent_binary),
    ]
    subprocess.run(build_command, check=True, capture_output=True)
    if _sha256(independent_binary.read_bytes()) != NATIVE_SHA256:
        raise ValueError("seed641_execution_independent_build_mismatch")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    _write_json_exclusive(
        output_dir / "independent-build/build-receipt.json",
        {
            "schema": "seed641-execution-independent-build-v1",
            "command": build_command,
            "compiler_path": compiler,
            "compiler_version": compiler_version,
            "source_sha256": _sha256(source.read_bytes()),
            "binary_sha256": _sha256(independent_binary.read_bytes()),
            "build_elapsed_seconds": time.monotonic() - build_started,
            "production_queries_before_build_receipt": 0,
        },
    )

    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    for binary, destination, rows in (
        (authenticated["native"], primary_path, primary_rows),
        (independent_binary, rebuilt_path, rebuilt_rows),
    ):
        with destination.open("xb") as stream:
            with NativeExactRootTablebase(binary, authenticated["tablebase"]) as oracle:
                oracle.warm()
                native_pid = oracle.process.pid
                for item in authenticated["population"]:
                    game = KalahGame.from_state(item["state"])
                    margin_map = oracle.root_action_margins(
                        game, perspective_player=game.current_player
                    )
                    if set(margin_map) != set(item["legal_actions"]):
                        raise ValueError(
                            f"seed641_legal_action_coverage_failure:{item['population_index']}"
                        )
                    labels = _action_labels(margin_map)
                    native_peak = _proc_memory_bytes(native_pid, "VmHWM:")
                    supervisor_peak = _proc_memory_bytes(os.getpid(), "VmHWM:")
                    peak_rss_bytes = max(peak_rss_bytes, native_peak + supervisor_peak)
                    row = {
                        **item,
                        "action_margins": {
                            str(k): margin_map[k] for k in sorted(margin_map)
                        },
                        **labels,
                        "margin_perspective": "root_side_to_move",
                        "complete_legal_action_coverage": True,
                        "native_peak_rss_bytes": native_peak,
                        "combined_peak_rss_bytes": native_peak + supervisor_peak,
                    }
                    _append_jsonl_durable(stream, row)
                    rows.append(row)

    for primary, rebuilt in zip(primary_rows, rebuilt_rows, strict=True):
        if (
            primary["population_index"] != rebuilt["population_index"]
            or primary["canonical_identity"] != rebuilt["canonical_identity"]
            or primary["action_margins"] != rebuilt["action_margins"]
            or primary["optimal_actions"] != rebuilt["optimal_actions"]
        ):
            raise ValueError(
                f"seed641_independent_margin_mismatch:{primary['population_index']}"
            )

    calibration_by_identity = {
        row["canonical_identity"]: row
        for row in authenticated["seed640_results"]["results"]
    }
    overlap_count = 0
    for row in primary_rows:
        old = calibration_by_identity.get(row["canonical_identity"])
        if old is not None:
            overlap_count += 1
            if (
                old["action_margins"] != row["action_margins"]
                or old["optimal_actions"] != row["optimal_actions"]
            ):
                raise ValueError(
                    f"seed641_seed640_overlap_mismatch:{row['population_index']}"
                )
    if overlap_count != CALIBRATION_OVERLAP_ROOTS:
        raise ValueError("seed641_seed640_overlap_coverage_invalid")

    elapsed = time.monotonic() - started_monotonic
    resource_after_self = resource.getrusage(resource.RUSAGE_SELF)
    resource_after_children = resource.getrusage(resource.RUSAGE_CHILDREN)
    action_count = sum(len(row["legal_actions"]) for row in primary_rows)
    if (
        len(primary_rows) != POPULATION_SIZE
        or len(rebuilt_rows) != POPULATION_SIZE
        or action_count != FULL_ACTION_COUNT
    ):
        raise ValueError("seed641_population_or_action_coverage_incomplete")
    budget = registration["resource_budgets"]
    result = {
        "schema": "seed641-exact-oracle-benchmark-results-v1",
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": ATTEMPT_ID,
        "source_commit": authorization["merge_commit"],
        "selected_inventory_sha256": registration["population_identity"][
            "selected_inventory_sha256"
        ],
        "native_sha256": NATIVE_SHA256,
        "tablebase_sha256": TABLEBASE_SHA256,
        "independent_rebuild_sha256": _sha256(independent_binary.read_bytes()),
        "state_count": POPULATION_SIZE,
        "legal_action_margin_count": action_count,
        "stone_bin_counts": {str(k): v for k, v in FULL_BIN_COUNTS.items()},
        "seed640_overlap_roots_verified": overlap_count,
        "primary_sha256": _sha256(primary_path.read_bytes()),
        "rebuilt_sha256": _sha256(rebuilt_path.read_bytes()),
        "independent_solver_agreement": True,
        "complete_coverage": True,
        "elapsed_seconds": elapsed,
        "cpu_seconds": (
            resource_after_self.ru_utime
            + resource_after_self.ru_stime
            - resource_before_self.ru_utime
            - resource_before_self.ru_stime
            + resource_after_children.ru_utime
            + resource_after_children.ru_stime
            - resource_before_children.ru_utime
            - resource_before_children.ru_stime
        ),
        "peak_rss_bytes": peak_rss_bytes,
        "python_process_peak_rss_bytes": resource_after_self.ru_maxrss * 1024,
        "wall_budget_seconds": WALL_LIMIT_SECONDS,
        "rss_limit_bytes": MEMORY_LIMIT_BYTES,
        "output_storage_limit_bytes": registration["resource_budgets"][
            "output_and_temporary_storage_limit_bytes"
        ],
    }
    result["output_storage_limit_bytes"] = budget[
        "output_and_temporary_storage_limit_bytes"
    ]
    result["output_storage_bytes"] = 0
    for _ in range(4):
        summary_bytes = len(
            (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
        )
        output_bytes = (
            sum(
                (output_dir / path).stat().st_size
                for path in RESOURCE_TRACKED_OUTPUTS
                if path != "results.json"
            )
            + summary_bytes
        )
        if result["output_storage_bytes"] == output_bytes:
            break
        result["output_storage_bytes"] = output_bytes
    _write_json_exclusive(output_dir / "results.json", result)
    output_bytes = sum(
        (output_dir / path).stat().st_size for path in RESOURCE_TRACKED_OUTPUTS
    )
    if output_bytes != result["output_storage_bytes"]:
        raise RuntimeError("seed641_output_storage_measurement_inconsistent")
    if elapsed > WALL_LIMIT_SECONDS or result["peak_rss_bytes"] > MEMORY_LIMIT_BYTES:
        raise RuntimeError("seed641_registered_resource_limit_exceeded")
    if (
        result["cpu_seconds"] > budget["cpu_time_limit_seconds"]
        or output_bytes > budget["output_and_temporary_storage_limit_bytes"]
    ):
        raise RuntimeError("seed641_registered_cpu_or_storage_limit_exceeded")
    return result


def run_benchmark(attempt_dir: Path) -> dict[str, Any]:
    """Execute once and preserve a create-only success or failure receipt."""
    attempt_dir = attempt_dir.resolve(strict=True)
    try:
        result = _run_benchmark(attempt_dir)
    except BaseException as error:
        _write_json_exclusive(
            attempt_dir / "execution-receipt.json",
            {
                "schema": "seed641-execution-receipt-v1",
                "status": "failed",
                "attempt_id": attempt_dir.name,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "partial_primary_records": sum(
                    1 for _ in (attempt_dir / "primary-results.jsonl").open()
                )
                if (attempt_dir / "primary-results.jsonl").is_file()
                else 0,
                "partial_rebuilt_records": sum(
                    1 for _ in (attempt_dir / "rebuilt-results.jsonl").open()
                )
                if (attempt_dir / "rebuilt-results.jsonl").is_file()
                else 0,
                "failure_time_unix": time.time(),
            },
        )
        raise
    receipt = {
        "schema": "seed641-execution-receipt-v1",
        "status": "completed",
        "attempt_id": attempt_dir.name,
        "state_count": result["state_count"],
        "legal_action_margin_count": result["legal_action_margin_count"],
        "elapsed_seconds": result["elapsed_seconds"],
        "cpu_seconds": result["cpu_seconds"],
        "peak_rss_bytes": result["peak_rss_bytes"],
        "output_storage_bytes": result["output_storage_bytes"],
    }
    receipt_base_bytes = sum(
        (attempt_dir / path).stat().st_size for path in RESOURCE_TRACKED_OUTPUTS
    )
    for _ in range(4):
        receipt_bytes = len(
            (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
        )
        total_bytes = receipt_base_bytes + receipt_bytes
        if receipt["output_storage_bytes"] == total_bytes:
            break
        receipt["output_storage_bytes"] = total_bytes
    if receipt["output_storage_bytes"] > result["output_storage_limit_bytes"]:
        _write_json_exclusive(
            attempt_dir / "execution-receipt.json",
            {
                **receipt,
                "status": "failed",
                "error_message": "seed641_total_output_storage_limit_exceeded",
            },
        )
        raise RuntimeError("seed641_total_output_storage_limit_exceeded")
    _write_json_exclusive(attempt_dir / "execution-receipt.json", receipt)
    return result


def freeze_benchmark(worktree: Path, spec_path: Path) -> dict[str, Any]:
    from ml.alphazero_lite import experiment_lifecycle
    from ml.alphazero_lite.seed641_authorization import authorize_execution

    worktree = worktree.resolve(strict=True)
    registration, registration_path = experiment_lifecycle.load_worktree_registration(
        worktree
    )
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed641_freeze_registration_path_invalid")
    source = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    auth = authorize_execution(worktree / registration_path, source)
    expected = build_freeze_spec(worktree)
    expected["configuration"]["registration_pr_authorization"] = auth
    spec = json.loads(spec_path.read_bytes())
    if "registration_pr_authorization" not in spec.get("configuration", {}):
        spec.setdefault("configuration", {})["registration_pr_authorization"] = auth
    if auth["merge_commit"] != source or spec != expected:
        raise PermissionError(
            "seed641_freeze_spec_does_not_match_authorized_registration"
        )
    frozen = experiment_lifecycle.freeze_attempt(worktree, **spec)
    return {
        "attempt_dir": str(frozen),
        "manifest_sha256": experiment_lifecycle.sha256_file(frozen / "manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ready = sub.add_parser("readiness")
    ready.add_argument("--worktree", type=Path, required=True)
    ready.add_argument("--output", type=Path, required=True)
    build = sub.add_parser("record-independent-build")
    build.add_argument("--worktree", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--worktree", type=Path, required=True)
    freeze.add_argument("--spec", type=Path, required=True)
    spec = sub.add_parser("prepare-freeze-spec")
    spec.add_argument("--worktree", type=Path, required=True)
    spec.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "readiness":
        result = readiness_check(args.worktree, args.output)
    elif args.command == "record-independent-build":
        result = record_independent_build(args.worktree, args.output)
    elif args.command == "prepare-freeze-spec":
        result = build_freeze_spec(args.worktree)
        _write_json_exclusive(args.output, result)
    elif args.command == "freeze":
        result = freeze_benchmark(args.worktree, args.spec)
    else:
        result = run_benchmark(args.attempt_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
