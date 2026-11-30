"""Independent physical-copy verifier for Seed 641."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import signal
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.experiment_lifecycle import artifact_sha256
from ml.alphazero_lite.seed641_authorization import validate_attempt

ACTION_COUNT = 2003
POPULATION_SIZE = 512
CALIBRATION_OVERLAP_ROOTS = 20
CALIBRATION_ACTION_MAPS_VERIFIED = 20
BIN_COUNTS = {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102}
EXPECTED_BINARY_SHA256 = (
    "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48"
)
EXPECTED_SOURCE_SHA256 = (
    "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956"
)
NATIVE_SOURCE_RELATIVE_PATH = Path("native/kalah_v1_tablebase/kalah_v1_tablebase.cc")
MEMORY_LIMIT_BYTES = 17_179_869_184
WALL_LIMIT_SECONDS = 86_400
CPU_LIMIT_SECONDS = 86_400


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _rss_bytes(pid: int, label: str) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(label):
            return int(line.split()[1]) * 1024
    raise RuntimeError(f"seed641_verifier_process_memory_missing:{label}")


def _tree_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _artifact_hash(path: Path) -> str:
    return artifact_sha256(path)


def _verification_source_identity(repository: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tree = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD^{tree}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {"commit": commit, "tree": tree, "clean": not dirty}


def _build_physical_copy(
    *, source_copy: Path, physical_copy_root: Path, output: Path, compiler: str
) -> tuple[list[str], str]:
    """Build authenticated copied source under its original relative filename."""
    if source_copy.is_symlink() or not source_copy.is_file():
        raise ValueError("seed641_physical_source_copy_invalid")
    source_sha256 = _sha(source_copy.read_bytes())
    if source_sha256 != EXPECTED_SOURCE_SHA256:
        raise ValueError("seed641_verifier_source_identity_mismatch")

    build_source = physical_copy_root / NATIVE_SOURCE_RELATIVE_PATH
    build_source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_copy, build_source)
    if build_source.is_symlink() or _sha(build_source.read_bytes()) != source_sha256:
        raise ValueError("seed641_physical_build_source_copy_mismatch")

    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        NATIVE_SOURCE_RELATIVE_PATH.as_posix(),
        "-o",
        str(output),
    ]
    subprocess.run(command, cwd=physical_copy_root, check=True, capture_output=True)
    return command, source_sha256


def _copy_inputs(registration: dict[str, Any], copy_root: Path) -> dict[str, Path]:
    copy_root.mkdir(parents=True, exist_ok=False)
    physical: dict[str, Path] = {}
    for index, (raw_path, expected) in enumerate(
        registration["input_artifacts"].items()
    ):
        source = Path(raw_path)
        destination = copy_root / f"input-{index:02d}-{source.name}"
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=False)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if destination.is_symlink() or _artifact_hash(destination) != expected:
            raise ValueError(f"seed641_physical_input_copy_hash_mismatch:{source}")
        physical[raw_path] = destination
    return physical


def _find(physical: dict[str, Path], suffix: str) -> Path:
    matches = [
        copied for original, copied in physical.items() if original.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed641_physical_copy_path_not_unique:{suffix}")
    return matches[0]


def _population_from_archive(archive_path: Path) -> dict[str, Any]:
    decoded = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(archive_path)], check=True, capture_output=True
    ).stdout
    import io

    with tarfile.open(fileobj=io.BytesIO(decoded), mode="r:") as archive:
        member = archive.extractfile("population/population.json")
        if member is None:
            raise ValueError("seed641_physical_population_member_missing")
        raw = member.read()
        if (
            _sha(raw)
            != "689269182824d86d55261b8c89141bbc578867339cc1adce695f57da2c7fc6fc"
        ):
            raise ValueError("seed641_physical_population_member_hash_mismatch")
        return json.loads(raw)


def _derive_action_labels(margins: dict[int, int]) -> dict[str, Any]:
    if not margins or any(type(value) is not int for value in margins.values()):
        raise ValueError("seed641_exact_margin_map_invalid")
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


def _validate_row(row: dict[str, Any], source: dict[str, Any], index: int) -> None:
    game = KalahGame.from_state(source["state"])
    legal = game.possible_moves()
    if (
        row.get("population_index") != index
        or row.get("canonical_identity") != source.get("canonical_identity")
        or row.get("production_float32_identity")
        != source.get("production_float32_identity")
        or row.get("game_id") != source.get("game_id")
        or row.get("opening_index") != source.get("opening_index")
        or row.get("opening_identity") != source.get("opening_identity")
        or row.get("continuation_ply") != source.get("continuation_ply")
        or row.get("active_pit_stones") != source.get("active_pit_stones")
        or row.get("side_to_move") != source.get("state", {}).get("current_player")
        or row.get("margin_perspective") != "root_side_to_move"
        or row.get("state") != source.get("state")
        or row.get("legal_actions") != legal
        or row.get("complete_legal_action_coverage") is not True
    ):
        raise ValueError(f"seed641_output_identity_or_legality_mismatch:{index}")
    margin_obj = row.get("action_margins")
    if not isinstance(margin_obj, dict) or set(margin_obj) != {
        str(action) for action in legal
    }:
        raise ValueError(f"seed641_output_action_coverage_mismatch:{index}")
    margins = {int(action): value for action, value in margin_obj.items()}
    labels = _derive_action_labels(margins)
    if any(row.get(key) != value for key, value in labels.items()):
        raise ValueError(f"seed641_output_regret_wdl_or_tie_mismatch:{index}")


def _finite_nonnegative(value: Any, label: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"seed641_resource_receipt_invalid:{label}")
    return float(value)


def _validate_primary_resource_receipts(
    *,
    attempt_dir: Path,
    registration: dict[str, Any],
    result_summary: dict[str, Any],
    execution_receipt: dict[str, Any],
    primary: list[dict[str, Any]],
    rebuilt: list[dict[str, Any]],
    output_copies: dict[str, Path],
) -> dict[str, Any]:
    terminal = json.loads((attempt_dir / "completed.json").read_bytes())
    budgets = registration["resource_budgets"]
    domain_elapsed = _finite_nonnegative(
        result_summary.get("elapsed_seconds"), "domain_elapsed_seconds"
    )
    lifecycle_elapsed = _finite_nonnegative(
        terminal.get("elapsed_seconds"), "lifecycle_elapsed_seconds"
    )
    domain_cpu = _finite_nonnegative(
        result_summary.get("cpu_seconds"), "domain_cpu_seconds"
    )
    usage = terminal.get("resource_usage_delta", {})
    if (
        usage.get("max_rss_scope")
        != "supervisor_children_high_water_including_prior_children"
    ):
        raise ValueError("seed641_lifecycle_rss_scope_receipt_invalid")
    lifecycle_cpu = _finite_nonnegative(
        usage.get("user_cpu_seconds"), "lifecycle_user_cpu_seconds"
    ) + _finite_nonnegative(
        usage.get("system_cpu_seconds"), "lifecycle_system_cpu_seconds"
    )
    domain_peak = _finite_nonnegative(
        result_summary.get("peak_rss_bytes"), "domain_peak_rss_bytes"
    )
    lifecycle_rss_units = _finite_nonnegative(
        usage.get("max_rss_platform_units"), "lifecycle_peak_rss_units"
    )
    lifecycle_peak = lifecycle_rss_units * 1024
    domain_storage = _finite_nonnegative(
        result_summary.get("output_storage_bytes"), "domain_output_storage_bytes"
    )
    receipt_storage = _finite_nonnegative(
        execution_receipt.get("output_storage_bytes"), "receipt_output_storage_bytes"
    )
    free_disk = terminal.get("free_disk_bytes_before")
    if type(free_disk) is not int or free_disk < budgets["minimum_free_disk_bytes"]:
        raise ValueError("seed641_lifecycle_free_disk_receipt_invalid")
    if terminal.get("status") != "completed" or terminal.get("exit_status") != 0:
        raise ValueError("seed641_lifecycle_terminal_receipt_invalid")
    if execution_receipt.get("status") != "completed":
        raise ValueError("seed641_execution_resource_receipt_invalid")
    if (
        execution_receipt.get("state_count") != result_summary.get("state_count")
        or execution_receipt.get("legal_action_margin_count")
        != result_summary.get("legal_action_margin_count")
        or execution_receipt.get("elapsed_seconds")
        != result_summary.get("elapsed_seconds")
        or execution_receipt.get("cpu_seconds") != result_summary.get("cpu_seconds")
        or execution_receipt.get("peak_rss_bytes")
        != result_summary.get("peak_rss_bytes")
    ):
        raise ValueError("seed641_execution_receipt_binding_invalid")
    if lifecycle_elapsed + 1e-6 < domain_elapsed:
        raise ValueError("seed641_elapsed_measurements_disagree")
    per_pass_peaks = []
    for label, rows in (("primary", primary), ("rebuilt", rebuilt)):
        pass_peak = 0.0
        for index, row in enumerate(rows):
            native_peak = _finite_nonnegative(
                row.get("native_peak_rss_bytes"), f"{label}_native_peak_{index}"
            )
            combined_peak = _finite_nonnegative(
                row.get("combined_peak_rss_bytes"), f"{label}_combined_peak_{index}"
            )
            if combined_peak < native_peak:
                raise ValueError(f"seed641_resource_row_peak_invalid:{label}:{index}")
            pass_peak = max(pass_peak, combined_peak)
        per_pass_peaks.append(pass_peak)
    reconstructed_peak = max(per_pass_peaks, default=0.0)
    if reconstructed_peak != domain_peak:
        raise ValueError("seed641_peak_rss_measurements_disagree")

    output_path_names = (
        "authorization.json",
        "execution-receipt.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
    )
    reconstructed_storage = sum(
        output_copies[name].stat().st_size for name in output_path_names
    )
    reconstructed_domain_storage = (
        reconstructed_storage - output_copies["execution-receipt.json"].stat().st_size
    )
    if (
        receipt_storage != reconstructed_storage
        or domain_storage != reconstructed_domain_storage
    ):
        raise ValueError("seed641_storage_measurements_disagree")

    cpu_limit = budgets["cpu_time_limit_seconds"]
    rss_limit = budgets["process_rss_limit_bytes"]
    storage_limit = budgets["output_and_temporary_storage_limit_bytes"]
    wall_limit = budgets["wall_time_limit_seconds"]
    if (
        domain_elapsed > wall_limit
        or lifecycle_elapsed > wall_limit
        or domain_cpu > cpu_limit
        or lifecycle_cpu > cpu_limit
        or domain_peak > rss_limit
        or lifecycle_peak > rss_limit
        or receipt_storage > storage_limit
    ):
        raise ValueError("seed641_primary_resource_acceptance_limit_failed")
    return {
        "domain_elapsed_seconds": domain_elapsed,
        "lifecycle_elapsed_seconds": lifecycle_elapsed,
        "domain_cpu_seconds": domain_cpu,
        "lifecycle_cpu_seconds": lifecycle_cpu,
        "domain_peak_rss_bytes": int(domain_peak),
        "lifecycle_peak_rss_bytes": int(lifecycle_peak),
        "domain_output_storage_bytes": int(domain_storage),
        "lifecycle_output_storage_bytes": int(receipt_storage),
        "registered_wall_limit_seconds": wall_limit,
        "registered_cpu_limit_seconds": cpu_limit,
        "registered_rss_limit_bytes": rss_limit,
        "registered_storage_limit_bytes": storage_limit,
    }


def verify(
    attempt_dir: Path,
    *,
    output_path: Path,
    physical_copy_root: Path,
    recovery_authorization: Path | None = None,
) -> dict[str, Any]:
    total_started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    execution_source_commit = manifest.get("source_commit")
    verification_root = Path(__file__).resolve().parents[2]
    verification_source = _verification_source_identity(verification_root)
    verification_recovery = None
    if (
        verification_source["commit"] != execution_source_commit
        or verification_source["tree"] != manifest.get("execution_source_identity")
        or not verification_source["clean"]
    ):
        if recovery_authorization is None:
            raise PermissionError(
                "seed641_verification_recovery_authorization_required"
            )
        from ml.alphazero_lite.seed641_verification_recovery import (
            authorize_verification_recovery,
        )

        verification_recovery = authorize_verification_recovery(
            recovery_authorization,
            attempt_dir,
            verifier_root=verification_root,
        )
    elif recovery_authorization is not None:
        raise PermissionError("seed641_verification_recovery_not_required")
    resource.setrlimit(
        resource.RLIMIT_AS,
        (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES),
    )
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (CPU_LIMIT_SECONDS, CPU_LIMIT_SECONDS),
    )
    binding = validate_attempt(attempt_dir, purpose="verify")
    registration = binding["registration"]
    cpu_limit = registration["resource_budgets"]["cpu_time_limit_seconds"]
    if cpu_limit != CPU_LIMIT_SECONDS:
        raise ValueError("seed641_verifier_cpu_budget_binding_invalid")
    if (
        shutil.disk_usage(physical_copy_root.parent).free
        < registration["resource_budgets"]["minimum_free_disk_bytes"]
    ):
        raise RuntimeError("seed641_verifier_free_disk_below_registered_minimum")
    physical = _copy_inputs(registration, physical_copy_root)
    storage_limit = registration["resource_budgets"][
        "output_and_temporary_storage_limit_bytes"
    ]
    if _tree_bytes(physical_copy_root) > storage_limit:
        raise RuntimeError("seed641_verifier_physical_copy_storage_limit_exceeded")
    manifest_path = _find(physical, "/selected-state-manifest.json")
    verification_path = _find(physical, "/selected-state-manifest-verification.json")
    archive_manifest_path = _find(
        physical, "seed636-prospective-population--attempt-0001.archive-manifest.json"
    )
    archive_path = _find(
        physical, "seed636-prospective-population--attempt-0001.tar.zst"
    )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    archive_manifest = json.loads(archive_manifest_path.read_bytes())
    seed636_verification = json.loads(verification_path.read_bytes())
    if (
        _sha(manifest_bytes)
        != registration["population_identity"]["selected_state_manifest_sha256"]
        or manifest.get("archive_sha256") != _sha(archive_path.read_bytes())
        or manifest.get("archive_manifest_sha256")
        != _sha(archive_manifest_path.read_bytes())
        or archive_manifest.get("archive_sha256") != manifest.get("archive_sha256")
        or seed636_verification.get("status") != "verified"
        or seed636_verification.get("selected_count") != 512
        or seed636_verification.get("manifest_sha256") != _sha(manifest_bytes)
        or seed636_verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed641_physical_seed636_archive_binding_invalid")
    population_archive = archive_path
    population = _population_from_archive(population_archive)["selection"]["states"]
    seed639_verification = json.loads(
        _find(physical, "/verification.json").read_bytes()
    )
    seed639_subset = json.loads(_find(physical, "/diagnostic-subset.json").read_bytes())
    if (
        seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_subset.get("available") is not True
        or seed639_subset.get("selected_count") != 64
    ):
        raise ValueError("seed641_physical_seed639_evidence_invalid")
    if (
        len(population) != POPULATION_SIZE
        or len(manifest.get("states", [])) != POPULATION_SIZE
    ):
        raise ValueError("seed641_physical_population_size_invalid")
    source_rows = []
    quotas = dict.fromkeys(BIN_COUNTS, 0)
    action_pairs = 0
    for index, row in enumerate(population):
        manifest_row = manifest["states"][index]
        for key in (
            "i",
            "canonical_identity",
            "production_float32_identity",
            "active_pit_stones",
            "game_id",
            "opening_index",
            "opening_identity",
            "continuation_ply",
        ):
            observed = index if key == "i" else row.get(key)
            if observed != manifest_row.get(key):
                raise ValueError(
                    f"seed641_physical_manifest_binding_mismatch:{index}:{key}"
                )
        state = row["state"]
        if _sha(_canonical(state)) != row["canonical_identity"]:
            raise ValueError(f"seed641_physical_canonical_hash_mismatch:{index}")
        game = KalahGame.from_state(state)
        legal = game.possible_moves()
        if row.get("legal_actions") != legal or sum(game.pits) != row.get(
            "active_pit_stones"
        ):
            raise ValueError(f"seed641_physical_rules_mismatch:{index}")
        quotas[str(sum(game.pits))] += 1
        action_pairs += len(legal)
        source_rows.append(row)
    if quotas != BIN_COUNTS or action_pairs != ACTION_COUNT:
        raise ValueError("seed641_physical_quota_or_action_count_invalid")

    attempt_dir = attempt_dir.resolve(strict=True)
    output_copies: dict[str, Path] = {}
    output_names = (
        "authorization.json",
        "execution-receipt.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
    )
    for name in output_names:
        source_output = attempt_dir / name
        destination = physical_copy_root / f"physical-output-{name.replace('/', '-')}"
        shutil.copy2(source_output, destination)
        if _sha(destination.read_bytes()) != _sha(source_output.read_bytes()):
            raise ValueError(f"seed641_physical_output_copy_mismatch:{name}")
        output_copies[name] = destination
    primary = [
        json.loads(line)
        for line in output_copies["primary-results.jsonl"].read_text().splitlines()
    ]
    rebuilt = [
        json.loads(line)
        for line in output_copies["rebuilt-results.jsonl"].read_text().splitlines()
    ]
    if len(primary) != POPULATION_SIZE or len(rebuilt) != POPULATION_SIZE:
        raise ValueError("seed641_persisted_record_count_invalid")
    result_summary = json.loads(output_copies["results.json"].read_bytes())
    execution_receipt = json.loads(output_copies["execution-receipt.json"].read_bytes())
    build_receipt = json.loads(
        output_copies["independent-build/build-receipt.json"].read_bytes()
    )
    if (
        result_summary.get("state_count") != POPULATION_SIZE
        or result_summary.get("legal_action_margin_count") != ACTION_COUNT
        or result_summary.get("experiment_id") != registration["experiment_id"]
        or result_summary.get("source_commit")
        != binding["authorization"]["merge_commit"]
        or result_summary.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
        or result_summary.get("stone_bin_counts") != BIN_COUNTS
        or result_summary.get("primary_sha256")
        != _sha(output_copies["primary-results.jsonl"].read_bytes())
        or result_summary.get("rebuilt_sha256")
        != _sha(output_copies["rebuilt-results.jsonl"].read_bytes())
        or execution_receipt.get("status") != "completed"
        or execution_receipt.get("state_count") != POPULATION_SIZE
        or execution_receipt.get("legal_action_margin_count") != ACTION_COUNT
        or build_receipt.get("binary_sha256") != EXPECTED_BINARY_SHA256
        or build_receipt.get("source_sha256") != EXPECTED_SOURCE_SHA256
        or build_receipt.get("production_queries_before_build_receipt") != 0
        or result_summary.get("output_storage_bytes")
        > registration["resource_budgets"]["output_and_temporary_storage_limit_bytes"]
    ):
        raise ValueError("seed641_result_summary_binding_invalid")
    for i, source in enumerate(source_rows):
        _validate_row(primary[i], source, i)
        _validate_row(rebuilt[i], source, i)
        if primary[i]["action_margins"] != rebuilt[i]["action_margins"]:
            raise ValueError(f"seed641_persisted_solver_disagreement:{i}")
    resource_verification = _validate_primary_resource_receipts(
        attempt_dir=attempt_dir,
        registration=registration,
        result_summary=result_summary,
        execution_receipt=execution_receipt,
        primary=primary,
        rebuilt=rebuilt,
        output_copies=output_copies,
    )

    # Rebuild from the copied registered C++ source, then query every state.
    source_copy = _find(physical, "/kalah_v1_tablebase.cc")
    rebuilt_binary = physical_copy_root / "independently-rebuilt-kalah-v1-tablebase"
    compiler = registration["runtime_identity"]["compiler_path"]
    independent_build_command, independent_source_sha256 = _build_physical_copy(
        source_copy=source_copy,
        physical_copy_root=physical_copy_root,
        output=rebuilt_binary,
        compiler=compiler,
    )
    if _sha(rebuilt_binary.read_bytes()) != EXPECTED_BINARY_SHA256:
        raise ValueError("seed641_verifier_independent_binary_identity_mismatch")
    tablebase_copy = _find(physical, "/kalah_v1_21.kvtb")

    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    peak_rss_bytes = 0
    with NativeExactRootTablebase(rebuilt_binary, tablebase_copy) as oracle:
        oracle.warm()
        native_pid = oracle.process.pid
        for index, (source_row, primary_row) in enumerate(
            zip(source_rows, primary, strict=True)
        ):
            game = KalahGame.from_state(source_row["state"])
            actual = oracle.root_action_margins(
                game, perspective_player=game.current_player
            )
            actual_map = {str(action): actual[action] for action in sorted(actual)}
            peak_rss_bytes = max(
                peak_rss_bytes,
                _rss_bytes(native_pid, "VmHWM:") + _rss_bytes(os.getpid(), "VmHWM:"),
            )
            if actual_map != primary_row["action_margins"]:
                raise ValueError(f"seed641_independent_oracle_margin_mismatch:{index}")

    calibration_dir = _find(
        physical,
        "seed640-prospective-exact-oracle-feasibility-calibration/attempt-0001",
    )
    calibration = json.loads((calibration_dir / "results.json").read_bytes())
    calibration_verification = json.loads(
        (calibration_dir / "independent-verification.json").read_bytes()
    )
    calibration_authorization = json.loads(
        (calibration_dir / "authorization.json").read_bytes()
    )
    if (
        calibration_verification.get("status") != "passed"
        or calibration_verification.get("legal_action_margin_maps_verified")
        != CALIBRATION_ACTION_MAPS_VERIFIED
        or calibration_authorization.get("registration_pr_authorization", {}).get(
            "merged_by"
        )
        != "useruby"
    ):
        raise ValueError("seed641_physical_seed640_evidence_invalid")
    calibration_by_id = {
        row["canonical_identity"]: row for row in calibration["results"]
    }
    overlap_count = 0
    for row in primary:
        previous = calibration_by_id.get(row["canonical_identity"])
        if previous is not None:
            overlap_count += 1
            if (
                previous["action_margins"] != row["action_margins"]
                or previous["optimal_actions"] != row["optimal_actions"]
            ):
                raise ValueError("seed641_seed640_calibration_overlap_mismatch")
    if overlap_count != CALIBRATION_OVERLAP_ROOTS:
        raise ValueError("seed641_seed640_overlap_count_invalid")

    elapsed = time.monotonic() - total_started
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds = (
        cpu_after.ru_utime
        + cpu_after.ru_stime
        - cpu_before.ru_utime
        - cpu_before.ru_stime
        + child_cpu_after.ru_utime
        + child_cpu_after.ru_stime
        - child_cpu_before.ru_utime
        - child_cpu_before.ru_stime
    )
    child_peak_rss_bytes = child_cpu_after.ru_maxrss * 1024
    peak_rss_bytes = max(
        peak_rss_bytes,
        child_peak_rss_bytes + _rss_bytes(os.getpid(), "VmHWM:"),
    )
    physical_storage_bytes = _tree_bytes(physical_copy_root)
    if (
        elapsed > registration["resource_budgets"]["wall_time_limit_seconds"]
        or cpu_seconds > cpu_limit
        or peak_rss_bytes > MEMORY_LIMIT_BYTES
        or physical_storage_bytes > storage_limit
    ):
        raise RuntimeError("seed641_independent_verifier_resource_limit_exceeded")
    result = {
        "schema": "seed641-independent-verification-v1",
        "status": "passed",
        "experiment_id": registration["experiment_id"],
        "attempt_id": attempt_dir.name,
        "physical_copy_hashes_verified": len(physical),
        "states_verified": len(primary),
        "legal_action_margins_verified": action_pairs,
        "stone_bin_counts": quotas,
        "seed640_overlap_roots_verified": overlap_count,
        "independent_rebuild_sha256": _sha(rebuilt_binary.read_bytes()),
        "independent_source_sha256": independent_source_sha256,
        "independent_build_command": independent_build_command,
        "independent_queries": len(source_rows),
        "independent_verifier_elapsed_seconds": elapsed,
        "independent_verifier_cpu_seconds": cpu_seconds,
        "independent_verifier_peak_rss_bytes": peak_rss_bytes,
        "independent_verifier_child_peak_rss_bytes": child_peak_rss_bytes,
        "physical_copy_storage_bytes": physical_storage_bytes,
        "primary_resource_reconstruction": resource_verification,
        "regrets_wdl_legality_identity_and_ties_reconstructed": True,
        "all_margins_reproduced": True,
    }
    if verification_recovery is not None:
        result["verification_only_recovery"] = verification_recovery
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        stream.write((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-copy-root", type=Path, required=True)
    parser.add_argument("--recovery-authorization", type=Path)
    args = parser.parse_args()

    def wall_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("seed641_independent_verifier_wall_limit_exceeded")

    signal.signal(signal.SIGALRM, wall_timeout)
    signal.setitimer(signal.ITIMER_REAL, WALL_LIMIT_SECONDS)
    try:
        result = verify(
            args.attempt_dir,
            output_path=args.output,
            physical_copy_root=args.physical_copy_root,
            recovery_authorization=args.recovery_authorization,
        )
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException as error:
        failure_path = args.output.with_name("verification-failure.json")
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        with failure_path.open("xb") as stream:
            stream.write(
                (
                    json.dumps(
                        {
                            "schema": "seed641-verification-failure-v1",
                            "attempt_id": args.attempt_dir.name,
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            "failed_at_unix": time.time(),
                            "physical_copy_path": str(args.physical_copy_root),
                            "independent_oracle_queries_may_have_started": True,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode()
            )
            stream.flush()
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
