"""Read-only recovery of authenticated Seed 643 attempt-0002 search evidence.

This entry point never invokes the production search runner. Its only model
inference is the independent replay of persisted network expansions performed by
the existing Seed 643 verifier.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import shutil
import time
from typing import Any
import sys

import numpy as np

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed643_authorization import validate_registration
from ml.alphazero_lite.seed641_authorization import (
    PROJECT_OWNER,
    REPOSITORY,
    _github_json,
    _git,
    _git_bytes,
    _is_ancestor,
)
from ml.alphazero_lite.seed643_mcts_attribution import (
    _load_population_policy,
    _load_exact_after_search,
    _read_jsonl_bytes,
    authenticate_inputs,
    materialize_model_bundle,
    validate_seed642_policy_consistency,
    analyze_search_records,
)
from ml.alphazero_lite.verify_seed643_mcts_attribution import (
    _copy_registered_inputs,
    _independent_join,
    _read_archive_copy,
    verify_search_evidence_files,
    verify_reconstruction,
)


RECOVERY_ID = "seed643-post-search-recovery"
ATTEMPT_ID = "attempt-0002"
EXPECTED_SEARCHES = 1536
EXPECTED_SIMULATIONS = 196608
RECOVERY_CPU_LIMIT_SECONDS = 14400
RECOVERY_MEMORY_LIMIT_BYTES = 8589934592
RECOVERY_STORAGE_LIMIT_BYTES = 12884901888
RECOVERY_MIN_FREE_DISK_BYTES = 21474836480
RECOVERY_WALL_LIMIT_SECONDS = 14400
SEARCH_ARCHIVE = "seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst"
SEARCH_SIDECAR = "seed643-prospective-controlled-mcts-attribution--attempt-0002.archive-manifest.json"
SEED642_ARCHIVE = (
    "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst"
)
SEED642_SIDECAR = "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json"


def _read_copy(copied: dict[str, Path], suffix: str) -> Path:
    matches = [
        destination for source, destination in copied.items() if source.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed643_recovery_input_not_unique:{suffix}")
    return matches[0]


def _registration_on_copies(
    registration: dict[str, Any],
    copied: dict[str, Path],
    additional_inputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Rebind every registered path to its verified physical copy."""
    aliases: dict[str, str] = {}
    for source, destination in copied.items():
        expected = registration["input_artifacts"].get(source)
        if expected is None and additional_inputs is not None:
            expected = additional_inputs.get(source)
        if expected is None:
            continue
        observed = experiment_lifecycle.artifact_sha256(destination)
        if observed != expected:
            raise ValueError(f"seed643_recovery_physical_copy_hash_mismatch:{source}")
        aliases[source] = str(destination)
    result = dict(registration)
    result["physical_input_path_map"] = aliases
    return result


def _create_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def _recovery_limits() -> Iterator[None]:
    old_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    old_memory = resource.getrlimit(resource.RLIMIT_AS)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    old_handler = signal.getsignal(signal.SIGALRM)
    cpu_soft = (
        RECOVERY_CPU_LIMIT_SECONDS
        if old_cpu[0] == resource.RLIM_INFINITY
        else min(RECOVERY_CPU_LIMIT_SECONDS, old_cpu[0])
    )
    memory_soft = (
        RECOVERY_MEMORY_LIMIT_BYTES
        if old_memory[0] == resource.RLIM_INFINITY
        else min(RECOVERY_MEMORY_LIMIT_BYTES, old_memory[0])
    )
    if old_cpu[1] != resource.RLIM_INFINITY:
        cpu_soft = min(cpu_soft, old_cpu[1])
    if old_memory[1] != resource.RLIM_INFINITY:
        memory_soft = min(memory_soft, old_memory[1])
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (cpu_soft, old_cpu[1]),
    )
    resource.setrlimit(
        resource.RLIMIT_AS,
        (memory_soft, old_memory[1]),
    )
    signal.signal(
        signal.SIGALRM,
        lambda _signal, _frame: (_ for _ in ()).throw(
            TimeoutError("seed643_recovery_wall_limit_exceeded")
        ),
    )
    signal.setitimer(signal.ITIMER_REAL, RECOVERY_WALL_LIMIT_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *old_timer)
        signal.signal(signal.SIGALRM, old_handler)
        resource.setrlimit(resource.RLIMIT_AS, old_memory)
        resource.setrlimit(resource.RLIMIT_CPU, old_cpu)


def _artifact_tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(member.stat().st_size for member in path.rglob("*") if member.is_file())


def authorize_recovery(
    registration_path: Path, source_commit: str, pull_number: int
) -> dict[str, Any]:
    """Require the exact owner-merged recovery registration before recovery."""
    root = registration_path.parents[3].resolve(strict=True)
    relative = registration_path.resolve(strict=True).relative_to(root).as_posix()
    expected_path = f"docs/experiments/{RECOVERY_ID}/registration.json"
    if relative != expected_path:
        raise PermissionError("seed643_recovery_registration_path_invalid")
    commit = _git(root, "rev-parse", "HEAD")
    if commit != source_commit:
        raise PermissionError("seed643_recovery_source_commit_invalid")
    raw_registration = registration_path.read_bytes()
    committed_registration = _git_bytes(root, "show", f"{commit}:{expected_path}")
    if committed_registration != raw_registration:
        raise PermissionError("seed643_recovery_registration_blob_mismatch")
    pull = _github_json(f"repos/{REPOSITORY}/pulls/{pull_number}")
    base = pull.get("base", {})
    head = pull.get("head", {})
    base_sha = base.get("sha")
    head_sha = head.get("sha")
    if (
        pull.get("number") != pull_number
        or pull.get("state") != "closed"
        or not pull.get("merged_at")
        or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
        or pull.get("merge_commit_sha") != commit
        or base.get("ref") != "main"
        or base.get("repo", {}).get("full_name") != REPOSITORY
        or not isinstance(base_sha, str)
        or not isinstance(head_sha, str)
        or _git(root, "rev-parse", "--verify", f"{base_sha}^{{commit}}") != base_sha
        or _git(root, "rev-parse", "--verify", f"{head_sha}^{{commit}}") != head_sha
        or not _is_ancestor(root, base_sha, commit)
        or not _is_ancestor(root, head_sha, commit)
    ):
        raise PermissionError("seed643_owner_merged_recovery_pr_required")
    files = _github_json(f"repos/{REPOSITORY}/pulls/{pull_number}/files?per_page=100")
    changed = {item.get("filename") for item in files}
    required = {
        expected_path,
        "ml/alphazero_lite/seed643_post_search_recovery.py",
        "ml/alphazero_lite/test_seed643_post_search_recovery.py",
        "ml/alphazero_lite/seed643_mcts_attribution.py",
        "ml/alphazero_lite/verify_seed643_mcts_attribution.py",
        "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
        "ml/alphazero_lite/seed643_authorization.py",
        "ml/alphazero_lite/experiment_lifecycle.py",
    }
    if not required.issubset(changed):
        raise PermissionError("seed643_recovery_pr_scope_incomplete")
    return {
        "schema": "seed643-post-search-recovery-authorization-v1",
        "pull_number": pull_number,
        "url": pull.get("html_url"),
        "merge_commit": commit,
        "merged_at": pull["merged_at"],
        "merged_by": PROJECT_OWNER,
        "registration_sha256": hashlib.sha256(raw_registration).hexdigest(),
    }


def reconstruct_authenticated_evidence(
    *,
    registration: dict[str, Any],
    accepted_members: dict[str, dict[str, bytes]],
    search_members: dict[str, bytes],
    seed642_members: dict[str, bytes],
    model_members: dict[str, dict[str, bytes]],
    physical_copy_root: Path,
    output_dir: Path,
    failed_terminal: dict[str, Any],
    failed_terminal_sha256: str,
    accepted_receipts: dict[str, Any],
    authorization: dict[str, Any],
    authenticated_physical_inputs: dict[str, str],
    expected_simulations: int = EXPECTED_SIMULATIONS,
) -> dict[str, Any]:
    """Run the registered joins, replay, analysis, and independent reconstruction."""
    for member in (
        "search-records.jsonl",
        "network-expansions.jsonl",
        "simulation-traces.jsonl",
    ):
        if member not in search_members:
            raise ValueError(f"seed643_recovery_evidence_member_missing:{member}")
    if "joined-results.jsonl" not in seed642_members:
        raise ValueError("seed643_recovery_seed642_archive_join_missing")
    output_dir.mkdir(parents=True, exist_ok=False)
    evidence_dir = output_dir / "authenticated-search-evidence"
    evidence_dir.mkdir()
    for name in (
        "search-records.jsonl",
        "network-expansions.jsonl",
        "simulation-traces.jsonl",
    ):
        with (evidence_dir / name).open("xb") as stream:
            stream.write(search_members[name])
    records = _read_jsonl_bytes(
        search_members["search-records.jsonl"], "search-records"
    )
    if (
        len(records) != EXPECTED_SEARCHES
        or sum(row.get("simulation_count", 0) for row in records)
        != expected_simulations
    ):
        raise ValueError("seed643_recovery_search_coverage_invalid")

    _joined_population, policy_rows, _subset, subset_indices = _load_population_policy(
        accepted_members, registration
    )
    exact_rows = _load_exact_after_search(registration)
    population_rows = json.loads(
        accepted_members["seed636"]["population/population.json"]
    )["selection"]["states"]
    labels, joined = _independent_join(population_rows, policy_rows, exact_rows)
    high_tv_order = [joined[index]["canonical_identity"] for index in subset_indices]
    high_tv_ids = set(high_tv_order)
    models = materialize_model_bundle(
        model_members, physical_copy_root / "authenticated-model-artifacts"
    )
    replay = verify_search_evidence_files(
        records,
        evidence_dir / "network-expansions.jsonl",
        evidence_dir / "simulation-traces.jsonl",
        models,
        policy_rows,
    )
    analysis = analyze_search_records(
        records, labels, high_tv_ids, high_tv_order, prior_records=policy_rows
    )
    seed642_rows = _read_jsonl_bytes(
        seed642_members["joined-results.jsonl"], "seed642-joined-results"
    )
    if len(seed642_rows) != len(policy_rows):
        raise ValueError("seed643_recovery_seed642_joined_coverage_invalid")
    validate_seed642_policy_consistency(policy_rows, labels, seed642_rows)
    independent_reconstruction = verify_reconstruction(
        records,
        labels,
        high_tv_ids,
        high_tv_order,
        analysis,
        replay,
    )
    _create_json(
        output_dir / "recovery-binding.json",
        {
            "schema": "seed643-post-search-recovery-binding-v1",
            "recovery_id": RECOVERY_ID,
            "recovery_output_id": "recovery-0001",
            "source_attempt_id": ATTEMPT_ID,
            "authorization_registration_sha256": registration[
                "recovery_registration_sha256"
            ],
            "owner_merged_authorization": authorization,
            "source_registration_sha256": registration["source_registration_sha256"],
            "input_artifacts": registration["input_artifacts"]
            | registration["recovery_input_artifacts"],
            "resources": {
                "wall_seconds": RECOVERY_WALL_LIMIT_SECONDS,
                "cpu_seconds": RECOVERY_CPU_LIMIT_SECONDS,
                "memory_bytes": RECOVERY_MEMORY_LIMIT_BYTES,
                "output_storage_bytes": RECOVERY_STORAGE_LIMIT_BYTES,
                "minimum_free_disk_bytes": RECOVERY_MIN_FREE_DISK_BYTES,
                "execution_concurrency": 1,
                "worker_count": 1,
            },
            "mode": "read_only_post_search_replay_no_new_search_or_oracle",
        },
    )
    authentication = {
        "schema": "seed643-post-search-recovery-authentication-v1",
        "recovery_id": RECOVERY_ID,
        "source_experiment_id": registration["experiment_id"],
        "source_attempt_id": ATTEMPT_ID,
        "original_failed_terminal_preserved": True,
        "original_terminal_status": failed_terminal["status"],
        "search_archive_sha256": registration["search_archive_sha256"],
        "seed642_archive_sha256": registration["seed642_archive_sha256"],
        "seed642_joined_results_source": "authenticated accepted Seed 642 archive",
        "seed642_joined_rows": len(seed642_rows),
        "authenticated_physical_inputs": authenticated_physical_inputs,
        "accepted_receipts": accepted_receipts,
    }
    _create_json(output_dir / "authentication.json", authentication)
    verification = {
        "schema": "seed643-post-search-recovery-verification-v1",
        "status": "reconstruction_verified_with_limitations",
        "recovery_execution_classification": "post-search evidence reconstruction only",
        "source_attempt_remains_failed": True,
        "search_evidence_replay": replay,
        "search_count": len(records),
        "simulation_trace_count": replay["simulations_reconstructed"],
        "analysis": analysis,
        "independent_reconstruction": independent_reconstruction,
        "independent_analysis_reproduced": independent_reconstruction[
            "analysis_reconstructed"
        ],
        "criteria_not_reconstructed": [
            "Attempt-specific domain resource receipt measurements are unavailable: the original attempt has only a failed lifecycle terminal and no successful domain execution receipt."
        ],
        "domain_resource_receipt_measurements": "unavailable: original failed attempt did not produce a successful domain execution receipt",
        "lifecycle_resource_measurements": failed_terminal.get("resource_usage_delta"),
        "recovery_process_resource_measurements": registration[
            "recovery_process_resource_measurements"
        ],
        "original_failed_terminal_sha256": failed_terminal_sha256,
    }
    _create_json(output_dir / "verification.json", verification)
    _create_json(
        output_dir / "limitation.json",
        {
            "schema": "seed643-post-search-recovery-limitation-v1",
            "status": "reconstruction_verified_with_limitations",
            "source_attempt_id": ATTEMPT_ID,
            "source_attempt_status": failed_terminal["status"],
            "criteria_not_reconstructed": verification["criteria_not_reconstructed"],
        },
    )
    if (
        _artifact_tree_bytes(physical_copy_root) + _artifact_tree_bytes(output_dir)
        > RECOVERY_STORAGE_LIMIT_BYTES
    ):
        raise OSError("seed643_recovery_storage_limit_exceeded")
    return verification


def _recover_with_limits(
    *,
    registration_path: Path,
    recovery_pr_number: int,
    physical_copy_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Authenticate physical inputs and reconstruct results into a new directory."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("seed643_recovery_output_create_only")
    registration_raw = registration_path.read_bytes()
    registration = json.loads(registration_raw)
    validate_registration(registration)
    recovery_registration_path = (
        registration_path.parents[3]
        / "docs"
        / "experiments"
        / RECOVERY_ID
        / "registration.json"
    )
    recovery_registration = json.loads(recovery_registration_path.read_bytes())
    if (
        recovery_registration.get("experiment_id") != RECOVERY_ID
        or recovery_registration.get("recovery_scope")
        != "post_search_analysis_and_verification_only"
        or recovery_registration.get("source_attempt_id") != ATTEMPT_ID
        or recovery_registration.get("recovery_output_id") != "recovery-0001"
    ):
        raise PermissionError("seed643_recovery_scope_invalid")
    authorization = authorize_recovery(
        recovery_registration_path,
        _git(recovery_registration_path.parents[3], "rev-parse", "HEAD"),
        recovery_pr_number,
    )
    if shutil.disk_usage(physical_copy_root.parent).free < RECOVERY_MIN_FREE_DISK_BYTES:
        raise OSError("seed643_recovery_minimum_disk_preflight_failed")
    recovery_started = time.monotonic()
    recovery_cpu_before = resource.getrusage(resource.RUSAGE_SELF)

    recovery_inputs = recovery_registration.get("input_artifacts")
    if not isinstance(recovery_inputs, dict) or not recovery_inputs:
        raise PermissionError("seed643_recovery_input_inventory_missing")
    physical_copy_root.mkdir(parents=True, exist_ok=False)
    source_copies = _copy_registered_inputs(
        registration, physical_copy_root / "registered-source-inputs"
    )
    source_input_paths = set(registration["input_artifacts"])
    missing_recovery_inputs = {
        path: digest
        for path, digest in recovery_inputs.items()
        if path not in source_input_paths
    }
    for path, digest in recovery_inputs.items():
        if (
            path in source_input_paths
            and registration["input_artifacts"][path] != digest
        ):
            raise PermissionError(f"seed643_recovery_registered_digest_conflict:{path}")
    recovery_copies: dict[str, Path] = {}
    if missing_recovery_inputs:
        recovery_copies = _copy_registered_inputs(
            {"input_artifacts": missing_recovery_inputs},
            physical_copy_root / "recovery-source-inputs",
        )
    copied = source_copies | recovery_copies
    copied_registration = _registration_on_copies(registration, copied, recovery_inputs)
    copied_registration["input_artifacts"] |= recovery_inputs
    copied_registration["require_physical_input_copies"] = True
    if set(copied_registration["input_artifacts"]) != set(
        copied_registration["physical_input_path_map"]
    ):
        raise ValueError("seed643_recovery_physical_input_mapping_incomplete")
    model_archive_copy = _read_copy(
        copied, "seed615-authenticated-model-artifacts--036e45d3.tar"
    )
    copied_registration["model_artifact_bundle"] = dict(
        registration["model_artifact_bundle"]
    )
    copied_registration["model_artifact_bundle"]["archive_path"] = str(
        model_archive_copy
    )
    source_registration_copy = _read_copy(
        copied,
        "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json",
    )
    source_registration_raw = source_registration_copy.read_bytes()
    if source_registration_raw != registration_raw:
        raise ValueError("seed643_recovery_source_registration_copy_mismatch")
    copied_registration["source_registration_sha256"] = hashlib.sha256(
        source_registration_raw
    ).hexdigest()
    copied_registration["recovery_registration_sha256"] = hashlib.sha256(
        recovery_registration_path.read_bytes()
    ).hexdigest()
    copied_registration["recovery_input_artifacts"] = recovery_inputs
    search_archive_copy = _read_copy(copied, SEARCH_ARCHIVE)
    seed642_archive_copy = _read_copy(copied, SEED642_ARCHIVE)
    copied_registration["search_archive_sha256"] = hashlib.sha256(
        search_archive_copy.read_bytes()
    ).hexdigest()
    copied_registration["seed642_archive_sha256"] = hashlib.sha256(
        seed642_archive_copy.read_bytes()
    ).hexdigest()
    copied_authorization = authenticate_inputs(
        copied_registration, source_commit=registration["base_commit"]
    )
    search_members = _read_archive_copy(
        copied_registration,
        copied,
        "seed643_attempt_0002",
        SEARCH_ARCHIVE,
        SEARCH_SIDECAR,
        "seed643-prospective-controlled-mcts-attribution",
        ATTEMPT_ID,
        {"search-records.jsonl", "network-expansions.jsonl", "simulation-traces.jsonl"},
        expected_status="failed",
    )
    seed642_members = _read_archive_copy(
        copied_registration,
        copied,
        "seed642_accepted_archive",
        SEED642_ARCHIVE,
        SEED642_SIDECAR,
        "seed642-prospective-raw-policy-exact-quality-diagnostic",
        "attempt-0001",
        {"joined-results.jsonl"},
    )
    manifest_path = _read_copy(copied, "/attempt-0002/manifest.json")
    failed_path = _read_copy(copied, "/attempt-0002/failed.json")
    manifest = json.loads(manifest_path.read_bytes())
    failed = json.loads(failed_path.read_bytes())
    search_archive_copy = _read_copy(copied, SEARCH_ARCHIVE)
    search_sidecar_copy = _read_copy(copied, SEARCH_SIDECAR)
    archive_inventory = experiment_lifecycle.verify_archive(
        search_archive_copy, search_sidecar_copy
    )
    sidecar = json.loads(search_sidecar_copy.read_bytes())
    sidecar_files = {item["path"]: item for item in sidecar["files"]}
    if (
        manifest.get("attempt_id") != ATTEMPT_ID
        or failed.get("status") != "failed"
        or archive_inventory.get("experiment_id") != registration["experiment_id"]
        or archive_inventory.get("attempt_id") != ATTEMPT_ID
        or sidecar.get("manifest_sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or sidecar_files.get("manifest.json", {}).get("sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or sidecar_files.get("failed.json", {}).get("sha256")
        != hashlib.sha256(failed_path.read_bytes()).hexdigest()
        or sidecar.get("attempt_verification", {}).get("status") != "failed"
        or sidecar.get("attempt_verification", {}).get("verified") is not True
        or sidecar.get("attempt_verification", {}).get("input_artifacts_verified")
        is not True
    ):
        raise ValueError("seed643_original_failed_attempt_binding_invalid")
    recovery_cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    accepted_members, accepted_receipts = copied_authorization
    copied_registration["physical_copy_root"] = str(physical_copy_root)
    copied_registration["recovery_process_resource_measurements"] = {
        "elapsed_seconds": time.monotonic() - recovery_started,
        "user_cpu_seconds": recovery_cpu_after.ru_utime - recovery_cpu_before.ru_utime,
        "system_cpu_seconds": recovery_cpu_after.ru_stime
        - recovery_cpu_before.ru_stime,
        "process_high_water_rss_bytes": recovery_cpu_after.ru_maxrss * 1024,
        "rss_scope": "process high-water mark; not an isolated recovery peak",
    }
    return reconstruct_authenticated_evidence(
        registration=copied_registration,
        accepted_members=accepted_members,
        search_members=search_members,
        seed642_members=seed642_members,
        model_members=accepted_members["seed615_model_artifacts"],
        physical_copy_root=physical_copy_root,
        output_dir=output_dir,
        failed_terminal=failed,
        failed_terminal_sha256=hashlib.sha256(failed_path.read_bytes()).hexdigest(),
        accepted_receipts=accepted_receipts,
        authorization=authorization,
        authenticated_physical_inputs={
            source: experiment_lifecycle.artifact_sha256(path)
            for source, path in copied.items()
        },
    )


def prepare_freeze_spec(worktree: Path, recovery_pr_number: int) -> dict[str, Any]:
    """Build the exact common-lifecycle freeze for the owner-authorized recovery."""
    worktree = worktree.resolve(strict=True)
    recovery_registration, recovery_path = (
        experiment_lifecycle.load_worktree_registration(worktree)
    )
    expected_recovery_path = f"docs/experiments/{RECOVERY_ID}/registration.json"
    budget = recovery_registration.get("resource_budgets", {})
    if (
        recovery_path != expected_recovery_path
        or recovery_registration.get("recovery_scope")
        != "post_search_analysis_and_verification_only"
        or recovery_registration.get("source_attempt_id") != ATTEMPT_ID
        or recovery_registration.get("recovery_output_id") != "recovery-0001"
        or budget.get("cpu_seconds") != RECOVERY_CPU_LIMIT_SECONDS
        or budget.get("memory_bytes") != RECOVERY_MEMORY_LIMIT_BYTES
        or budget.get("output_storage_bytes") != RECOVERY_STORAGE_LIMIT_BYTES
        or budget.get("maximum_state_arm_searches") != EXPECTED_SEARCHES
        or budget.get("maximum_simulation_replay_records") != EXPECTED_SIMULATIONS
        or budget.get("expected_runtime_seconds") != 7200
        or budget.get("minimum_free_disk_bytes") != RECOVERY_MIN_FREE_DISK_BYTES
        or budget.get("wall_time_limit_seconds") != RECOVERY_WALL_LIMIT_SECONDS
        or budget.get("worker_count") != 1
        or budget.get("execution_concurrency") != 1
    ):
        raise PermissionError("seed643_recovery_worktree_registration_path_invalid")
    source_commit = _git(worktree, "rev-parse", "HEAD")
    source_registration_path = (
        worktree
        / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
    )
    authorization = authorize_recovery(
        worktree / recovery_path, source_commit, recovery_pr_number
    )
    attempt_id = recovery_registration.get("recovery_output_id")
    if attempt_id != "recovery-0001":
        raise PermissionError("seed643_recovery_attempt_scope_invalid")
    attempt_dir = worktree / ".experiment/runtime/attempts" / attempt_id
    runtime_versions = {
        "numpy": np.__version__,
        "recovery_implementation": "seed643-post-search-recovery-v1",
    }
    outputs = [
        "recovery-output/recovery-binding.json",
        "recovery-output/authentication.json",
        "recovery-output/verification.json",
        "recovery-output/limitation.json",
    ]
    command = [
        sys.executable,
        "-m",
        "ml.alphazero_lite.seed643_post_search_recovery",
        "run-recovery",
        "--source-registration",
        str(source_registration_path),
        "--recovery-pr-number",
        str(recovery_pr_number),
        "--attempt-dir",
        str(attempt_dir),
    ]
    budget = recovery_registration["resource_budgets"]
    return {
        "attempt_id": attempt_id,
        "command": command,
        "configuration": {
            "recovery_id": RECOVERY_ID,
            "source_attempt_id": ATTEMPT_ID,
            "registration_pr_authorization": authorization,
            "mode": "read_only_post_search_replay_no_new_search_or_oracle",
            "physical_copy_root": str(attempt_dir / "physical-copy"),
            "recovery_output_dir": str(attempt_dir / "recovery-output"),
        },
        "runtime_versions": runtime_versions,
        "device": {"type": "cpu", "visible_devices": ""},
        "worker_count": 1,
        "expected_runtime_seconds": budget["expected_runtime_seconds"],
        "wall_time_limit_seconds": budget["wall_time_limit_seconds"],
        "minimum_free_disk_bytes": budget["minimum_free_disk_bytes"],
        "outputs": outputs,
        "input_artifacts": recovery_registration["input_artifacts"],
        "random_seeds": recovery_registration["random_seeds"],
        "additional_resource_limits": {
            "cpu_seconds": budget["cpu_seconds"],
            "address_space_bytes": budget["memory_bytes"],
            "output_storage_bytes": budget["output_storage_bytes"],
        },
        "publication_outputs": outputs,
        "environment": {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
    }


def freeze_recovery_attempt(
    worktree: Path, spec_path: Path, recovery_pr_number: int
) -> dict[str, str]:
    expected = prepare_freeze_spec(worktree, recovery_pr_number)
    if json.loads(spec_path.read_bytes()) != expected:
        raise PermissionError("seed643_recovery_freeze_spec_mismatch")
    attempt_dir = experiment_lifecycle.freeze_attempt(worktree, **expected)
    return {
        "attempt_dir": str(attempt_dir),
        "manifest_sha256": experiment_lifecycle.sha256_file(
            attempt_dir / "manifest.json"
        ),
    }


def _run_recovery_attempt(attempt_dir: Path) -> dict[str, Any]:
    """Execute only from the common lifecycle's frozen recovery attempt."""
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    if (
        manifest.get("attempt_id") != "recovery-0001"
        or manifest.get("experiment_id") != RECOVERY_ID
        or manifest.get("status") != "frozen"
        or not (attempt_dir / "started.json").is_file()
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
        or manifest.get("configuration", {}).get("mode")
        != "read_only_post_search_replay_no_new_search_or_oracle"
    ):
        raise PermissionError("seed643_recovery_frozen_attempt_scope_invalid")
    experiment_lifecycle._authenticate_frozen_attempt(attempt_dir, manifest)
    command = manifest.get("command", [])
    try:
        pr_index = command.index("--recovery-pr-number")
        recovery_pr_number = int(command[pr_index + 1])
        source_index = command.index("--source-registration")
        source_registration_path = Path(command[source_index + 1])
    except (ValueError, IndexError) as error:
        raise PermissionError("seed643_recovery_frozen_command_invalid") from error
    worktree = Path(manifest["worktree_path"]).resolve(strict=True)
    expected = prepare_freeze_spec(worktree, recovery_pr_number)
    expected_runtime = {
        "python": manifest.get("runtime_versions", {}).get("python"),
        "platform": manifest.get("runtime_versions", {}).get("platform"),
        **expected["runtime_versions"],
    }
    expected_resource_budget = {
        "expected_runtime_seconds": expected["expected_runtime_seconds"],
        "wall_time_limit_seconds": expected["wall_time_limit_seconds"],
        "minimum_free_disk_bytes": expected["minimum_free_disk_bytes"],
        "additional_limits": expected["additional_resource_limits"],
    }
    if (
        command != expected["command"]
        or manifest.get("configuration") != expected["configuration"]
        or manifest.get("runtime_versions") != expected_runtime
        or manifest.get("device") != expected["device"]
        or manifest.get("worker_count") != expected["worker_count"]
        or manifest.get("expected_runtime_seconds")
        != expected["expected_runtime_seconds"]
        or manifest.get("resource_budget") != expected_resource_budget
        or manifest.get("output_paths") != expected["outputs"]
        or manifest.get("publication_outputs") != expected["publication_outputs"]
        or manifest.get("random_seeds") != expected["random_seeds"]
        or manifest.get("environment", {}).get("OPENBLAS_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("OMP_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("MKL_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise PermissionError("seed643_recovery_frozen_manifest_binding_invalid")
    with _recovery_limits():
        result = _recover_with_limits(
            registration_path=source_registration_path,
            recovery_pr_number=recovery_pr_number,
            physical_copy_root=attempt_dir / "physical-copy",
            output_dir=attempt_dir / "recovery-output",
        )
        if _artifact_tree_bytes(attempt_dir) > RECOVERY_STORAGE_LIMIT_BYTES:
            raise OSError("seed643_recovery_storage_limit_exceeded")
        return result


def run_recovery_attempt(attempt_dir: Path) -> dict[str, Any]:
    """Record an explicit limitation in the lifecycle attempt if replay aborts."""
    try:
        return _run_recovery_attempt(attempt_dir)
    except BaseException as error:
        if (
            attempt_dir.name == "recovery-0001"
            and (attempt_dir / "manifest.json").is_file()
        ):
            manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
            if manifest.get("experiment_id") == RECOVERY_ID:
                output_dir = attempt_dir / "recovery-output"
                output_dir.mkdir(parents=True, exist_ok=True)
                failure = {
                    "schema": "seed643-post-search-recovery-limitation-v1",
                    "status": "recovery_blocked",
                    "recovery_id": RECOVERY_ID,
                    "lifecycle_attempt_id": attempt_dir.name,
                    "source_attempt_id": ATTEMPT_ID,
                    "source_attempt_classification": "failed; not upgraded",
                    "error_type": type(error).__name__,
                    "limitation": str(error),
                    "no_successful_execution_or_scientific_conclusion_claimed": True,
                }
                for name in (
                    "recovery-binding.json",
                    "authentication.json",
                    "verification.json",
                    "limitation.json",
                ):
                    path = output_dir / name
                    if not path.exists() and not path.is_symlink():
                        _create_json(path, failure)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare = subparsers.add_parser("prepare-freeze-spec")
    prepare.add_argument("--worktree", type=Path, required=True)
    prepare.add_argument("--recovery-pr-number", type=int, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--worktree", type=Path, required=True)
    freeze.add_argument("--recovery-pr-number", type=int, required=True)
    freeze.add_argument("--spec", type=Path, required=True)
    run = subparsers.add_parser("run-recovery")
    run.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare-freeze-spec":
        spec = prepare_freeze_spec(args.worktree, args.recovery_pr_number)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write((json.dumps(spec, indent=2, sort_keys=True) + "\n").encode())
        result = {"spec": str(args.output)}
    elif args.action == "freeze":
        result = freeze_recovery_attempt(
            args.worktree, args.spec, args.recovery_pr_number
        )
    else:
        result = run_recovery_attempt(args.attempt_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
