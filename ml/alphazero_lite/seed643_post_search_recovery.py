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
from ml.alphazero_lite import seed643_authorization as authorization_module
from ml.alphazero_lite import seed643_mcts_attribution as benchmark
from ml.alphazero_lite import verify_seed643_mcts_attribution as verifier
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
    verify_search_population_identity,
    verify_reconstruction,
)


RECOVERY_ID = "seed643-post-search-recovery"
ATTEMPT_ID = "attempt-0002"
RECOVERY_ATTEMPT_ID = "recovery-0002"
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
HISTORICAL_ENCODER_PATH = "ml/alphazero_lite/input_encodings.py"
HISTORICAL_ENCODER_COMMIT = "0708e381c9ba55f6f1dcdc26ea2fd29ae2377580"
HISTORICAL_ENCODER_SHA256 = (
    "0a4f56ed60f0c2ed6b93a673dbc0850a966a907912dc26edd092bfd1ac209dbe"
)
RECOVERY_0001_ARCHIVE = "seed643-post-search-recovery--recovery-0001.tar.zst"
RECOVERY_0001_SIDECAR = (
    "seed643-post-search-recovery--recovery-0001.archive-manifest.json"
)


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


def _bind_historical_source_dependencies(
    registration: dict[str, Any],
    recovery_registration: dict[str, Any],
    physical_copy_root: Path,
    repository_root: Path,
) -> dict[str, Any]:
    """Bind the receipt-required encoder to its registered historical Git blob."""
    expected = recovery_registration.get("historical_source_dependencies", {}).get(
        "seed639_input_encoder", {}
    )
    if expected != {
        "git_commit": HISTORICAL_ENCODER_COMMIT,
        "path": HISTORICAL_ENCODER_PATH,
        "sha256": HISTORICAL_ENCODER_SHA256,
    }:
        raise PermissionError(
            "seed643_recovery_historical_encoder_registration_invalid"
        )
    if not _is_ancestor(
        repository_root, HISTORICAL_ENCODER_COMMIT, registration["base_commit"]
    ):
        raise ValueError("seed643_recovery_historical_encoder_commit_not_ancestral")
    raw = _git_bytes(
        repository_root,
        "show",
        f"{HISTORICAL_ENCODER_COMMIT}:{HISTORICAL_ENCODER_PATH}",
    )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HISTORICAL_ENCODER_SHA256:
        raise ValueError("seed643_recovery_historical_encoder_identity_mismatch")
    destination = physical_copy_root / "historical-source" / "input_encodings.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    original = str(repository_root / HISTORICAL_ENCODER_PATH)
    result = dict(registration)
    result["input_artifacts"] = dict(registration["input_artifacts"])
    result["input_artifacts"][original] = digest
    result["physical_input_path_map"] = dict(
        registration.get("physical_input_path_map", {})
    )
    result["physical_input_path_map"][original] = str(destination)
    return result


def _verify_recovery_0001_failure(
    copied: dict[str, Path], registration: dict[str, Any]
) -> dict[str, Any]:
    """Authenticate the immutable recovery-0001 failed terminal and archive."""
    bindings = registration.get("input_bindings", {}).get("recovery_0001_failure", {})
    manifest_path = _read_copy(copied, "/recovery-0001/manifest.json")
    failed_path = _read_copy(copied, "/recovery-0001/failed.json")
    reference_path = _read_copy(copied, "/recovery-0001/archive-reference.json")
    archive_path = _read_copy(copied, RECOVERY_0001_ARCHIVE)
    sidecar_path = _read_copy(copied, RECOVERY_0001_SIDECAR)
    manifest = json.loads(manifest_path.read_bytes())
    failed = json.loads(failed_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    sidecar = json.loads(sidecar_path.read_bytes())
    verified = experiment_lifecycle.verify_archive(archive_path, sidecar_path)
    sidecar_members = {item["path"]: item for item in sidecar["files"]}
    if (
        manifest.get("experiment_id") != RECOVERY_ID
        or manifest.get("attempt_id") != "recovery-0001"
        or failed.get("experiment_id") != RECOVERY_ID
        or failed.get("attempt_id") != "recovery-0001"
        or failed.get("status") != "failed"
        or failed.get("manifest_sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or reference.get("attempt_id") != "recovery-0001"
        or reference.get("verified") is not True
        or reference.get("archive_sha256")
        != hashlib.sha256(archive_path.read_bytes()).hexdigest()
        or reference.get("archive_manifest_sha256")
        != hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
        or verified.get("experiment_id") != RECOVERY_ID
        or verified.get("attempt_id") != "recovery-0001"
        or verified.get("verified") is not True
        or sidecar.get("attempt_verification", {}).get("status") != "failed"
        or sidecar.get("attempt_verification", {}).get("verified") is not True
        or sidecar.get("manifest_sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or sidecar_members.get("manifest.json", {}).get("sha256")
        != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or sidecar_members.get("failed.json", {}).get("sha256")
        != hashlib.sha256(failed_path.read_bytes()).hexdigest()
        or any(
            registration["input_artifacts"].get(path) != digest
            for path, digest in bindings.items()
        )
    ):
        raise ValueError("seed643_recovery_0001_failure_binding_invalid")
    return {
        "attempt_id": "recovery-0001",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "failed_terminal_sha256": hashlib.sha256(failed_path.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "archive_manifest_sha256": hashlib.sha256(
            sidecar_path.read_bytes()
        ).hexdigest(),
        "archive_member_count": len(sidecar["files"]),
        "status": "failed; preserved",
    }


def authenticate_registered_inputs(
    registration_path: Path,
    recovery_registration_path: Path,
    physical_copy_root: Path,
    *,
    source_input_overrides: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run the shared production authentication pipeline on disposable copies."""
    registration = json.loads(registration_path.read_bytes())
    recovery_registration = json.loads(recovery_registration_path.read_bytes())
    validate_registration(registration)
    if (
        recovery_registration.get("experiment_id") != RECOVERY_ID
        or recovery_registration.get("recovery_scope")
        != "post_search_analysis_and_verification_only"
        or recovery_registration.get("source_attempt_id") != ATTEMPT_ID
        or recovery_registration.get("recovery_output_id") != RECOVERY_ATTEMPT_ID
    ):
        raise PermissionError("seed643_recovery_scope_invalid")

    recovery_inputs = recovery_registration.get("input_artifacts")
    if not isinstance(recovery_inputs, dict) or not recovery_inputs:
        raise PermissionError("seed643_recovery_input_inventory_missing")
    registered_input_count = len(
        set(registration["input_artifacts"]) | set(recovery_inputs)
    )
    overrides = source_input_overrides or {}
    physical_copy_root.mkdir(parents=True, exist_ok=False)
    source_copies = _copy_registered_inputs(
        registration,
        physical_copy_root / "registered-source-inputs",
        source_overrides={
            path: source
            for path, source in overrides.items()
            if path in registration["input_artifacts"]
        },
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
            source_overrides={
                path: source
                for path, source in overrides.items()
                if path in missing_recovery_inputs
            },
        )
    copied = source_copies | recovery_copies
    copied_registration = _registration_on_copies(registration, copied, recovery_inputs)
    copied_registration["input_artifacts"] |= recovery_inputs
    copied_registration["require_physical_input_copies"] = True
    copied_registration = _bind_historical_source_dependencies(
        copied_registration,
        recovery_registration,
        physical_copy_root,
        registration_path.parents[3].resolve(strict=True),
    )
    if set(copied_registration["input_artifacts"]) != set(
        copied_registration["physical_input_path_map"]
    ):
        raise ValueError("seed643_recovery_physical_input_mapping_incomplete")
    prior_failure = _verify_recovery_0001_failure(copied, recovery_registration)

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
    if source_registration_raw != registration_path.read_bytes():
        raise ValueError("seed643_recovery_source_registration_copy_mismatch")
    copied_registration["source_registration_sha256"] = hashlib.sha256(
        source_registration_raw
    ).hexdigest()
    copied_registration["recovery_registration_sha256"] = hashlib.sha256(
        recovery_registration_path.read_bytes()
    ).hexdigest()
    copied_registration["recovery_input_artifacts"] = recovery_inputs
    copied_registration["recovery_output_id"] = recovery_registration[
        "recovery_output_id"
    ]
    copied_registration["prior_recovery_failure"] = prior_failure

    search_archive_copy = _read_copy(copied, SEARCH_ARCHIVE)
    seed642_archive_copy = _read_copy(copied, SEED642_ARCHIVE)
    copied_registration["search_archive_sha256"] = hashlib.sha256(
        search_archive_copy.read_bytes()
    ).hexdigest()
    copied_registration["seed642_archive_sha256"] = hashlib.sha256(
        seed642_archive_copy.read_bytes()
    ).hexdigest()
    accepted_members, accepted_receipts = authenticate_inputs(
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

    authenticated_inputs = {
        source: experiment_lifecycle.artifact_sha256(path)
        for source, path in copied.items()
    }
    encoder_original = str(
        registration_path.parents[3].resolve(strict=True) / HISTORICAL_ENCODER_PATH
    )
    authenticated_inputs[encoder_original] = HISTORICAL_ENCODER_SHA256
    for path, digest in recovery_registration["input_artifacts"].items():
        authenticated_inputs[path] = digest
    return {
        "registration": copied_registration,
        "recovery_registration": recovery_registration,
        "registered_input_count": registered_input_count,
        "copied": copied,
        "accepted_members": accepted_members,
        "accepted_receipts": accepted_receipts,
        "search_members": search_members,
        "seed642_members": seed642_members,
        "manifest": manifest,
        "failed_terminal": failed,
        "failed_terminal_sha256": hashlib.sha256(failed_path.read_bytes()).hexdigest(),
        "prior_recovery_failure": prior_failure,
        "authenticated_physical_inputs": authenticated_inputs,
    }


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
        "docs/experiments/seed643-post-search-recovery/README.md",
        "docs/seed643-production-input-readiness-audit.md",
        "ml/alphazero_lite/seed643_post_search_recovery.py",
        "ml/alphazero_lite/seed643_recovery_readiness.py",
        "ml/alphazero_lite/test_seed643_post_search_recovery.py",
    }
    if changed != required:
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
    reconstruction_started = time.monotonic()
    reconstruction_cpu_before = resource.getrusage(resource.RUSAGE_SELF)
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
    search_population_identity = verify_search_population_identity(records, joined)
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
    reconstruction_cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    reconstruction_resources = {
        "measurement_scope": "search evidence replay, cohort joins, registered analysis, and independent aggregate reconstruction",
        "elapsed_seconds": time.monotonic() - reconstruction_started,
        "user_cpu_seconds": reconstruction_cpu_after.ru_utime
        - reconstruction_cpu_before.ru_utime,
        "system_cpu_seconds": reconstruction_cpu_after.ru_stime
        - reconstruction_cpu_before.ru_stime,
        "process_high_water_rss_bytes": reconstruction_cpu_after.ru_maxrss * 1024,
        "rss_scope": "process high-water mark; not an isolated recovery peak",
    }
    _create_json(
        output_dir / "recovery-binding.json",
        {
            "schema": "seed643-post-search-recovery-binding-v1",
            "recovery_id": RECOVERY_ID,
            "recovery_output_id": registration["recovery_output_id"],
            "prior_failed_recovery": registration["prior_recovery_failure"],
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
        "search_population_identity": search_population_identity,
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
        "scientific_reconstruction_resource_measurements": reconstruction_resources,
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
    recovery_registration_path = (
        registration_path.parents[3]
        / "docs"
        / "experiments"
        / RECOVERY_ID
        / "registration.json"
    )
    authorization = authorize_recovery(
        recovery_registration_path,
        _git(recovery_registration_path.parents[3], "rev-parse", "HEAD"),
        recovery_pr_number,
    )
    if shutil.disk_usage(physical_copy_root.parent).free < RECOVERY_MIN_FREE_DISK_BYTES:
        raise OSError("seed643_recovery_minimum_disk_preflight_failed")
    authenticated = authenticate_registered_inputs(
        registration_path, recovery_registration_path, physical_copy_root
    )
    copied_registration = authenticated["registration"]
    copied_registration["physical_copy_root"] = str(physical_copy_root)
    accepted_members = authenticated["accepted_members"]
    return reconstruct_authenticated_evidence(
        registration=copied_registration,
        accepted_members=authenticated["accepted_members"],
        search_members=authenticated["search_members"],
        seed642_members=authenticated["seed642_members"],
        model_members=accepted_members["seed615_model_artifacts"],
        physical_copy_root=physical_copy_root,
        output_dir=output_dir,
        failed_terminal=authenticated["failed_terminal"],
        failed_terminal_sha256=authenticated["failed_terminal_sha256"],
        accepted_receipts=authenticated["accepted_receipts"],
        authorization=authorization,
        authenticated_physical_inputs=authenticated["authenticated_physical_inputs"],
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
        or recovery_registration.get("recovery_output_id") != RECOVERY_ATTEMPT_ID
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
    if attempt_id != RECOVERY_ATTEMPT_ID:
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
        "--attempt-dir",
        str(attempt_dir),
    ]
    environment = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    configuration = {
        "recovery_id": RECOVERY_ID,
        "source_attempt_id": ATTEMPT_ID,
        "registration_pr_authorization": authorization,
        "source_registration_path": str(source_registration_path),
        "mode": "read_only_post_search_replay_no_new_search_or_oracle",
        "physical_copy_root": str(attempt_dir / "physical-copy"),
        "recovery_output_dir": str(attempt_dir / "recovery-output"),
    }
    synthetic_fixture = recovery_registration.get("synthetic_fixture")
    if synthetic_fixture is not None:
        if synthetic_fixture.get("schema") != "seed643-synthetic-recovery-fixture-v1":
            raise PermissionError("seed643_synthetic_fixture_contract_invalid")
        configuration["synthetic_fixture"] = synthetic_fixture
        mock_bin = str(Path(synthetic_fixture["mock_gh"]).parent)
        current_path = os.environ.get("PATH", "")
        environment["PATH"] = (
            current_path
            if current_path.split(os.pathsep, 1)[0] == mock_bin
            else f"{mock_bin}{os.pathsep}{current_path}"
        )
        environment["PYTHONPATH"] = synthetic_fixture["module_source_root"]
        environment["SEED643_GH_FIXTURE_REPO"] = synthetic_fixture["git_root"]
    budget = recovery_registration["resource_budgets"]
    return {
        "attempt_id": attempt_id,
        "command": command,
        "configuration": configuration,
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
        "environment": environment,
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


def _run_synthetic_fixture_attempt(
    attempt_dir: Path,
    *,
    source_registration_path: Path,
    recovery_pr_number: int,
    fixture: dict[str, Any],
    authorization: dict[str, Any],
) -> dict[str, Any]:
    """Exercise the full persisted-evidence path only for an explicitly synthetic registration."""
    if fixture.get("schema") != "seed643-synthetic-recovery-fixture-v1":
        raise PermissionError("seed643_synthetic_fixture_contract_invalid")
    if (
        fixture.get("expected_searches") != EXPECTED_SEARCHES
        or authorization.get("pull_number") != recovery_pr_number
    ):
        raise PermissionError("seed643_synthetic_fixture_search_count_invalid")
    benchmark.SIMULATIONS = 1
    verifier.SIMULATIONS = 1
    benchmark.BOOTSTRAP_REPLICATES = fixture.get("bootstrap_replicates", 8)
    verifier.BOOTSTRAP_REPLICATES = fixture.get("bootstrap_replicates", 8)
    expected_members = fixture["model_members"]
    authorization_module.EXPECTED_MODEL_MEMBERS = expected_members
    benchmark.EXPECTED_MODEL_MEMBERS = expected_members
    authorization_module.MODEL_ARTIFACT_SOURCE_COMMIT = fixture["model_source_commit"]

    recovery_registration_path = (
        source_registration_path.parents[3]
        / "docs"
        / "experiments"
        / RECOVERY_ID
        / "registration.json"
    )
    recovery_registration = json.loads(recovery_registration_path.read_bytes())
    source_registration_raw = source_registration_path.read_bytes()
    source_registration = json.loads(source_registration_raw)
    recovery_inputs = recovery_registration["input_artifacts"]
    physical_copy_root = attempt_dir / "physical-copy"
    physical_copy_root.mkdir(parents=True, exist_ok=False)
    source_copies = _copy_registered_inputs(
        source_registration, physical_copy_root / "registered-source-inputs"
    )
    source_paths = set(source_registration["input_artifacts"])
    recovery_only = {
        path: digest
        for path, digest in recovery_inputs.items()
        if path not in source_paths
    }
    recovery_copies: dict[str, Path] = {}
    if recovery_only:
        recovery_copies = _copy_registered_inputs(
            {"input_artifacts": recovery_only},
            physical_copy_root / "recovery-source-inputs",
        )
    copied = source_copies | recovery_copies
    copied_registration = _registration_on_copies(
        source_registration, copied, recovery_inputs
    )
    copied_registration["input_artifacts"] |= recovery_inputs
    copied_registration["require_physical_input_copies"] = True
    copied_registration["model_artifact_bundle"] = dict(
        source_registration["model_artifact_bundle"]
    )
    model_archive_copy = _read_copy(
        copied, "seed615-authenticated-model-artifacts--036e45d3.tar"
    )
    copied_registration["model_artifact_bundle"]["archive_path"] = str(
        model_archive_copy
    )
    source_copy = _read_copy(
        copied,
        "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json",
    )
    if source_copy.read_bytes() != source_registration_raw:
        raise ValueError("seed643_synthetic_source_registration_copy_mismatch")

    # Temporarily make all artifact sources unavailable after their copies have
    # been independently hashed. They are restored for the lifecycle post-run
    # input verification and remain fixture-only files in this subprocess test.
    originals = {}
    for raw_path in copied:
        path = Path(raw_path)
        if path.is_file():
            originals[path] = path.read_bytes()
            path.unlink()
    try:
        if any(path.exists() for path in originals):
            raise AssertionError("synthetic_original_inputs_still_available")
        accepted_members: dict[str, dict[str, bytes]] = {}
        for label, archive, sidecar, exp_id, attempt_id, retained in (
            (
                "seed636",
                "seed636-prospective-population--attempt-0001.tar.zst",
                "seed636-prospective-population--attempt-0001.archive-manifest.json",
                "seed636-prospective-population",
                "attempt-0001",
                {"population/population.json"},
            ),
            (
                "seed639",
                "seed639-prospective-policy-prior-classification--attempt-0002.tar.zst",
                "seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json",
                "seed639-prospective-policy-prior-classification",
                "attempt-0002",
                {
                    f"seed639-output/state-records/state-{index:04d}.json"
                    for index in range(512)
                }
                | {"seed639-output/diagnostic-subset.json"},
            ),
            (
                "seed641",
                "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
                "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
                "seed641-prospective-complete-exact-oracle-benchmark",
                "attempt-0001",
                {"primary-results.jsonl"},
            ),
        ):
            accepted_members[label] = _read_archive_copy(
                copied_registration,
                copied,
                label,
                archive,
                sidecar,
                exp_id,
                attempt_id,
                retained,
            )
        search_members = _read_archive_copy(
            copied_registration,
            copied,
            "attempt-0002",
            SEARCH_ARCHIVE,
            SEARCH_SIDECAR,
            "seed643-prospective-controlled-mcts-attribution",
            ATTEMPT_ID,
            {
                "search-records.jsonl",
                "network-expansions.jsonl",
                "simulation-traces.jsonl",
            },
            expected_status="failed",
        )
        search_archive_copy = _read_copy(copied, SEARCH_ARCHIVE)
        search_sidecar_copy = _read_copy(copied, SEARCH_SIDECAR)
        archive_inventory = experiment_lifecycle.verify_archive(
            search_archive_copy, search_sidecar_copy
        )
        source_manifest_copy = _read_copy(copied, "/attempt-0002/manifest.json")
        source_failed_copy = _read_copy(copied, "/attempt-0002/failed.json")
        source_manifest_doc = json.loads(source_manifest_copy.read_bytes())
        source_failed_raw = source_failed_copy.read_bytes()
        source_failed_doc = json.loads(source_failed_raw)
        sidecar_doc = json.loads(search_sidecar_copy.read_bytes())
        sidecar_files = {item["path"]: item for item in sidecar_doc["files"]}
        if (
            archive_inventory.get("attempt_id") != ATTEMPT_ID
            or archive_inventory.get("experiment_id")
            != "seed643-prospective-controlled-mcts-attribution"
            or source_manifest_doc.get("attempt_id") != ATTEMPT_ID
            or source_failed_doc.get("status") != "failed"
            or sidecar_doc.get("manifest_sha256")
            != hashlib.sha256(source_manifest_copy.read_bytes()).hexdigest()
            or sidecar_files.get("manifest.json", {}).get("sha256")
            != hashlib.sha256(source_manifest_copy.read_bytes()).hexdigest()
            or sidecar_files.get("failed.json", {}).get("sha256")
            != hashlib.sha256(source_failed_raw).hexdigest()
            or sidecar_doc.get("attempt_verification", {}).get("status") != "failed"
        ):
            raise ValueError("seed643_synthetic_failed_attempt_binding_invalid")
        copied_registration.update(
            {
                "source_registration_sha256": hashlib.sha256(
                    source_registration_raw
                ).hexdigest(),
                "recovery_registration_sha256": hashlib.sha256(
                    recovery_registration_path.read_bytes()
                ).hexdigest(),
                "recovery_input_artifacts": recovery_inputs,
                "recovery_output_id": recovery_registration["recovery_output_id"],
                "prior_recovery_failure": {
                    "attempt_id": "recovery-0001",
                    "status": "synthetic fixture; production artifact not consumed",
                },
                "search_archive_sha256": hashlib.sha256(
                    search_archive_copy.read_bytes()
                ).hexdigest(),
                "seed642_archive_sha256": hashlib.sha256(
                    _read_copy(copied, SEED642_ARCHIVE).read_bytes()
                ).hexdigest(),
            }
        )
        seed642_members = _read_archive_copy(
            copied_registration,
            copied,
            "seed642",
            SEED642_ARCHIVE,
            SEED642_SIDECAR,
            "seed642-prospective-raw-policy-exact-quality-diagnostic",
            "attempt-0001",
            {"joined-results.jsonl"},
        )
        model_members = authorization_module.authenticate_model_artifact_bundle(
            copied_registration,
            archive_path_override=model_archive_copy,
            repository_root=Path(fixture["model_repository_root"]),
        )
        failed_terminal_raw = source_failed_raw
        failed_terminal = json.loads(failed_terminal_raw)
        copied_registration.update(
            {
                "experiment_id": RECOVERY_ID,
                "recovery_registration_sha256": hashlib.sha256(
                    recovery_registration_path.read_bytes()
                ).hexdigest(),
                "source_registration_sha256": hashlib.sha256(
                    source_registration_raw
                ).hexdigest(),
                "recovery_input_artifacts": recovery_inputs,
                "search_archive_sha256": hashlib.sha256(
                    search_archive_copy.read_bytes()
                ).hexdigest(),
                "seed642_archive_sha256": hashlib.sha256(
                    _read_copy(copied, SEED642_ARCHIVE).read_bytes()
                ).hexdigest(),
            }
        )
        return reconstruct_authenticated_evidence(
            registration=copied_registration,
            accepted_members=accepted_members,
            search_members=search_members,
            seed642_members=seed642_members,
            model_members=model_members,
            physical_copy_root=physical_copy_root,
            output_dir=attempt_dir / "recovery-output",
            failed_terminal=failed_terminal,
            failed_terminal_sha256=hashlib.sha256(failed_terminal_raw).hexdigest(),
            accepted_receipts={
                "synthetic_archive_verification": True,
                "accepted_archive_labels": sorted(accepted_members),
            },
            authorization=authorization,
            authenticated_physical_inputs={
                source: experiment_lifecycle.artifact_sha256(path)
                for source, path in copied.items()
            },
            expected_simulations=fixture["expected_simulations"],
        )
    finally:
        for path, raw in originals.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)


def _run_recovery_attempt(attempt_dir: Path) -> dict[str, Any]:
    """Execute only from the common lifecycle's frozen recovery attempt."""
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    if (
        manifest.get("attempt_id") != RECOVERY_ATTEMPT_ID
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
    configuration = manifest.get("configuration", {})
    authorization = configuration.get("registration_pr_authorization", {})
    recovery_pr_number = authorization.get("pull_number")
    source_registration_text = configuration.get("source_registration_path")
    if (
        type(recovery_pr_number) is not int
        or not isinstance(source_registration_text, str)
        or not source_registration_text
    ):
        raise PermissionError("seed643_recovery_frozen_authorization_config_invalid")
    source_registration_path = Path(source_registration_text)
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
        or manifest.get("resource_budget") != expected_resource_budget
        or manifest.get("output_paths") != expected["outputs"]
        or manifest.get("publication_outputs") != expected["publication_outputs"]
        or manifest.get("random_seeds") != expected["random_seeds"]
        or manifest.get("environment", {}).get("OPENBLAS_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("OMP_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("MKL_NUM_THREADS") != "1"
        or manifest.get("environment", {}).get("CUDA_VISIBLE_DEVICES") != ""
        or any(
            manifest.get("environment", {}).get(name) != value
            for name, value in expected["environment"].items()
        )
    ):
        raise PermissionError("seed643_recovery_frozen_manifest_binding_invalid")
    with _recovery_limits():
        synthetic_fixture = expected["configuration"].get("synthetic_fixture")
        if synthetic_fixture is not None:
            result = _run_synthetic_fixture_attempt(
                attempt_dir,
                source_registration_path=source_registration_path,
                recovery_pr_number=recovery_pr_number,
                fixture=synthetic_fixture,
                authorization=expected["configuration"][
                    "registration_pr_authorization"
                ],
            )
            if _artifact_tree_bytes(attempt_dir) > RECOVERY_STORAGE_LIMIT_BYTES:
                raise OSError("seed643_recovery_storage_limit_exceeded")
            return result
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
            attempt_dir.name == RECOVERY_ATTEMPT_ID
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
