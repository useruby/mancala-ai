"""Seed 643 owner-merge authorization and standard lifecycle freeze binding."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from ml.alphazero_lite import experiment_lifecycle as lifecycle
from ml.alphazero_lite.seed641_authorization import (
    PROJECT_OWNER,
    REPOSITORY,
    _github_json,
    _git,
    _git_bytes,
    _is_ancestor,
)

EXPERIMENT_ID = "seed643-prospective-controlled-mcts-attribution"
REGISTRATION_PATH = f"docs/experiments/{EXPERIMENT_ID}/registration.json"
ATTEMPT_ID = "attempt-0002"
EXPECTED_BIN_COUNTS = {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102}
EXPECTED_MODELS = {
    "B512": "bd181ef6c9ea99902d0a02bec1fa30b7b73c0827f5a38b06e839d1ab3375824c",
    "S615": "cdf1e36c4c9374f28b182757b12471b3f00567eb59825bb938435cb56cf8d780",
}
MODEL_ARTIFACT_SOURCE_COMMIT = "036e45d3a037cd6791addf94e47a86e6741abf73"
EXPECTED_MODEL_MEMBERS = {
    "B512": {
        "model.npz": "bd181ef6c9ea99902d0a02bec1fa30b7b73c0827f5a38b06e839d1ab3375824c",
        "weights.json": "d3effd234fe657fd8be3e3896153441d75ba338e83e83b66d7541936b3c01ccd",
        "metadata.json": "510d4d5056d1b68ddd83eed89a4e8da13e9305d2fa39a46eefcebcf13334dce6",
    },
    "S615": {
        "model.npz": "cdf1e36c4c9374f28b182757b12471b3f00567eb59825bb938435cb56cf8d780",
        "weights.json": "8f36140461390d317e7e5bcf604357ca65fa1b605bd1e9562bf923b840e13433",
        "metadata.json": "24e42998824856d0242e04ff8a98431b139375e0bc4540d759373ccb335983b3",
    },
}
MODEL_ARCHIVE_PREFIX = (
    "docs/data/seed615-source-opening-diversity/evaluation-preparation/"
    "runtime-artifacts/"
)
EXPECTED_PROTOCOL_DOCS = {
    "docs/experiment-execution-protocol.md",
    "docs/seed623-631-execution-contract-amendment.md",
    "docs/seed623-prospective-exact-quality-benchmark.md",
}
AUTHORIZATION_CORRECTION = {
    "schema": "seed643-direct-pr-authorization-v1",
    "historical_registration_pr": 652,
    "historical_merge_commit": "5497500133b6c6ab23d23fdd104006327891e07a",
    "lookup": "explicit_pull_number_direct_github_endpoint",
    "execution_commit": "corrective_pr_owner_merge_commit",
    "rationale": "PR #652 is owner-merged, but GitHub's commit-to-PR association endpoint returned no association for its merge commit. The corrected entry point accepts the corrective PR number solely as a lookup parameter and independently validates PR metadata, Git ancestry, inclusion of this amendment, the exact registration blob and digest, and registered protocol hashes. PR #652 and its merge commit remain historical evidence; execution is bound only to the exact owner-merged corrective PR commit.",
}
CORRECTIVE_ATTEMPT_AUTHORIZATION = {
    "schema": "seed643-single-corrective-attempt-v1",
    "failed_attempt_id": "attempt-0001",
    "authorized_attempt_ids": ["attempt-0002"],
    "maximum_corrected_attempts": 1,
    "reason": "Implementation error: JSONL streams were opened in binary mode while production search wrote text.",
    "failure_evidence": {
        "source_commit": "0bc8e5926e5f563e943797df5253f0a6831a046c",
        "manifest_path": "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0001/manifest.json",
        "manifest_sha256": "8f31a113cdf581054e94e4f0a4e8c6fbdbe7984d1c0eec57d348a91b8822f54b",
        "failed_receipt_path": "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0001/failed.json",
        "failed_receipt_sha256": "a3b1fd65cb2d7c829c2e01dabfe5dcba222e9b9e803e3303f939958cc99bfe40",
        "archive_path": "/home/alex/mancala-ai-experiment-archives/seed643-prospective-controlled-mcts-attribution--attempt-0001.tar.zst",
        "archive_sha256": "1d93eb8bcceb0920558851a24f04866618bf79437d72c1a4e8ecf09cb09dc151",
        "archive_manifest_path": "/home/alex/mancala-ai-experiment-archives/seed643-prospective-controlled-mcts-attribution--attempt-0001.archive-manifest.json",
        "archive_manifest_sha256": "7247d73a183379857210b25b4b3ea85802f68c9255be267ceaa3b9f83adce20d",
        "archive_member_count": 15,
        "archive_member_inventory_sha256": "7adc3cbfe2a3477f5874ca2229c761ef6179172cbf2a6913b1ef5202562bb989",
    },
    "execution_authorization": "Only attempt-0002 may be frozen and executed, after this amendment is merged by useruby. Bind to the exact corrective owner-merge commit using the registered direct pull-request-number authorization mechanism. No further retries or workloads are authorized.",
}
SEED642_PUBLICATION_FILES = {
    "archive-reference.json",
    "completed.json",
    "authentication.json",
    "manifest.json",
    "results.json",
    "execution-receipt.json",
    "stdout.log",
    "stderr.log",
    "publication-manifest.json",
    "report.md",
    "independent-verification.json",
    "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json",
}


def validate_registration(registration: dict[str, Any]) -> None:
    budgets = registration.get("resource_budgets", {})
    population = registration.get("population_identity", {})
    criteria = registration.get("acceptance_criteria", [])
    if (
        registration.get("schema") != lifecycle.REGISTRATION_SCHEMA
        or registration.get("experiment_id") != EXPERIMENT_ID
        or registration.get("experiment_type") != "prospective_benchmark"
        or registration.get("random_seeds") != [64320261201, 64320261202]
        or registration.get("checkpoint_identity") != EXPECTED_MODELS
        or registration.get("model_artifact_bundle", {}).get("source_git_commit")
        != MODEL_ARTIFACT_SOURCE_COMMIT
        or registration.get("model_artifact_bundle", {}).get("members")
        != EXPECTED_MODEL_MEMBERS
        or registration.get("model_artifact_bundle", {}).get("archive_sha256")
        != registration.get("input_artifacts", {}).get(
            registration.get("model_artifact_bundle", {}).get("archive_path")
        )
        or population.get("population_size") != 512
        or population.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
        or population.get("stone_bin_quotas") != EXPECTED_BIN_COUNTS
        or population.get("seed639_high_tv_subset_count") != 64
        or population.get("seed639_high_tv_subset_sha256")
        != "ea42b27f1163e33be1d7adc0c7ac89136c5d9befaf7c48983c0a28fd75564497"
        or budgets.get("simulations") != 196608
        or budgets.get("state_arm_pairs") != 1536
        or budgets.get("worker_count") != 1
        or budgets.get("execution_concurrency") != 1
        or budgets.get("wall_time_limit_seconds") != 14_400
        or budgets.get("cpu_time_limit_seconds") != 14_400
        or budgets.get("process_rss_limit_bytes") != 8_589_934_592
        or budgets.get("output_and_temporary_storage_limit_bytes") != 5_368_709_120
        or budgets.get("minimum_free_disk_bytes") != 10_737_418_240
        or budgets.get("opening_bootstrap_replicates") != 20_000
        or budgets.get("expected_runtime_seconds") != 7_200
        or budgets.get("verification_wall_time_limit_seconds") != 14_400
        or budgets.get("verification_cpu_time_limit_seconds") != 14_400
        or budgets.get("verification_process_rss_limit_bytes") != 8_589_934_592
        or budgets.get("verification_output_storage_limit_bytes") != 12_884_901_888
        or budgets.get("verification_minimum_free_disk_bytes") != 21_474_836_480
        or len(criteria) < 9
        or set(registration.get("protocol_documents", {})) != EXPECTED_PROTOCOL_DOCS
        or registration.get("accepted_upstream_publications", {})
        .get("seed642_results_pr", {})
        .get("pull_number")
        != 651
        or registration.get("accepted_upstream_publications", {})
        .get("seed642_results_pr", {})
        .get("merge_commit")
        != "58f2b3f53844fe6b1a1cc7e501a54c09ea7e7d34"
        or registration.get("accepted_upstream_publications", {})
        .get("seed642_results_pr", {})
        .get("merged_by")
        != PROJECT_OWNER
        or not registration.get("input_artifacts")
        or registration.get("authorization_correction") != AUTHORIZATION_CORRECTION
        or registration.get("corrective_attempt_authorization")
        != CORRECTIVE_ATTEMPT_AUTHORIZATION
    ):
        raise PermissionError("seed643_registration_scope_or_budget_invalid")
    scope = registration.get("execution_scope", "").lower()
    forbidden = ("training", "arena evaluation", "candidate promotion")
    if any(claim not in scope for claim in forbidden):
        raise PermissionError("seed643_execution_scope_missing_exclusions")


def authorize_execution(
    registration_path: Path, source_commit: str, pull_number: int
) -> dict[str, Any]:
    """Authenticate the explicitly selected PR directly; its number is not approval."""
    if type(pull_number) is not int or pull_number <= 0:
        raise PermissionError("seed643_registration_pr_number_invalid")
    if registration_path.is_symlink() or not registration_path.is_file():
        raise PermissionError("seed643_registration_file_invalid")
    raw = registration_path.read_bytes()
    registration = json.loads(raw)
    validate_registration(registration)
    root = Path(_git(registration_path.parent, "rev-parse", "--show-toplevel"))
    if registration_path.resolve().relative_to(root).as_posix() != REGISTRATION_PATH:
        raise PermissionError("seed643_registration_path_invalid")
    if _git_bytes(root, "show", f"{source_commit}:{REGISTRATION_PATH}") != raw:
        raise PermissionError("seed643_registration_blob_mismatch")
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
        or pull.get("merge_commit_sha") != source_commit
        or base.get("ref") != "main"
        or base.get("repo", {}).get("full_name") != REPOSITORY
        or not isinstance(base_sha, str)
        or not isinstance(head_sha, str)
        or _git(root, "rev-parse", "--verify", f"{base_sha}^{{commit}}") != base_sha
        or _git(root, "rev-parse", "--verify", f"{head_sha}^{{commit}}") != head_sha
        or not _is_ancestor(root, base_sha, source_commit)
        or not _is_ancestor(root, head_sha, source_commit)
    ):
        raise PermissionError("seed643_registration_pr_metadata_invalid")
    files = _github_json(f"repos/{REPOSITORY}/pulls/{pull_number}/files?per_page=100")
    if not any(row.get("filename") == REGISTRATION_PATH for row in files):
        raise PermissionError("seed643_registration_amendment_missing_from_pr")
    for relative, expected in registration["protocol_documents"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise PermissionError("seed643_protocol_path_invalid")
        blob = _git_bytes(root, "show", f"{source_commit}:{relative}")
        if hashlib.sha256(blob).hexdigest() != expected:
            raise PermissionError(f"seed643_protocol_hash_mismatch:{relative}")
    return {
        "pull_number": pull_number,
        "pr_url": pull.get("html_url"),
        "merge_commit": source_commit,
        "merged_at": pull["merged_at"],
        "merged_by": PROJECT_OWNER,
        "registration_sha256": hashlib.sha256(raw).hexdigest(),
        "registration_path": REGISTRATION_PATH,
        "source_tree": _git(root, "rev-parse", f"{source_commit}^{{tree}}"),
    }


def _validate_registered_inputs(registration: dict[str, Any]) -> None:
    for raw, expected in registration["input_artifacts"].items():
        if lifecycle.artifact_sha256(Path(raw)) != expected:
            raise PermissionError(f"seed643_input_artifact_hash_mismatch:{raw}")
    failure = registration["corrective_attempt_authorization"]["failure_evidence"]
    archive_verification = lifecycle.verify_archive(
        Path(failure["archive_path"]), Path(failure["archive_manifest_path"])
    )
    if (
        archive_verification.get("attempt_id") != "attempt-0001"
        or archive_verification.get("manifest_sha256") != failure["manifest_sha256"]
        or archive_verification.get("required_artifact_inventory_sha256")
        != failure["archive_member_inventory_sha256"]
        or archive_verification.get("archive_sha256") != failure["archive_sha256"]
    ):
        raise PermissionError("seed643_failed_attempt_archive_binding_mismatch")


def _hardware_identity() -> dict[str, Any]:
    cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
    cpu_model = next(
        (
            line.split(":", 1)[1].strip()
            for line in cpu_info
            if line.startswith("model name")
        ),
        None,
    )
    if cpu_model is None or os.cpu_count() is None:
        raise PermissionError("seed643_cpu_hardware_identity_unavailable")
    return {
        "cpu_architecture": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": os.sysconf("SC_PHYS_PAGES")
        * os.sysconf("SC_PAGE_SIZE"),
    }


def authenticate_runtime_identity(registration: dict[str, Any]) -> dict[str, str]:
    """Verify the registered interpreter, NumPy lock, and archive/auth binaries."""
    runtime = registration["runtime_identity"]
    if (
        sys.executable != runtime["python_executable"]
        or platform.python_version() != runtime["python_version"]
        or platform.platform() != runtime["platform"]
        or np.__version__ != runtime["numpy_version"]
        or _hardware_identity()
        != {
            key: runtime[key]
            for key in (
                "cpu_architecture",
                "cpu_model",
                "logical_cpu_count",
                "physical_memory_bytes",
            )
        }
    ):
        raise PermissionError("seed643_registered_runtime_mismatch")
    lock_candidates = [
        Path(path)
        for path in registration["input_artifacts"]
        if path.endswith(runtime["dependency_lock"])
    ]
    if (
        len(lock_candidates) != 1
        or lifecycle.sha256_file(lock_candidates[0])
        != runtime["dependency_lock_sha256"]
    ):
        raise PermissionError("seed643_dependency_lock_identity_mismatch")
    result: dict[str, str] = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_full_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        **_hardware_identity(),
        "dependency_lock_sha256": runtime["dependency_lock_sha256"],
    }
    for name in ("git", "zstd", "gh"):
        executable = runtime[f"{name}_path"]
        if shutil.which(name) != executable:
            raise PermissionError(f"seed643_registered_binary_path_mismatch:{name}")
        completed = subprocess.run(
            [executable, "--version"], check=True, capture_output=True, text=True
        )
        version = completed.stdout.splitlines()[0].strip()
        digest = lifecycle.artifact_sha256(Path(executable))
        if (
            version != runtime[f"{name}_version"]
            or digest != runtime[f"{name}_sha256"]
            or digest != registration["input_artifacts"].get(executable)
        ):
            raise PermissionError(f"seed643_registered_binary_identity_mismatch:{name}")
        result[f"{name}_path"] = executable
        result[f"{name}_version"] = version
        result[f"{name}_sha256"] = digest
    return result


def authenticate_model_artifact_bundle(
    registration: dict[str, Any],
    *,
    archive_path_override: Path | None = None,
    repository_root: Path | None = None,
) -> dict[str, dict[str, bytes]]:
    """Authenticate model bytes from a Git-object export, never a retained worktree."""
    bundle = registration["model_artifact_bundle"]
    archive = (
        archive_path_override
        if archive_path_override is not None
        else Path(bundle["archive_path"])
    )
    if lifecycle.artifact_sha256(archive) != bundle["archive_sha256"]:
        raise PermissionError("seed643_model_bundle_archive_hash_mismatch")
    root = repository_root or Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    source_commit = bundle["source_git_commit"]
    if source_commit != MODEL_ARTIFACT_SOURCE_COMMIT or not _is_ancestor(
        root, source_commit, registration["base_commit"]
    ):
        raise PermissionError("seed643_model_bundle_git_source_mismatch")
    expected: dict[str, str] = {
        f"{MODEL_ARCHIVE_PREFIX}{model}/{filename}": digest
        for model, files in EXPECTED_MODEL_MEMBERS.items()
        for filename, digest in files.items()
    }
    loaded: dict[str, bytes] = {}
    seen: set[str] = set()
    try:
        with tarfile.open(archive, mode="r:") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or member.name in seen:
                    raise PermissionError("seed643_model_bundle_unsafe_member")
                if member.isdir():
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise PermissionError("seed643_model_bundle_nonregular_member")
                seen.add(member.name)
                expected_sha = expected.get(member.name)
                stream = tar.extractfile(member)
                if expected_sha is None or stream is None:
                    raise PermissionError("seed643_model_bundle_unregistered_member")
                raw = stream.read()
                if hashlib.sha256(raw).hexdigest() != expected_sha:
                    raise PermissionError(
                        f"seed643_model_bundle_member_hash_mismatch:{member.name}"
                    )
                if _git_bytes(root, "show", f"{source_commit}:{member.name}") != raw:
                    raise PermissionError(
                        f"seed643_model_bundle_git_blob_mismatch:{member.name}"
                    )
                loaded[member.name] = raw
    except (OSError, tarfile.TarError) as error:
        raise PermissionError("seed643_model_bundle_archive_unreadable") from error
    if seen != set(expected):
        raise PermissionError("seed643_model_bundle_member_inventory_mismatch")
    result: dict[str, dict[str, bytes]] = {"B512": {}, "S615": {}}
    for model, files in EXPECTED_MODEL_MEMBERS.items():
        for filename in files:
            member_name = f"{MODEL_ARCHIVE_PREFIX}{model}/{filename}"
            result[model][filename] = loaded[member_name]
        metadata = json.loads(result[model]["metadata.json"])
        if (
            metadata.get("framework") != "numpy"
            or metadata.get("input_encoding") != "kalah_v3"
            or metadata.get("artifacts", {}).get("weights_sha256") != files["model.npz"]
            or metadata.get("artifacts", {}).get("weights_json_sha256")
            != files["weights.json"]
        ):
            raise PermissionError(f"seed643_model_bundle_metadata_mismatch:{model}")
    return result


def authenticate_seed642_results_publication(
    registration: dict[str, Any], source_commit: str
) -> dict[str, Any]:
    """Rebind accepted Seed 642 results to owner-merged PR #651 GitHub metadata."""
    publication = registration["accepted_upstream_publications"]["seed642_results_pr"]
    pull_number = publication["pull_number"]
    pull = _github_json(f"repos/{REPOSITORY}/pulls/{pull_number}")
    base = pull.get("base", {})
    if (
        pull.get("state") != "closed"
        or not pull.get("merged_at")
        or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
        or pull.get("merge_commit_sha") != publication["merge_commit"]
        or pull.get("html_url") != publication["url"]
        or pull.get("merged_at") != publication["merged_at"]
        or base.get("ref") != "main"
        or base.get("repo", {}).get("full_name") != REPOSITORY
        or not _is_ancestor(
            Path(_git(Path.cwd(), "rev-parse", "--show-toplevel")),
            publication["merge_commit"],
            source_commit,
        )
    ):
        raise PermissionError("seed643_seed642_results_pr_authorization_invalid")
    files = _github_json(f"repos/{REPOSITORY}/pulls/{pull_number}/files?per_page=100")
    publication_path = publication["publication_manifest"]
    changed = {row.get("filename") for row in files}
    publication_dir = Path(publication_path).parent
    required = {
        (publication_dir / name).as_posix() for name in SEED642_PUBLICATION_FILES
    }
    if not required.issubset(changed):
        raise PermissionError("seed643_seed642_results_pr_file_set_incomplete")
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    selected_manifest_paths = [
        Path(path)
        for path in registration["input_artifacts"]
        if path.endswith(
            "seed636-prospective-population/attempt-0001/selected-state-manifest.json"
        )
    ]
    if len(selected_manifest_paths) != 1:
        raise PermissionError("seed643_seed642_publication_root_binding_missing")
    accepted_repository_root = selected_manifest_paths[0].parents[4]
    for relative in required:
        blob = _git_bytes(root, "show", f"{publication['merge_commit']}:{relative}")
        logical_path = accepted_repository_root / relative
        local = lifecycle.registered_input_path(registration, str(logical_path))
        if (
            not local.is_file()
            or hashlib.sha256(blob).hexdigest()
            != hashlib.sha256(local.read_bytes()).hexdigest()
        ):
            raise PermissionError(f"seed643_seed642_published_blob_mismatch:{relative}")
    return {
        "pull_number": pull_number,
        "url": pull["html_url"],
        "merge_commit": pull["merge_commit_sha"],
        "merged_at": pull["merged_at"],
        "merged_by": PROJECT_OWNER,
        "publication_manifest": publication_path,
        "publication_files": sorted(required),
    }


def prepare_freeze_spec(worktree: Path, pull_number: int) -> dict[str, Any]:
    worktree = worktree.resolve(strict=True)
    registration, registration_path = lifecycle.load_worktree_registration(worktree)
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed643_worktree_registration_path_invalid")
    source_commit = _git(worktree, "rev-parse", "HEAD")
    authorization = authorize_execution(
        worktree / registration_path, source_commit, pull_number
    )
    if authorization["merge_commit"] != source_commit:
        raise PermissionError("seed643_freeze_requires_registration_merge_commit")
    _validate_registered_inputs(registration)
    runtime_versions = authenticate_runtime_identity(registration)
    attempt_dir = worktree / ".experiment/runtime/attempts" / ATTEMPT_ID
    resources = registration["resource_budgets"]
    return {
        "attempt_id": ATTEMPT_ID,
        "command": [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed643_mcts_attribution",
            "run",
            "--attempt-dir",
            str(attempt_dir),
        ],
        "configuration": {
            "registration_pr_authorization": authorization,
            "arms": {
                "A": ["B512", "B512"],
                "B": ["S615", "S615"],
                "C": ["S615", "B512"],
            },
            "simulations_per_state_arm": 128,
            "expected_state_arm_pairs": 1536,
            "expected_simulations": 196608,
            "c_puct": 1.25,
            "fpu_mode": "zero",
            "root_fpu_mode": None,
            "normalize_values": False,
            "root_policy_mode": "visit_count",
            "root_temperature": 0.0,
            "tactical_root_bias": 0.0,
            "root_noise": False,
            "exact_root_solving": False,
            "exact_leaf_solving": False,
            "subtree_reuse": False,
            "evaluation_cache_reuse": False,
            "selection_trace_capture": True,
            "analysis_seed": 64320261202,
            "seed_formula": "sha256(seed643-prospective-controlled-mcts-attribution:v1:64320261201:canonical_identity:arm)[:8], big-endian unsigned",
            "independent_verification_resource_budget": {
                "wall_time_limit_seconds": resources[
                    "verification_wall_time_limit_seconds"
                ],
                "cpu_time_limit_seconds": resources[
                    "verification_cpu_time_limit_seconds"
                ],
                "process_rss_limit_bytes": resources[
                    "verification_process_rss_limit_bytes"
                ],
                "output_and_temporary_storage_limit_bytes": resources[
                    "verification_output_storage_limit_bytes"
                ],
                "minimum_free_disk_bytes": resources[
                    "verification_minimum_free_disk_bytes"
                ],
            },
            "cohort_inventory_sha256": registration["population_identity"][
                "selected_inventory_sha256"
            ],
            "high_tv_subset_sha256": registration["population_identity"][
                "seed639_high_tv_subset_sha256"
            ],
        },
        "runtime_versions": runtime_versions,
        "device": {
            "kind": "cpu",
            "platform": platform.platform(),
            **_hardware_identity(),
        },
        "worker_count": 1,
        "expected_runtime_seconds": resources["expected_runtime_seconds"],
        "wall_time_limit_seconds": resources["wall_time_limit_seconds"],
        "minimum_free_disk_bytes": resources["minimum_free_disk_bytes"],
        "additional_resource_limits": {
            "cpu_time_seconds": resources["cpu_time_limit_seconds"],
            "address_space_bytes": resources["process_rss_limit_bytes"],
            "output_storage_bytes": resources[
                "output_and_temporary_storage_limit_bytes"
            ],
        },
        "outputs": [
            "authentication.json",
            "authenticated-model-artifacts",
            "search-records.jsonl",
            "network-expansions.jsonl",
            "simulation-traces.jsonl",
            "results.json",
            "execution-receipt.json",
        ],
        "publication_outputs": [
            "authentication.json",
            "results.json",
            "execution-receipt.json",
        ],
        "input_artifacts": registration["input_artifacts"],
        "random_seeds": registration["random_seeds"],
        "environment": registration["execution_environment"],
    }


def validate_attempt(attempt_dir: Path, *, purpose: str) -> dict[str, Any]:
    if purpose not in {"execute", "verify"} or attempt_dir.name != ATTEMPT_ID:
        raise PermissionError("seed643_attempt_identity_or_purpose_invalid")
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    worktree = Path(manifest["worktree_path"]).resolve(strict=True)
    registration, registration_path = lifecycle.load_worktree_registration(worktree)
    validate_registration(registration)
    authorization_receipt = manifest.get("configuration", {}).get(
        "registration_pr_authorization", {}
    )
    pull_number = authorization_receipt.get("pull_number")
    authorization = authorize_execution(
        worktree / registration_path, manifest["source_commit"], pull_number
    )
    expected = prepare_freeze_spec(worktree, pull_number)
    if (
        manifest.get("schema") != lifecycle.SCHEMA
        or manifest.get("status") != "frozen"
        or manifest.get("experiment_id") != EXPERIMENT_ID
        or manifest.get("experiment_type") != "prospective_benchmark"
        or manifest.get("attempt_id") != ATTEMPT_ID
        or manifest.get("registration_sha256") != authorization["registration_sha256"]
        or manifest.get("source_commit") != authorization["merge_commit"]
        or manifest.get("execution_source_identity") != authorization["source_tree"]
        or _git(worktree, "rev-parse", "HEAD") != authorization["merge_commit"]
        or _git(worktree, "rev-parse", "HEAD^{tree}") != authorization["source_tree"]
        or manifest.get("configuration") != expected["configuration"]
        or manifest.get("command") != expected["command"]
        or manifest.get("worker_count") != 1
        or manifest.get("random_seeds") != registration["random_seeds"]
        or manifest.get("runtime_versions")
        != {
            "python": sys.version,
            "platform": platform.platform(),
            **expected["runtime_versions"],
        }
        or manifest.get("device") != expected["device"]
        or manifest.get("input_artifacts")
        != {
            str(Path(path).absolute()): digest
            for path, digest in registration["input_artifacts"].items()
        }
        or manifest.get("resource_budget")
        != {
            "expected_runtime_seconds": expected["expected_runtime_seconds"],
            "wall_time_limit_seconds": expected["wall_time_limit_seconds"],
            "minimum_free_disk_bytes": expected["minimum_free_disk_bytes"],
            "additional_limits": expected["additional_resource_limits"],
        }
        or manifest.get("output_paths") != expected["outputs"]
        or manifest.get("publication_outputs") != expected["publication_outputs"]
        or manifest.get("environment") != expected["environment"]
        or attempt_dir != worktree / ".experiment/runtime/attempts" / ATTEMPT_ID
    ):
        raise PermissionError("seed643_attempt_manifest_binding_invalid")
    if _git(worktree, "status", "--porcelain", "--untracked-files=all"):
        raise PermissionError("seed643_source_worktree_dirty")
    lifecycle._validate_experiment_worktree(worktree)
    _validate_registered_inputs(registration)
    start = attempt_dir / "started.json"
    if (
        start.is_symlink()
        or not start.is_file()
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
    ):
        raise PermissionError("seed643_lifecycle_start_receipt_missing")
    terminal = [
        attempt_dir / f"{name}.json"
        for name in ("completed", "failed", "interrupted")
        if (attempt_dir / f"{name}.json").is_file()
    ]
    if purpose == "execute" and terminal:
        raise PermissionError("seed643_attempt_already_terminal")
    if purpose == "verify":
        if len(terminal) != 1 or terminal[0].name != "completed.json":
            raise PermissionError("seed643_successful_terminal_required")
        if lifecycle.verify_attempt(attempt_dir).get("status") != "completed":
            raise PermissionError("seed643_lifecycle_verification_failed")
    return {
        "registration": registration,
        "manifest": manifest,
        "authorization": authorization,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare = subparsers.add_parser("prepare-freeze-spec")
    prepare.add_argument("--worktree", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--registration-pr-number", type=int, required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--worktree", type=Path, required=True)
    freeze.add_argument("--spec", type=Path, required=True)
    freeze.add_argument("--registration-pr-number", type=int, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare-freeze-spec":
        spec = prepare_freeze_spec(args.worktree, args.registration_pr_number)
        with args.output.open("xb") as stream:
            stream.write((json.dumps(spec, indent=2, sort_keys=True) + "\n").encode())
        result = {"spec": str(args.output)}
    else:
        expected = prepare_freeze_spec(args.worktree, args.registration_pr_number)
        if json.loads(args.spec.read_bytes()) != expected:
            raise PermissionError("seed643_freeze_spec_mismatch")
        attempt = lifecycle.freeze_attempt(args.worktree, **expected)
        result = {
            "attempt_dir": str(attempt),
            "manifest_sha256": lifecycle.sha256_file(attempt / "manifest.json"),
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
