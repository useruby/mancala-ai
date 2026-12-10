"""Owner-merge authorization for Seed 641 execution."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ml.alphazero_lite.seed641_exact_oracle_benchmark import (
    ATTEMPT_ID,
    EXPERIMENT_ID,
    REGISTRATION_PATH,
    build_freeze_spec,
)

REPOSITORY = "useruby/mancala-ai"
PROJECT_OWNER = "useruby"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _git_bytes(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True
    ).stdout


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return (
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "merge-base",
                "--is-ancestor",
                ancestor,
                descendant,
            ],
            capture_output=True,
        ).returncode
        == 0
    )


def _github_json(endpoint: str) -> Any:
    result = subprocess.run(
        ["gh", "api", endpoint], check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def _validate_registration(registration: dict[str, Any]) -> None:
    identity = registration.get("population_identity", {})
    budgets = registration.get("resource_budgets", {})
    if (
        registration.get("schema") != "mancala-experiment-registration-v1"
        or registration.get("experiment_id") != EXPERIMENT_ID
        or registration.get("experiment_type") != "exact_oracle_benchmark"
        or registration.get("authorization_contract")
        != "seed641-registration-pr-authorization-v1"
        or registration.get("random_seeds") != []
        or registration.get("execution_scope", "").count("512") == 0
        or identity.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
        or identity.get("full_population_legal_action_pairs") != 2003
        or identity.get("stone_bin_quotas")
        != {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102}
        or identity.get("seed639_high_tv_subset_count") != 64
        or identity.get("seed640_calibration_action_margins") != 82
        or budgets.get("wall_time_limit_seconds") != 86_400
        or budgets.get("projected_full_oracle_wall_time_limit_seconds") != 86_400
        or budgets.get("process_rss_limit_bytes") != 17_179_869_184
        or budgets.get("worker_count") != 1
        or budgets.get("execution_concurrency") != 1
        or budgets.get("solver_queries") != 512
        or budgets.get("legal_state_action_pairs") != 2003
    ):
        raise PermissionError("seed641_registration_scope_or_resource_binding_invalid")
    if not registration.get("protocol_documents"):
        raise PermissionError("seed641_protocol_documents_missing")


def authorize_execution(registration_path: Path, source_commit: str) -> dict[str, Any]:
    """Require exactly one owner-merged registration PR whose merge is source."""
    if registration_path.is_symlink() or not registration_path.is_file():
        raise PermissionError("seed641_registration_file_invalid")
    registration_raw = registration_path.read_bytes()
    registration = json.loads(registration_raw)
    _validate_registration(registration)
    root = Path(_git(registration_path.parent, "rev-parse", "--show-toplevel"))
    if registration_path.resolve().relative_to(root).as_posix() != REGISTRATION_PATH:
        raise PermissionError("seed641_registration_path_invalid")
    if (
        _git_bytes(root, "show", f"{source_commit}:{REGISTRATION_PATH}")
        != registration_raw
    ):
        raise PermissionError("seed641_registration_blob_mismatch")

    accepted: list[dict[str, Any]] = []
    for association in _github_json(
        f"repos/{REPOSITORY}/commits/{source_commit}/pulls"
    ):
        number = association.get("number")
        if type(number) is not int:
            continue
        pull = _github_json(f"repos/{REPOSITORY}/pulls/{number}")
        base = pull.get("base", {})
        base_commit = base.get("sha")
        if (
            pull.get("state") != "closed"
            or not pull.get("merged_at")
            or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
            or pull.get("merge_commit_sha") != source_commit
            or base.get("ref") != "main"
            or base.get("repo", {}).get("full_name") != REPOSITORY
            or not isinstance(base_commit, str)
            or _git(root, "rev-parse", "--verify", f"{base_commit}^{{commit}}")
            != base_commit
            or not _is_ancestor(root, base_commit, source_commit)
            or not isinstance(pull.get("head", {}).get("sha"), str)
            or not _is_ancestor(root, pull["head"]["sha"], source_commit)
        ):
            continue
        changed_files = _github_json(
            f"repos/{REPOSITORY}/pulls/{number}/files?per_page=100"
        )
        if not any(file.get("filename") == REGISTRATION_PATH for file in changed_files):
            continue
        try:
            prior_registration = _git_bytes(
                root, "show", f"{base_commit}:{REGISTRATION_PATH}"
            )
        except subprocess.CalledProcessError:
            prior_registration = None
        if prior_registration == registration_raw:
            continue
        for relative, expected in registration["protocol_documents"].items():
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise PermissionError("seed641_protocol_path_invalid")
            blob = subprocess.run(
                ["git", "-C", str(root), "show", f"{source_commit}:{relative}"],
                check=True,
                capture_output=True,
            ).stdout
            if hashlib.sha256(blob).hexdigest() != expected:
                raise PermissionError(f"seed641_protocol_blob_hash_mismatch:{relative}")
        accepted.append(
            {
                "pull_number": number,
                "pr_url": pull.get("html_url"),
                "merge_commit": source_commit,
                "merged_at": pull["merged_at"],
                "merged_by": PROJECT_OWNER,
                "registration_sha256": hashlib.sha256(registration_raw).hexdigest(),
                "source_tree": _git(root, "rev-parse", f"{source_commit}^{{tree}}"),
                "registration_path": REGISTRATION_PATH,
            }
        )
    if len(accepted) != 1:
        raise PermissionError("seed641_unique_owner_merged_registration_pr_required")
    return accepted[0]


def validate_attempt(attempt_dir: Path, *, purpose: str) -> dict[str, Any]:
    """Bind execution to the frozen exact merge, source tree, and attempt manifest."""
    from ml.alphazero_lite import experiment_lifecycle

    if purpose not in {"execute", "verify"} or attempt_dir.name != ATTEMPT_ID:
        raise PermissionError("seed641_attempt_identity_or_purpose_invalid")
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    worktree = Path(manifest["worktree_path"]).resolve(strict=True)
    registration, path = experiment_lifecycle.load_worktree_registration(worktree)
    if path != REGISTRATION_PATH:
        raise PermissionError("seed641_attempt_registration_invalid")
    experiment_lifecycle._validate_experiment_worktree(worktree)
    if (
        manifest.get("schema") != experiment_lifecycle.SCHEMA
        or manifest.get("status") != "frozen"
        or manifest.get("worktree_path") != str(worktree)
        or manifest.get("experiment_type") != registration["experiment_type"]
        or manifest.get("authorization_reference")
        != registration.get("authorization_reference")
        or manifest.get("hypothesis") != registration["hypothesis"]
        or manifest.get("objective") != registration["objective"]
        or manifest.get("base_commit") != registration["base_commit"]
    ):
        raise PermissionError("seed641_lifecycle_manifest_registration_binding_invalid")
    authorization = authorize_execution(worktree / path, manifest["source_commit"])
    expected = build_freeze_spec(worktree)
    expected["configuration"]["registration_pr_authorization"] = authorization
    expected_runtime_versions = {
        "python": sys.version,
        "platform": registration["runtime_identity"]["platform"],
        **expected["runtime_versions"],
    }
    expected_inputs = {
        str(Path(path).absolute()): digest
        for path, digest in registration["input_artifacts"].items()
    }
    current_commit = _git(worktree, "rev-parse", "HEAD")
    current_tree = _git(worktree, "rev-parse", "HEAD^{tree}")
    registration_digest = hashlib.sha256(
        (worktree / REGISTRATION_PATH).read_bytes()
    ).hexdigest()
    expected_budget = {
        "expected_runtime_seconds": expected["expected_runtime_seconds"],
        "wall_time_limit_seconds": expected["wall_time_limit_seconds"],
        "minimum_free_disk_bytes": expected["minimum_free_disk_bytes"],
        "additional_limits": expected["additional_resource_limits"],
    }
    if (
        manifest.get("experiment_id") != EXPERIMENT_ID
        or manifest.get("attempt_id") != ATTEMPT_ID
        or manifest.get("registration_path") != REGISTRATION_PATH
        or manifest.get("registration_sha256") != registration_digest
        or manifest.get("source_commit") != authorization["merge_commit"]
        or manifest.get("execution_source_identity") != authorization["source_tree"]
        or manifest.get("source_commit") != current_commit
        or manifest.get("execution_source_identity") != current_tree
        or manifest.get("configuration") != expected["configuration"]
        or manifest.get("command") != expected["command"]
        or manifest.get("input_artifacts") != expected_inputs
        or manifest.get("random_seeds") != []
        or manifest.get("runtime_versions") != expected_runtime_versions
        or manifest.get("environment") != registration["execution_environment"]
        or manifest.get("resource_budget") != expected_budget
        or manifest.get("output_paths") != expected["outputs"]
        or manifest.get("publication_outputs") != expected["publication_outputs"]
        or manifest.get("device") != expected["device"]
        or manifest.get("worker_count") != 1
        or attempt_dir != worktree / ".experiment/runtime/attempts" / ATTEMPT_ID
    ):
        raise PermissionError("seed641_attempt_manifest_binding_invalid")
    dirty = _git(worktree, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise PermissionError("seed641_source_worktree_dirty")
    started_path = attempt_dir / "started.json"
    if started_path.is_symlink() or not started_path.is_file():
        raise PermissionError("seed641_lifecycle_start_receipt_missing")
    started = json.loads(started_path.read_bytes())
    if (
        type(started.get("monotonic_ns")) is not int
        or started["monotonic_ns"] <= 0
        or not isinstance(started.get("started_at"), str)
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
    ):
        raise PermissionError("seed641_lifecycle_start_receipt_invalid")
    terminal_records = [
        attempt_dir / f"{name}.json"
        for name in ("completed", "failed", "interrupted")
        if (attempt_dir / f"{name}.json").is_file()
    ]
    if purpose == "execute" and terminal_records:
        raise PermissionError("seed641_attempt_already_terminal")
    if purpose == "verify":
        if len(terminal_records) != 1 or terminal_records[0].name != "completed.json":
            raise PermissionError("seed641_successful_terminal_required")
        if (
            experiment_lifecycle.verify_attempt(attempt_dir).get("status")
            != "completed"
        ):
            raise PermissionError("seed641_lifecycle_verification_failed")
    return {
        "authorization": authorization,
        "registration": registration,
        "manifest": manifest,
    }
