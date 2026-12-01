"""Owner-merge and lifecycle binding for Seed 642 read-only analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed641_authorization import (
    PROJECT_OWNER,
    REPOSITORY,
    _github_json,
    _git,
    _git_bytes,
    _is_ancestor,
)

EXPERIMENT_ID = "seed642-prospective-raw-policy-exact-quality-diagnostic"
REGISTRATION_PATH = f"docs/experiments/{EXPERIMENT_ID}/registration.json"
ATTEMPT_ID = "attempt-0001"


def _validate_registration(registration: dict[str, Any]) -> None:
    if (
        registration.get("schema") != experiment_lifecycle.REGISTRATION_SCHEMA
        or registration.get("experiment_id") != EXPERIMENT_ID
        or registration.get("experiment_type") != "retrospective_diagnostic"
        or registration.get("random_seeds") != [64220261130]
        or registration.get("population_identity", {}).get("population_size") != 512
        or registration.get("population_identity", {}).get(
            "seed639_high_tv_subset_count"
        )
        != 64
        or registration.get("population_identity", {}).get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
        or registration.get("population_identity", {}).get("stone_bin_quotas")
        != {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102}
        or registration.get("resource_budgets", {}).get("worker_count") != 1
        or registration.get("resource_budgets", {}).get("execution_concurrency") != 1
        or registration.get("resource_budgets", {}).get("wall_time_limit_seconds")
        != 3600
        or registration.get("resource_budgets", {}).get("cpu_time_limit_seconds")
        != 3600
        or registration.get("resource_budgets", {}).get("process_rss_limit_bytes")
        != 4_294_967_296
        or registration.get("resource_budgets", {}).get(
            "output_and_temporary_storage_limit_bytes"
        )
        != 1_073_741_824
        or registration.get("resource_budgets", {}).get("minimum_free_disk_bytes")
        != 2_147_483_648
        or registration.get("resource_budgets", {}).get("bootstrap_replicates")
        != 20_000
        or not registration.get("protocol_documents")
        or not registration.get("input_artifacts")
    ):
        raise PermissionError("seed642_registration_scope_or_budget_invalid")
    scope = registration.get("execution_scope", "").lower()
    if any(
        claim in scope
        for claim in (
            "playing-strength improvement",
            "clean historical non-exposure",
            "candidate qualification",
        )
    ):
        raise PermissionError("seed642_registration_claim_scope_invalid")


def authorize_execution(registration_path: Path, source_commit: str) -> dict[str, Any]:
    """Require the unique owner-merged PR and bind registration/protocol Git blobs."""
    if registration_path.is_symlink() or not registration_path.is_file():
        raise PermissionError("seed642_registration_file_invalid")
    raw = registration_path.read_bytes()
    registration = json.loads(raw)
    _validate_registration(registration)
    root = Path(_git(registration_path.parent, "rev-parse", "--show-toplevel"))
    if registration_path.resolve().relative_to(root).as_posix() != REGISTRATION_PATH:
        raise PermissionError("seed642_registration_path_invalid")
    if _git_bytes(root, "show", f"{source_commit}:{REGISTRATION_PATH}") != raw:
        raise PermissionError("seed642_registration_blob_mismatch")

    accepted = []
    for association in _github_json(
        f"repos/{REPOSITORY}/commits/{source_commit}/pulls"
    ):
        number = association.get("number")
        if type(number) is not int:
            continue
        pull = _github_json(f"repos/{REPOSITORY}/pulls/{number}")
        base = pull.get("base", {})
        base_sha = base.get("sha")
        if (
            pull.get("state") != "closed"
            or not pull.get("merged_at")
            or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
            or pull.get("merge_commit_sha") != source_commit
            or base.get("ref") != "main"
            or base.get("repo", {}).get("full_name") != REPOSITORY
            or not isinstance(base_sha, str)
            or _git(root, "rev-parse", "--verify", f"{base_sha}^{{commit}}") != base_sha
            or not _is_ancestor(root, base_sha, source_commit)
            or not _is_ancestor(
                root, pull.get("head", {}).get("sha", ""), source_commit
            )
        ):
            continue
        changed = _github_json(f"repos/{REPOSITORY}/pulls/{number}/files?per_page=100")
        if not any(item.get("filename") == REGISTRATION_PATH for item in changed):
            continue
        for relative, expected in registration["protocol_documents"].items():
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                raise PermissionError("seed642_protocol_path_invalid")
            blob = _git_bytes(root, "show", f"{source_commit}:{relative}")
            if hashlib.sha256(blob).hexdigest() != expected:
                raise PermissionError(f"seed642_protocol_blob_hash_mismatch:{relative}")
        accepted.append(
            {
                "pull_number": number,
                "pr_url": pull.get("html_url"),
                "merge_commit": source_commit,
                "merged_at": pull["merged_at"],
                "merged_by": PROJECT_OWNER,
                "registration_sha256": hashlib.sha256(raw).hexdigest(),
                "registration_path": REGISTRATION_PATH,
                "source_tree": _git(root, "rev-parse", f"{source_commit}^{{tree}}"),
            }
        )
    if len(accepted) != 1:
        raise PermissionError("seed642_unique_owner_merged_registration_pr_required")
    return accepted[0]


def prepare_freeze_spec(worktree: Path) -> dict[str, Any]:
    """Build the exact lifecycle freeze from the owner-merged registration."""
    worktree = worktree.resolve(strict=True)
    registration, registration_path = experiment_lifecycle.load_worktree_registration(
        worktree
    )
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed642_worktree_registration_path_invalid")
    source_commit = _git(worktree, "rev-parse", "HEAD")
    authorization = authorize_execution(worktree / registration_path, source_commit)
    if authorization["merge_commit"] != source_commit:
        raise PermissionError("seed642_freeze_must_use_registration_merge_commit")
    _validate_registered_inputs(registration)
    attempt_dir = worktree / ".experiment/runtime/attempts" / ATTEMPT_ID
    resources = registration["resource_budgets"]
    return {
        "attempt_id": ATTEMPT_ID,
        "command": [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed642_raw_policy_exact_quality",
            "run",
            "--attempt-dir",
            str(attempt_dir),
        ],
        "configuration": {
            "registration_pr_authorization": authorization,
            "execution_scope": registration["execution_scope"],
            "analysis_seed": 64220261130,
            "bootstrap_replicates": 20_000,
            "selected_inventory_sha256": registration["population_identity"][
                "selected_inventory_sha256"
            ],
            "population_size": 512,
            "high_tv_subset_count": 64,
            "no_new_inference_or_search": True,
        },
        "runtime_versions": {
            "python": sys.version,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "device": {"kind": "cpu", "platform": platform.platform()},
        "worker_count": 1,
        "expected_runtime_seconds": 900,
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
            "joined-results.jsonl",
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


def _validate_registered_inputs(registration: dict[str, Any]) -> None:
    for raw_path, expected in registration["input_artifacts"].items():
        if experiment_lifecycle.artifact_sha256(Path(raw_path)) != expected:
            raise PermissionError(f"seed642_registered_input_hash_mismatch:{raw_path}")


def validate_attempt(attempt_dir: Path, *, purpose: str) -> dict[str, Any]:
    """Apply lifecycle, owner PR, source tree, inputs, and terminal-state safeguards."""
    if purpose not in {"execute", "verify"} or attempt_dir.name != ATTEMPT_ID:
        raise PermissionError("seed642_attempt_identity_or_purpose_invalid")
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    worktree = Path(manifest["worktree_path"]).resolve(strict=True)
    registration, registration_path = experiment_lifecycle.load_worktree_registration(
        worktree
    )
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed642_attempt_registration_invalid")
    experiment_lifecycle._validate_experiment_worktree(worktree)
    _validate_registration(registration)
    authorization = authorize_execution(
        worktree / registration_path, manifest["source_commit"]
    )
    expected = prepare_freeze_spec(worktree)
    if (
        manifest.get("schema") != experiment_lifecycle.SCHEMA
        or manifest.get("status") != "frozen"
        or manifest.get("experiment_id") != EXPERIMENT_ID
        or manifest.get("attempt_id") != ATTEMPT_ID
        or manifest.get("registration_sha256") != authorization["registration_sha256"]
        or manifest.get("source_commit") != authorization["merge_commit"]
        or manifest.get("execution_source_identity") != authorization["source_tree"]
        or _git(worktree, "rev-parse", "HEAD") != authorization["merge_commit"]
        or _git(worktree, "rev-parse", "HEAD^{tree}") != authorization["source_tree"]
        or manifest.get("input_artifacts")
        != {
            str(Path(path).absolute()): digest
            for path, digest in registration["input_artifacts"].items()
        }
        or manifest.get("random_seeds") != [64220261130]
        or manifest.get("worker_count") != 1
        or manifest.get("configuration") != expected["configuration"]
        or manifest.get("command") != expected["command"]
        or manifest.get("runtime_versions")
        != {
            "python": sys.version,
            "platform": platform.platform(),
            **expected["runtime_versions"],
        }
        or manifest.get("device") != expected["device"]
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
        raise PermissionError("seed642_attempt_manifest_binding_invalid")
    dirty = _git(worktree, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise PermissionError("seed642_source_worktree_dirty")
    start_path = attempt_dir / "started.json"
    if start_path.is_symlink() or not start_path.is_file():
        raise PermissionError("seed642_lifecycle_start_receipt_missing")
    started = json.loads(start_path.read_bytes())
    if (
        type(started.get("monotonic_ns")) is not int
        or started["monotonic_ns"] <= 0
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
    ):
        raise PermissionError("seed642_lifecycle_start_receipt_invalid")
    _validate_registered_inputs(registration)
    terminal = [
        attempt_dir / f"{name}.json"
        for name in ("completed", "failed", "interrupted")
        if (attempt_dir / f"{name}.json").is_file()
    ]
    if purpose == "execute" and terminal:
        raise PermissionError("seed642_attempt_already_terminal")
    if purpose == "verify":
        if len(terminal) != 1 or terminal[0].name != "completed.json":
            raise PermissionError("seed642_successful_terminal_required")
        lifecycle_receipt = experiment_lifecycle.verify_attempt(attempt_dir)
        if lifecycle_receipt.get("status") != "completed":
            raise PermissionError("seed642_lifecycle_verification_failed")
    return {
        "registration": registration,
        "manifest": manifest,
        "authorization": authorization,
    }


def main() -> None:
    """Prepare and freeze only the exact owner-merged Seed 642 registration."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    authorize_parser = commands.add_parser("authorize")
    authorize_parser.add_argument("--registration", type=Path, required=True)
    authorize_parser.add_argument("--source-commit", required=True)
    prepare_parser = commands.add_parser("prepare-freeze-spec")
    prepare_parser.add_argument("--worktree", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--worktree", type=Path, required=True)
    freeze_parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "authorize":
        result = authorize_execution(args.registration, args.source_commit)
    elif args.action == "prepare-freeze-spec":
        result = prepare_freeze_spec(args.worktree)
        if args.output is not None:
            payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as stream:
                stream.write(payload)
                stream.flush()
    else:
        worktree = args.worktree.resolve(strict=True)
        expected = prepare_freeze_spec(worktree)
        supplied = json.loads(args.spec.read_bytes())
        if supplied != expected:
            raise PermissionError(
                "seed642_freeze_spec_differs_from_authorized_configuration"
            )
        attempt_dir = experiment_lifecycle.freeze_attempt(worktree, **supplied)
        result = {
            "attempt_dir": str(attempt_dir),
            "manifest_sha256": experiment_lifecycle.sha256_file(
                attempt_dir / "manifest.json"
            ),
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
