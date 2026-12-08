"""Disposable, repeatable production-input readiness checks.

Readiness invokes the caller's production authenticator against a new scratch
directory. It does not allocate or execute a scientific lifecycle attempt.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from ml.alphazero_lite import experiment_lifecycle


def _attempt_record_inventory(repository_root: Path) -> dict[str, str]:
    attempts = repository_root / ".experiment" / "runtime" / "attempts"
    if not attempts.exists():
        return {}
    return {
        str(path.relative_to(repository_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(attempts.rglob("*.json"))
        if path.name
        in {
            "manifest.json",
            "started.json",
            "completed.json",
            "failed.json",
            "interrupted.json",
        }
    }


def check_readiness(
    repository_root: Path,
    scratch_root: Path,
    report_path: Path,
    authenticate: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    """Run actual production authentication in scratch and write a create-only report.

    ``authenticate`` receives the fresh scratch root and must call the same
    authentication and consumer functions used by its production command. Each
    run uses fresh scratch and report paths; no lifecycle attempt ID is created.
    """
    repository_root = repository_root.resolve(strict=True)
    raw_scratch_root = Path(scratch_root)
    raw_report_path = Path(report_path)
    if raw_scratch_root.exists() or raw_scratch_root.is_symlink():
        raise FileExistsError("readiness_scratch_must_be_new")
    if raw_report_path.exists() or raw_report_path.is_symlink():
        raise FileExistsError("readiness_report_must_be_new")
    scratch_root = scratch_root.resolve(strict=False)
    report_path = report_path.resolve(strict=False)
    protected_runtime = (repository_root / ".experiment" / "runtime").resolve(
        strict=False
    )
    if scratch_root.exists():
        raise FileExistsError("readiness_scratch_must_be_new")
    if report_path.exists():
        raise FileExistsError("readiness_report_must_be_new")
    if scratch_root == protected_runtime or scratch_root.is_relative_to(
        protected_runtime
    ):
        raise ValueError("readiness_scratch_must_not_be_attempt_runtime")
    if report_path == protected_runtime or report_path.is_relative_to(
        protected_runtime
    ):
        raise ValueError("readiness_report_must_not_be_attempt_runtime")
    if report_path == scratch_root or report_path.is_relative_to(scratch_root):
        raise ValueError("readiness_report_must_not_be_inside_scratch")

    before = _attempt_record_inventory(repository_root)
    source_commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_tree = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD^{tree}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty_paths = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    try:
        try:
            authenticated = authenticate(scratch_root)
            status = "passed"
            failure: dict[str, str] | None = None
        except Exception as error:
            authenticated = None
            status = "failed"
            failure = {"type": type(error).__name__, "message": str(error)}
    finally:
        if scratch_root.exists():
            import shutil

            shutil.rmtree(scratch_root)

    after = _attempt_record_inventory(repository_root)
    dirty_paths_after = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    source_commit_after = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_tree_after = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD^{tree}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_identity_preserved = (
        source_commit == source_commit_after
        and source_tree == source_tree_after
        and dirty_paths == dirty_paths_after
    )
    source_clean = source_identity_preserved and not dirty_paths_after
    preserved_before_publication = before == after
    if not source_identity_preserved:
        status = "failed"
        failure = {
            "type": "RuntimeError",
            "message": "readiness_source_identity_changed",
        }
    if not preserved_before_publication:
        status = "failed"
        failure = {
            "type": "RuntimeError",
            "message": "readiness_modified_immutable_attempt_records",
        }
    inventory_digest = hashlib.sha256(
        json.dumps(before, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report = {
        "schema": "mancala-experiment-input-readiness-v1",
        "status": status,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "source_commit_after": source_commit_after,
        "source_tree_after": source_tree_after,
        "source_clean": source_clean,
        "source_identity_preserved": source_identity_preserved,
        "evidence_classification": (
            "clean-source-readiness" if source_clean else "development-readiness"
        ),
        "dirty_paths": dirty_paths,
        "dirty_paths_after": dirty_paths_after,
        "authentication": authenticated,
        "failure": failure,
        "attempt_records_before_sha256": inventory_digest,
        "attempt_records_after_scratch_cleanup_sha256": hashlib.sha256(
            json.dumps(after, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "attempt_records_preserved_before_report_publication": preserved_before_publication,
        "scientific_attempts_created": 0,
        "scientific_workloads_performed": [],
    }
    experiment_lifecycle._write_create_only(report_path, report)
    final_inventory = _attempt_record_inventory(repository_root)
    if final_inventory != before:
        raise RuntimeError("readiness_modified_immutable_attempt_records")
    if failure is not None:
        raise ValueError(
            f"readiness_authentication_failed:{failure['type']}:{failure['message']}"
        )
    return report
