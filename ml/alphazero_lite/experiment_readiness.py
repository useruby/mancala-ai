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
    scratch_root = scratch_root.absolute()
    report_path = report_path.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("readiness_scratch_must_be_new")
    if scratch_root.is_relative_to(repository_root / ".experiment" / "runtime"):
        raise ValueError("readiness_scratch_must_not_be_attempt_runtime")
    before = _attempt_record_inventory(repository_root)
    source_commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    try:
        try:
            authenticated = authenticate(scratch_root)
            status = "passed"
            failure: dict[str, str] | None = None
        except Exception as error:
            authenticated = None
            status = "failed"
            failure = {"type": type(error).__name__, "message": str(error)}
        after = _attempt_record_inventory(repository_root)
        if before != after:
            raise RuntimeError("readiness_modified_immutable_attempt_records")
        report = {
            "schema": "mancala-experiment-input-readiness-v1",
            "status": status,
            "source_commit": source_commit,
            "authentication": authenticated,
            "failure": failure,
            "attempt_records_before_sha256": hashlib.sha256(
                json.dumps(before, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "attempt_records_after_sha256": hashlib.sha256(
                json.dumps(after, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "scientific_attempts_created": 0,
            "scientific_workloads_performed": [],
        }
        experiment_lifecycle._write_create_only(report_path, report)
        if failure is not None:
            raise ValueError(
                f"readiness_authentication_failed:{failure['type']}:{failure['message']}"
            )
        return report
    finally:
        if scratch_root.exists():
            import shutil

            shutil.rmtree(scratch_root)
