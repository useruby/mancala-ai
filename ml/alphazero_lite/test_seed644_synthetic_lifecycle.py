"""Synthetic end-to-end coverage of the actual Seed 644 CLI and lifecycle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ml.alphazero_lite import experiment_lifecycle as lifecycle
from ml.alphazero_lite.verify_seed644_value_function_quality import (
    verify_synthetic_outputs,
)


PACKAGE_FILES = (
    "seed644_execution.py",
    "seed644_value_function_quality.py",
    "verify_seed644_value_function_quality.py",
)
LIFECYCLE_OUTPUTS = [
    "analysis.json",
    "per-state-results.jsonl",
    "bootstrap-replicates.jsonl",
    "execution-receipt.json",
]


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_commit(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Seed 644 synthetic test",
            "-c",
            "user.email=seed644-synthetic@example.invalid",
            "commit",
            "-m",
            message,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_actual_command_completes_synthetic_lifecycle_through_publication(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    package = repo / "ml" / "alphazero_lite"
    package.mkdir(parents=True)
    (repo / ".gitignore").write_text(".experiment/\n", encoding="utf-8")
    (repo / "ml" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    source_package = Path(__file__).parent
    for filename in PACKAGE_FILES:
        shutil.copy2(source_package / filename, package / filename)
    fixture = repo / "synthetic-fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "schema": "seed644-synthetic-fixture-v1",
                "generator": "fixed-512-state-218-cluster",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    protocol = repo / "docs" / "protocol.md"
    protocol.parent.mkdir(parents=True)
    protocol.write_text("Synthetic lifecycle test protocol.\n", encoding="utf-8")
    _git(repo, "add", "-A")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Seed 644 synthetic test",
            "-c",
            "user.email=seed644-synthetic@example.invalid",
            "commit",
            "-m",
            "add synthetic Seed 644 command fixture",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    base_commit = _git(repo, "rev-parse", "HEAD")

    worktree = lifecycle.create_worktree(
        repo,
        "seed644-synthetic-lifecycle",
        "test/seed644-synthetic-lifecycle",
        base_commit,
        hypothesis="Synthetic lifecycle wiring only.",
        objective="Exercise the actual command, lifecycle verification, archive and publication.",
        experiment_type="synthetic_regression_test",
        random_seeds=[64320261202],
        input_artifacts={
            str(fixture): hashlib.sha256(fixture.read_bytes()).hexdigest()
        },
        checkpoint_identity=None,
        acceptance_criteria=["No production inputs or scientific workload are used."],
        worktree_root=repo / ".worktrees",
        registration_metadata={
            "execution_scope": "Synthetic test fixture only; no scientific inputs or workloads.",
            "protocol_documents": {
                "docs/protocol.md": hashlib.sha256(protocol.read_bytes()).hexdigest()
            },
        },
    )
    registration_path = worktree / lifecycle.registration_repository_path(
        "seed644-synthetic-lifecycle"
    )
    _git(worktree, "add", registration_path.relative_to(worktree).as_posix())
    subprocess.run(
        [
            "git",
            "-C",
            str(worktree),
            "-c",
            "user.name=Seed 644 synthetic test",
            "-c",
            "user.email=seed644-synthetic@example.invalid",
            "commit",
            "-m",
            "register synthetic lifecycle test",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    registration = json.loads(registration_path.read_bytes())
    attempt_id = "attempt-0001"
    attempt_dir = worktree / ".experiment" / "runtime" / "attempts" / attempt_id
    command = [
        sys.executable,
        "-m",
        "ml.alphazero_lite.seed644_execution",
        "--synthetic-smoke",
        "--synthetic-fixture",
        str(fixture),
        "--attempt-dir",
        str(attempt_dir),
    ]
    frozen = lifecycle.freeze_attempt(
        worktree,
        attempt_id=attempt_id,
        command=command,
        configuration={"synthetic": True},
        runtime_versions={"python": sys.version},
        device={"kind": "cpu"},
        worker_count=1,
        expected_runtime_seconds=600,
        wall_time_limit_seconds=120,
        minimum_free_disk_bytes=0,
        outputs=LIFECYCLE_OUTPUTS,
        publication_outputs=LIFECYCLE_OUTPUTS,
        input_artifacts=registration["input_artifacts"],
        random_seeds=registration["random_seeds"],
    )
    terminal = lifecycle.execute_attempt(
        frozen,
        expected_manifest_sha256=lifecycle.sha256_file(frozen / "manifest.json"),
    )
    assert terminal["status"] == "completed"
    assert lifecycle.verify_attempt(frozen)["verified"] is True
    assert verify_synthetic_outputs(frozen)["status"] == "passed"

    archives = tmp_path / "archives"
    archived = lifecycle.archive_attempt(frozen, archives)
    archive_path = Path(archived["archive_path"])
    sidecar_path = Path(archived["archive_manifest_path"])
    assert lifecycle.verify_archive(archive_path, sidecar_path)["verified"] is True
    publication = (
        worktree / "docs" / "data" / "seed644-synthetic-lifecycle" / attempt_id
    )
    prepared = lifecycle.prepare_publication(frozen, publication)
    assert prepared["attempt_id"] == attempt_id
    assert (publication / "analysis.json").is_file()
    assert (publication / "archive-reference.json").is_file()
