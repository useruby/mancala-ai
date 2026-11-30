"""Synthetic owner-authorization and scope tests for Seed 641 recovery."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ml.alphazero_lite import seed641_verification_recovery as recovery
from ml.alphazero_lite import verify_seed641_exact_oracle_benchmark as verifier


def _write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    authorization_overrides: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path, Path]:
    verifier_root = tmp_path / "corrected-verifier"
    verifier_root.mkdir()
    _git(verifier_root, "init", "-b", "main")
    _git(verifier_root, "config", "user.name", "Seed 641 recovery fixture")
    _git(
        verifier_root,
        "config",
        "user.email",
        "seed641-recovery@example.invalid",
    )

    frozen_commit = "a" * 40
    monkeypatch.setattr(recovery, "EXPECTED_REGISTRATION_COMMIT", frozen_commit)
    execution_root = tmp_path / "frozen-execution"
    attempt_dir = execution_root / ".experiment/runtime/attempts/attempt-0001"
    attempt_dir.mkdir(parents=True)
    manifest = {
        "attempt_id": "attempt-0001",
        "source_commit": frozen_commit,
        "worktree_path": str(execution_root),
    }
    manifest_raw = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    _write(attempt_dir / "manifest.json", manifest_raw)
    monkeypatch.setattr(
        recovery, "EXPECTED_MANIFEST_SHA256", hashlib.sha256(manifest_raw).hexdigest()
    )

    attempt_artifacts = {
        "authorization.json": b"authorized attempt-0001\n",
        "completed.json": b"completed\n",
        "execution-receipt.json": b"verified output\n",
        "independent-build/build-receipt.json": b"build receipt\n",
        "independent-build/kalah_v1_tablebase": b"compile-only fixture binary\n",
        "manifest.json": manifest_raw,
        "primary-results.jsonl": b"primary fixture records\n",
        "rebuilt-results.jsonl": b"rebuilt fixture records\n",
        "results.json": b"summary\n",
        "started.json": b"started\n",
    }
    artifact_hashes = {}
    for relative, raw in attempt_artifacts.items():
        artifact = attempt_dir / relative
        _write(artifact, raw)
        artifact_hashes[relative] = _sha256(artifact)

    archive_path = tmp_path / "attempt-0001.tar.zst"
    sidecar_path = tmp_path / "attempt-0001.archive-manifest.json"
    _write(archive_path, b"immutable archive fixture\n")
    _write(sidecar_path, b"immutable sidecar fixture\n")
    failure_path = tmp_path / "prior-verification-failure.json"
    _write(failure_path, b"preserved failure fixture\n")
    archive_sha256 = _sha256(archive_path)
    sidecar_sha256 = _sha256(sidecar_path)
    _write(
        attempt_dir / "archive-reference.json",
        (
            json.dumps(
                {
                    "archive_sha256": archive_sha256,
                    "archive_manifest_sha256": sidecar_sha256,
                    "attempt_manifest_sha256": recovery.EXPECTED_MANIFEST_SHA256,
                    "verified": True,
                },
                sort_keys=True,
            )
            + "\n"
        ).encode(),
    )

    authorization = {
        "schema": "seed641-verification-only-recovery-v1",
        "recovery_id": "attempt-0001-physical-copy-verifier",
        "attempt_id": "attempt-0001",
        "mode": "verification_only",
        "execution_authorized": False,
        "attempt_0002_authorized": False,
        "original_execution_commit": frozen_commit,
        "attempt_manifest_sha256": recovery.EXPECTED_MANIFEST_SHA256,
        "attempt_artifact_sha256": artifact_hashes,
        "archive_path": str(archive_path),
        "archive_manifest_path": str(sidecar_path),
        "archive_sha256": archive_sha256,
        "archive_manifest_sha256": sidecar_sha256,
        "prior_verification_failure_path": str(failure_path),
        "prior_verification_failure_sha256": _sha256(failure_path),
    }
    authorization.update(authorization_overrides or {})
    authorization_path = verifier_root / recovery.AUTHORIZATION_PATH
    _write(
        authorization_path,
        (json.dumps(authorization, sort_keys=True) + "\n").encode(),
    )
    _write(
        verifier_root / "ml/alphazero_lite/verify_seed641_exact_oracle_benchmark.py",
        b"corrected verifier fixture\n",
    )
    _write(
        verifier_root / "ml/alphazero_lite/seed641_verification_recovery.py",
        b"recovery implementation fixture\n",
    )
    _git(verifier_root, "add", ".")
    _git(verifier_root, "commit", "-m", "owner-merged verifier recovery fixture")
    merge_commit = _git(verifier_root, "rev-parse", "HEAD")

    def github_json(endpoint: str) -> Any:
        if endpoint.endswith(f"commits/{merge_commit}/pulls"):
            return [{"number": 647}]
        if endpoint == "repos/useruby/mancala-ai/pulls/647":
            return {
                "state": "closed",
                "merged_at": "2026-11-30T12:00:00Z",
                "merged_by": {"login": "useruby"},
                "base": {
                    "ref": "main",
                    "repo": {"full_name": "useruby/mancala-ai"},
                },
                "merge_commit_sha": merge_commit,
                "html_url": "https://github.com/useruby/mancala-ai/pull/647",
            }
        if endpoint.endswith("pulls/647/files?per_page=100"):
            return [
                {"filename": recovery.AUTHORIZATION_PATH.as_posix()},
                {
                    "filename": "ml/alphazero_lite/verify_seed641_exact_oracle_benchmark.py"
                },
                {"filename": "ml/alphazero_lite/seed641_verification_recovery.py"},
            ]
        raise AssertionError(f"unexpected GitHub API endpoint: {endpoint}")

    monkeypatch.setattr(recovery, "_github_json", github_json)
    return verifier_root, authorization_path, attempt_dir, archive_path


def test_committed_recovery_authorization_uses_attempt_id_field() -> None:
    repository = Path(__file__).resolve().parents[2]
    authorization = json.loads((repository / recovery.AUTHORIZATION_PATH).read_bytes())

    assert authorization["attempt_id"] == "attempt-0001"
    assert "authorized_attempt_id" not in authorization
    assert authorization["mode"] == "verification_only"
    assert authorization["execution_authorized"] is False
    assert authorization["attempt_0002_authorized"] is False


def test_owner_merged_recovery_authorizes_only_frozen_attempt_0001(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier_root, authorization_path, attempt_dir, _archive_path = _fixture(
        tmp_path, monkeypatch
    )

    receipt = recovery.authorize_verification_recovery(
        authorization_path,
        attempt_dir,
        verifier_root=verifier_root,
    )

    assert receipt["mode"] == "verification_only"
    assert receipt["attempt_id"] == "attempt-0001"
    assert receipt["execution_authorized"] is False
    assert receipt["attempt_0002_authorized"] is False
    assert receipt["owner_merged_corrective_pr"]["merged_by"] == "useruby"


@pytest.mark.parametrize(
    "authorization_overrides",
    [
        {"attempt_id": "attempt-0002"},
        {"execution_authorized": True},
        {"attempt_0002_authorized": True},
        {"mode": "execution"},
    ],
)
def test_recovery_rejects_unauthorized_attempt_or_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authorization_overrides: dict[str, Any],
) -> None:
    verifier_root, authorization_path, attempt_dir, _archive_path = _fixture(
        tmp_path,
        monkeypatch,
        authorization_overrides=authorization_overrides,
    )

    with pytest.raises(PermissionError, match="recovery_scope_invalid"):
        recovery.authorize_verification_recovery(
            authorization_path,
            attempt_dir,
            verifier_root=verifier_root,
        )


def test_recovery_rejects_changed_attempt_artifact_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier_root, authorization_path, attempt_dir, _archive_path = _fixture(
        tmp_path, monkeypatch
    )
    (attempt_dir / "results.json").write_bytes(b"changed results\n")

    with pytest.raises(
        PermissionError, match="recovery_attempt_artifact_mismatch:results.json"
    ):
        recovery.authorize_verification_recovery(
            authorization_path,
            attempt_dir,
            verifier_root=verifier_root,
        )


def test_corrected_verifier_rejects_missing_recovery_authorization(
    tmp_path: Path,
) -> None:
    attempt_dir = tmp_path / "frozen-attempt-0001"
    attempt_dir.mkdir()
    (attempt_dir / "manifest.json").write_text(
        json.dumps({"source_commit": recovery.EXPECTED_REGISTRATION_COMMIT})
    )

    with pytest.raises(
        PermissionError,
        match="verification_recovery_authorization_required",
    ):
        verifier.verify(
            attempt_dir,
            output_path=tmp_path / "verification.json",
            physical_copy_root=tmp_path / "physical-copy",
        )
