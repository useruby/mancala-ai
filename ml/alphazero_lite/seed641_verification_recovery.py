"""Owner-merged, verification-only recovery authorization for Seed 641."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPOSITORY = "useruby/mancala-ai"
PROJECT_OWNER = "useruby"
AUTHORIZATION_PATH = Path(
    "docs/data/seed641-prospective-complete-exact-oracle-benchmark/"
    "attempt-0001-verification-recovery-authorization.json"
)
EXPECTED_REGISTRATION_COMMIT = "e96e4d75559bfcd3776a3ddd5e8c518a1f815704"
EXPECTED_MANIFEST_SHA256 = (
    "d283313f576788ef3a66645025f39f62809c62cdd4747ffe2eb1e91e226fb70d"
)
REQUIRED_ATTEMPT_ARTIFACTS = frozenset(
    {
        "authorization.json",
        "completed.json",
        "execution-receipt.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
        "manifest.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "started.json",
    }
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_bytes(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True
    ).stdout


def _github_json(endpoint: str) -> Any:
    result = subprocess.run(
        ["gh", "api", endpoint], check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authorize_verification_recovery(
    authorization_path: Path,
    attempt_dir: Path,
    *,
    verifier_root: Path,
) -> dict[str, Any]:
    """Bind recovery to the merged corrective PR and immutable attempt/archive."""
    if authorization_path.is_symlink():
        raise PermissionError("seed641_recovery_authorization_file_invalid")
    authorization_path = authorization_path.resolve(strict=True)
    attempt_dir = attempt_dir.resolve(strict=True)
    verifier_root = verifier_root.resolve(strict=True)
    if not authorization_path.is_file():
        raise PermissionError("seed641_recovery_authorization_file_invalid")
    if authorization_path.relative_to(verifier_root).as_posix() != str(
        AUTHORIZATION_PATH
    ):
        raise PermissionError("seed641_recovery_authorization_path_invalid")

    source_commit = _git(verifier_root, "rev-parse", "HEAD")
    source_tree = _git(verifier_root, "rev-parse", "HEAD^{tree}")
    if _git(verifier_root, "status", "--porcelain", "--untracked-files=all"):
        raise PermissionError("seed641_recovery_verifier_worktree_dirty")
    authorization_raw = authorization_path.read_bytes()
    if (
        _git_bytes(
            verifier_root, "show", f"{source_commit}:{AUTHORIZATION_PATH.as_posix()}"
        )
        != authorization_raw
    ):
        raise PermissionError("seed641_recovery_authorization_blob_mismatch")
    authorization = json.loads(authorization_raw)
    if (
        authorization.get("schema") != "seed641-verification-only-recovery-v1"
        or authorization.get("recovery_id") != "attempt-0001-physical-copy-verifier"
        or authorization.get("attempt_id") != "attempt-0001"
        or authorization.get("mode") != "verification_only"
        or authorization.get("execution_authorized") is not False
        or authorization.get("attempt_0002_authorized") is not False
        or authorization.get("original_execution_commit")
        != EXPECTED_REGISTRATION_COMMIT
        or authorization.get("attempt_manifest_sha256") != EXPECTED_MANIFEST_SHA256
    ):
        raise PermissionError("seed641_recovery_scope_invalid")
    artifact_hashes = authorization.get("attempt_artifact_sha256")
    if (
        not isinstance(artifact_hashes, dict)
        or set(artifact_hashes) != REQUIRED_ATTEMPT_ARTIFACTS
        or any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            for digest in artifact_hashes.values()
        )
    ):
        raise PermissionError("seed641_recovery_artifact_hash_inventory_invalid")

    manifest_path = attempt_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    expected_attempt_dir = (
        Path(manifest["worktree_path"]) / ".experiment/runtime/attempts/attempt-0001"
    ).resolve(strict=True)
    if (
        attempt_dir != expected_attempt_dir
        or manifest.get("attempt_id") != "attempt-0001"
        or manifest.get("source_commit") != EXPECTED_REGISTRATION_COMMIT
        or _sha256(manifest_path) != EXPECTED_MANIFEST_SHA256
    ):
        raise PermissionError("seed641_recovery_frozen_attempt_binding_invalid")

    for relative, expected in artifact_hashes.items():
        artifact = attempt_dir / relative
        if (
            artifact.is_symlink()
            or not artifact.is_file()
            or _sha256(artifact) != expected
        ):
            raise PermissionError(
                f"seed641_recovery_attempt_artifact_mismatch:{relative}"
            )

    archive_path = Path(authorization["archive_path"])
    sidecar_path = Path(authorization["archive_manifest_path"])
    if (
        archive_path.is_symlink()
        or sidecar_path.is_symlink()
        or _sha256(archive_path) != authorization["archive_sha256"]
        or _sha256(sidecar_path) != authorization["archive_manifest_sha256"]
    ):
        raise PermissionError("seed641_recovery_archive_identity_mismatch")
    archive_reference = json.loads(
        (attempt_dir / "archive-reference.json").read_bytes()
    )
    if (
        archive_reference.get("archive_sha256") != authorization["archive_sha256"]
        or archive_reference.get("archive_manifest_sha256")
        != authorization["archive_manifest_sha256"]
        or archive_reference.get("attempt_manifest_sha256") != EXPECTED_MANIFEST_SHA256
        or archive_reference.get("verified") is not True
    ):
        raise PermissionError("seed641_recovery_archive_reference_mismatch")
    failure_evidence = Path(authorization["prior_verification_failure_path"])
    if (
        failure_evidence.is_symlink()
        or _sha256(failure_evidence)
        != authorization["prior_verification_failure_sha256"]
    ):
        raise PermissionError("seed641_prior_verification_failure_evidence_mismatch")

    associated = _github_json(f"repos/{REPOSITORY}/commits/{source_commit}/pulls")
    approved: list[dict[str, Any]] = []
    for association in associated:
        number = association.get("number")
        if type(number) is not int:
            continue
        pull = _github_json(f"repos/{REPOSITORY}/pulls/{number}")
        if (
            pull.get("state") != "closed"
            or not pull.get("merged_at")
            or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
            or pull.get("base", {}).get("ref") != "main"
            or pull.get("base", {}).get("repo", {}).get("full_name") != REPOSITORY
            or not isinstance(pull.get("merge_commit_sha"), str)
        ):
            continue
        merge_commit = pull["merge_commit_sha"]
        if merge_commit != source_commit:
            continue
        is_ancestor = (
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(verifier_root),
                    "merge-base",
                    "--is-ancestor",
                    merge_commit,
                    source_commit,
                ],
                capture_output=True,
            ).returncode
            == 0
        )
        if not is_ancestor:
            continue
        files = _github_json(f"repos/{REPOSITORY}/pulls/{number}/files?per_page=100")
        filenames = {item.get("filename") for item in files}
        if (
            AUTHORIZATION_PATH.as_posix() not in filenames
            or "ml/alphazero_lite/verify_seed641_exact_oracle_benchmark.py"
            not in filenames
            or "ml/alphazero_lite/seed641_verification_recovery.py" not in filenames
        ):
            continue
        approved.append(
            {
                "pull_number": number,
                "url": pull.get("html_url"),
                "merge_commit": merge_commit,
                "merged_at": pull["merged_at"],
                "merged_by": PROJECT_OWNER,
            }
        )
    if len(approved) != 1:
        raise PermissionError("seed641_owner_merged_verification_recovery_pr_required")

    return {
        "schema": "seed641-verification-only-recovery-receipt-v1",
        "recovery_id": authorization["recovery_id"],
        "mode": "verification_only",
        "attempt_id": "attempt-0001",
        "execution_authorized": False,
        "attempt_0002_authorized": False,
        "authorization_sha256": hashlib.sha256(authorization_raw).hexdigest(),
        "original_execution_commit": EXPECTED_REGISTRATION_COMMIT,
        "attempt_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "archive_sha256": authorization["archive_sha256"],
        "archive_manifest_sha256": authorization["archive_manifest_sha256"],
        "verification_source_commit": source_commit,
        "verification_source_tree": source_tree,
        "verification_source_files_sha256": {
            "ml/alphazero_lite/verify_seed641_exact_oracle_benchmark.py": _sha256(
                verifier_root
                / "ml/alphazero_lite/verify_seed641_exact_oracle_benchmark.py"
            ),
            "ml/alphazero_lite/seed641_verification_recovery.py": _sha256(
                verifier_root / "ml/alphazero_lite/seed641_verification_recovery.py"
            ),
            AUTHORIZATION_PATH.as_posix(): hashlib.sha256(
                authorization_raw
            ).hexdigest(),
        },
        "owner_merged_corrective_pr": approved[0],
    }
