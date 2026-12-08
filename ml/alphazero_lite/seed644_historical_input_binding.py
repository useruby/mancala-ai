"""Bind historical registered inputs to authenticated immutable archive members."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from ml.alphazero_lite import experiment_lifecycle


HISTORICAL_PROTOCOL_PATH = "/home/alex/Mancala/ai/docs/experiment-execution-protocol.md"
HISTORICAL_PROTOCOL_SHA256 = (
    "69a77cdc24e2828f92d8d9eb96c75f619aa594240910c1684835fc1245519d6b"
)
RECOVERY_ARCHIVE_MEMBER = (
    "physical-copy/registered-source-inputs/input-019-experiment-execution-protocol.md"
)


def _unique_input(registration: dict[str, Any], suffix: str) -> tuple[str, str]:
    matches = [
        (path, digest)
        for path, digest in registration["input_artifacts"].items()
        if path.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed644_historical_input_not_unique:{suffix}")
    return matches[0]


def bind_historical_protocol(
    *,
    source_registration: dict[str, Any],
    archive_path: Path,
    sidecar_path: Path,
    expected_archive_sha256: str,
    expected_sidecar_sha256: str,
    scratch_root: Path,
    materialize_path: Path | None = None,
    existing_snapshot: Path | None = None,
) -> dict[str, Any]:
    """Verify recovery-0002 and materialize its exact historical protocol member.

    The historical path and digest remain the registration keys. The returned
    ``source_overrides`` map is passed to the shared lifecycle input copier,
    which authenticates the materialized bytes against that unchanged digest.
    """
    scratch_root = scratch_root.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("seed644_historical_binding_scratch_must_be_new")
    if (
        experiment_lifecycle.sha256_file(archive_path) != expected_archive_sha256
        or experiment_lifecycle.sha256_file(sidecar_path) != expected_sidecar_sha256
    ):
        raise ValueError("seed644_recovery_archive_input_digest_mismatch")

    verified = experiment_lifecycle.verify_archive(archive_path, sidecar_path)
    if (
        verified.get("experiment_id") != "seed643-post-search-recovery"
        or verified.get("attempt_id") != "recovery-0002"
        or verified.get("archive_sha256") != expected_archive_sha256
    ):
        raise ValueError("seed644_recovery_archive_identity_mismatch")

    sidecar = json.loads(sidecar_path.read_bytes())
    member = [
        record
        for record in sidecar["files"]
        if record["path"] == RECOVERY_ARCHIVE_MEMBER
    ]
    if (
        len(member) != 1
        or member[0].get("sha256") != HISTORICAL_PROTOCOL_SHA256
        or member[0].get("size_bytes") != 24562
    ):
        raise ValueError("seed644_historical_protocol_member_binding_mismatch")

    extracted = subprocess.run(
        [
            "tar",
            "--use-compress-program=zstd",
            "-xO",
            "-f",
            str(archive_path),
            RECOVERY_ARCHIVE_MEMBER,
        ],
        check=True,
        capture_output=True,
    ).stdout
    observed = hashlib.sha256(extracted).hexdigest()
    if (
        len(extracted) != member[0]["size_bytes"]
        or observed != HISTORICAL_PROTOCOL_SHA256
    ):
        raise ValueError("seed644_historical_protocol_extraction_mismatch")

    source_key, source_digest = _unique_input(
        source_registration, "docs/experiment-execution-protocol.md"
    )
    if (
        source_key != HISTORICAL_PROTOCOL_PATH
        or source_digest != HISTORICAL_PROTOCOL_SHA256
    ):
        raise ValueError("seed644_registered_historical_protocol_identity_mismatch")

    snapshot = scratch_root / "docs" / "experiment-execution-protocol.md"
    snapshot.parent.mkdir(parents=True, exist_ok=False)
    snapshot.write_bytes(extracted)
    if experiment_lifecycle.sha256_file(snapshot) != HISTORICAL_PROTOCOL_SHA256:
        raise ValueError("seed644_historical_protocol_snapshot_hash_mismatch")

    bound_path = snapshot
    if existing_snapshot is not None:
        existing_snapshot = existing_snapshot.resolve(strict=True)
        if (
            not existing_snapshot.is_file()
            or experiment_lifecycle.sha256_file(existing_snapshot)
            != HISTORICAL_PROTOCOL_SHA256
            or existing_snapshot.read_bytes() != extracted
        ):
            raise ValueError("seed644_historical_protocol_committed_snapshot_mismatch")
        bound_path = existing_snapshot
    elif materialize_path is not None:
        materialize_path = materialize_path.absolute()
        if materialize_path.exists() or materialize_path.is_symlink():
            raise FileExistsError("seed644_historical_snapshot_must_be_create_only")
        materialize_path.parent.mkdir(parents=True, exist_ok=True)
        materialize_path.write_bytes(extracted)
        if (
            experiment_lifecycle.sha256_file(materialize_path)
            != HISTORICAL_PROTOCOL_SHA256
        ):
            raise ValueError("seed644_historical_protocol_snapshot_hash_mismatch")
        bound_path = materialize_path

    return {
        "historical_path": HISTORICAL_PROTOCOL_PATH,
        "historical_sha256": HISTORICAL_PROTOCOL_SHA256,
        "archive_member": RECOVERY_ARCHIVE_MEMBER,
        "archive_sha256": expected_archive_sha256,
        "sidecar_sha256": expected_sidecar_sha256,
        "archive_members_verified": verified["files_verified"],
        "scratch_snapshot_path": str(snapshot),
        "snapshot_path": str(bound_path),
        "source_overrides": {HISTORICAL_PROTOCOL_PATH: bound_path},
    }
