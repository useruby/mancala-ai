"""Regression tests for the Seed 644 historical protocol binding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed644_historical_input_binding as binding


def test_historical_protocol_is_bound_to_registered_archive_member(
    tmp_path: Path,
) -> None:
    payload = b"x" * 24562
    digest = hashlib.sha256(payload).hexdigest()
    archive_path = tmp_path / "recovery.tar.zst"
    sidecar_path = tmp_path / "recovery.archive-manifest.json"
    archive_path.write_bytes(b"archive")
    sidecar_path.write_bytes(b"sidecar")
    archive_digest = experiment_lifecycle.sha256_file(archive_path)
    sidecar_digest = experiment_lifecycle.sha256_file(sidecar_path)
    sidecar = {
        "files": [
            {
                "path": binding.RECOVERY_ARCHIVE_MEMBER,
                "sha256": digest,
                "size_bytes": 24562,
            }
        ]
    }
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    sidecar_digest = experiment_lifecycle.sha256_file(sidecar_path)
    source_registration = {
        "input_artifacts": {
            binding.HISTORICAL_PROTOCOL_PATH: binding.HISTORICAL_PROTOCOL_SHA256
        }
    }
    archive_verification = {
        "verified": True,
        "experiment_id": "seed643-post-search-recovery",
        "attempt_id": "recovery-0002",
        "archive_sha256": archive_digest,
        "files_verified": 127,
        "files": sidecar["files"],
    }

    def fake_extract(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess([], 0, stdout=payload, stderr=b"")

    # The fixture member digest is substituted only at the archive boundary;
    # the production binding constant remains immutable and is tested separately.
    with (
        patch.object(
            experiment_lifecycle, "verify_archive", return_value=archive_verification
        ),
        patch.object(binding.subprocess, "run", side_effect=fake_extract),
        patch.object(binding, "HISTORICAL_PROTOCOL_SHA256", digest),
        patch.object(binding, "RECOVERY_ARCHIVE_MEMBER", sidecar["files"][0]["path"]),
    ):
        source_registration["input_artifacts"][binding.HISTORICAL_PROTOCOL_PATH] = (
            digest
        )
        result = binding.bind_historical_protocol(
            source_registration=source_registration,
            archive_path=archive_path,
            sidecar_path=sidecar_path,
            expected_archive_sha256=archive_digest,
            expected_sidecar_sha256=sidecar_digest,
            scratch_root=tmp_path / "binding",
        )

    assert Path(result["snapshot_path"]).read_bytes() == payload
    assert result["source_overrides"][binding.HISTORICAL_PROTOCOL_PATH] == Path(
        result["snapshot_path"]
    )
    assert result["historical_sha256"] == digest


def test_historical_protocol_rejects_archive_digest_mismatch(tmp_path: Path) -> None:
    archive_path = tmp_path / "recovery.tar.zst"
    sidecar_path = tmp_path / "recovery.archive-manifest.json"
    archive_path.write_bytes(b"archive")
    sidecar_path.write_text("{}", encoding="utf-8")

    with pytest.raises(
        ValueError, match="seed644_recovery_archive_input_digest_mismatch"
    ):
        binding.bind_historical_protocol(
            source_registration={"input_artifacts": {}},
            archive_path=archive_path,
            sidecar_path=sidecar_path,
            expected_archive_sha256="0" * 64,
            expected_sidecar_sha256=experiment_lifecycle.sha256_file(sidecar_path),
            scratch_root=tmp_path / "binding",
        )
