"""Synthetic recovery-archive binding tests without historical worktrees."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed644_historical_input_binding as binding


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_all_historical_worktree_inputs_bind_to_recovery_members_and_copy(
    tmp_path: Path,
) -> None:
    protocol_bytes = b"historical protocol fixture\n"
    source_root = str(tmp_path / "absent-seed643-source") + "/"
    recovery_root = str(tmp_path / "absent-seed643-recovery") + "/"
    worktree_roots = {
        source_root: (
            "seed643-prospective-controlled-mcts-attribution",
            "physical-copy/registered-source-inputs/",
        ),
        recovery_root: (
            "seed643-post-search-recovery",
            "physical-copy/recovery-source-inputs/",
        ),
    }
    source_paths = {
        f"{source_root}{relative}": f"source-fixture-{index}".encode()
        for index, relative in enumerate(
            (
                "docs/data/seed643/attempt-0001/manifest.json",
                "docs/data/seed643/attempt-0001/failed.json",
                "ml/alphazero_lite/arena.py",
                "ml/alphazero_lite/experiment_lifecycle.py",
                "ml/alphazero_lite/kalah_rules.py",
                "ml/alphazero_lite/requirements-seed643-mcts.txt",
                "ml/alphazero_lite/self_play.py",
                "ml/alphazero_lite/seed639_policy_prior_classification.py",
                "ml/alphazero_lite/seed641_authorization.py",
                "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
            )
        )
    }
    recovery_paths = {
        f"{recovery_root}{relative}": f"recovery-fixture-{index}".encode()
        for index, relative in enumerate(
            (
                "docs/experiments/seed643/registration.json",
                "docs/data/seed643/attempt-0002/manifest.json",
                "docs/data/seed643/attempt-0002/failed.json",
            )
        )
    }
    source_registration = {
        "input_artifacts": {
            binding.HISTORICAL_PROTOCOL_PATH: "0" * 64,
            **{path: _digest(data) for path, data in source_paths.items()},
        }
    }
    recovery_registration = {
        "input_artifacts": {
            path: _digest(data) for path, data in recovery_paths.items()
        }
    }
    archive_path = tmp_path / "recovery-0002.tar.zst"
    sidecar_path = tmp_path / "recovery-0002.archive-manifest.json"
    archive_path.write_bytes(b"synthetic recovery archive envelope")
    archive_sha256 = experiment_lifecycle.sha256_file(archive_path)

    member_payloads = {binding.RECOVERY_ARCHIVE_MEMBER: protocol_bytes}
    member_records = [
        {
            "path": binding.RECOVERY_ARCHIVE_MEMBER,
            "size_bytes": len(protocol_bytes),
            "sha256": _digest(protocol_bytes),
        }
    ]
    for index, (logical_path, data) in enumerate(source_paths.items()):
        member = f"physical-copy/registered-source-inputs/input-{index:03d}-fixture"
        member_payloads[member] = data
        member_records.append(
            {"path": member, "size_bytes": len(data), "sha256": _digest(data)}
        )
    for index, (logical_path, data) in enumerate(recovery_paths.items()):
        member = f"physical-copy/recovery-source-inputs/input-{index:03d}-fixture"
        member_payloads[member] = data
        member_records.append(
            {"path": member, "size_bytes": len(data), "sha256": _digest(data)}
        )
    sidecar = {
        "schema": "mancala-experiment-archive-v1",
        "experiment_id": "seed643-post-search-recovery",
        "attempt_id": "recovery-0002",
        "archive_sha256": archive_sha256,
        "files": member_records,
    }
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    sidecar_sha256 = experiment_lifecycle.sha256_file(sidecar_path)
    verified_archive = {
        "verified": True,
        "experiment_id": "seed643-post-search-recovery",
        "attempt_id": "recovery-0002",
        "archive_sha256": archive_sha256,
        "files_verified": len(member_records),
    }

    with (
        patch.object(
            experiment_lifecycle, "verify_archive", return_value=verified_archive
        ),
        patch.object(
            binding,
            "authenticate_archive",
            return_value=member_payloads,
        ),
        patch.object(binding, "HISTORICAL_PROTOCOL_SHA256", _digest(protocol_bytes)),
        patch.object(binding, "WORKTREE_INPUT_ROOTS", worktree_roots),
    ):
        source_registration["input_artifacts"][binding.HISTORICAL_PROTOCOL_PATH] = (
            _digest(protocol_bytes)
        )
        bound = binding.bind_historical_inputs(
            source_registration=source_registration,
            recovery_registration=recovery_registration,
            archive_path=archive_path,
            sidecar_path=sidecar_path,
            expected_archive_sha256=archive_sha256,
            expected_sidecar_sha256=sidecar_sha256,
            scratch_root=tmp_path / "binding-scratch",
            protocol_snapshot_path=tmp_path / "inputs" / "protocol.md",
            historical_snapshot_root=tmp_path / "inputs" / "historical-worktrees",
            materialize=True,
        )

    assert bound["historical_worktree_input_count"] == 13
    assert len(bound["source_overrides"]) == 14
    assert Path(bound["protocol_snapshot_path"]).read_bytes() == protocol_bytes
    for logical_path in (*source_paths, *recovery_paths):
        assert not Path(logical_path).exists()
        snapshot = bound["source_overrides"][logical_path]
        expected = source_paths.get(logical_path, recovery_paths.get(logical_path))
        assert snapshot.read_bytes() == expected

    source_copies = experiment_lifecycle.copy_registered_inputs(
        source_registration,
        tmp_path / "source-copies",
        source_overrides={
            path: bound["source_overrides"][path]
            for path in source_registration["input_artifacts"]
            if path in bound["source_overrides"]
        },
    )
    recovery_copies = experiment_lifecycle.copy_registered_inputs(
        recovery_registration,
        tmp_path / "recovery-copies",
        source_overrides={
            path: bound["source_overrides"][path] for path in recovery_paths
        },
    )
    assert all(
        experiment_lifecycle.sha256_file(source_copies[path]) == digest
        for path, digest in source_registration["input_artifacts"].items()
    )
    assert all(
        experiment_lifecycle.sha256_file(recovery_copies[path]) == digest
        for path, digest in recovery_registration["input_artifacts"].items()
    )


def test_historical_binding_rejects_recovery_archive_digest_mismatch(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "recovery-0002.tar.zst"
    sidecar_path = tmp_path / "recovery-0002.archive-manifest.json"
    archive_path.write_bytes(b"synthetic archive")
    sidecar_path.write_text("{}", encoding="utf-8")

    with pytest.raises(
        ValueError, match="seed644_recovery_archive_input_digest_mismatch"
    ):
        binding.bind_historical_inputs(
            source_registration={"input_artifacts": {}},
            recovery_registration={"input_artifacts": {}},
            archive_path=archive_path,
            sidecar_path=sidecar_path,
            expected_archive_sha256="0" * 64,
            expected_sidecar_sha256=experiment_lifecycle.sha256_file(sidecar_path),
            scratch_root=tmp_path / "scratch",
            protocol_snapshot_path=tmp_path / "protocol.md",
            historical_snapshot_root=tmp_path / "history",
            materialize=True,
        )
