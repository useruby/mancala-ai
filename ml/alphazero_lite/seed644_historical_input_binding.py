"""Bind historical Seed 643 paths to immutable recovery-0002 archive inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed642_raw_policy_exact_quality import authenticate_archive


HISTORICAL_PROTOCOL_PATH = "/home/alex/Mancala/ai/docs/experiment-execution-protocol.md"
HISTORICAL_PROTOCOL_SHA256 = (
    "69a77cdc24e2828f92d8d9eb96c75f619aa594240910c1684835fc1245519d6b"
)
RECOVERY_ARCHIVE_MEMBER = (
    "physical-copy/registered-source-inputs/input-019-experiment-execution-protocol.md"
)
WORKTREE_INPUT_ROOTS = {
    "/home/alex/Mancala/ai/.worktrees/seed643-prospective-controlled-mcts-attribution/": (
        "seed643-prospective-controlled-mcts-attribution",
        "physical-copy/registered-source-inputs/",
    ),
    "/home/alex/Mancala/ai/.worktrees/seed643-post-search-recovery/": (
        "seed643-post-search-recovery",
        "physical-copy/recovery-source-inputs/",
    ),
}
BINDING_SCHEMA = "seed644-seed643-historical-input-binding-v1"


def _unique_input(registration: dict[str, Any], suffix: str) -> tuple[str, str]:
    matches = [
        (path, digest)
        for path, digest in registration["input_artifacts"].items()
        if path.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed644_historical_input_not_unique:{suffix}")
    return matches[0]


def _relative_worktree_path(logical_path: str, root: str) -> str:
    relative = logical_path.removeprefix(root)
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        raise ValueError("seed644_historical_logical_path_invalid")
    return path.as_posix()


def _worktree_bindings(
    source_registration: dict[str, Any],
    recovery_registration: dict[str, Any],
    archive_members: list[dict[str, Any]],
    worktree_roots: dict[str, tuple[str, str]],
) -> list[dict[str, str]]:
    bindings = []
    for registration_kind, registration in (
        ("source", source_registration),
        ("recovery", recovery_registration),
    ):
        for logical_path, expected_sha256 in registration["input_artifacts"].items():
            matched_root = next(
                (
                    (root, label, archive_prefix)
                    for root, (label, archive_prefix) in worktree_roots.items()
                    if logical_path.startswith(root)
                ),
                None,
            )
            if matched_root is None:
                continue
            root, label, archive_prefix = matched_root
            candidates = [
                record
                for record in archive_members
                if record.get("path", "").startswith(archive_prefix)
                and record.get("sha256") == expected_sha256
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"seed644_historical_archive_member_not_unique:{logical_path}"
                )
            bindings.append(
                {
                    "registration_kind": registration_kind,
                    "logical_path": logical_path,
                    "sha256": expected_sha256,
                    "archive_member": candidates[0]["path"],
                    "snapshot_relative_path": (
                        Path(label) / _relative_worktree_path(logical_path, root)
                    ).as_posix(),
                }
            )
    if not bindings:
        raise ValueError("seed644_historical_worktree_input_bindings_missing")
    return sorted(
        bindings, key=lambda row: (row["logical_path"], row["registration_kind"])
    )


def bind_historical_inputs(
    *,
    source_registration: dict[str, Any],
    recovery_registration: dict[str, Any],
    archive_path: Path,
    sidecar_path: Path,
    expected_archive_sha256: str,
    expected_sidecar_sha256: str,
    scratch_root: Path,
    protocol_snapshot_path: Path,
    historical_snapshot_root: Path,
    materialize: bool = False,
    historical_worktree_roots: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Authenticate historical paths and map them to archived immutable bytes.

    Source and recovery registrations are read-only and retain all original
    logical paths and SHA-256 values. Materialized snapshots come only from the
    authenticated recovery-0002 archive. The returned aliases are supplied to
    the shared production lifecycle input copier, which rechecks each expected
    digest without consulting the historical worktrees.
    """
    scratch_root = scratch_root.absolute()
    protocol_snapshot_path = protocol_snapshot_path.absolute()
    historical_snapshot_root = historical_snapshot_root.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("seed644_historical_binding_scratch_must_be_new")
    if (
        experiment_lifecycle.sha256_file(archive_path) != expected_archive_sha256
        or experiment_lifecycle.sha256_file(sidecar_path) != expected_sidecar_sha256
    ):
        raise ValueError("seed644_recovery_archive_input_digest_mismatch")

    lifecycle_verification = experiment_lifecycle.verify_archive(
        archive_path, sidecar_path
    )
    if (
        lifecycle_verification.get("experiment_id") != "seed643-post-search-recovery"
        or lifecycle_verification.get("attempt_id") != "recovery-0002"
        or lifecycle_verification.get("archive_sha256") != expected_archive_sha256
    ):
        raise ValueError("seed644_recovery_archive_identity_mismatch")
    sidecar = json.loads(sidecar_path.read_bytes())
    if (
        sidecar.get("archive_sha256") != expected_archive_sha256
        or sidecar.get("experiment_id") != "seed643-post-search-recovery"
        or sidecar.get("attempt_id") != "recovery-0002"
    ):
        raise ValueError("seed644_recovery_archive_sidecar_identity_mismatch")
    sidecar_files = sidecar["files"]

    protocol_path, protocol_digest = _unique_input(
        source_registration, "docs/experiment-execution-protocol.md"
    )
    protocol_records = [
        item for item in sidecar_files if item.get("path") == RECOVERY_ARCHIVE_MEMBER
    ]
    if (
        protocol_path != HISTORICAL_PROTOCOL_PATH
        or protocol_digest != HISTORICAL_PROTOCOL_SHA256
        or len(protocol_records) != 1
        or protocol_records[0].get("sha256") != HISTORICAL_PROTOCOL_SHA256
    ):
        raise ValueError("seed644_historical_protocol_member_binding_mismatch")

    worktree_bindings = _worktree_bindings(
        source_registration,
        recovery_registration,
        sidecar_files,
        historical_worktree_roots or WORKTREE_INPUT_ROOTS,
    )
    retained_members = {RECOVERY_ARCHIVE_MEMBER} | {
        item["archive_member"] for item in worktree_bindings
    }
    archived = authenticate_archive(
        archive_path,
        sidecar_path,
        expected_archive_sha256=expected_archive_sha256,
        expected_sidecar_sha256=expected_sidecar_sha256,
        expected_experiment_id="seed643-post-search-recovery",
        expected_attempt_id="recovery-0002",
        retained_members=retained_members,
    )

    protocol_bytes = archived[RECOVERY_ARCHIVE_MEMBER]
    if hashlib.sha256(protocol_bytes).hexdigest() != HISTORICAL_PROTOCOL_SHA256:
        raise ValueError("seed644_historical_protocol_extraction_mismatch")
    scratch_protocol = scratch_root / "docs" / "experiment-execution-protocol.md"
    scratch_protocol.parent.mkdir(parents=True, exist_ok=False)
    scratch_protocol.write_bytes(protocol_bytes)
    if materialize:
        if protocol_snapshot_path.exists() or protocol_snapshot_path.is_symlink():
            if (
                protocol_snapshot_path.is_symlink()
                or not protocol_snapshot_path.is_file()
                or experiment_lifecycle.sha256_file(protocol_snapshot_path)
                != HISTORICAL_PROTOCOL_SHA256
                or protocol_snapshot_path.read_bytes() != protocol_bytes
            ):
                raise ValueError(
                    "seed644_historical_protocol_existing_snapshot_mismatch"
                )
        else:
            protocol_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            with protocol_snapshot_path.open("xb") as stream:
                stream.write(protocol_bytes)
    elif (
        protocol_snapshot_path.is_symlink()
        or not protocol_snapshot_path.is_file()
        or experiment_lifecycle.sha256_file(protocol_snapshot_path)
        != HISTORICAL_PROTOCOL_SHA256
        or protocol_snapshot_path.read_bytes() != protocol_bytes
    ):
        raise ValueError("seed644_historical_protocol_committed_snapshot_mismatch")

    binding_manifest = {
        "schema": BINDING_SCHEMA,
        "recovery_archive_sha256": expected_archive_sha256,
        "recovery_sidecar_sha256": expected_sidecar_sha256,
        "recovery_archive_member_count": lifecycle_verification["files_verified"],
        "historical_protocol": {
            "logical_path": HISTORICAL_PROTOCOL_PATH,
            "sha256": HISTORICAL_PROTOCOL_SHA256,
            "archive_member": RECOVERY_ARCHIVE_MEMBER,
        },
        "worktree_inputs": worktree_bindings,
    }
    manifest_path = historical_snapshot_root / "binding-manifest.json"
    if materialize:
        if historical_snapshot_root.exists() or historical_snapshot_root.is_symlink():
            raise FileExistsError("seed644_historical_snapshot_directory_create_only")
        historical_snapshot_root.mkdir(parents=True)
        for binding in worktree_bindings:
            data = archived[binding["archive_member"]]
            if hashlib.sha256(data).hexdigest() != binding["sha256"]:
                raise ValueError("seed644_historical_input_member_digest_mismatch")
            destination = historical_snapshot_root / binding["snapshot_relative_path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(data)
        with manifest_path.open("xb") as stream:
            stream.write(
                (json.dumps(binding_manifest, indent=2, sort_keys=True) + "\n").encode()
            )
    else:
        if (
            historical_snapshot_root.is_symlink()
            or not historical_snapshot_root.is_dir()
        ):
            raise ValueError("seed644_historical_snapshot_directory_missing")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("seed644_historical_binding_manifest_missing")
        if json.loads(manifest_path.read_bytes()) != binding_manifest:
            raise ValueError("seed644_historical_binding_manifest_mismatch")
        expected_relative_paths = {
            item["snapshot_relative_path"] for item in worktree_bindings
        } | {"binding-manifest.json"}
        actual_relative_paths = {
            item.relative_to(historical_snapshot_root).as_posix()
            for item in historical_snapshot_root.rglob("*")
            if item.is_file()
        }
        if actual_relative_paths != expected_relative_paths:
            raise ValueError("seed644_historical_snapshot_inventory_mismatch")
        for binding in worktree_bindings:
            destination = historical_snapshot_root / binding["snapshot_relative_path"]
            data = archived[binding["archive_member"]]
            if (
                destination.is_symlink()
                or not destination.is_file()
                or experiment_lifecycle.sha256_file(destination) != binding["sha256"]
                or destination.read_bytes() != data
            ):
                raise ValueError("seed644_historical_input_snapshot_mismatch")

    source_overrides = {HISTORICAL_PROTOCOL_PATH: protocol_snapshot_path}
    for binding in worktree_bindings:
        source_overrides[binding["logical_path"]] = (
            historical_snapshot_root / binding["snapshot_relative_path"]
        )
    return {
        "schema": BINDING_SCHEMA,
        "historical_protocol_sha256": HISTORICAL_PROTOCOL_SHA256,
        "historical_worktree_input_count": len(worktree_bindings),
        "recovery_archive_member_count": lifecycle_verification["files_verified"],
        "recovery_archive_sha256": expected_archive_sha256,
        "recovery_sidecar_sha256": expected_sidecar_sha256,
        "protocol_snapshot_path": str(protocol_snapshot_path),
        "historical_snapshot_root": str(historical_snapshot_root),
        "historical_snapshot_directory_sha256": experiment_lifecycle.artifact_sha256(
            historical_snapshot_root
        ),
        "binding_manifest": binding_manifest,
        "source_overrides": source_overrides,
    }
