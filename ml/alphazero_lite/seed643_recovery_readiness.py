"""Read-only production-input readiness check for Seed 643 recovery-0002."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed643_post_search_recovery import (
    RECOVERY_0001_SIDECAR,
    SEARCH_SIDECAR,
    SEED642_SIDECAR,
    authenticate_registered_inputs,
    _read_copy,
)


SOURCE_REGISTRATION = Path(
    "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
)
RECOVERY_REGISTRATION = Path(
    "docs/experiments/seed643-post-search-recovery/registration.json"
)


def _jsonl_count(raw: bytes, label: str, expected: int) -> int:
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"seed643_readiness_invalid_jsonl:{label}") from error
    if len(rows) != expected or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"seed643_readiness_jsonl_shape_invalid:{label}")
    return len(rows)


def _sidecar_member_count(copied: dict[str, Path], suffix: str) -> int:
    sidecar_path = _read_copy(copied, suffix)
    sidecar = json.loads(sidecar_path.read_bytes())
    return len(sidecar.get("files", []))


def run_readiness(repository_root: Path, scratch_root: Path) -> dict[str, Any]:
    """Authenticate all registered inputs with production functions and no replay."""
    repository_root = repository_root.resolve(strict=True)
    registration_path = repository_root / SOURCE_REGISTRATION
    recovery_registration_path = repository_root / RECOVERY_REGISTRATION
    scratch_root = scratch_root.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("seed643_readiness_scratch_must_be_new")

    authenticated = authenticate_registered_inputs(
        registration_path,
        recovery_registration_path,
        scratch_root / "physical-copy",
    )
    copied = authenticated["copied"]
    registration = authenticated["registration"]
    expected_rows = {
        "search-records.jsonl": 1536,
        "network-expansions.jsonl": 161637,
        "simulation-traces.jsonl": 196608,
        "seed642 joined-results.jsonl": 512,
    }
    search_members = authenticated["search_members"]
    seed642_members = authenticated["seed642_members"]
    rows = {
        name: _jsonl_count(search_members[name], name, count)
        for name, count in expected_rows.items()
        if name != "seed642 joined-results.jsonl"
    }
    rows["seed642 joined-results.jsonl"] = _jsonl_count(
        seed642_members["joined-results.jsonl"],
        "seed642 joined-results.jsonl",
        expected_rows["seed642 joined-results.jsonl"],
    )

    source_sidecars = {
        "seed636": "seed636-prospective-population--attempt-0001.archive-manifest.json",
        "seed639": "seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json",
        "seed641": "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
        "seed641_verification_recovery": "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json",
        "seed642": SEED642_SIDECAR,
        "seed643_attempt_0002": SEARCH_SIDECAR,
        "recovery_0001": RECOVERY_0001_SIDECAR,
    }
    archive_member_counts = {
        label: _sidecar_member_count(copied, suffix)
        for label, suffix in source_sidecars.items()
    }
    archive_member_counts["seed615_model_bundle"] = sum(
        len(files)
        for files in registration["model_artifact_bundle"]["members"].values()
    )
    resolved_paths = [
        experiment_lifecycle.registered_input_path(registration, raw)
        for raw in registration["input_artifacts"]
    ]
    if any(not path.is_relative_to(scratch_root) for path in resolved_paths):
        raise ValueError("seed643_readiness_original_path_fallback_detected")
    source_commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    inventory_sha256 = hashlib.sha256(
        json.dumps(
            sorted(authenticated["authenticated_physical_inputs"].items()),
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "schema": "seed643-recovery-0002-input-readiness-v1",
        "status": "passed",
        "source_commit": source_commit,
        "registered_input_count": authenticated["registered_input_count"],
        "physical_copy_count": len(authenticated["authenticated_physical_inputs"]),
        "historical_source_dependency_count": 1,
        "authenticated_input_inventory_sha256": inventory_sha256,
        "authenticated_physical_input_inventory": authenticated[
            "authenticated_physical_inputs"
        ],
        "archive_member_counts": archive_member_counts,
        "upstream_archive_consumers": sorted(authenticated["accepted_members"]),
        "upstream_receipt_consumers": sorted(authenticated["accepted_receipts"]),
        "model_bundle_models": sorted(
            authenticated["accepted_members"]["seed615_model_artifacts"]
        ),
        "jsonl_rows": rows,
        "prior_recovery_failure": authenticated["prior_recovery_failure"],
        "source_attempt_classification": authenticated["failed_terminal"]["status"],
        "original_path_fallback": False,
        "scientific_workloads_performed": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    result = run_readiness(args.repo, args.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
