"""Create the authenticated Git publication for Seed 643 attempt-0001 failure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ml.alphazero_lite import experiment_lifecycle


def _copy_create_only(source: Path, destination: Path, expected_sha256: str) -> None:
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"seed643_failure_publication_source_hash_mismatch:{source}")
    if destination.exists():
        if (
            destination.is_symlink()
            or hashlib.sha256(destination.read_bytes()).hexdigest() != expected_sha256
        ):
            raise FileExistsError(
                f"seed643_failure_publication_collision:{destination}"
            )
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(raw)


def prepare_failure_publication(
    attempt_dir: Path, archive_root: Path, destination: Path
) -> dict[str, Any]:
    attempt_dir = attempt_dir.resolve(strict=True)
    archive_root = archive_root.resolve(strict=True)
    destination = destination.resolve()
    verification = experiment_lifecycle.verify_attempt(attempt_dir)
    if verification.get("status") != "failed" or not verification.get("verified"):
        raise ValueError("seed643_attempt_0001_not_verified_failed")
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    terminal = json.loads((attempt_dir / "failed.json").read_bytes())
    if (
        manifest.get("attempt_id") != "attempt-0001"
        or terminal.get("attempt_id") != "attempt-0001"
        or terminal.get("status") != "failed"
    ):
        raise ValueError("seed643_failed_attempt_identity_mismatch")
    reference = json.loads((attempt_dir / "archive-reference.json").read_bytes())
    archive = Path(reference["archive_path"])
    sidecar = Path(reference["archive_manifest_path"])
    if archive.parent != archive_root or sidecar.parent != archive_root:
        raise ValueError("seed643_failed_attempt_archive_root_mismatch")
    archive_verification = experiment_lifecycle.verify_archive(archive, sidecar)
    if (
        not archive_verification.get("verified")
        or archive_verification.get("attempt_id") != "attempt-0001"
        or archive_verification.get("manifest_sha256")
        != reference["attempt_manifest_sha256"]
        or hashlib.sha256((archive_root / archive.name).read_bytes()).hexdigest()
        != reference["archive_sha256"]
    ):
        raise ValueError("seed643_failed_attempt_archive_binding_mismatch")
    sidecar_json = json.loads(sidecar.read_bytes())
    if sidecar_json.get("attempt_verification") != verification:
        raise ValueError("seed643_failed_attempt_sidecar_verification_mismatch")

    files = {
        "archive-reference.json": (attempt_dir / "archive-reference.json", None),
        "manifest.json": (attempt_dir / "manifest.json", None),
        "failed.json": (attempt_dir / "failed.json", None),
        "authentication.json": (attempt_dir / "authentication.json", None),
        "stdout.log": (attempt_dir / "stdout.log", None),
        "stderr.log": (attempt_dir / "stderr.log", None),
        "seed643-prospective-controlled-mcts-attribution--attempt-0001.archive-manifest.json": (
            sidecar,
            None,
        ),
    }
    destination.mkdir(parents=True, exist_ok=True)
    published: dict[str, str] = {}
    for relative, (source, _unused) in files.items():
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        _copy_create_only(source, destination / relative, digest)
        published[relative] = digest
    report = {
        "schema": "seed643-failed-attempt-publication-v1",
        "experiment_id": manifest["experiment_id"],
        "attempt_id": "attempt-0001",
        "classification": "failed due to implementation error; no scientific conclusion available",
        "source_commit": manifest["source_commit"],
        "manifest_sha256": verification["manifest_sha256"],
        "failed_receipt_sha256": hashlib.sha256(
            (attempt_dir / "failed.json").read_bytes()
        ).hexdigest(),
        "failure": {
            "reason": terminal["reason"],
            "exit_status": terminal["exit_status"],
            "elapsed_seconds": terminal["elapsed_seconds"],
            "exception": "TypeError: a bytes-like object is required, not 'str'",
            "location": "run_searches while writing search-records.jsonl",
        },
        "scientific_outputs_missing": [
            "complete search records (search-records.jsonl remained empty)",
            "network expansion evidence (network-expansions.jsonl remained empty)",
            "simulation traces (simulation-traces.jsonl remained empty)",
            "exact-label analysis (results.json)",
            "execution receipt (execution-receipt.json)",
            "independent scientific verification",
        ],
        "attempt_verification": verification,
        "archive_reference": reference,
        "archive_manifest_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        "archive_member_count": len(sidecar_json["files"]),
        "archive_member_inventory_sha256": sidecar_json[
            "required_artifact_inventory_sha256"
        ],
        "published_files": published,
    }
    report_path = destination / "failure-report.json"
    report_raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if report_path.exists():
        if report_path.is_symlink() or report_path.read_bytes() != report_raw:
            raise FileExistsError("seed643_failure_report_publication_collision")
    else:
        with report_path.open("xb") as stream:
            stream.write(report_raw)
    report["published_files"]["failure-report.json"] = hashlib.sha256(
        report_raw
    ).hexdigest()
    report_text = (
        "# Seed 643 attempt-0001 failure\n\n"
        "**Classification:** failed due to implementation error. No scientific "
        "conclusion is available.\n\n"
        "The lifecycle launched the frozen attempt from source commit "
        f"`{manifest['source_commit']}` with manifest SHA-256 "
        f"`{verification['manifest_sha256']}`. It exited with status "
        f"{terminal['exit_status']} after {terminal['elapsed_seconds']:.3f} seconds.\n\n"
        "The production runner opened `search-records.jsonl`, "
        "`network-expansions.jsonl`, and `simulation-traces.jsonl` in binary "
        "mode, then `run_searches` wrote JSON strings. The resulting "
        "`TypeError: a bytes-like object is required, not 'str'` occurred on "
        "the first search-record write. All three partial JSONL files are "
        "empty; `results.json`, `execution-receipt.json`, complete search "
        "records, routing/selection traces, and independent scientific "
        "verification are absent.\n\n"
        "The attempt is preserved without modification. Common lifecycle "
        "integrity verification passed with zero declared outputs verified. "
        f"The external 15-member archive passed inventory/hash verification; "
        f"archive SHA-256 `{reference['archive_sha256']}`, sidecar SHA-256 "
        f"`{hashlib.sha256(sidecar.read_bytes()).hexdigest()}`, member inventory "
        f"SHA-256 `{sidecar_json['required_artifact_inventory_sha256']}`.\n"
    ).encode("utf-8")
    report_md_path = destination / "failure-report.md"
    if report_md_path.exists():
        if report_md_path.is_symlink() or report_md_path.read_bytes() != report_text:
            raise FileExistsError("seed643_failure_markdown_publication_collision")
    else:
        with report_md_path.open("xb") as stream:
            stream.write(report_text)
    report["published_files"]["failure-report.md"] = hashlib.sha256(
        report_text
    ).hexdigest()
    inventory = {
        "schema": "seed643-failed-attempt-publication-inventory-v1",
        "attempt_id": "attempt-0001",
        "files": report["published_files"],
        "archive_member_inventory_sha256": sidecar_json[
            "required_artifact_inventory_sha256"
        ],
        "archive_members": sidecar_json["files"],
    }
    inventory_path = destination / "publication-manifest.json"
    inventory_raw = (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode()
    if inventory_path.exists():
        if inventory_path.is_symlink() or inventory_path.read_bytes() != inventory_raw:
            raise FileExistsError("seed643_failure_inventory_publication_collision")
    else:
        with inventory_path.open("xb") as stream:
            stream.write(inventory_raw)
    return {
        "destination": str(destination),
        "attempt_id": "attempt-0001",
        "archive_sha256": reference["archive_sha256"],
        "archive_manifest_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        "archive_member_count": len(sidecar_json["files"]),
        "publication_file_count": len(inventory["files"]),
        "status": "failed; no scientific conclusion available",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare_failure_publication(
                args.attempt_dir, args.archive_root, args.destination
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
