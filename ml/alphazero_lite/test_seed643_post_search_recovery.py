"""Synthetic end-to-end coverage for archived Seed 643 recovery inputs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.alphazero_lite import seed643_post_search_recovery as recovery
from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed643_mcts_attribution import (
    _execute_synthetic_attempt,
    canonical_json,
    registered_input_digest,
    registered_input_path,
)


def test_recovery_authorization_requires_owner_merge_and_committed_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    registration_path = (
        repository / "docs/experiments/seed643-post-search-recovery/registration.json"
    )
    registration_path.parent.mkdir(parents=True)
    raw = json.dumps({"experiment_id": recovery.RECOVERY_ID}).encode() + b"\n"
    registration_path.write_bytes(raw)
    commit = "c" * 40
    pull: dict[str, Any] = {
        "state": "closed",
        "merged_at": "2026-12-04T00:00:00Z",
        "merged_by": {"login": "another-user"},
        "user": {"login": "researcher"},
        "merge_commit_sha": commit,
        "base": {
            "ref": "main",
            "repo": {"full_name": "useruby/mancala-ai"},
        },
        "html_url": "https://example.invalid/pull/7001",
    }
    required_files = [
        "docs/experiments/seed643-post-search-recovery/registration.json",
        "ml/alphazero_lite/seed643_post_search_recovery.py",
        "ml/alphazero_lite/test_seed643_post_search_recovery.py",
        "ml/alphazero_lite/seed643_mcts_attribution.py",
        "ml/alphazero_lite/verify_seed643_mcts_attribution.py",
        "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
    ]

    def fake_run(
        command: list[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[Any]:
        if command[:4] == ["git", "-C", str(repository), "rev-parse"]:
            return subprocess.CompletedProcess(command, 0, stdout=commit + "\n")
        if command[:4] == ["git", "-C", str(repository), "show"]:
            return subprocess.CompletedProcess(command, 0, stdout=raw)
        if command[:2] == ["gh", "api"] and command[2].endswith("/pulls/7001"):
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(pull))
        if command[:2] == ["gh", "api"] and command[2].endswith("/files?per_page=100"):
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps([{"filename": name} for name in required_files]),
            )
        if command[:2] == ["gh", "api"] and command[2].endswith(
            "/reviews?per_page=100"
        ):
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps(
                    [
                        {
                            "state": "APPROVED",
                            "user": {"login": "independent-reviewer"},
                        }
                    ]
                ),
            )
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(recovery.subprocess, "run", fake_run)
    with pytest.raises(PermissionError, match="owner_merged_recovery_pr_required"):
        recovery.authorize_recovery(registration_path, 7001)
    pull["merged_by"] = {"login": "useruby"}
    receipt = recovery.authorize_recovery(registration_path, 7001)
    assert receipt["merge_commit"] == commit
    assert receipt["merged_by"] == "useruby"


class _FixtureModel:
    def __init__(self, identity: str, prior: list[float], value: float) -> None:
        self.artifact_sha256 = identity
        self.prior = np.asarray(prior, dtype=np.float32)
        self.value = value

    def evaluate(self, game: KalahGame) -> tuple[np.ndarray, float]:
        legal = game.possible_moves()
        output = np.zeros(6, dtype=np.float32)
        output[legal] = self.prior[legal]
        output[legal] /= output[legal].sum()
        return output, self.value


def test_registered_archive_resolves_only_to_hash_bound_physical_copy(
    tmp_path: Path,
) -> None:
    original = tmp_path / "source" / "accepted.tar.zst"
    copied = tmp_path / "physical-copy" / "archive-copy.tar.zst"
    original.parent.mkdir()
    copied.parent.mkdir()
    original.write_bytes(b"authenticated-by-source-registration")
    copied.write_bytes(original.read_bytes())
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    registration = {
        "input_artifacts": {str(original): digest},
        "physical_input_path_map": {str(original): str(copied)},
    }
    original.unlink()

    assert registered_input_path(registration, "accepted.tar.zst") == copied
    assert registered_input_digest(registration, copied) == digest


def _archive_fixture(
    directory: Path,
    *,
    experiment_id: str,
    attempt_id: str,
    files: dict[str, bytes],
    status: str,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True)
    tar_path = directory / "fixture.tar"
    with tarfile.open(tar_path, "w") as archive:
        for name, raw in sorted(files.items()):
            import io

            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    archive_path = directory / "fixture.tar.zst"
    subprocess.run(
        ["zstd", "-q", "-f", str(tar_path), "-o", str(archive_path)],
        check=True,
        capture_output=True,
    )
    tar_path.unlink()
    sidecar_path = directory / "fixture.archive-manifest.json"
    sidecar = {
        "schema": "mancala-experiment-archive-v1",
        "archive_format": "tar.zst",
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "archive_size_bytes": archive_path.stat().st_size,
        "manifest_sha256": hashlib.sha256(files.get("manifest.json", b"")).hexdigest(),
        "source_commit": "a" * 40,
        "attempt_id": attempt_id,
        "experiment_id": experiment_id,
        "attempt_verification": {
            "verified": True,
            "integrity_verified": True,
            "status": status,
            "input_artifacts_verified": True,
            "input_artifact_mismatches": [],
        },
        "files": [
            {
                "path": name,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for name, raw in sorted(files.items())
        ],
    }
    sidecar["required_artifact_inventory_sha256"] = (
        experiment_lifecycle._artifact_inventory_digest(sidecar["files"])
    )
    sidecar_path.write_text(json.dumps(sidecar, sort_keys=True) + "\n")
    return archive_path, sidecar_path


def test_complete_synthetic_recovery_reads_archived_only_join_after_copy(
    tmp_path: Path, monkeypatch: Any
) -> None:
    project = tmp_path / "project"
    original_registration_path = (
        project
        / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
    )
    original_registration_path.parent.mkdir(parents=True)
    recovery_registration_path = (
        project / "docs/experiments/seed643-post-search-recovery/registration.json"
    )
    recovery_registration_path.parent.mkdir(parents=True)

    evidence_dir = tmp_path / "synthetic-search"
    result = _execute_synthetic_attempt(evidence_dir)
    assert result["status"] == "passed"
    state = KalahGame(pits=[4] * 12, captured_seeds=[0, 0], current_player=0).to_state()
    state_id = hashlib.sha256(canonical_json(state)).hexdigest()
    model_archive = tmp_path / "model-bundle.tar"
    model_archive.write_bytes(b"synthetic-model-bundle")
    manifest_path = tmp_path / "attempt-0002/manifest.json"
    failed_path = tmp_path / "attempt-0002/failed.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(json.dumps({"attempt_id": "attempt-0002"}) + "\n")
    failed_path.write_text(
        json.dumps(
            {"status": "failed", "resource_usage_delta": {"user_cpu_seconds": 1}}
        )
        + "\n"
    )

    search_files = {
        name: (evidence_dir / name).read_bytes()
        for name in (
            "search-records.jsonl",
            "network-expansions.jsonl",
            "simulation-traces.jsonl",
        )
    }
    search_files["manifest.json"] = manifest_path.read_bytes()
    search_files["failed.json"] = failed_path.read_bytes()
    search_archive, search_sidecar = _archive_fixture(
        tmp_path / "search-archive",
        experiment_id="seed643-prospective-controlled-mcts-attribution",
        attempt_id="attempt-0002",
        files=search_files,
        status="failed",
    )
    named_search_archive = search_archive.with_name(
        "seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst"
    )
    named_search_sidecar = search_sidecar.with_name(
        "seed643-prospective-controlled-mcts-attribution--attempt-0002.archive-manifest.json"
    )
    search_archive.rename(named_search_archive)
    search_sidecar.rename(named_search_sidecar)
    search_archive, search_sidecar = named_search_archive, named_search_sidecar
    joined_rows = [{"population_index": 0, "archived_only": True}]
    seed642_archive, seed642_sidecar = _archive_fixture(
        tmp_path / "seed642-archive",
        experiment_id="seed642-prospective-raw-policy-exact-quality-diagnostic",
        attempt_id="attempt-0001",
        files={"joined-results.jsonl": (json.dumps(joined_rows[0]) + "\n").encode()},
        status="completed",
    )
    named_seed642_archive = seed642_archive.with_name(
        "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst"
    )
    named_seed642_sidecar = seed642_sidecar.with_name(
        "seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.archive-manifest.json"
    )
    seed642_archive.rename(named_seed642_archive)
    seed642_sidecar.rename(named_seed642_sidecar)
    seed642_archive, seed642_sidecar = named_seed642_archive, named_seed642_sidecar
    named_model_archive = model_archive.with_name(
        "seed615-authenticated-model-artifacts--036e45d3.tar"
    )
    model_archive.rename(named_model_archive)
    model_archive = named_model_archive

    source_inputs: dict[str, str] = {}
    recovery_inputs = {
        str(original_registration_path): "0" * 64,
        str(manifest_path): recovery.experiment_lifecycle.artifact_sha256(
            manifest_path
        ),
        str(failed_path): recovery.experiment_lifecycle.artifact_sha256(failed_path),
        str(search_archive): recovery.experiment_lifecycle.artifact_sha256(
            search_archive
        ),
        str(search_sidecar): recovery.experiment_lifecycle.artifact_sha256(
            search_sidecar
        ),
        str(seed642_archive): recovery.experiment_lifecycle.artifact_sha256(
            seed642_archive
        ),
        str(seed642_sidecar): recovery.experiment_lifecycle.artifact_sha256(
            seed642_sidecar
        ),
        str(model_archive): recovery.experiment_lifecycle.artifact_sha256(
            model_archive
        ),
    }
    original_registration = {
        "experiment_id": "seed643-prospective-controlled-mcts-attribution",
        "base_commit": "a" * 40,
        "input_artifacts": source_inputs,
        "model_artifact_bundle": {"archive_path": str(model_archive)},
    }
    original_registration_path.write_text(json.dumps(original_registration) + "\n")
    recovery_inputs[str(original_registration_path)] = (
        recovery.experiment_lifecycle.artifact_sha256(original_registration_path)
    )
    recovery_registration = {
        "experiment_id": recovery.RECOVERY_ID,
        "source_attempt_id": "attempt-0002",
        "recovery_output_id": "recovery-0001",
        "recovery_scope": "post_search_analysis_and_verification_only",
        "input_artifacts": recovery_inputs,
    }
    recovery_registration_path.write_text(json.dumps(recovery_registration) + "\n")

    row_by_arm = {
        json.loads(line)["arm"]: json.loads(line)
        for line in search_files["search-records.jsonl"].decode().splitlines()
    }
    fixture_policy = {
        "population_index": 0,
        "canonical_identity": state_id,
        "B512_legal_probabilities": row_by_arm["A"][
            "pre_search_historical_legal_prior"
        ],
        "S615_legal_probabilities": row_by_arm["B"][
            "pre_search_historical_legal_prior"
        ],
        "B512_top_action": row_by_arm["A"]["raw_policy_action"],
        "S615_top_action": row_by_arm["B"]["raw_policy_action"],
    }
    fake_members = {
        "seed636": {"population/population.json": b'{"selection":{"states":[]}}'},
        "seed615_model_artifacts": {"B512": {}, "S615": {}},
    }
    fake_models = {
        "B512": _FixtureModel("b" * 64, [0.8, 0.1, 0.04, 0.03, 0.02, 0.01], 0.75),
        "S615": _FixtureModel("s" * 64, [0.01, 0.02, 0.03, 0.04, 0.1, 0.8], -0.75),
    }

    def copy_and_remove_originals(registration: dict[str, Any], destination: Path):
        copied = real_copy(registration, destination)
        for source in registration["input_artifacts"]:
            Path(source).unlink(missing_ok=True)
        return copied

    real_copy = recovery._copy_registered_inputs
    monkeypatch.setattr(recovery, "_copy_registered_inputs", copy_and_remove_originals)

    def authenticate_copied(registration: dict[str, Any], *, source_commit: str):
        assert all(
            Path(path).is_relative_to(tmp_path / "physical-copies")
            for path in registration["physical_input_path_map"].values()
        )
        assert not any(
            Path(path).exists()
            for path in (
                str(manifest_path),
                str(failed_path),
                str(search_archive),
                str(search_sidecar),
                str(seed642_archive),
                str(seed642_sidecar),
                str(model_archive),
            )
        )
        return fake_members, {"synthetic_source_receipts": True}

    monkeypatch.setattr(recovery, "validate_registration", lambda _registration: None)
    monkeypatch.setattr(
        recovery,
        "authorize_recovery",
        lambda _path, pull_number: {
            "pull_number": pull_number,
            "merged_by": "useruby",
            "merge_commit": "b" * 40,
        },
    )
    monkeypatch.setattr(recovery, "authenticate_inputs", authenticate_copied)
    monkeypatch.setattr(
        recovery,
        "_load_population_policy",
        lambda _members, _registration: ([], [fixture_policy], {}, [0]),
    )
    monkeypatch.setattr(
        recovery, "_load_exact_after_search", lambda _registration: [{}]
    )
    monkeypatch.setattr(
        recovery,
        "_independent_join",
        lambda _population, _policy, _exact: (
            {state_id: {}},
            [{"canonical_identity": state_id}],
        ),
    )
    monkeypatch.setattr(
        recovery, "materialize_model_bundle", lambda _members, _root: fake_models
    )
    monkeypatch.setattr(recovery, "EXPECTED_SEARCHES", 3)
    monkeypatch.setattr(recovery, "EXPECTED_SIMULATIONS", 384)
    monkeypatch.setattr(
        recovery,
        "analyze_search_records",
        lambda *_args, **_kwargs: {"fixture_analysis": "reconstructed"},
    )
    monkeypatch.setattr(
        recovery,
        "_metrics_from_labels",
        lambda *_args, **_kwargs: {"fixture_analysis": "reconstructed"},
    )
    monkeypatch.setattr(
        recovery,
        "validate_seed642_policy_consistency",
        lambda _policy, _labels, rows: (
            rows == joined_rows
            or (_ for _ in ()).throw(AssertionError("archive rows not loaded"))
        ),
    )

    output = recovery.recover(
        registration_path=original_registration_path,
        recovery_pr_number=9999,
        physical_copy_root=tmp_path / "physical-copies",
        output_dir=tmp_path / "recovery-output",
    )
    assert output["status"] == "reconstruction_verified_with_limitations"
    assert output["source_attempt_remains_failed"] is True
    assert output["search_evidence_replay"]["simulations_reconstructed"] == 384
    persisted_binding = json.loads(
        (tmp_path / "recovery-output/recovery-binding.json").read_bytes()
    )
    assert (
        persisted_binding["mode"]
        == "read_only_post_search_replay_no_new_search_or_oracle"
    )
    persisted_authentication = json.loads(
        (tmp_path / "recovery-output/authentication.json").read_bytes()
    )
    assert (
        persisted_authentication["seed642_joined_results_source"]
        == "authenticated accepted Seed 642 archive"
    )
    assert persisted_authentication["seed642_joined_rows"] == 1
