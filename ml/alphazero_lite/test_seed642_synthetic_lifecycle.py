"""Synthetic end-to-end coverage of Seed 642 authorization and analysis entrypoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import contextlib
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed642_authorization as authorization
from ml.alphazero_lite import seed642_raw_policy_exact_quality as analysis
from ml.alphazero_lite import verify_seed642_raw_policy_exact_quality as verifier
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import encode_state


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_python_module_entrypoint_subprocess_loads_all_analysis_functions():
    repository = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed642_raw_policy_exact_quality",
            "entrypoint-check",
        ],
        cwd=repository,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "module_ready"
    assert "build_report" in receipt["entrypoints"]


def _synthetic_population() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[int],
]:
    quotas = {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
    population: list[dict[str, Any]] = []
    policies: list[dict[str, Any]] = []
    exact: list[dict[str, Any]] = []
    for stones, count in quotas.items():
        for _ in range(count):
            index = len(population)
            positive = 3 if index < 45 else 4
            pits = [
                stones - positive + 1,
                *([1] * (positive - 1)),
                *([0] * (6 - positive)),
            ]
            state = {
                "current_player": 1,
                "opponent_pits": pits,
                "opponent_store": 0,
                "player_pits": [0] * 6,
                "player_store": index,
            }
            game = KalahGame.from_state(state)
            legal = [int(action) for action in game.possible_moves()]
            canonical = hashlib.sha256(
                json.dumps(
                    state, sort_keys=True, separators=(",", ":"), ensure_ascii=True
                ).encode("ascii")
            ).hexdigest()
            float32 = hashlib.sha256(
                __import__("numpy")
                .asarray(encode_state(state, input_encoding="kalah_v3"), dtype="<f4")
                .tobytes()
            ).hexdigest()
            opening_index = index // 4
            opening_identity = hashlib.sha256(
                f"opening-{opening_index}".encode()
            ).hexdigest()
            game_id = f"opening-{opening_index}-game-{(index % 4) // 2}"
            common = {
                "state": state,
                "canonical_identity": canonical,
                "production_float32_identity": float32,
                "active_pit_stones": stones,
                "opening_identity": opening_identity,
                "opening_index": opening_index,
                "game_id": game_id,
                "continuation_ply": index,
                "side_to_move": 1,
                "legal_actions": legal,
            }
            population.append(common)
            b_top, s_top = legal[0], legal[1] if index < 23 else legal[0]
            policy = {
                **common,
                "population_index": index,
                "B512_legal_probabilities": [0.0] * 6,
                "S615_legal_probabilities": [0.0] * 6,
                "B512_top_action": b_top,
                "S615_top_action": s_top,
                "top_action_disagreement": b_top != s_top,
            }
            policy["B512_legal_probabilities"][b_top] = 1.0
            policy["S615_legal_probabilities"][s_top] = 1.0
            policies.append(policy)
            margins = {
                str(action): 4
                if action == legal[0]
                else 0
                if action == legal[1]
                else -2
                for action in legal
            }
            best = max(margins.values())
            regrets = {action: best - value for action, value in margins.items()}
            exact.append(
                {
                    **common,
                    "population_index": index,
                    "action_margins": margins,
                    "best_margin": best,
                    "optimal_actions": [
                        int(action)
                        for action, margin in margins.items()
                        if margin == best
                    ],
                    "action_regrets": regrets,
                    "action_wdl": {
                        action: "win"
                        if margins[action] > 0
                        else "draw"
                        if margins[action] == 0
                        else "loss"
                        for action in margins
                    },
                }
            )
    bins: dict[int, list[int]] = {stone_bin: [] for stone_bin in quotas}
    for index, row in enumerate(population):
        bins[row["active_pit_stones"]].append(index)
    subset_indices = []
    for stone_bin in quotas:
        target_count = 13 if stone_bin < 21 else 12
        subset_indices.extend(bins[stone_bin][::8][:target_count])
    subset = {
        "available": True,
        "selected_count": 64,
        "selected_rows": [policies[index] for index in subset_indices],
    }
    return population, policies, exact, subset, subset_indices


def _mock_receipt() -> dict[str, Any]:
    return {
        "seed636": {"verification_status": "verified"},
        "seed639": {"verification_passed": True},
        "seed641": {"verification_status": "passed"},
    }


def _synthetic_archive(
    path: Path, *, member_name: str, member_bytes: bytes
) -> tuple[Path, Path]:
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w:") as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(member_bytes)
        tar.addfile(info, io.BytesIO(member_bytes))
    compressed = subprocess.run(
        ["zstd", "-q", "-c"], input=raw_tar.getvalue(), check=True, capture_output=True
    ).stdout
    path.write_bytes(compressed)
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    sidecar_data = {
        "archive_sha256": hashlib.sha256(compressed).hexdigest(),
        "archive_size_bytes": len(compressed),
        "experiment_id": "synthetic-seed642-input",
        "attempt_id": "attempt-0001",
        "attempt_verification": {
            "verified": True,
            "integrity_verified": True,
            "status": "completed",
            "input_artifacts_verified": True,
            "input_artifact_mismatches": [],
        },
        "files": [
            {
                "path": member_name,
                "size_bytes": len(member_bytes),
                "sha256": hashlib.sha256(member_bytes).hexdigest(),
            }
        ],
    }
    sidecar.write_text(json.dumps(sidecar_data))
    return path, sidecar


def test_archive_authentication_checks_member_inventory_and_hashes(tmp_path):
    archive_path, sidecar_path = _synthetic_archive(
        tmp_path / "synthetic.tar.zst",
        member_name="inputs/record.json",
        member_bytes=b'{"accepted":true}\n',
    )
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    sidecar_sha = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    members = analysis.authenticate_archive(
        archive_path,
        sidecar_path,
        expected_archive_sha256=archive_sha,
        expected_sidecar_sha256=sidecar_sha,
        expected_experiment_id="synthetic-seed642-input",
        expected_attempt_id="attempt-0001",
        retained_members={"inputs/record.json"},
    )
    assert members["inputs/record.json"] == b'{"accepted":true}\n'

    sidecar = json.loads(sidecar_path.read_bytes())
    sidecar["files"][0]["sha256"] = "0" * 64
    sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="member_hash_mismatch"):
        analysis.authenticate_archive(
            archive_path,
            sidecar_path,
            expected_archive_sha256=archive_sha,
            expected_sidecar_sha256=hashlib.sha256(
                sidecar_path.read_bytes()
            ).hexdigest(),
            expected_experiment_id="synthetic-seed642-input",
            expected_attempt_id="attempt-0001",
            retained_members={"inputs/record.json"},
        )


def test_authorization_and_freeze_use_owner_merge_and_lifecycle(
    monkeypatch, tmp_path, capsys
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)], check=True, capture_output=True
    )
    (repo / "docs").mkdir()
    protocol_paths = {
        "docs/experiment-execution-protocol.md": b"synthetic lifecycle protocol\n",
        "docs/seed623-631-execution-contract-amendment.md": b"synthetic seed contract\n",
        "docs/seed623-prospective-exact-quality-benchmark.md": b"synthetic bootstrap contract\n",
    }
    for relative, content in protocol_paths.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (repo / ".gitignore").write_text("/.experiment/\n/.worktrees/\n")
    _git(repo, "add", "docs", ".gitignore")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Seed 642 Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "base",
        ],
        check=True,
        capture_output=True,
    )
    base = _git(repo, "rev-parse", "HEAD")
    input_path = tmp_path / "accepted-synthetic-input.json"
    input_path.write_text('{"synthetic":true}\n')
    input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    protocols = {
        path: hashlib.sha256(content).hexdigest()
        for path, content in protocol_paths.items()
    }
    spec = {
        "experiment_id": authorization.EXPERIMENT_ID,
        "experiment_type": "retrospective_diagnostic",
        "hypothesis": "Synthetic authorization fixture.",
        "objective": "Exercise the registered read-only lifecycle.",
        "random_seeds": [64220261130],
        "input_artifacts": {str(input_path): input_hash},
        "checkpoint_identity": None,
        "acceptance_criteria": ["Authenticate and reconstruct exact source joins."],
        "protocol_documents": protocols,
        "population_identity": {
            "population_size": 512,
            "seed639_high_tv_subset_count": 64,
            "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
            "stone_bin_quotas": {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102},
        },
        "resource_budgets": {
            "wall_time_limit_seconds": 3600,
            "cpu_time_limit_seconds": 3600,
            "process_rss_limit_bytes": 4294967296,
            "output_and_temporary_storage_limit_bytes": 1073741824,
            "minimum_free_disk_bytes": 2147483648,
            "worker_count": 1,
            "execution_concurrency": 1,
            "bootstrap_replicates": 20_000,
        },
        "execution_environment": {
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": str(tmp_path),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PATH": "/usr/bin:/bin",
            "PYTHONHASHSEED": "0",
        },
        "execution_scope": "Synthetic validation of the read-only raw-policy comparison.",
    }
    worktree = experiment_lifecycle.create_worktree(
        repo,
        spec["experiment_id"],
        "experiment/seed642-synthetic-auth",
        base,
        hypothesis=spec["hypothesis"],
        objective=spec["objective"],
        experiment_type=spec["experiment_type"],
        random_seeds=spec["random_seeds"],
        input_artifacts=spec["input_artifacts"],
        checkpoint_identity=None,
        acceptance_criteria=spec["acceptance_criteria"],
        worktree_root=repo / ".worktrees",
        registration_metadata={
            key: spec[key]
            for key in (
                "protocol_documents",
                "population_identity",
                "resource_budgets",
                "execution_environment",
                "execution_scope",
            )
        },
    )
    relative_registration = authorization.REGISTRATION_PATH
    _git(worktree, "add", relative_registration)
    subprocess.run(
        [
            "git",
            "-C",
            str(worktree),
            "-c",
            "user.name=Seed 642 Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "register synthetic fixture",
        ],
        check=True,
        capture_output=True,
    )
    merge_commit = _git(worktree, "rev-parse", "HEAD")
    responses = {
        f"repos/{authorization.REPOSITORY}/commits/{merge_commit}/pulls": [
            {"number": 700}
        ],
        f"repos/{authorization.REPOSITORY}/pulls/700": {
            "state": "closed",
            "merged_at": "2026-11-30T00:00:00Z",
            "merged_by": {"login": "useruby"},
            "merge_commit_sha": merge_commit,
            "base": {
                "ref": "main",
                "sha": base,
                "repo": {"full_name": authorization.REPOSITORY},
            },
            "head": {"sha": merge_commit},
            "html_url": "https://example.invalid/pr/700",
        },
        f"repos/{authorization.REPOSITORY}/pulls/700/files?per_page=100": [
            {"filename": relative_registration}
        ],
    }
    monkeypatch.setattr(
        authorization, "_github_json", lambda endpoint: responses[endpoint]
    )
    pull_endpoint = f"repos/{authorization.REPOSITORY}/pulls/700"
    responses[pull_endpoint]["merged_by"] = {"login": "not-the-owner"}
    with pytest.raises(PermissionError, match="unique_owner_merged"):
        authorization.authorize_execution(
            worktree / relative_registration, merge_commit
        )
    responses[pull_endpoint]["merged_by"] = {"login": "useruby"}
    freeze_path = tmp_path / "attempt-0001-freeze.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "seed642_authorization",
            "prepare-freeze-spec",
            "--worktree",
            str(worktree),
            "--output",
            str(freeze_path),
        ],
    )
    authorization.main()
    capsys.readouterr()
    freeze_spec = json.loads(freeze_path.read_bytes())
    assert freeze_spec["attempt_id"] == "attempt-0001"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "seed642_authorization",
            "freeze",
            "--worktree",
            str(worktree),
            "--spec",
            str(freeze_path),
        ],
    )
    authorization.main()
    freeze_result = json.loads(capsys.readouterr().out)
    attempt = Path(freeze_result["attempt_dir"])
    started = {"monotonic_ns": 1, "started_at": "2026-11-30T00:00:00Z"}
    (attempt / "started.json").write_text(json.dumps(started))
    (attempt / "stdout.log").write_bytes(b"")
    (attempt / "stderr.log").write_bytes(b"")
    checked = authorization.validate_attempt(attempt, purpose="execute")
    assert checked["authorization"]["merged_by"] == "useruby"
    assert checked["manifest"]["source_commit"] == merge_commit
    with pytest.raises(PermissionError, match="already_terminal"):
        (attempt / "completed.json").write_text("{}")
        authorization.validate_attempt(attempt, purpose="execute")


def test_domain_execution_and_independent_verification_on_synthetic_records(
    monkeypatch, tmp_path, capsys
):
    population, policies, exact, subset, subset_indices = _synthetic_population()
    archives = {
        "seed636": {
            "population/population.json": json.dumps(
                {"selection": {"states": population}}
            ).encode()
        },
        "seed639": {
            **{
                f"seed639-output/state-records/state-{index:04d}.json": json.dumps(
                    row
                ).encode()
                for index, row in enumerate(policies)
            },
            "seed639-output/diagnostic-subset.json": json.dumps(subset).encode(),
        },
        "seed641": {
            "primary-results.jsonl": b"".join(
                (json.dumps(row) + "\n").encode() for row in exact
            )
        },
    }
    exact_blob = archives["seed641"]["primary-results.jsonl"]
    archives["seed641"]["results.json"] = json.dumps(
        {
            "primary_sha256": hashlib.sha256(exact_blob).hexdigest(),
            "state_count": 512,
            "legal_action_margin_count": 2003,
        }
    ).encode()
    subset_path = (
        tmp_path
        / "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/diagnostic-subset.json"
    )
    subset_path.parent.mkdir(parents=True)
    subset_path.write_bytes(json.dumps(subset).encode())
    manifest_path = (
        tmp_path
        / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json"
    )
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
                "states": [
                    {
                        "i": index,
                        **{
                            key: row[key]
                            for key in (
                                "canonical_identity",
                                "production_float32_identity",
                                "active_pit_stones",
                                "game_id",
                                "opening_index",
                                "opening_identity",
                                "continuation_ply",
                            )
                        },
                    }
                    for index, row in enumerate(population)
                ],
            }
        )
    )
    registration = {
        "checkpoint_identity": None,
        "input_artifacts": {str(subset_path): "0" * 64, str(manifest_path): "0" * 64},
        "resource_budgets": {
            "wall_time_limit_seconds": 3600,
            "cpu_time_limit_seconds": 3600,
            "process_rss_limit_bytes": 4294967296,
            "output_and_temporary_storage_limit_bytes": 1073741824,
            "minimum_free_disk_bytes": 2147483648,
        },
    }
    receipts = _mock_receipt()
    receipts["seed639"]["model_identity"] = {
        "B512": "synthetic-B512",
        "S615": "synthetic-S615",
    }
    monkeypatch.setattr(
        authorization,
        "validate_attempt",
        lambda attempt_dir, purpose: {
            "registration": registration,
            "manifest": {},
            "authorization": {"merged_by": "useruby"},
        },
    )
    monkeypatch.setattr(
        analysis, "authenticate_registered_inputs", lambda _registration: archives
    )
    monkeypatch.setattr(
        analysis,
        "authenticate_accepted_receipts",
        lambda _registration, _archives: receipts,
    )
    monkeypatch.setattr(
        analysis,
        "load_authenticated_records",
        lambda _registration, _archives: (population, policies, exact, subset),
    )
    attempt = tmp_path / "attempt-0001"
    attempt.mkdir()
    (attempt / "manifest.json").write_text(
        json.dumps(
            {
                "resource_budget": {
                    "wall_time_limit_seconds": 3600,
                    "minimum_free_disk_bytes": 2147483648,
                    "additional_limits": {
                        "cpu_time_seconds": 3600,
                        "address_space_bytes": 4294967296,
                        "output_storage_bytes": 1073741824,
                    },
                },
                "output_paths": [
                    "authentication.json",
                    "joined-results.jsonl",
                    "results.json",
                    "execution-receipt.json",
                ],
            }
        )
    )
    monkeypatch.setattr(analysis, "_execution_resource_limits", contextlib.nullcontext)
    monkeypatch.setattr(
        analysis.shutil,
        "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 2_147_483_648})(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["seed642_raw_policy_exact_quality", "run", "--attempt-dir", str(attempt)],
    )
    analysis.main()
    result_receipt = json.loads(capsys.readouterr().out)
    assert result_receipt["status"] == "completed"
    assert result_receipt["state_count"] == 512
    assert result_receipt["model_inference_performed"] is False
    domain_usage = result_receipt["domain_resource_usage"]
    (attempt / "completed.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_status": 0,
                "elapsed_seconds": domain_usage["elapsed_seconds"] + 0.1,
                "free_disk_bytes_before": 2_147_483_648,
                "resource_usage_delta": {
                    "user_cpu_seconds": domain_usage["cpu_seconds"],
                    "system_cpu_seconds": 0.0,
                    "max_rss_platform_units": (domain_usage["peak_rss_bytes"] + 1023)
                    // 1024,
                    "max_rss_scope": "supervisor_children_high_water_including_prior_children",
                },
            }
        )
    )
    report = json.loads((attempt / "results.json").read_bytes())
    assert report["primary"]["top_action_disagreements"]["count"] == 23
    assert (
        report["high_tv_diagnostic"]["population_indices_in_seed639_subset_order"]
        == subset_indices
    )

    monkeypatch.setattr(
        verifier, "authenticate_registered_inputs", lambda _registration: archives
    )
    monkeypatch.setattr(
        verifier,
        "authenticate_accepted_receipts",
        lambda _registration, _archives: receipts,
    )
    monkeypatch.setattr(
        verifier,
        "validate_attempt",
        lambda attempt_dir, purpose: {
            "registration": registration,
            "manifest": {},
            "authorization": {"merged_by": "useruby"},
        },
    )
    monkeypatch.setattr(
        verifier.shutil,
        "disk_usage",
        lambda _path: type("DiskUsage", (), {"free": 2_147_483_648})(),
    )
    verification_path = tmp_path / "independent-verification.json"
    physical_copy = tmp_path / "physical-copy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_seed642_raw_policy_exact_quality",
            "--attempt-dir",
            str(attempt),
            "--output",
            str(verification_path),
            "--physical-copy-root",
            str(physical_copy),
        ],
    )
    verifier.main()
    verification = json.loads(capsys.readouterr().out)
    assert verification["status"] == "passed"
    assert verification["population_records_reconstructed"] == 512
    assert verification["high_tv_subset_records"] == 64
    assert (
        verification["primary_execution_resource_reconstruction"][
            "declared_output_storage_bytes"
        ]
        == json.loads((attempt / "execution-receipt.json").read_bytes())[
            "declared_output_storage_bytes"
        ]
    )
    completed = json.loads((attempt / "completed.json").read_bytes())
    completed["resource_usage_delta"]["max_rss_platform_units"] = (
        verifier.MEMORY_LIMIT_BYTES // 1024
    ) + 1
    (attempt / "completed.json").write_text(json.dumps(completed))
    with pytest.raises(ValueError, match="resource_limit_failed"):
        verifier._validate_primary_resources(
            attempt,
            registration,
            json.loads((attempt / "execution-receipt.json").read_bytes()),
        )


def test_independent_comparison_rejects_modified_summary_or_bootstrap():
    with pytest.raises(ValueError, match="numeric_mismatch"):
        verifier._check_equal({"mean": 1.0}, {"mean": 2.0})
    with pytest.raises(ValueError, match="numeric_mismatch"):
        verifier._check_equal(
            {"interval": {"lower": 0.1}}, {"interval": {"lower": 0.2}}
        )


def test_verifier_resource_soft_limits_handle_infinity():
    assert verifier._soft_limit(verifier.resource.RLIM_INFINITY, 1024) == 1024
    assert verifier._soft_limit(512, 1024) == 512
    assert verifier._soft_limit(2048, 1024) == 1024


def test_verifier_rejects_peak_rss_over_registered_limit():
    with pytest.raises(RuntimeError, match="resource_limit_exceeded"):
        verifier._validate_verifier_resource_measurements(
            elapsed_seconds=1.0,
            cpu_seconds=1.0,
            peak_rss_bytes=verifier.MEMORY_LIMIT_BYTES + 1,
        )


def test_primary_resource_limits_are_applied_and_restored():
    before_as = analysis.resource.getrlimit(analysis.resource.RLIMIT_AS)
    before_cpu = analysis.resource.getrlimit(analysis.resource.RLIMIT_CPU)
    with analysis._execution_resource_limits():
        current_as = analysis.resource.getrlimit(analysis.resource.RLIMIT_AS)
        current_cpu = analysis.resource.getrlimit(analysis.resource.RLIMIT_CPU)
        assert current_as[0] <= analysis.ADDRESS_SPACE_LIMIT_BYTES
        assert current_cpu[0] <= analysis.CPU_LIMIT_SECONDS
    assert analysis.resource.getrlimit(analysis.resource.RLIMIT_AS) == before_as
    assert analysis.resource.getrlimit(analysis.resource.RLIMIT_CPU) == before_cpu
