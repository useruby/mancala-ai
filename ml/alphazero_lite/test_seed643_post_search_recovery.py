"""Synthetic end-to-end checks for Seed 643 recovery and lifecycle bindings."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed643_authorization as authorization
from ml.alphazero_lite import seed643_mcts_attribution as benchmark
from ml.alphazero_lite import seed643_post_search_recovery as recovery
from ml.alphazero_lite import verify_seed643_mcts_attribution as verifier
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
    state_metrics,
)
from ml.alphazero_lite.seed643_mcts_attribution import (
    canonical_json,
    materialize_model_bundle,
    reproduce_seed639_legal_probabilities,
)
from ml.alphazero_lite.self_play import encode_state
from ml.alphazero_lite.verify_seed643_mcts_attribution import (
    _copy_registered_inputs,
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_historical_encoder_dependency_uses_registered_git_blob(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    source_registration = json.loads(
        (
            repository_root
            / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
        ).read_bytes()
    )
    dependency = {
        "git_commit": recovery.HISTORICAL_ENCODER_COMMIT,
        "path": recovery.HISTORICAL_ENCODER_PATH,
        "sha256": recovery.HISTORICAL_ENCODER_SHA256,
    }
    rebound = recovery._bind_historical_source_dependencies(
        {
            "base_commit": source_registration["base_commit"],
            "input_artifacts": {},
            "physical_input_path_map": {},
        },
        {"historical_source_dependencies": {"seed639_input_encoder": dependency}},
        tmp_path,
        repository_root,
    )
    physical = Path(
        rebound["physical_input_path_map"][str(repository_root / dependency["path"])]
    )
    assert physical.is_relative_to(tmp_path)
    assert hashlib.sha256(physical.read_bytes()).hexdigest() == dependency["sha256"]
    assert (
        rebound["input_artifacts"][str(repository_root / dependency["path"])]
        == dependency["sha256"]
    )

    incorrect = dict(dependency, sha256="0" * 64)
    with pytest.raises(
        PermissionError, match="historical_encoder_registration_invalid"
    ):
        recovery._bind_historical_source_dependencies(
            rebound,
            {"historical_source_dependencies": {"seed639_input_encoder": incorrect}},
            tmp_path / "different-copy",
            repository_root,
        )


def _archive_fixture(
    directory: Path,
    *,
    experiment_id: str,
    attempt_id: str,
    filename: str,
    files: dict[str, bytes],
    status: str,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True)
    tar_path = directory / "fixture.tar"
    with tarfile.open(tar_path, "w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    archive_path = directory / filename
    subprocess.run(
        ["zstd", "-q", "-f", str(tar_path), "-o", str(archive_path)],
        check=True,
        capture_output=True,
    )
    tar_path.unlink()
    sidecar_path = directory / filename.replace(".tar.zst", ".archive-manifest.json")
    members = [
        {
            "path": name,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        for name, raw in sorted(files.items())
    ]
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
        "files": members,
        "required_artifact_inventory_sha256": experiment_lifecycle._artifact_inventory_digest(
            members
        ),
    }
    sidecar_path.write_text(json.dumps(sidecar, sort_keys=True) + "\n")
    return archive_path, sidecar_path


def test_accepted_receipt_reads_copied_receipt_files_and_fails_closed(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    receipt_dirs = {
        "seed636": source_root
        / "docs/data/seed636-prospective-population/attempt-0001",
        "seed639": source_root
        / "docs/data/seed639-prospective-policy-prior-classification/attempt-0002",
        "seed641": source_root
        / "docs/data/seed641-prospective-complete-exact-oracle-benchmark/attempt-0001",
    }
    files = [
        receipt_dirs["seed636"] / "selected-state-manifest-verification.json",
        receipt_dirs["seed636"] / "selected-state-manifest.json",
        receipt_dirs["seed639"] / "verification.json",
        receipt_dirs["seed639"] / "preflight-receipt.json",
        receipt_dirs["seed639"] / "manifest.json",
        receipt_dirs["seed639"] / "completed.json",
        receipt_dirs["seed641"] / "verification-recovery/verification.json",
        receipt_dirs["seed641"] / "archive-reference.json",
        receipt_dirs["seed641"] / "verification-recovery/archive-reference.json",
        source_root
        / "docs/experiments/seed639-prospective-policy-prior-classification/registration.json",
        source_root
        / "archive/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
        source_root
        / "archive/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json",
    ]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    registration_inputs = {
        str(path): experiment_lifecycle.artifact_sha256(path)
        for path in (*receipt_dirs.values(), *files[9:])
    }
    copied = _copy_registered_inputs(
        {"input_artifacts": registration_inputs}, tmp_path / "physical-receipts"
    )
    registration = {
        "input_artifacts": registration_inputs,
        "physical_input_path_map": {
            source: str(target) for source, target in copied.items()
        },
        "require_physical_input_copies": True,
    }
    import shutil

    for path in receipt_dirs.values():
        shutil.rmtree(path)
    for path in files[9:]:
        path.unlink()
    archive_members = {
        "seed639": {},
        "seed641": {
            name: b"{}\n"
            for name in (
                "authorization.json",
                "results.json",
                "manifest.json",
                "completed.json",
                "execution-receipt.json",
            )
        },
    }
    from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
        authenticate_accepted_receipts,
    )

    with pytest.raises(ValueError, match="seed642_seed636_acceptance_receipt_invalid"):
        authenticate_accepted_receipts(registration, archive_members)
    incomplete = dict(registration)
    incomplete["physical_input_path_map"] = dict(
        registration["physical_input_path_map"]
    )
    incomplete["physical_input_path_map"].pop(str(receipt_dirs["seed636"]))
    with pytest.raises(ValueError, match="physical_input_copy_mapping_missing"):
        authenticate_accepted_receipts(incomplete, archive_members)


def test_seed642_publication_binding_reads_only_verified_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "git-publication"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Synthetic publication")
    _git(repo, "config", "user.email", "publication@example.invalid")
    publication_dir = Path(
        "docs/data/seed642-prospective-raw-policy-exact-quality-diagnostic/attempt-0001"
    )
    original_dir = tmp_path / "publication-source" / publication_dir
    selected_manifest = (
        tmp_path
        / "publication-source/docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json"
    )
    selected_manifest.parent.mkdir(parents=True, exist_ok=True)
    selected_manifest.write_text("synthetic selected population binding\n")
    required = sorted(
        (publication_dir / name).as_posix()
        for name in authorization.SEED642_PUBLICATION_FILES
    )
    for relative in required:
        payload = f"synthetic:{relative}\n".encode()
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_bytes(payload)
        relative_to_attempt = Path(relative).relative_to(publication_dir)
        (original_dir / relative_to_attempt).parent.mkdir(parents=True, exist_ok=True)
        (original_dir / relative_to_attempt).write_bytes(payload)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add synthetic accepted Seed 642 publication")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "synthetic-seed642-publication")
    _git(repo, "commit", "--allow-empty", "-m", "Synthetic publication PR head")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "--no-edit", "synthetic-seed642-publication")
    merge = _git(repo, "rev-parse", "HEAD")
    publication_manifest = publication_dir / "publication-manifest.json"
    registration = {
        "input_artifacts": {
            str(original_dir): experiment_lifecycle.artifact_sha256(original_dir),
            str(selected_manifest): experiment_lifecycle.artifact_sha256(
                selected_manifest
            ),
        },
        "accepted_upstream_publications": {
            "seed642_results_pr": {
                "pull_number": 651,
                "url": "https://example.invalid/pull/651",
                "merged_by": "useruby",
                "merged_at": "2026-12-01T18:39:07Z",
                "merge_commit": merge,
                "publication_manifest": publication_manifest.as_posix(),
            }
        },
    }
    copied = _copy_registered_inputs(
        registration, tmp_path / "physical-seed642-publication"
    )
    registration["physical_input_path_map"] = {
        source: str(target) for source, target in copied.items()
    }
    registration["require_physical_input_copies"] = True
    import shutil

    shutil.rmtree(original_dir)
    selected_manifest.unlink()
    pull = {
        "state": "closed",
        "merged_at": "2026-12-01T18:39:07Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge,
        "html_url": "https://example.invalid/pull/651",
        "base": {
            "ref": "main",
            "sha": base,
            "repo": {"full_name": "useruby/mancala-ai"},
        },
    }
    monkeypatch.setattr(
        authorization,
        "_github_json",
        lambda endpoint: (
            pull
            if endpoint.endswith("/pulls/651")
            else [{"filename": filename} for filename in required]
        ),
    )
    monkeypatch.setattr(authorization, "_git", lambda *_args: str(repo))
    receipt = authorization.authenticate_seed642_results_publication(
        registration, merge
    )
    assert receipt["merge_commit"] == merge
    assert receipt["merged_by"] == "useruby"
    assert not original_dir.exists()


def test_recovery_freeze_uses_common_attempt_and_publication_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "lifecycle-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Synthetic recovery lifecycle")
    _git(repo, "config", "user.email", "recovery-lifecycle@example.invalid")
    (repo / ".gitignore").write_text("/.experiment/\n")
    source_registration = (
        repo
        / "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
    )
    source_registration.parent.mkdir(parents=True)
    source_registration.write_text(
        '{"experiment_id":"seed643-prospective-controlled-mcts-attribution"}\n'
    )
    required_pr_files = [
        "docs/experiments/seed643-post-search-recovery/registration.json",
        "ml/alphazero_lite/seed643_post_search_recovery.py",
        "ml/alphazero_lite/test_seed643_post_search_recovery.py",
        "ml/alphazero_lite/seed643_mcts_attribution.py",
        "ml/alphazero_lite/verify_seed643_mcts_attribution.py",
        "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
        "ml/alphazero_lite/seed643_authorization.py",
        "ml/alphazero_lite/experiment_lifecycle.py",
        "ml/alphazero_lite/seed643_recovery_readiness.py",
        "docs/seed643-production-input-readiness-audit.md",
    ]
    for relative in required_pr_files[1:]:
        file_path = repo / relative
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("synthetic source file\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Create synthetic recovery base")
    base = _git(repo, "rev-parse", "HEAD")
    input_path = tmp_path / "registered-input.json"
    input_path.write_text('{"synthetic":true}\n')
    input_digest = experiment_lifecycle.artifact_sha256(input_path)
    budget = {
        "cpu_seconds": 14400,
        "execution_concurrency": 1,
        "expected_runtime_seconds": 7200,
        "minimum_free_disk_bytes": 21474836480,
        "maximum_simulation_replay_records": 196608,
        "maximum_state_arm_searches": 1536,
        "memory_bytes": 8589934592,
        "output_storage_bytes": 12884901888,
        "wall_time_limit_seconds": 14400,
        "worker_count": 1,
    }
    worktree = experiment_lifecycle.create_worktree(
        repo,
        recovery.RECOVERY_ID,
        "experiment/seed643-post-search-recovery-fixture",
        base,
        hypothesis="Synthetic physical-copy recovery fixture.",
        objective="Exercise common lifecycle freeze wiring only.",
        experiment_type="retrospective_diagnostic",
        random_seeds=[64320261201, 64320261202],
        input_artifacts={str(input_path): input_digest},
        checkpoint_identity=None,
        acceptance_criteria=["Synthetic fixture only; no scientific inference."],
        registration_metadata={
            "recovery_scope": "post_search_analysis_and_verification_only",
            "source_attempt_id": "attempt-0002",
            "recovery_output_id": "recovery-0002",
            "resource_budgets": budget,
        },
    )
    _git(
        worktree,
        "add",
        "docs/experiments/seed643-post-search-recovery/registration.json",
    )
    _git(worktree, "commit", "-m", "Register synthetic recovery fixture")
    head = _git(worktree, "rev-parse", "HEAD")
    _git(
        repo,
        "merge",
        "--no-ff",
        "-m",
        "Merge synthetic recovery registration",
        "experiment/seed643-post-search-recovery-fixture",
    )
    merge = _git(repo, "rev-parse", "HEAD")
    _git(worktree, "reset", "--hard", merge)
    pull = {
        "number": 7002,
        "state": "closed",
        "merged_at": "2026-12-04T00:00:00Z",
        "merged_by": {"login": "useruby"},
        "user": {"login": "useruby"},
        "merge_commit_sha": merge,
        "base": {
            "ref": "main",
            "sha": base,
            "repo": {"full_name": "useruby/mancala-ai"},
        },
        "head": {"sha": head},
        "html_url": "https://example.invalid/pull/7002",
    }
    monkeypatch.setattr(
        recovery,
        "_github_json",
        lambda endpoint: (
            pull
            if endpoint.endswith("/pulls/7002")
            else [{"filename": name} for name in required_pr_files]
        ),
    )
    spec = recovery.prepare_freeze_spec(worktree, 7002)
    assert spec["attempt_id"] == "recovery-0002"
    assert spec["command"][3] == "run-recovery"
    assert spec["command"][-1].endswith(".experiment/runtime/attempts/recovery-0002")
    assert spec["outputs"] == [
        "recovery-output/recovery-binding.json",
        "recovery-output/authentication.json",
        "recovery-output/verification.json",
        "recovery-output/limitation.json",
    ]
    assert spec["publication_outputs"] == spec["outputs"]
    assert spec["worker_count"] == 1
    assert spec["additional_resource_limits"]["cpu_seconds"] == 14400
    spec_path = worktree / ".experiment/runtime/recovery-freeze.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    frozen = recovery.freeze_recovery_attempt(worktree, spec_path, 7002)
    manifest = json.loads((Path(frozen["attempt_dir"]) / "manifest.json").read_bytes())
    assert manifest["attempt_id"] == "recovery-0002"
    assert manifest["command"] == spec["command"]
    assert manifest["output_paths"] == spec["outputs"]
    assert manifest["publication_outputs"] == spec["publication_outputs"]


def _write_model_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state = KalahGame([1] * 12, [0, 0], 0).to_state()
    input_size = len(encode_state(state, input_encoding="kalah_v3"))
    members: dict[str, dict[str, bytes]] = {}
    expected: dict[str, dict[str, str]] = {}
    for model, favored in (("B512", 0), ("S615", 1)):
        logits = [0.0] * 6
        logits[favored] = 7.0
        weights = {
            "w1": np.zeros((input_size, 1), dtype=np.float32).tolist(),
            "b1": [1.0],
            "w2": [[0.0]],
            "b2": [1.0],
            "w_policy": [logits],
            "b_policy": [0.0] * 6,
            "w_value": [[0.0]],
            "b_value": [0.0],
        }
        weights_raw = (
            json.dumps(weights, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        npz_buffer = io.BytesIO()
        np.savez(npz_buffer, fixture=np.asarray([favored], dtype=np.int64))
        model_raw = npz_buffer.getvalue()
        metadata = {
            "framework": "numpy",
            "input_encoding": "kalah_v3",
            "architecture": {"model_type": "mlp_v1"},
            "artifacts": {
                "weights_sha256": hashlib.sha256(model_raw).hexdigest(),
                "weights_json_sha256": hashlib.sha256(weights_raw).hexdigest(),
            },
        }
        metadata_raw = (json.dumps(metadata, sort_keys=True) + "\n").encode()
        members[model] = {
            "model.npz": model_raw,
            "weights.json": weights_raw,
            "metadata.json": metadata_raw,
        }
        expected[model] = {
            name: hashlib.sha256(raw).hexdigest()
            for name, raw in members[model].items()
        }
    monkeypatch.setattr(authorization, "EXPECTED_MODEL_MEMBERS", expected)
    monkeypatch.setattr(benchmark, "EXPECTED_MODEL_MEMBERS", expected)

    repository = tmp_path / "model-source"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Synthetic model fixture")
    _git(repository, "config", "user.email", "synthetic-model@example.invalid")
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w") as archive:
        for model, files in members.items():
            for name, raw in files.items():
                member_path = f"{authorization.MODEL_ARCHIVE_PREFIX}{model}/{name}"
                disk_path = repository / member_path
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                disk_path.write_bytes(raw)
                info = tarfile.TarInfo(member_path)
                info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))
    _git(repository, "add", ".")
    _git(repository, "commit", "-m", "Add synthetic evaluator artifacts")
    source_commit = _git(repository, "rev-parse", "HEAD")
    monkeypatch.setattr(authorization, "MODEL_ARTIFACT_SOURCE_COMMIT", source_commit)
    model_archive = tmp_path / "seed615-authenticated-model-artifacts--036e45d3.tar"
    model_archive.write_bytes(tar_buffer.getvalue())
    bundle = {
        "archive_path": str(model_archive),
        "archive_sha256": hashlib.sha256(model_archive.read_bytes()).hexdigest(),
        "source_git_commit": source_commit,
        "seed615_evaluation_freeze_sha256": "d" * 64,
        "members": expected,
    }
    return members, expected, model_archive, bundle, repository, source_commit


def _synthetic_population() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    quotas = {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
    states: list[dict[str, Any]] = []
    legal_patterns = list(itertools.combinations(range(6), 2))
    _ = legal_patterns  # Deliberately keep legal-action construction explicit below.
    index = 0
    for stone_count, count in quotas.items():
        local_index = 0
        for _row in range(count):
            if index < 23:
                legal = [0, 1, 2]
            elif index < 45:
                legal = [0, 2, 3]
            else:
                legal = [0, 2, 3, 4]
            player_pits = [0] * 6
            for action in legal:
                player_pits[action] = 1
            remaining = stone_count - len(legal)
            opponent_pits = [0] * 6
            pairs = list(itertools.combinations(range(6), 2))
            split_count = remaining - 1
            pair_index = (local_index // split_count) % len(pairs)
            first = 1 + local_index % split_count
            left, right = pairs[pair_index]
            opponent_pits[left] = first
            opponent_pits[right] = remaining - first
            state = KalahGame(
                pits=player_pits + opponent_pits,
                captured_seeds=[0, 0],
                current_player=0,
            ).to_state()
            canonical = hashlib.sha256(canonical_json(state)).hexdigest()
            encoded = np.asarray(
                encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
            )
            states.append(
                {
                    "state": state,
                    "state_id": canonical,
                    "canonical_identity": canonical,
                    "production_float32_identity": hashlib.sha256(
                        encoded.tobytes()
                    ).hexdigest(),
                    "legal_actions": legal,
                    "side_to_move": 0,
                    "active_pit_stones": stone_count,
                    "opening_identity": f"opening-{index // 4:03d}",
                    "opening_index": index // 4,
                    "game_id": f"game-{index // 2:03d}",
                    "continuation_ply": 0,
                    "population_index": index,
                }
            )
            index += 1
            local_index += 1
    return states, states


def _exact_rows(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, row in enumerate(states):
        legal = row["legal_actions"]
        best_action = 0 if index < 10 or index >= 23 else 1
        margins = {str(action): (5 if action == best_action else 0) for action in legal}
        best_margin = max(margins.values())
        regrets = {action: best_margin - value for action, value in margins.items()}
        rows.append(
            {
                **{
                    key: row[key]
                    for key in (
                        "state",
                        "canonical_identity",
                        "production_float32_identity",
                        "legal_actions",
                        "side_to_move",
                        "active_pit_stones",
                        "opening_identity",
                        "opening_index",
                        "game_id",
                        "continuation_ply",
                    )
                },
                "population_index": index,
                "best_margin": best_margin,
                "action_margins": margins,
                "optimal_actions": sorted(
                    int(action)
                    for action, margin in margins.items()
                    if margin == best_margin
                ),
                "action_regrets": regrets,
                "action_wdl": {
                    action: "win" if margins[action] > 0 else "draw"
                    for action in margins
                },
            }
        )
    return rows


def _persist_synthetic_one_step_evidence(
    output_dir: Path,
    states: list[dict[str, Any]],
    models: dict[str, Any],
) -> None:
    """Persist one-step fixture traces without invoking a search runner."""
    from ml.alphazero_lite.seed643_mcts_attribution import ARMS

    records: list[dict[str, Any]] = []
    expansions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for population in states:
        state = population["state"]
        state_id = population["state_id"]
        for arm, (prior_source, value_source) in ARMS.items():
            game = KalahGame.from_state(state)
            legal = sorted(game.possible_moves())
            raw_prior, masked_prior, _root_value = benchmark._network_outputs(
                models[prior_source], game
            )
            historical_prior = reproduce_seed639_legal_probabilities(
                masked_prior, legal
            )
            root_expansion = {
                "expansion_index": 0,
                "state_sha256": verifier._state_hash(game),
                "state": game.to_state(),
                "side_to_move": int(game.current_player),
                "value_perspective": "side_to_move",
                "legal_actions": legal,
                "prior_source": prior_source,
                "value_source": value_source,
                "prior_source_sha256": models[prior_source].artifact_sha256,
                "value_source_sha256": models[value_source].artifact_sha256,
                "legal_prior": [float(masked_prior[action]) for action in legal],
                "raw_prior_vector": [float(value) for value in raw_prior],
                "masked_prior_vector": [float(value) for value in masked_prior],
                "value": float(
                    benchmark._network_outputs(models[value_source], game)[2]
                ),
            }
            expansions.append({"state_id": state_id, "arm": arm, **root_expansion})

            root_priors = np.zeros(6, dtype=np.float32)
            root_priors[legal] = np.asarray(masked_prior, dtype=np.float32)[legal]
            root_priors /= float(np.sum(root_priors))
            selection_entries = []
            for action in legal:
                prior = float(root_priors[action])
                u_component = 1.25 * prior
                selection_entries.append(
                    {
                        "move": action,
                        "prior": prior,
                        "visit_count": 0,
                        "q_value": 0.0,
                        "stored_q_value": 0.0,
                        "selection_q_value": 0.0,
                        "selection_q_overridden": False,
                        "q_component": 0.0,
                        "u_component": u_component,
                        "selection_score": u_component,
                        "used_fpu": True,
                        "fpu_value": 0.0,
                    }
                )
            selected = max(
                legal,
                key=lambda action: (1.25 * float(root_priors[action]), -action),
            )
            parent_player = game.current_player
            assert game.move(game.pit_index(selected))
            leaf_state = game.to_state()
            terminal = game.over()
            if terminal:
                leaf_value = (
                    0.0
                    if game.winner is None
                    else (1.0 if game.winner == game.current_player else -1.0)
                )
            else:
                _leaf_raw, _leaf_policy, leaf_value = benchmark._network_outputs(
                    models[value_source], game
                )
                leaf_value = float(leaf_value)
                _raw, leaf_prior, _prior_value = benchmark._network_outputs(
                    models[prior_source], game
                )
                expansions.append(
                    {
                        "state_id": state_id,
                        "arm": arm,
                        "expansion_index": 1,
                        "state_sha256": verifier._state_hash(game),
                        "state": leaf_state,
                        "side_to_move": int(game.current_player),
                        "value_perspective": "side_to_move",
                        "legal_actions": sorted(game.possible_moves()),
                        "prior_source": prior_source,
                        "value_source": value_source,
                        "prior_source_sha256": models[prior_source].artifact_sha256,
                        "value_source_sha256": models[value_source].artifact_sha256,
                        "legal_prior": [
                            float(leaf_prior[action])
                            for action in sorted(game.possible_moves())
                        ],
                        "raw_prior_vector": [
                            float(value)
                            for value in benchmark._network_outputs(
                                models[prior_source], game
                            )[0]
                        ],
                        "masked_prior_vector": [float(value) for value in leaf_prior],
                        "value": float(leaf_value),
                    }
                )
            backed_up = float(leaf_value)
            if game.current_player != parent_player:
                backed_up = -backed_up
            visits = {str(action): int(action == selected) for action in legal}
            final_visits = [visits.get(str(action), 0) for action in range(6)]
            record = {
                "state_id": state_id,
                "arm": arm,
                "prior_source": prior_source,
                "value_source": value_source,
                "simulation_count": 1,
                "visit_total": 1,
                "raw_policy_action": int(np.argmax(historical_prior)),
                "actual_evaluator_prior_action": min(
                    legal, key=lambda action: (-float(masked_prior[action]), action)
                ),
                "pre_search_prior_source": prior_source,
                "pre_search_prior_source_sha256": models[prior_source].artifact_sha256,
                "pre_search_raw_prior": [float(value) for value in raw_prior],
                "pre_search_legal_prior": [
                    float(masked_prior[action]) for action in legal
                ],
                "pre_search_historical_legal_prior": [
                    float(value) for value in historical_prior
                ],
                "root_state": state,
                "selected_action": selected,
                "legal_actions": legal,
                "visit_counts": visits,
                "root_children": {
                    str(action): {
                        "visit_count": visits[str(action)],
                        "q_value": backed_up if action == selected else 0.0,
                        "prior": float(root_priors[action]),
                    }
                    for action in legal
                },
                "exact_root_solving": False,
                "exact_leaf_solving": False,
                "root_noise": False,
                "subtree_reuse": False,
                "evaluation_cache_reuse": False,
                "value_perspective": "side_to_move",
                "routing_expansions": 1 if terminal else 2,
                "simulation_trace_count": 1,
            }
            for field in (
                "population_index",
                "canonical_identity",
                "production_float32_identity",
                "opening_identity",
                "opening_index",
                "game_id",
                "continuation_ply",
            ):
                record[field] = population[field]
            record["stone_bin"] = population["active_pit_stones"]
            records.append(record)
            traces.append(
                {
                    "state_id": state_id,
                    "arm": arm,
                    "simulation_index": 1,
                    "selection_path": [
                        {
                            "tree_depth": 0,
                            "state_hash": verifier._state_hash(
                                KalahGame.from_state(state)
                            ),
                            "player_to_move": int(
                                KalahGame.from_state(state).current_player
                            ),
                            "legal_moves": legal,
                            "parent_visit_count": 1,
                            "chosen_move": selected,
                            "children": selection_entries,
                        }
                    ],
                    "selected_leaf_state_hash": verifier._state_hash(game),
                    "selected_leaf_player_to_move": int(game.current_player),
                    "selected_leaf_legal_moves": game.possible_moves(),
                    "leaf_evaluator_value": float(leaf_value),
                    "terminal_leaf": terminal,
                    "backed_up_value": backed_up,
                    "root_visit_count_after": 1,
                    "final_root_visits": final_visits,
                    "final_selected_root_move": selected,
                }
            )
    for filename, rows in (
        ("search-records.jsonl", records),
        ("network-expansions.jsonl", expansions),
        ("simulation-traces.jsonl", traces),
    ):
        (output_dir / filename).write_text(
            "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )


def test_recovery_reconstructs_real_science_from_copied_archive_only_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "SIMULATIONS", 1)
    monkeypatch.setattr(verifier, "SIMULATIONS", 1)
    monkeypatch.setattr(benchmark, "BOOTSTRAP_REPLICATES", 8)
    monkeypatch.setattr(verifier, "BOOTSTRAP_REPLICATES", 8)
    (
        model_bytes,
        model_hashes,
        model_archive,
        model_bundle,
        model_repo,
        source_commit,
    ) = _write_model_bundle(tmp_path, monkeypatch)
    model_members = authorization.authenticate_model_artifact_bundle(
        {
            "model_artifact_bundle": model_bundle,
            "base_commit": source_commit,
        },
        archive_path_override=model_archive,
        repository_root=model_repo,
    )
    models_root = tmp_path / "source-model-copy"
    models = materialize_model_bundle(model_members, models_root)
    states, _ = _synthetic_population()
    population_doc = {"selection": {"states": states}}
    policy_rows: list[dict[str, Any]] = []
    for index, source in enumerate(states):
        game = KalahGame.from_state(source["state"])
        policy_row = {
            key: source[key]
            for key in (
                "population_index",
                "state",
                "canonical_identity",
                "production_float32_identity",
                "legal_actions",
                "side_to_move",
                "active_pit_stones",
                "opening_identity",
                "opening_index",
                "game_id",
                "continuation_ply",
            )
        }
        for name, model in models.items():
            raw, _value = model.evaluate(game)
            normalized = reproduce_seed639_legal_probabilities(
                raw, source["legal_actions"]
            )
            policy_row[f"{name}_legal_probabilities"] = [
                float(value) for value in normalized
            ]
            policy_row[f"{name}_top_action"] = min(
                source["legal_actions"],
                key=lambda action: (-float(normalized[action]), action),
            )
        policy_rows.append(policy_row)
    high_tv_indices = [
        *range(0, 13),
        *range(103, 116),
        *range(206, 219),
        *range(308, 321),
        *range(410, 422),
    ]
    subset_rows = [dict(policy_rows[index]) for index in high_tv_indices]
    subset = {"available": True, "selected_count": 64, "selected_rows": subset_rows}
    exact_rows = _exact_rows(states)
    exact_labels = {
        row["canonical_identity"]: {
            "best_margin": row["best_margin"],
            "optimal_actions": row["optimal_actions"],
            "action_regrets": row["action_regrets"],
            "action_wdl": row["action_wdl"],
            "population_index": row["population_index"],
            "opening_identity": row["opening_identity"],
        }
        for row in exact_rows
    }
    seed642_rows = []
    for index, (policy_row, label_row) in enumerate(
        zip(policy_rows, exact_rows, strict=True)
    ):
        label = exact_labels[label_row["canonical_identity"]]
        metrics = {
            name: state_metrics(
                {
                    action: policy_row[f"{name}_legal_probabilities"][action]
                    for action in policy_row["legal_actions"]
                },
                label,
            )
            for name in ("B512", "S615")
        }
        seed642_rows.append(
            {
                "population_index": index,
                "canonical_identity": policy_row["canonical_identity"],
                "legal_actions": policy_row["legal_actions"],
                "optimal_actions": label_row["optimal_actions"],
                "action_regrets": label_row["action_regrets"],
                "action_wdl": label_row["action_wdl"],
                "B512_top_action": policy_row["B512_top_action"],
                "S615_top_action": policy_row["S615_top_action"],
                "metrics": metrics,
            }
        )

    search_dir = tmp_path / "persisted-search"
    search_dir.mkdir()
    _persist_synthetic_one_step_evidence(search_dir, states, models)
    search_files = {
        name: (search_dir / name).read_bytes()
        for name in (
            "search-records.jsonl",
            "network-expansions.jsonl",
            "simulation-traces.jsonl",
        )
    }
    source_manifest = json.dumps({"attempt_id": "attempt-0002"}).encode()
    source_failed = json.dumps(
        {"status": "failed", "resource_usage_delta": {"user_cpu_seconds": 1}}
    ).encode()
    search_files["manifest.json"] = source_manifest
    search_files["failed.json"] = source_failed
    search_archive, search_sidecar = _archive_fixture(
        tmp_path / "search-archive",
        experiment_id="seed643-prospective-controlled-mcts-attribution",
        attempt_id="attempt-0002",
        filename="seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst",
        files=search_files,
        status="failed",
    )
    seed636_archive, seed636_sidecar = _archive_fixture(
        tmp_path / "seed636-archive",
        experiment_id="seed636-prospective-population",
        attempt_id="attempt-0001",
        filename="seed636-prospective-population--attempt-0001.tar.zst",
        files={"population/population.json": json.dumps(population_doc).encode()},
        status="completed",
    )
    seed639_files = {
        f"seed639-output/state-records/state-{index:04d}.json": json.dumps(row).encode()
        for index, row in enumerate(policy_rows)
    }
    seed639_files["seed639-output/diagnostic-subset.json"] = json.dumps(subset).encode()
    seed639_archive, seed639_sidecar = _archive_fixture(
        tmp_path / "seed639-archive",
        experiment_id="seed639-prospective-policy-prior-classification",
        attempt_id="attempt-0002",
        filename="seed639-prospective-policy-prior-classification--attempt-0002.tar.zst",
        files=seed639_files,
        status="completed",
    )
    exact_bytes = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in exact_rows
    )
    seed641_archive, seed641_sidecar = _archive_fixture(
        tmp_path / "seed641-archive",
        experiment_id="seed641-prospective-complete-exact-oracle-benchmark",
        attempt_id="attempt-0001",
        filename="seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
        files={"primary-results.jsonl": exact_bytes},
        status="completed",
    )
    seed642_joined = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in seed642_rows
    )
    seed642_archive, seed642_sidecar = _archive_fixture(
        tmp_path / "seed642-archive",
        experiment_id="seed642-prospective-raw-policy-exact-quality-diagnostic",
        attempt_id="attempt-0001",
        filename="seed642-prospective-raw-policy-exact-quality-diagnostic--attempt-0001.tar.zst",
        files={"joined-results.jsonl": seed642_joined},
        status="completed",
    )
    source_manifest_path = tmp_path / "attempt-0002/manifest.json"
    source_failed_path = tmp_path / "attempt-0002/failed.json"
    source_manifest_path.parent.mkdir()
    source_manifest_path.write_bytes(source_manifest)
    source_failed_path.write_bytes(source_failed)
    files_to_copy = [
        search_archive,
        search_sidecar,
        seed636_archive,
        seed636_sidecar,
        seed639_archive,
        seed639_sidecar,
        seed641_archive,
        seed641_sidecar,
        seed642_archive,
        seed642_sidecar,
        model_archive,
        source_manifest_path,
        source_failed_path,
    ]
    registered_inputs = {
        str(path): experiment_lifecycle.artifact_sha256(path) for path in files_to_copy
    }
    registration = {
        "experiment_id": "seed643-prospective-controlled-mcts-attribution",
        "base_commit": source_commit,
        "input_artifacts": registered_inputs,
        "model_artifact_bundle": model_bundle,
        "checkpoint_identity": {
            model: model_hashes[model]["model.npz"] for model in model_hashes
        },
        "population_identity": {
            "selected_inventory_sha256": hashlib.sha256(
                canonical_json(states)
            ).hexdigest(),
            "stone_bin_quotas": {
                str(key): value
                for key, value in {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}.items()
            },
        },
    }
    project = tmp_path / "recovery-project"
    project.mkdir()
    _git(project, "init", "-b", "main")
    _git(project, "config", "user.name", "Synthetic recovery lifecycle")
    _git(project, "config", "user.email", "recovery@example.invalid")
    (project / ".gitignore").write_text("/.experiment/\n__pycache__/\n*.py[cod]\n")
    source_relative = Path(
        "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
    )
    source_path = project / source_relative
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(registration, sort_keys=True) + "\n")
    required_pr_files = [
        "docs/experiments/seed643-post-search-recovery/registration.json",
        "ml/alphazero_lite/seed643_post_search_recovery.py",
        "ml/alphazero_lite/test_seed643_post_search_recovery.py",
        "ml/alphazero_lite/seed643_mcts_attribution.py",
        "ml/alphazero_lite/verify_seed643_mcts_attribution.py",
        "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
        "ml/alphazero_lite/seed643_authorization.py",
        "ml/alphazero_lite/experiment_lifecycle.py",
        "ml/alphazero_lite/seed643_recovery_readiness.py",
        "docs/seed643-production-input-readiness-audit.md",
    ]
    shutil.copytree(
        Path(__file__).resolve().parent,
        project / "ml/alphazero_lite",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    _git(project, "add", ".")
    _git(project, "commit", "-m", "Create synthetic recovery integration base")
    base_commit = _git(project, "rev-parse", "HEAD")
    recovery_worktree_path = project / ".worktrees" / recovery.RECOVERY_ID
    source_worktree_registration = recovery_worktree_path / source_relative

    fake_bin = tmp_path / "mock-gh-bin"
    fake_bin.mkdir()
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "endpoint = sys.argv[2]\n"
        "repo = __import__('os').environ['SEED643_GH_FIXTURE_REPO']\n"
        "git = lambda *args: subprocess.check_output(['git', '-C', repo, *args], text=True).strip()\n"
        "merge = git('rev-parse', 'HEAD')\n"
        "base = git('rev-parse', 'HEAD^1')\n"
        "head = git('rev-parse', 'HEAD^2')\n"
        f"files = {json.dumps([{'filename': name} for name in required_pr_files])}\n"
        "pull = {'number':7003,'state':'closed','merged_at':'2026-12-04T00:00:00Z',"
        "'merged_by':{'login':'useruby'},'user':{'login':'useruby'},"
        "'merge_commit_sha':merge,'html_url':'https://example.invalid/pull/7003',"
        "'base':{'ref':'main','sha':base,'repo':{'full_name':'useruby/mancala-ai'}},"
        "'head':{'sha':head}}\n"
        "print(json.dumps(pull if endpoint.endswith('/pulls/7003') else files))\n"
    )
    fake_gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")
    fake_bin_hash = experiment_lifecycle.artifact_sha256(fake_gh)
    source_registration_hash = experiment_lifecycle.artifact_sha256(source_path)
    recovery_inputs = {
        **registered_inputs,
        str(source_worktree_registration): source_registration_hash,
        str(fake_gh): fake_bin_hash,
    }
    budget = {
        "cpu_seconds": 14400,
        "execution_concurrency": 1,
        "expected_runtime_seconds": 7200,
        "minimum_free_disk_bytes": 21474836480,
        "maximum_simulation_replay_records": 196608,
        "maximum_state_arm_searches": 1536,
        "memory_bytes": 8589934592,
        "output_storage_bytes": 12884901888,
        "wall_time_limit_seconds": 14400,
        "worker_count": 1,
    }
    synthetic_contract = {
        "schema": "seed643-synthetic-recovery-fixture-v1",
        "source_registration_path": str(source_worktree_registration),
        "model_repository_root": str(model_repo),
        "model_source_commit": source_commit,
        "model_members": model_hashes,
        "expected_searches": 1536,
        "expected_simulations": 1536,
        "bootstrap_replicates": 8,
        "mock_gh": str(fake_gh),
        "git_root": str(project / ".worktrees" / recovery.RECOVERY_ID),
        "module_source_root": str(project / ".worktrees" / recovery.RECOVERY_ID),
    }
    worktree = experiment_lifecycle.create_worktree(
        project,
        recovery.RECOVERY_ID,
        "experiment/seed643-synthetic-recovery-integration",
        base_commit,
        hypothesis="Synthetic integration regression, not research evidence.",
        objective="Execute actual frozen recovery parser and reconstruction in lifecycle.",
        experiment_type="retrospective_diagnostic",
        random_seeds=[64320261201, 64320261202],
        input_artifacts=recovery_inputs,
        checkpoint_identity=None,
        acceptance_criteria=["Synthetic persisted evidence reconstructs exactly."],
        registration_metadata={
            "recovery_scope": "post_search_analysis_and_verification_only",
            "source_attempt_id": "attempt-0002",
            "recovery_output_id": "recovery-0002",
            "resource_budgets": budget,
            "synthetic_fixture": synthetic_contract,
        },
        worktree_root=project / ".worktrees",
    )
    _git(
        worktree,
        "add",
        "docs/experiments/seed643-post-search-recovery/registration.json",
    )
    _git(worktree, "commit", "-m", "Register synthetic recovery execution")
    pr_head = _git(worktree, "rev-parse", "HEAD")
    _git(
        project,
        "merge",
        "--no-ff",
        "-m",
        "Merge synthetic recovery registration",
        "experiment/seed643-synthetic-recovery-integration",
    )
    merge_commit = _git(project, "rev-parse", "HEAD")
    _git(worktree, "reset", "--hard", merge_commit)

    fake_pull = {
        "number": 7003,
        "state": "closed",
        "merged_at": "2026-12-04T00:00:00Z",
        "merged_by": {"login": "useruby"},
        "user": {"login": "useruby"},
        "merge_commit_sha": merge_commit,
        "html_url": "https://example.invalid/pull/7003",
        "base": {
            "ref": "main",
            "sha": base_commit,
            "repo": {"full_name": "useruby/mancala-ai"},
        },
        "head": {"sha": pr_head},
    }
    monkeypatch.setattr(
        recovery,
        "_github_json",
        lambda endpoint: (
            fake_pull
            if endpoint.endswith("/pulls/7003")
            else [{"filename": name} for name in required_pr_files]
        ),
    )
    spec_path = worktree / ".experiment/runtime/recovery-freeze.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(
        json.dumps(
            recovery.prepare_freeze_spec(worktree, 7003), indent=2, sort_keys=True
        )
        + "\n"
    )
    frozen = recovery.freeze_recovery_attempt(worktree, spec_path, 7003)
    attempt_dir = Path(frozen["attempt_dir"])
    manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    assert manifest["command"][3:] == [
        "run-recovery",
        "--attempt-dir",
        str(attempt_dir),
    ]
    assert manifest["configuration"]["synthetic_fixture"] == synthetic_contract

    terminal = experiment_lifecycle.execute_attempt(
        attempt_dir, expected_manifest_sha256=frozen["manifest_sha256"]
    )
    assert terminal["status"] == "completed"
    assert experiment_lifecycle.verify_attempt(attempt_dir)["status"] == "completed"
    recovery_report = json.loads(
        (attempt_dir / "recovery-output/verification.json").read_bytes()
    )
    assert (
        recovery_report["search_evidence_replay"]["simulations_reconstructed"] == 1536
    )
    assert (
        recovery_report["independent_reconstruction"]["analysis_reconstructed"] is True
    )
    assert recovery_report["search_population_identity"]["population_order_verified"]
    assert recovery_report["search_population_identity"][
        "search_root_identity_verified"
    ]
    assert recovery_report["scientific_reconstruction_resource_measurements"][
        "measurement_scope"
    ]
    persisted_records = [
        json.loads(line)
        for line in (
            attempt_dir
            / "recovery-output/authenticated-search-evidence/search-records.jsonl"
        )
        .read_text()
        .splitlines()
    ]
    _labels, joined = verifier._independent_join(states, policy_rows, exact_rows)
    assert verifier.verify_search_population_identity(persisted_records, joined)[
        "population_order_verified"
    ]
    with pytest.raises(ValueError, match="search_population_order_mismatch"):
        verifier.verify_search_population_identity(
            persisted_records[3:] + persisted_records[:3], joined
        )
    changed_root = [dict(row) for row in persisted_records]
    changed_root[0]["root_state"] = dict(changed_root[0]["root_state"])
    changed_root[0]["root_state"]["player_store"] += 1
    with pytest.raises(ValueError, match="search_root_identity_mismatch"):
        verifier.verify_search_population_identity(changed_root, joined)
    archive_root = tmp_path / "recovery-archives"
    archive_reference = experiment_lifecycle.archive_attempt(attempt_dir, archive_root)
    publication_dir = worktree / "docs/data/seed643-post-search-recovery/recovery-0002"
    publication = experiment_lifecycle.prepare_publication(attempt_dir, publication_dir)
    assert archive_reference["verified"] is True
    assert publication["attempt_id"] == "recovery-0002"
    assert (publication_dir / "verification.json").is_file()
    assert (publication_dir / "limitation.json").is_file()
    assert (publication_dir / "archive-reference.json").is_file()
