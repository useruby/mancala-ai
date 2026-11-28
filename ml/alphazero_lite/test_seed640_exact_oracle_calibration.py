"""Synthetic regression tests for Seed 640 calibration preparation logic."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest

from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed640_exact_oracle_calibration import (
    SELECTION_INDICES,
    _canonical_json,
    _optimal_actions,
    _selection_records,
    _validate_margins,
)
from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase
from ml.alphazero_lite.seed640_authorization import _validate_registration
from ml.alphazero_lite import experiment_lifecycle, seed640_authorization
from ml.alphazero_lite import seed640_exact_oracle_calibration as calibration
from ml.alphazero_lite import verify_seed640_exact_oracle_calibration as verifier

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _state(stones: int, variant: int) -> dict[str, object]:
    pits = [stones - variant - 1, 1, variant, 0, 0, 0]
    return {
        "player_pits": pits,
        "opponent_pits": [0, 0, 0, 0, 0, 0],
        "player_store": 0,
        "opponent_store": 0,
        "current_player": 0,
    }


def _selection_fixture() -> tuple[dict, dict]:
    manifest_rows: list[dict[str, object]] = [{"i": index} for index in range(512)]
    population_rows: list[dict[str, object]] = [{} for _ in range(512)]
    for stones, indices in SELECTION_INDICES.items():
        for variant, index in enumerate(indices):
            state = _state(stones, variant)
            canonical = hashlib.sha256(_canonical_json(state)).hexdigest()
            row = {
                "active_pit_stones": stones,
                "canonical_identity": canonical,
                "production_float32_identity": f"float-{index}",
                "game_id": f"game-{index}",
                "opening_index": index,
                "opening_identity": f"opening-{index}",
                "continuation_ply": index,
                "state": state,
                "legal_actions": KalahGame.from_state(state).possible_moves(),
            }
            population_rows[index] = row
            manifest_rows[index] = {
                "i": index,
                "active_pit_stones": stones,
                "canonical_identity": canonical,
                "production_float32_identity": f"float-{index}",
                "game_id": f"game-{index}",
                "opening_index": index,
            }
    return {
        "states": manifest_rows,
        "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
    }, {"selection": {"states": population_rows}}


def test_selection_reconstructs_exact_registered_indices_and_bins() -> None:
    manifest, population = _selection_fixture()
    rows = _selection_records(manifest, population)

    assert [row["population_index"] for row in rows] == [
        index for indexes in SELECTION_INDICES.values() for index in indexes
    ]
    assert [row["active_pit_stones"] for row in rows] == [
        stones for stones, indexes in SELECTION_INDICES.items() for _ in indexes
    ]
    assert len({row["canonical_identity"] for row in rows}) == 20


def test_selection_rejects_population_bin_mismatch() -> None:
    manifest, population = _selection_fixture()
    index = SELECTION_INDICES[19][0]
    population["selection"]["states"][index]["active_pit_stones"] = 20

    with pytest.raises(ValueError, match="selection_binding_mismatch"):
        _selection_records(manifest, population)


def test_margin_validation_requires_exact_legal_coverage_and_integers() -> None:
    game = KalahGame.from_state(_state(17, 0))
    legal = game.possible_moves()
    _validate_margins(game, {action: action for action in legal})

    with pytest.raises(ValueError, match="incomplete_or_noninteger"):
        _validate_margins(game, {legal[0]: 1})
    with pytest.raises(ValueError, match="incomplete_or_noninteger"):
        _validate_margins(game, {action: 1.0 for action in legal})


def test_optimal_action_set_preserves_all_exact_ties() -> None:
    assert _optimal_actions({0: 4, 1: 7, 2: 7, 5: -1}) == [1, 2]


def test_empty_margin_map_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty_exact_action_margin_map"):
        _optimal_actions({})


def test_native_margin_adapter_converts_current_player_perspective() -> None:
    game = KalahGame.from_state(
        {
            "player_pits": [0, 0, 0, 0, 0, 0],
            "opponent_pits": [2, 1, 0, 0, 0, 0],
            "player_store": 14,
            "opponent_store": 17,
            "current_player": 1,
        }
    )
    probe = NativeExactRootTablebase.__new__(NativeExactRootTablebase)
    probe.calls = 0
    probe._probe = lambda _pits, _player: {0: 5, 1: -4}

    margins = probe.root_action_margins(game, perspective_player=1)

    assert margins == {0: -2, 1: 7}
    assert probe.calls == 1


def test_kalah_extra_turn_keeps_the_same_side_to_move() -> None:
    game = KalahGame.from_state(
        {
            "player_pits": [1, 0, 0, 0, 0, 1],
            "opponent_pits": [1, 1, 1, 1, 1, 1],
            "player_store": 0,
            "opponent_store": 0,
            "current_player": 0,
        }
    )

    assert game.move(5)
    assert game.current_player == 0


def test_permanent_registration_passes_execution_scope_guard() -> None:
    root = Path(__file__).resolve().parents[2]
    registration = json.loads(
        (
            root
            / "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
        ).read_bytes()
    )

    _validate_registration(registration)


def test_warmup_failure_closes_native_process_and_preserves_partial_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_root_path = REPOSITORY_ROOT / ".tmp"
    temp_root_path.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=temp_root_path, prefix="seed640-prewarm-failure-"
    ) as temporary:
        record_path = Path(temporary) / "primary-results.jsonl"
        closed = {"value": False}

        class FailedWarmProbe:
            def __init__(self, _binary: Path, _tablebase: Path) -> None:
                self.process = SimpleNamespace(pid=os.getpid())

            def warm(self) -> None:
                raise RuntimeError("synthetic warmup failure")

            def close(self) -> None:
                closed["value"] = True

        monkeypatch.setattr(
            "ml.alphazero_lite.native_exact_root_tablebase.NativeExactRootTablebase",
            FailedWarmProbe,
        )
        with pytest.raises(RuntimeError, match="synthetic warmup failure"):
            calibration._root_tablebase_rows(
                Path("unused-probe"), Path("unused-tablebase"), [], record_path
            )

        records = [json.loads(line) for line in record_path.read_text().splitlines()]
        assert closed["value"]
        assert records == [
            {
                "process_startup_ms": records[0]["process_startup_ms"],
                "record_type": "process_started",
            }
        ]


def test_resource_verifier_rejects_nonfinite_or_unbound_latency() -> None:
    valid = [
        {
            "record_type": "root_action_margins",
            "query_elapsed_ms": 1.0,
            "per_action_amortized_ms": 0.5,
            "legal_actions": [0, 1],
            "action_margins": {"0": 2, "1": 2},
            "complete_legal_action_coverage": True,
            "all_margins_integer": True,
            "native_peak_rss_bytes": 1234,
            "combined_peak_rss_bytes": 5678,
        }
        for _ in range(20)
    ]
    latencies, action_count = verifier._verify_timing_rows(valid, "synthetic")
    assert latencies == [1.0] * 20
    assert action_count == 40

    invalid = [dict(row) for row in valid]
    invalid[0]["query_elapsed_ms"] = float("inf")
    with pytest.raises(ValueError, match="resource_value_invalid"):
        verifier._verify_timing_rows(invalid, "synthetic")

    invalid = [dict(row) for row in valid]
    invalid[0]["per_action_amortized_ms"] = 0.25
    with pytest.raises(ValueError, match="amortized_action_latency_mismatch"):
        verifier._verify_timing_rows(invalid, "synthetic")


def _fixture_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _authorization_fixture(tmp_path: Path, include_prior_registration: bool = False):
    repository = tmp_path / "authorization-repo"
    repository.mkdir()
    _fixture_git(repository, "init", "-b", "main")
    _fixture_git(repository, "config", "user.name", "Seed 640 authorization test")
    _fixture_git(repository, "config", "user.email", "seed640-auth@example.invalid")
    (repository / "README.md").write_text("authorization fixture\n")
    registration_path = repository / calibration.REGISTRATION_PATH
    registration_path.parent.mkdir(parents=True)
    protocol_paths = {
        "docs/experiment-execution-protocol.md",
        "docs/seed623-prospective-exact-quality-benchmark.md",
        "docs/seed623-631-execution-contract-amendment.md",
    }
    for relative in protocol_paths:
        target = repository / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPOSITORY_ROOT / relative).read_bytes())
    if include_prior_registration:
        registration_path.write_text('{"prior":"registration"}\n')
    _fixture_git(repository, "add", ".")
    _fixture_git(repository, "commit", "-m", "authorization fixture base")
    base_commit = _fixture_git(repository, "rev-parse", "HEAD")
    registration = json.loads(
        (
            REPOSITORY_ROOT
            / "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
        ).read_bytes()
    )
    registration_path.write_text(
        json.dumps(registration, indent=2, sort_keys=True) + "\n"
    )
    _fixture_git(repository, "add", calibration.REGISTRATION_PATH)
    _fixture_git(repository, "commit", "-m", "register Seed 640 authorization fixture")
    merge_commit = _fixture_git(repository, "rev-parse", "HEAD")
    return repository, registration_path, base_commit, merge_commit


def test_authorization_requires_owner_merge_that_introduced_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_root_path = REPOSITORY_ROOT / ".tmp"
    temp_root_path.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=temp_root_path, prefix="seed640-auth-"
    ) as temporary:
        repository, registration_path, base_commit, merge_commit = (
            _authorization_fixture(Path(temporary))
        )

        def fake_github(endpoint: str):
            if endpoint.endswith(f"commits/{merge_commit}/pulls"):
                return [{"number": 1244}]
            if endpoint.endswith("pulls/1244"):
                return {
                    "number": 1244,
                    "state": "closed",
                    "merged_at": "2026-11-28T00:00:00Z",
                    "merged_by": {"login": "useruby"},
                    "base": {
                        "ref": "main",
                        "repo": {"full_name": "useruby/mancala-ai"},
                        "sha": base_commit,
                    },
                    "merge_commit_sha": merge_commit,
                    "html_url": "https://example.invalid/pull/1244",
                }
            raise AssertionError(endpoint)

        monkeypatch.setattr(seed640_authorization, "_github_json", fake_github)
        receipt = seed640_authorization.authorize_execution(
            registration_path, merge_commit
        )
        assert receipt["pull_number"] == 1244
        assert receipt["merge_commit"] == merge_commit
        assert receipt["merged_by"] == "useruby"

        _fixture_git(
            repository, "commit", "--allow-empty", "-m", "unrelated later merge"
        )
        unrelated_commit = _fixture_git(repository, "rev-parse", "HEAD")

        def unrelated_github(endpoint: str):
            if endpoint.endswith(f"commits/{unrelated_commit}/pulls"):
                return [{"number": 1245}]
            if endpoint.endswith("pulls/1245"):
                return {
                    "number": 1245,
                    "state": "closed",
                    "merged_at": "2026-11-28T01:00:00Z",
                    "merged_by": {"login": "useruby"},
                    "base": {
                        "ref": "main",
                        "repo": {"full_name": "useruby/mancala-ai"},
                        "sha": merge_commit,
                    },
                    "merge_commit_sha": unrelated_commit,
                    "html_url": "https://example.invalid/pull/1245",
                }
            raise AssertionError(endpoint)

        monkeypatch.setattr(seed640_authorization, "_github_json", unrelated_github)
        with pytest.raises(
            PermissionError, match="unique_owner_merged_registration_pr_required"
        ):
            seed640_authorization.authorize_execution(
                registration_path, unrelated_commit
            )


def test_authorization_accepts_owner_merged_registration_amendment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_root_path = REPOSITORY_ROOT / ".tmp"
    temp_root_path.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=temp_root_path, prefix="seed640-auth-amend-"
    ) as temporary:
        _, registration_path, base_commit, merge_commit = _authorization_fixture(
            Path(temporary), include_prior_registration=True
        )

        def fake_github(endpoint: str):
            if endpoint.endswith(f"commits/{merge_commit}/pulls"):
                return [{"number": 1246}]
            if endpoint.endswith("pulls/1246"):
                return {
                    "number": 1246,
                    "state": "closed",
                    "merged_at": "2026-11-28T00:00:00Z",
                    "merged_by": {"login": "useruby"},
                    "base": {
                        "ref": "main",
                        "repo": {"full_name": "useruby/mancala-ai"},
                        "sha": base_commit,
                    },
                    "merge_commit_sha": merge_commit,
                    "html_url": "https://example.invalid/pull/1246",
                }
            raise AssertionError(endpoint)

        monkeypatch.setattr(seed640_authorization, "_github_json", fake_github)
        assert (
            seed640_authorization.authorize_execution(registration_path, merge_commit)[
                "pull_number"
            ]
            == 1246
        )


def _json_file(path: Path, value: object) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def _synthetic_cohort() -> dict[str, object]:
    rows = []
    for stones, indexes in SELECTION_INDICES.items():
        for variant, population_index in enumerate(indexes):
            state = _state(stones, variant)
            game = KalahGame.from_state(state)
            canonical = hashlib.sha256(_canonical_json(state)).hexdigest()
            rows.append(
                {
                    "population_index": population_index,
                    "active_pit_stones": stones,
                    "canonical_identity": canonical,
                    "production_float32_identity": f"float32-{population_index}",
                    "game_id": f"game-{population_index}",
                    "opening_index": population_index,
                    "opening_identity": f"opening-{population_index}",
                    "continuation_ply": population_index,
                    "side_to_move": 0,
                    "legal_actions": game.possible_moves(),
                    "state": state,
                }
            )
    return {"schema": "seed640-exact-oracle-calibration-cohort-v1", "states": rows}


def test_domain_freeze_run_and_verifier_use_real_lifecycle_with_mocked_native_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_root_path = REPOSITORY_ROOT / ".tmp"
    temp_root_path.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=temp_root_path, prefix="seed640-lifecycle-e2e-"
    ) as temporary:
        temp_root = Path(temporary)
        source_repo = temp_root / "source"
        source_repo.mkdir()
        _fixture_git(source_repo, "init", "-b", "main")
        _fixture_git(source_repo, "config", "user.name", "Seed 640 lifecycle test")
        _fixture_git(source_repo, "config", "user.email", "seed640@example.invalid")
        (source_repo / "README.md").write_text("synthetic Seed 640 lifecycle fixture\n")

        source_bytes = b"synthetic-source-for-mocked-solver\n"
        build_script_bytes = b"#!/bin/sh\nexit 0\n"
        protocol_bytes = {
            "docs/experiment-execution-protocol.md": b"synthetic lifecycle protocol\n",
            "docs/seed623-prospective-exact-quality-benchmark.md": b"synthetic Seed 623 protocol\n",
            "docs/seed623-631-execution-contract-amendment.md": b"synthetic amendment\n",
        }
        fixture_cohort = _synthetic_cohort()
        cohort_bytes = (
            json.dumps(fixture_cohort, indent=2, sort_keys=True) + "\n"
        ).encode()
        selected_manifest = {"states": []}
        selected_verification = {
            "status": "verified",
            "selected_count": 512,
            "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
        }
        seed639_verification = {
            "passed": True,
            "states_verified": 512,
            "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
        }
        fixture_files: dict[str, bytes] = {
            "native/kalah_v1_tablebase/kalah_v1_tablebase.cc": source_bytes,
            "native/kalah_v1_tablebase/build.sh": build_script_bytes,
            "docs/data/seed640-prospective-exact-oracle-feasibility-calibration/calibration-cohort.json": cohort_bytes,
            "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json": (
                json.dumps(selected_manifest, sort_keys=True) + "\n"
            ).encode(),
            "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest-verification.json": (
                json.dumps(selected_verification, sort_keys=True) + "\n"
            ).encode(),
            "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/verification.json": (
                json.dumps(seed639_verification, sort_keys=True) + "\n"
            ).encode(),
        }
        for relative, raw in protocol_bytes.items():
            fixture_files[relative] = raw
        for relative, raw in fixture_files.items():
            target = source_repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)

        external = temp_root / "external"
        external.mkdir()
        external_assets = {
            "seed636-prospective-population--attempt-0001.tar.zst": b"fake archive",
            "kalah_v1_tablebase_build/kalah_v1_tablebase": b"fake native binary",
            "kalah_v1_21.kvtb": b"fake tablebase bytes",
        }
        for relative, raw in external_assets.items():
            asset = external / relative
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(raw)

        worktree_root = temp_root / "worktrees"
        experiment_id = calibration.EXPERIMENT_ID
        worktree_path = worktree_root / experiment_id
        input_artifacts: dict[str, str] = {
            str(asset): hashlib.sha256(asset.read_bytes()).hexdigest()
            for relative in external_assets
            for asset in [external / relative]
        }
        input_artifacts.update(
            {
                str(worktree_path / relative): hashlib.sha256(raw).hexdigest()
                for relative, raw in fixture_files.items()
            }
        )
        protocol_hashes = {
            relative: hashlib.sha256(protocol_bytes[relative]).hexdigest()
            for relative in protocol_bytes
        }
        _fixture_git(source_repo, "add", ".")
        _fixture_git(source_repo, "commit", "-m", "synthetic lifecycle base")
        base_commit = _fixture_git(source_repo, "rev-parse", "HEAD")

        fake_native_sha = hashlib.sha256(
            external_assets["kalah_v1_tablebase_build/kalah_v1_tablebase"]
        ).hexdigest()
        fake_tablebase_sha = hashlib.sha256(
            external_assets["kalah_v1_21.kvtb"]
        ).hexdigest()
        fake_source_sha = hashlib.sha256(source_bytes).hexdigest()
        cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()
        runtime = {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "git_path": "/usr/bin/git",
            "git_version": "git version 2.55.0",
            "gh_path": "/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin/gh",
            "gh_version": "gh version 2.93.0 (2026-05-27)",
            "compiler_path": "/usr/bin/g++",
            "compiler_version": "g++ (GCC) 16.2.1 20260810",
            "zstd_path": "/usr/bin/zstd",
            "zstd_version": "*** Zstandard CLI (64-bit) v1.5.7, by Yann Collet ***",
            "platform": platform.platform(),
        }
        environment = {
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": str(Path.home()),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PATH": "/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin:/usr/bin:/bin",
            "PYTHONHASHSEED": "0",
        }
        resource_budgets = {
            "expected_runtime_seconds": 600,
            "wall_time_limit_seconds": 86400,
            "cpu_time_limit_seconds": 86400,
            "minimum_free_disk_bytes": 0,
            "output_and_temporary_storage_limit_bytes": 5_368_709_120,
            "process_rss_limit_bytes": 17_179_869_184,
            "projected_full_oracle_wall_time_limit_seconds": 86400,
            "execution_concurrency": 1,
            "worker_count": 1,
        }
        registration_metadata = {
            "authorization_contract": "seed640-registration-pr-authorization-v1",
            "execution_scope": "Exactly 20 indexed states from the frozen Seed 636 primary population, four per active-pit-stone bin 17-21. For each selected root, query every legal root action and compute exact final-score margins from the root player's perspective, including extra turns. Repeat each full solve identically for deterministic verification. No other state may be queried.",
            "selection_indices_by_active_pit_stones": {
                str(stones): indexes for stones, indexes in SELECTION_INDICES.items()
            },
            "resource_budgets": resource_budgets,
            "population_identity": {
                "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
                "calibration_cohort_sha256": cohort_sha,
                "full_population_legal_action_pairs": 2003,
                "preparation_readiness_sha256": "8d4c31465fef4ded5d81cce3f25306b6bdfbc6d44dab98866eec77a71a70e483",
            },
            "oracle_identity": {
                "native_sha256": fake_native_sha,
                "tablebase_sha256": fake_tablebase_sha,
                "source_sha256": fake_source_sha,
                "compiler": runtime["compiler_version"],
                "platform": runtime["platform"],
                "tablebase_format": "KVTB1",
                "tablebase_identity": "kalah_v1 exact tablebase, maximum supported tier 21",
                "objective": "Exact final-score margin from the root player's perspective; correctly preserve root perspective across extra turns.",
            },
            "runtime_identity": runtime,
            "execution_environment": environment,
            "protocol_documents": protocol_hashes,
        }
        lifecycle_worktree = experiment_lifecycle.create_worktree(
            source_repo,
            experiment_id,
            f"experiment/{experiment_id}",
            base_commit,
            hypothesis="Synthetic lifecycle regression only.",
            objective="Exercise actual Seed 640 freeze/run/verifier with fake native values.",
            experiment_type="exact_solver_feasibility_calibration",
            random_seeds=[],
            input_artifacts=input_artifacts,
            checkpoint_identity=None,
            acceptance_criteria=["synthetic lifecycle completes and verifies"],
            worktree_root=worktree_root,
            registration_metadata=registration_metadata,
        )
        _fixture_git(
            lifecycle_worktree,
            "add",
            ".experiment/.gitignore",
            f"docs/experiments/{experiment_id}/registration.json",
        )
        _fixture_git(lifecycle_worktree, "commit", "-m", "synthetic registration")

        monkeypatch.setattr(calibration, "EXPECTED_NATIVE_SHA256", fake_native_sha)
        monkeypatch.setattr(
            calibration, "EXPECTED_TABLEBASE_SHA256", fake_tablebase_sha
        )
        monkeypatch.setattr(calibration, "EXPECTED_SOURCE_SHA256", fake_source_sha)
        monkeypatch.setattr(verifier, "EXPECTED_NATIVE_SHA256", fake_native_sha)
        monkeypatch.setattr(verifier, "EXPECTED_TABLEBASE_SHA256", fake_tablebase_sha)
        monkeypatch.setattr(verifier, "EXPECTED_SOURCE_SHA256", fake_source_sha)
        monkeypatch.setattr(
            calibration,
            "_read_seed636_population",
            lambda _archive: {
                "selection": {
                    "states": [{"legal_actions": [0, 1, 2, 3]} for _ in range(467)]
                    + [{"legal_actions": [0, 1, 2]} for _ in range(45)]
                }
            },
        )
        monkeypatch.setattr(
            calibration,
            "_selection_records",
            lambda _manifest, _population: fixture_cohort["states"],
        )
        monkeypatch.setattr(
            verifier,
            "_reconstruct_selection",
            lambda _cohort, _manifest, _archive: 2003,
        )

        fake_authorization_holder: dict[str, dict[str, object]] = {}

        def fake_authorize(
            registration_path: Path, source_commit: str
        ) -> dict[str, object]:
            tree = _fixture_git(
                lifecycle_worktree, "rev-parse", f"{source_commit}^{{tree}}"
            )
            authorization = {
                "repository": "useruby/mancala-ai",
                "pull_number": 999999,
                "pr_url": "https://example.invalid/pr/999999",
                "merge_commit": source_commit,
                "merged_at": "2026-11-28T00:00:00Z",
                "merged_by": "useruby",
                "registration_sha256": hashlib.sha256(
                    registration_path.read_bytes()
                ).hexdigest(),
                "source_tree": tree,
                "registration_path": calibration.REGISTRATION_PATH,
            }
            fake_authorization_holder["receipt"] = authorization
            return authorization

        monkeypatch.setattr(
            seed640_authorization, "authorize_execution", fake_authorize
        )
        freeze_spec = calibration.build_freeze_spec(lifecycle_worktree)
        freeze_spec_path = temp_root / "freeze-spec.json"
        freeze_spec_path.write_text(json.dumps(freeze_spec, sort_keys=True))
        frozen = calibration.freeze_calibration(lifecycle_worktree, freeze_spec_path)
        attempt_dir = Path(frozen["attempt_dir"])

        class FakeNativeProbe:
            def __init__(self, _binary: Path, _tablebase: Path) -> None:
                self.process = SimpleNamespace(pid=os.getpid())

            def warm(self) -> None:
                return None

            def root_action_margins(
                self, game: KalahGame, perspective_player: int
            ) -> dict[int, int]:
                assert perspective_player == game.current_player
                return {move: (move * 2) - 1 for move in game.possible_moves()}

            def close(self) -> None:
                return None

        monkeypatch.setattr(
            "ml.alphazero_lite.native_exact_root_tablebase.NativeExactRootTablebase",
            FakeNativeProbe,
        )

        def fake_build(_source: Path, output: Path, compiler: str) -> dict[str, str]:
            output.parent.mkdir(parents=True, exist_ok=False)
            output.write_bytes(
                external_assets["kalah_v1_tablebase_build/kalah_v1_tablebase"]
            )
            return {"compiler": compiler, "sha256": fake_native_sha}

        monkeypatch.setattr(calibration, "_build_independent_binary", fake_build)
        monkeypatch.setattr(calibration.resource, "setrlimit", lambda *_args: None)

        class CompletedChild:
            pid = 2_000_000_000
            returncode = 0

            def wait(self, timeout: int | None = None) -> int:
                del timeout
                return 0

        def launch_domain_runner(command, *, cwd, stdout, stderr, environment):
            del cwd, environment
            result = calibration.run_calibration(Path(command[-1]))
            stdout.write((json.dumps(result) + "\n").encode())
            stdout.flush()
            stderr.flush()
            return CompletedChild()

        monkeypatch.setattr(
            experiment_lifecycle, "_launch_command", launch_domain_runner
        )
        monkeypatch.setattr(
            experiment_lifecycle, "_stop_orphaned_group", lambda _pid: None
        )
        terminal = experiment_lifecycle.execute_attempt(
            attempt_dir,
            expected_manifest_sha256=experiment_lifecycle.sha256_file(
                attempt_dir / "manifest.json"
            ),
        )
        assert terminal["status"] == "completed"
        assert experiment_lifecycle.verify_attempt(attempt_dir)["status"] == "completed"
        execution_binding = json.loads(
            (attempt_dir / "authorization.json").read_bytes()
        )
        assert (
            execution_binding["lifecycle_start_receipt_sha256"]
            == hashlib.sha256((attempt_dir / "started.json").read_bytes()).hexdigest()
        )
        assert execution_binding["source_commit"] == terminal["source_commit"]
        with pytest.raises(PermissionError, match="attempt_already_terminal"):
            calibration.run_calibration(attempt_dir)

        def fake_verifier_build(
            _source: Path, output: Path, _compiler: Path, expected_sha256: str
        ) -> dict[str, object]:
            output.parent.mkdir(parents=True, exist_ok=False)
            output.write_bytes(
                external_assets["kalah_v1_tablebase_build/kalah_v1_tablebase"]
            )
            return {"command": ["synthetic-build"], "binary_sha256": expected_sha256}

        def fake_solver_probe(_binary: Path, _tablebase: Path, cohort: dict[str, Any]):
            rows = []
            for row in cohort["states"]:
                game = KalahGame.from_state(row["state"])
                margins = {move: (move * 2) - 1 for move in game.possible_moves()}
                best = max(margins.values())
                rows.append(
                    {
                        "population_index": row["population_index"],
                        "canonical_identity": row["canonical_identity"],
                        "action_margins": {
                            str(move): value for move, value in margins.items()
                        },
                        "optimal_actions": sorted(
                            move for move, value in margins.items() if value == best
                        ),
                    }
                )
            return rows

        monkeypatch.setattr(verifier, "_build_verification_solver", fake_verifier_build)
        monkeypatch.setattr(verifier, "_fresh_solver_probe", fake_solver_probe)
        verification = verifier.verify(
            attempt_dir,
            output_path=attempt_dir / "verification.json",
            tablebase=external / "kalah_v1_21.kvtb",
            historical_native=external / "kalah_v1_tablebase_build/kalah_v1_tablebase",
            archive=external / "seed636-prospective-population--attempt-0001.tar.zst",
            selected_manifest=lifecycle_worktree
            / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json",
        )
        assert verification["status"] == "passed"
        assert verification["states_verified"] == 20
        with pytest.raises(PermissionError, match="attempt_identity_not_authorized"):
            seed640_authorization.validate_attempt(
                attempt_dir.parent / "attempt-0002", purpose="execute"
            )
