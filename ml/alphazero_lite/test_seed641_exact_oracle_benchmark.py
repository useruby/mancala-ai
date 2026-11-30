"""Synthetic regressions for Seed 641 labels and lifecycle integration."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed641_exact_oracle_benchmark import (
    _action_labels,
)
from ml.alphazero_lite import seed641_exact_oracle_benchmark as benchmark
from ml.alphazero_lite.verify_seed641_exact_oracle_benchmark import (
    EXPECTED_BINARY_SHA256,
    EXPECTED_SOURCE_SHA256,
    NATIVE_SOURCE_RELATIVE_PATH,
    _build_physical_copy,
    _finite_nonnegative,
    _validate_primary_resource_receipts,
    _validate_row,
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_exact_labels_preserve_ties_regret_and_root_side_wdl() -> None:
    assert _action_labels({0: -2, 1: 0, 2: 0, 3: 4}) == {
        "best_margin": 4,
        "optimal_actions": [3],
        "action_regrets": {"0": 6, "1": 4, "2": 4, "3": 0},
        "action_wdl": {"0": "loss", "1": "draw", "2": "draw", "3": "win"},
    }
    assert _action_labels({1: 7, 4: 7})["optimal_actions"] == [1, 4]
    with pytest.raises(ValueError, match="exact_integers"):
        _action_labels({0: 1.0})


def test_independent_row_verifier_rejects_wrong_regret_and_wdl() -> None:
    state = {
        "player_pits": [1, 0, 0, 0, 0, 0],
        "opponent_pits": [1, 0, 0, 0, 0, 0],
        "player_store": 0,
        "opponent_store": 0,
        "current_player": 0,
    }
    source = {
        "state": state,
        "canonical_identity": "canonical",
        "production_float32_identity": "float32",
        "game_id": "synthetic-game",
        "opening_index": 0,
        "opening_identity": "opening",
        "continuation_ply": 1,
        "active_pit_stones": 1,
    }
    row = {
        **source,
        "population_index": 0,
        "side_to_move": 0,
        "legal_actions": [0],
        "action_margins": {"0": 1},
        **_action_labels({0: 1}),
        "margin_perspective": "root_side_to_move",
        "complete_legal_action_coverage": True,
    }
    _validate_row(row, source, 0)
    row["action_wdl"] = {"0": "draw"}
    with pytest.raises(ValueError, match="regret_wdl_or_tie"):
        _validate_row(row, source, 0)


def test_physical_copy_compile_preserves_gcc_source_basename(tmp_path: Path) -> None:
    """A real GCC rebuild from the physical copy preserves the registered ELF hash."""
    repository = Path(__file__).resolve().parents[2]
    source = repository / NATIVE_SOURCE_RELATIVE_PATH
    source_copy = tmp_path / "authenticated-source-copy.cc"
    source_copy.write_bytes(source.read_bytes())
    physical_copy_root = tmp_path / "physical-copy"
    physical_copy_root.mkdir()
    output = tmp_path / "rebuilt-native"

    command, source_sha256 = _build_physical_copy(
        source_copy=source_copy,
        physical_copy_root=physical_copy_root,
        output=output,
        compiler="/usr/bin/g++",
    )

    preserved_source = physical_copy_root / NATIVE_SOURCE_RELATIVE_PATH
    assert source_sha256 == EXPECTED_SOURCE_SHA256
    assert preserved_source.is_file()
    assert preserved_source.name == "kalah_v1_tablebase.cc"
    assert command[6] == "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    assert hashlib.sha256(output.read_bytes()).hexdigest() == EXPECTED_BINARY_SHA256
    symbol_table = subprocess.run(
        ["readelf", "-Ws", str(output)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "FILE    LOCAL  DEFAULT  ABS kalah_v1_tablebase.cc" in symbol_table


def test_resource_verifier_rejects_nonfinite_lifecycle_measurement(
    tmp_path: Path,
) -> None:
    attempt = tmp_path / "attempt-0001"
    attempt.mkdir()
    (attempt / "completed.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_status": 0,
                "elapsed_seconds": 1.0,
                "free_disk_bytes_before": 10_000,
                "resource_usage_delta": {
                    "user_cpu_seconds": float("nan"),
                    "system_cpu_seconds": 0.1,
                    "max_rss_platform_units": 100,
                    "max_rss_scope": "supervisor_children_high_water_including_prior_children",
                },
            }
        )
    )
    with pytest.raises(ValueError, match="lifecycle_user_cpu_seconds"):
        _validate_primary_resource_receipts(
            attempt_dir=attempt,
            registration={
                "resource_budgets": {
                    "minimum_free_disk_bytes": 1,
                    "wall_time_limit_seconds": 10,
                    "cpu_time_limit_seconds": 10,
                    "process_rss_limit_bytes": 10_000_000,
                    "output_and_temporary_storage_limit_bytes": 10_000_000,
                }
            },
            result_summary={
                "state_count": 1,
                "legal_action_margin_count": 1,
                "elapsed_seconds": 1.0,
                "cpu_seconds": 1.0,
                "peak_rss_bytes": 1024,
                "output_storage_bytes": 0,
            },
            execution_receipt={
                "status": "completed",
                "state_count": 512,
                "legal_action_margin_count": 2003,
                "elapsed_seconds": 1.0,
                "cpu_seconds": 1.0,
                "peak_rss_bytes": 1024,
                "output_storage_bytes": 0,
            },
            primary=[],
            rebuilt=[],
            output_copies={},
        )
    with pytest.raises(ValueError, match="measurement"):
        _finite_nonnegative(float("inf"), "measurement")


def test_seed640_cpu_measurements_allow_different_valid_scopes(
    tmp_path: Path,
) -> None:
    """The persisted Seed 640 receipts demonstrate valid CPU interval deltas."""
    attempt = tmp_path / "attempt-0001"
    attempt.mkdir()
    (attempt / "completed.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_status": 0,
                "elapsed_seconds": 12.0346067128703,
                "free_disk_bytes_before": 566_000_000_000,
                "resource_usage_delta": {
                    "user_cpu_seconds": 9.053221,
                    "system_cpu_seconds": 2.077178,
                    "max_rss_platform_units": 1_389_860,
                    "max_rss_scope": "supervisor_children_high_water_including_prior_children",
                },
            }
        )
    )
    names = (
        "authorization.json",
        "execution-receipt.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
    )
    copies = {}
    for index, name in enumerate(names):
        path = tmp_path / f"seed640-output-{index}"
        path.write_bytes(b"x" * (index + 1))
        copies[name] = path
    total_storage = sum(path.stat().st_size for path in copies.values())
    domain_storage = total_storage - copies["execution-receipt.json"].stat().st_size
    result = {
        "elapsed_seconds": 10.391378317028284,
        "cpu_seconds": 10.297566,
        "peak_rss_bytes": 2_194_690_048,
        "output_storage_bytes": domain_storage,
        "state_count": 512,
        "legal_action_margin_count": 2003,
    }
    receipt = {
        "status": "completed",
        "elapsed_seconds": result["elapsed_seconds"],
        "cpu_seconds": result["cpu_seconds"],
        "peak_rss_bytes": result["peak_rss_bytes"],
        "output_storage_bytes": total_storage,
        "state_count": result["state_count"],
        "legal_action_margin_count": result["legal_action_margin_count"],
    }
    row = {
        "native_peak_rss_bytes": 1_423_216_640,
        "combined_peak_rss_bytes": 2_194_690_048,
    }
    reconstructed = _validate_primary_resource_receipts(
        attempt_dir=attempt,
        registration={
            "resource_budgets": {
                "minimum_free_disk_bytes": 2_147_483_648,
                "wall_time_limit_seconds": 86_400,
                "cpu_time_limit_seconds": 86_400,
                "process_rss_limit_bytes": 17_179_869_184,
                "output_and_temporary_storage_limit_bytes": 5_368_709_120,
            }
        },
        result_summary=result,
        execution_receipt=receipt,
        primary=[row],
        rebuilt=[row],
        output_copies=copies,
    )
    assert reconstructed["domain_cpu_seconds"] == pytest.approx(10.297566)
    assert reconstructed["lifecycle_cpu_seconds"] == pytest.approx(11.130399)
    assert reconstructed["lifecycle_cpu_seconds"] > reconstructed["domain_cpu_seconds"]


def test_resource_verifier_rejects_measurements_over_registered_budget(
    tmp_path: Path,
) -> None:
    attempt = tmp_path / "attempt-0001"
    attempt.mkdir()
    (attempt / "completed.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_status": 0,
                "elapsed_seconds": 1.0,
                "free_disk_bytes_before": 10_000,
                "resource_usage_delta": {
                    "user_cpu_seconds": 5.0,
                    "system_cpu_seconds": 1.0,
                    "max_rss_platform_units": 0.5,
                    "max_rss_scope": "supervisor_children_high_water_including_prior_children",
                },
            }
        )
    )
    output_names = (
        "authorization.json",
        "execution-receipt.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
    )
    output_copies = {}
    for index, name in enumerate(output_names):
        path = tmp_path / f"copy-{index}"
        path.write_bytes(b"x" * (index + 1))
        output_copies[name] = path
    storage_bytes = sum(path.stat().st_size for path in output_copies.values())
    result_summary = {
        "state_count": 1,
        "legal_action_margin_count": 1,
        "elapsed_seconds": 1.0,
        "cpu_seconds": 11.0,
        "peak_rss_bytes": 1024,
        "output_storage_bytes": storage_bytes
        - output_copies["execution-receipt.json"].stat().st_size,
    }
    execution_receipt = {
        "status": "completed",
        "state_count": 1,
        "legal_action_margin_count": 1,
        "elapsed_seconds": 1.0,
        "cpu_seconds": 11.0,
        "peak_rss_bytes": 1024,
        "output_storage_bytes": storage_bytes,
    }
    row = {"native_peak_rss_bytes": 512, "combined_peak_rss_bytes": 1024}
    with pytest.raises(ValueError, match="resource_acceptance_limit_failed"):
        _validate_primary_resource_receipts(
            attempt_dir=attempt,
            registration={
                "resource_budgets": {
                    "minimum_free_disk_bytes": 1,
                    "wall_time_limit_seconds": 10,
                    "cpu_time_limit_seconds": 10,
                    "process_rss_limit_bytes": 4096,
                    "output_and_temporary_storage_limit_bytes": 4096,
                }
            },
            result_summary=result_summary,
            execution_receipt=execution_receipt,
            primary=[row],
            rebuilt=[row],
            output_copies=output_copies,
        )


def test_lifecycle_freeze_execute_verify_roundtrip_is_synthetic(tmp_path: Path) -> None:
    """Exercise the actual shared lifecycle without launching a solver."""
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "-b", "main")
    _git(source, "config", "user.name", "Seed 641 synthetic test")
    _git(source, "config", "user.email", "seed641-test@example.invalid")
    (source / "README.md").write_text("synthetic Seed 641 lifecycle\n")
    _git(source, "add", "README.md")
    _git(source, "commit", "-m", "synthetic lifecycle base")
    base = _git(source, "rev-parse", "HEAD")
    input_file = tmp_path / "input.json"
    input_file.write_text('{"synthetic":true}\n')
    input_digest = hashlib.sha256(input_file.read_bytes()).hexdigest()
    experiment_id = "seed641-synthetic-lifecycle-test"
    worktree = experiment_lifecycle.create_worktree(
        source,
        experiment_id,
        f"experiment/{experiment_id}",
        base,
        hypothesis="Exercise lifecycle state transitions only.",
        objective="Prove synthetic output passes freeze, run, and verification.",
        experiment_type="synthetic_regression_test",
        random_seeds=[],
        input_artifacts={str(input_file): input_digest},
        checkpoint_identity=None,
        acceptance_criteria=["synthetic output is created and lifecycle hashes verify"],
        worktree_root=tmp_path / "worktrees",
        registration_metadata={
            "scientific_protocol": "synthetic lifecycle fixture",
            "resource_budgets": {"wall_seconds": 30, "cpu_seconds": 30},
        },
    )
    _git(
        worktree,
        "add",
        ".experiment/.gitignore",
        f"docs/experiments/{experiment_id}/registration.json",
    )
    _git(worktree, "commit", "-m", "synthetic lifecycle registration")
    output = "synthetic-result.json"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; Path('.experiment/runtime/attempts/attempt-0001/synthetic-result.json').write_text('ok')",
    ]
    attempt = experiment_lifecycle.freeze_attempt(
        worktree,
        attempt_id="attempt-0001",
        command=command,
        configuration={"scope": "synthetic-only"},
        runtime_versions={"python": sys.version},
        device={"kind": "cpu"},
        worker_count=1,
        expected_runtime_seconds=1,
        wall_time_limit_seconds=30,
        minimum_free_disk_bytes=0,
        outputs=[output],
        publication_outputs=[output],
        input_artifacts={str(input_file): input_digest},
        random_seeds=[],
    )
    terminal = experiment_lifecycle.execute_attempt(
        attempt,
        expected_manifest_sha256=experiment_lifecycle.sha256_file(
            attempt / "manifest.json"
        ),
    )
    assert terminal["status"] == "completed"
    assert (attempt / output).read_text() == "ok"
    assert experiment_lifecycle.verify_attempt(attempt)["verified"] is True


def test_seed641_driver_completes_synthetic_lifecycle_without_native_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the actual domain driver through lifecycle with a fake oracle."""
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "-b", "main")
    _git(source, "config", "user.name", "Seed 641 synthetic driver")
    _git(source, "config", "user.email", "seed641-driver@example.invalid")
    (source / "README.md").write_text("synthetic Seed 641 driver fixture\n")
    synthetic_cpp = source / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    synthetic_cpp.parent.mkdir(parents=True)
    synthetic_cpp.write_text("int main() { return 0; }\n")
    _git(source, "add", "README.md", "native")
    _git(source, "commit", "-m", "synthetic driver base")
    base = _git(source, "rev-parse", "HEAD")

    input_file = tmp_path / "registered-input.json"
    input_file.write_text("synthetic input\n")
    input_digest = hashlib.sha256(input_file.read_bytes()).hexdigest()
    experiment_id = "seed641-synthetic-driver-test"
    worktree = experiment_lifecycle.create_worktree(
        source,
        experiment_id,
        f"experiment/{experiment_id}",
        base,
        hypothesis="Exercise the Seed 641 runner using synthetic evidence.",
        objective="Test the exact lifecycle command path without real solver queries.",
        experiment_type="synthetic_regression_test",
        random_seeds=[],
        input_artifacts={str(input_file): input_digest},
        checkpoint_identity=None,
        acceptance_criteria=["synthetic rows complete the lifecycle"],
        worktree_root=tmp_path / "driver-worktrees",
        registration_metadata={"resource_budgets": {"synthetic": True}},
    )
    _git(
        worktree,
        "add",
        ".experiment/.gitignore",
        f"docs/experiments/{experiment_id}/registration.json",
    )
    _git(worktree, "commit", "-m", "synthetic driver registration")

    state = {
        "player_pits": [1, 0, 0, 0, 0, 0],
        "opponent_pits": [16, 0, 0, 0, 0, 0],
        "player_store": 0,
        "opponent_store": 0,
        "current_player": 0,
    }
    population_row = {
        "population_index": 0,
        "active_pit_stones": 17,
        "canonical_identity": "canonical",
        "production_float32_identity": "float32",
        "game_id": "synthetic-game",
        "opening_index": 0,
        "opening_identity": "opening",
        "continuation_ply": 1,
        "side_to_move": 0,
        "legal_actions": [0],
        "state": state,
    }
    fake_binary = tmp_path / "native"
    fake_binary.write_bytes(b"synthetic-native")
    fake_tablebase = tmp_path / "tablebase"
    fake_tablebase.write_bytes(b"synthetic-tablebase")
    registration = {
        "population_identity": {"selected_inventory_sha256": "inventory"},
        "resource_budgets": {
            "cpu_time_limit_seconds": 100,
            "output_and_temporary_storage_limit_bytes": 10_000_000,
        },
        "runtime_identity": {"compiler_path": "/usr/bin/g++"},
    }
    auth = {
        "merge_commit": _git(worktree, "rev-parse", "HEAD"),
        "source_tree": _git(worktree, "rev-parse", "HEAD^{tree}"),
        "pull_number": 999,
        "registration_sha256": hashlib.sha256(
            (
                worktree / f"docs/experiments/{experiment_id}/registration.json"
            ).read_bytes()
        ).hexdigest(),
    }
    monkeypatch.setattr(benchmark, "FULL_BIN_COUNTS", {17: 1})
    monkeypatch.setattr(benchmark, "FULL_ACTION_COUNT", 1)
    monkeypatch.setattr(benchmark, "POPULATION_SIZE", 1)
    monkeypatch.setattr(benchmark, "CALIBRATION_OVERLAP_ROOTS", 0)
    monkeypatch.setattr(
        benchmark, "NATIVE_SHA256", hashlib.sha256(b"rebuilt").hexdigest()
    )
    monkeypatch.setattr(
        benchmark,
        "_load_authorized_attempt",
        lambda _attempt: (registration, auth),
    )
    monkeypatch.setattr(
        benchmark, "_apply_execution_limits", lambda _registration: None
    )
    monkeypatch.setattr(
        benchmark,
        "_check_upstream_evidence",
        lambda *_args: {
            "population": [population_row],
            "seed640_results": {"results": []},
            "native": fake_binary,
            "tablebase": fake_tablebase,
        },
    )

    class FakeOracle:
        def __init__(self, _binary: Path, _tablebase: Path) -> None:
            self.process = SimpleNamespace(pid=os.getpid())

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def warm(self) -> None:
            return None

        def root_action_margins(self, _game, perspective_player: int) -> dict[int, int]:
            assert perspective_player == 0
            return {0: 3}

    monkeypatch.setattr(
        "ml.alphazero_lite.native_exact_root_tablebase.NativeExactRootTablebase",
        FakeOracle,
    )
    original_run = subprocess.run

    def fake_build(command, **kwargs):
        if command[0] == "/usr/bin/g++" and command[1] == "-std=c++17":
            Path(command[-1]).write_bytes(b"rebuilt")
            return SimpleNamespace(stdout="", stderr="", returncode=0)
        return original_run(command, **kwargs)

    monkeypatch.setattr(benchmark.subprocess, "run", fake_build)

    class FakeChild:
        pid = 2_000_000_000

        def wait(self, timeout: int | None = None) -> int:
            del timeout
            return 0

    def launch(command, *, cwd, stdout, stderr, environment):
        del cwd, environment
        result = benchmark.run_benchmark(Path(command[-1]))
        stdout.write((json.dumps(result) + "\n").encode())
        stdout.flush()
        stderr.flush()
        return FakeChild()

    monkeypatch.setattr(experiment_lifecycle, "_launch_command", launch)
    monkeypatch.setattr(experiment_lifecycle, "_stop_orphaned_group", lambda _pid: None)
    output_paths = [
        "authorization.json",
        "execution-receipt.json",
        "primary-results.jsonl",
        "rebuilt-results.jsonl",
        "results.json",
        "independent-build/build-receipt.json",
        "independent-build/kalah_v1_tablebase",
    ]
    attempt = experiment_lifecycle.freeze_attempt(
        worktree,
        attempt_id="attempt-0001",
        command=[
            sys.executable,
            "-m",
            "synthetic-runner",
            "--attempt-dir",
            str(worktree / ".experiment/runtime/attempts/attempt-0001"),
        ],
        configuration={"synthetic": True},
        runtime_versions={"python_version": sys.version},
        device={"kind": "cpu"},
        worker_count=1,
        expected_runtime_seconds=1,
        wall_time_limit_seconds=30,
        minimum_free_disk_bytes=0,
        outputs=output_paths,
        publication_outputs=[
            "authorization.json",
            "execution-receipt.json",
            "results.json",
        ],
        input_artifacts={str(input_file): input_digest},
        random_seeds=[],
    )
    manifest_sha = experiment_lifecycle.sha256_file(attempt / "manifest.json")
    terminal = experiment_lifecycle.execute_attempt(
        attempt, expected_manifest_sha256=manifest_sha
    )
    assert terminal["status"] == "completed"
    assert (
        json.loads((attempt / "results.json").read_text())["legal_action_margin_count"]
        == 1
    )
    assert experiment_lifecycle.verify_attempt(attempt)["verified"] is True
