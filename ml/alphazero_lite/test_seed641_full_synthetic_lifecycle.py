"""Full synthetic Seed 641 authorization, lifecycle, and physical verification."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed641_exact_oracle_benchmark as benchmark
from ml.alphazero_lite import seed641_authorization as authorization
from ml.alphazero_lite import verify_seed641_exact_oracle_benchmark as verifier
from ml.alphazero_lite.kalah_rules import KalahGame

INVENTORY_SHA256 = "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _write_json(path: Path, value: object) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return raw


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _runtime() -> dict[str, str]:
    def version(path: str, *args: str) -> str:
        output = subprocess.run(
            [path, *args], check=True, capture_output=True, text=True
        ).stdout
        return output.strip() if path == "/usr/bin/git" else output.splitlines()[0]

    gh = "/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin/gh"
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "git_path": "/usr/bin/git",
        "git_version": version("/usr/bin/git", "--version"),
        "gh_path": gh,
        "gh_version": version(gh, "--version"),
        "compiler_path": "/usr/bin/g++",
        "compiler_version": version("/usr/bin/g++", "--version"),
        "zstd_path": "/usr/bin/zstd",
        "zstd_version": version("/usr/bin/zstd", "--version"),
        "platform": platform.platform(),
    }


def test_seed641_domain_freeze_owner_auth_lifecycle_and_physical_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise all Seed 641 gates with synthetic upstream data and a fake oracle."""
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Seed 641 integration fixture")
    _git(repository, "config", "user.email", "seed641-integration@example.invalid")

    project_root = Path(__file__).resolve().parents[2]
    protocol_paths = (
        "docs/experiment-execution-protocol.md",
        "docs/seed623-prospective-exact-quality-benchmark.md",
        "docs/seed623-631-execution-contract-amendment.md",
    )
    protocol_hashes: dict[str, str] = {}
    for relative in protocol_paths:
        raw = (project_root / relative).read_bytes()
        target = repository / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        protocol_hashes[relative] = _hash(raw)

    for relative in (
        "native/kalah_v1_tablebase/kalah_v1_tablebase.cc",
        "native/kalah_v1_tablebase/build.sh",
        "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json",
    ):
        raw = (project_root / relative).read_bytes()
        target = repository / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (repository / "README.md").write_text("synthetic repository base\n")
    _git(repository, "add", "README.md", "docs", "native")
    _git(repository, "commit", "-m", "synthetic Seed 641 base")
    base_commit = _git(repository, "rev-parse", "HEAD")

    assets = tmp_path / "assets"
    tablebase = assets / ".tmp/kalah_v1_21.kvtb"
    native = assets / ".tmp/kalah_v1_tablebase_build/kalah_v1_tablebase"
    tablebase.parent.mkdir(parents=True)
    native.parent.mkdir(parents=True)
    tablebase.write_bytes(b"synthetic tablebase")
    native.write_bytes(b"synthetic historical native")
    seed559 = assets / "seed559/run-0003"
    seed559.mkdir(parents=True)
    (seed559 / "evidence.json").write_text("synthetic Seed 559 evidence\n")

    state = {
        "player_pits": [1, 0, 0, 0, 0, 0],
        "opponent_pits": [16, 0, 0, 0, 0, 0],
        "player_store": 0,
        "opponent_store": 0,
        "current_player": 0,
    }
    game = KalahGame.from_state(state)
    state_id = _hash(json.dumps(state, sort_keys=True, separators=(",", ":")).encode())
    source_row = {
        "active_pit_stones": 17,
        "canonical_identity": state_id,
        "production_float32_identity": "a" * 64,
        "game_id": "synthetic-game",
        "opening_index": 3,
        "opening_identity": "b" * 64,
        "continuation_ply": 9,
        "side_to_move": game.current_player,
        "legal_actions": game.possible_moves(),
        "state": state,
    }
    archive = assets / "seed636/seed636-prospective-population--attempt-0001.tar.zst"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"synthetic compressed archive")
    archive_sha = _hash(archive.read_bytes())
    archive_sidecar = (
        archive.parent
        / "seed636-prospective-population--attempt-0001.archive-manifest.json"
    )
    archive_sidecar_raw = _write_json(archive_sidecar, {"archive_sha256": archive_sha})
    selected_manifest = {
        "selected_inventory_sha256": INVENTORY_SHA256,
        "archive_sha256": archive_sha,
        "archive_manifest_sha256": _hash(archive_sidecar_raw),
        "states": [
            {
                "i": 0,
                "canonical_identity": state_id,
                "production_float32_identity": source_row[
                    "production_float32_identity"
                ],
                "active_pit_stones": 17,
                "game_id": source_row["game_id"],
                "opening_index": source_row["opening_index"],
                "opening_identity": source_row["opening_identity"],
                "continuation_ply": source_row["continuation_ply"],
            }
        ],
    }
    selected_manifest_raw = _write_json(
        assets / "seed636/attempt-0001/selected-state-manifest.json",
        selected_manifest,
    )
    _write_json(
        assets / "seed636/attempt-0001/selected-state-manifest-verification.json",
        {
            "status": "verified",
            "selected_count": 512,
            "manifest_sha256": _hash(selected_manifest_raw),
            "selected_inventory_sha256": INVENTORY_SHA256,
        },
    )

    seed639 = assets / "seed639/attempt-0002"
    _write_json(
        seed639 / "verification.json",
        {
            "passed": True,
            "states_verified": 512,
            "selected_inventory_sha256": INVENTORY_SHA256,
        },
    )
    _write_json(
        seed639 / "diagnostic-subset.json", {"available": True, "selected_count": 64}
    )

    seed640 = (
        assets
        / "seed640/seed640-prospective-exact-oracle-feasibility-calibration/attempt-0001"
    )
    _write_json(
        seed640 / "results.json",
        {
            "state_count": 20,
            "independently_rebuilt_solver": {"legal_action_queries": 82},
            "results": [],
        },
    )
    _write_json(
        seed640 / "independent-verification.json",
        {"status": "passed", "legal_action_margin_maps_verified": 20},
    )
    _write_json(
        seed640 / "authorization.json",
        {"registration_pr_authorization": {"merged_by": "useruby"}},
    )

    worktree_root = repository / ".worktrees"
    experiment_id = benchmark.EXPERIMENT_ID
    target_worktree = worktree_root / experiment_id
    runtime = _runtime()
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
        "projected_full_oracle_wall_time_limit_seconds": 86400,
        "process_rss_limit_bytes": 17_179_869_184,
        "output_and_temporary_storage_limit_bytes": 5_368_709_120,
        "minimum_free_disk_bytes": 0,
        "worker_count": 1,
        "execution_concurrency": 1,
        "solver_queries": 512,
        "legal_state_action_pairs": 2003,
    }
    population_identity = {
        "selected_inventory_sha256": INVENTORY_SHA256,
        "selected_state_manifest_sha256": _hash(selected_manifest_raw),
        "full_population_legal_action_pairs": 2003,
        "stone_bin_quotas": {"17": 103, "18": 103, "19": 102, "20": 102, "21": 102},
        "seed639_high_tv_subset_count": 64,
        "seed640_calibration_states": 20,
        "seed640_calibration_action_margins": 82,
        "seed640_projected_full_runtime_seconds": 4.9,
        "seed640_measured_peak_rss_bytes": 2_194_690_048,
    }
    registered_inputs = {
        str(tablebase): experiment_lifecycle.artifact_sha256(tablebase),
        str(native): experiment_lifecycle.artifact_sha256(native),
        str(seed559): experiment_lifecycle.artifact_sha256(seed559),
        str(archive): experiment_lifecycle.artifact_sha256(archive),
        str(archive_sidecar): experiment_lifecycle.artifact_sha256(archive_sidecar),
        str(
            assets / "seed636/attempt-0001/selected-state-manifest.json"
        ): experiment_lifecycle.artifact_sha256(
            assets / "seed636/attempt-0001/selected-state-manifest.json"
        ),
        str(
            assets / "seed636/attempt-0001/selected-state-manifest-verification.json"
        ): experiment_lifecycle.artifact_sha256(
            assets / "seed636/attempt-0001/selected-state-manifest-verification.json"
        ),
        str(seed639): experiment_lifecycle.artifact_sha256(seed639),
        str(seed639 / "diagnostic-subset.json"): experiment_lifecycle.artifact_sha256(
            seed639 / "diagnostic-subset.json"
        ),
        str(seed639 / "verification.json"): experiment_lifecycle.artifact_sha256(
            seed639 / "verification.json"
        ),
        str(seed640): experiment_lifecycle.artifact_sha256(seed640),
        str(
            target_worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
        ): experiment_lifecycle.artifact_sha256(
            repository / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
        ),
        str(
            target_worktree / "native/kalah_v1_tablebase/build.sh"
        ): experiment_lifecycle.artifact_sha256(
            repository / "native/kalah_v1_tablebase/build.sh"
        ),
    }
    for relative in protocol_paths:
        registered_inputs[str(target_worktree / relative)] = (
            experiment_lifecycle.artifact_sha256(repository / relative)
        )
    seed640_registration = (
        repository
        / "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
    )
    registered_inputs[str(seed640_registration)] = experiment_lifecycle.artifact_sha256(
        seed640_registration
    )

    registration_metadata = {
        "execution_scope": "Exactly the ordered 512 states and 2,003 legal actions.",
        "exposure_classification": "known-exposure-screened; inherited P-E4 exposure unresolved",
        "population_identity": population_identity,
        "oracle_identity": {
            "native_sha256": "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48",
            "tablebase_sha256": "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7",
            "source_sha256": "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956",
            "tablebase_format": "KVTB1",
        },
        "runtime_identity": runtime,
        "execution_environment": environment,
        "resource_budgets": resource_budgets,
        "protocol_documents": protocol_hashes,
        "authorization_contract": "seed641-registration-pr-authorization-v1",
        "scientific_protocol": "synthetic test of the registered Seed 623 exact-label protocol",
        "stop_conditions": ["Synthetic fixture only; do not query the native oracle."],
        "artifact_retention_class": "synthetic lifecycle regression only",
    }
    worktree = experiment_lifecycle.create_worktree(
        repository,
        experiment_id,
        f"experiment/{experiment_id}",
        base_commit,
        hypothesis="Synthetic authorization and lifecycle regression only.",
        objective="Exercise domain freeze, owner authorization, lifecycle run, and physical-copy verifier with a fake native oracle.",
        experiment_type="exact_oracle_benchmark",
        random_seeds=[],
        input_artifacts=registered_inputs,
        checkpoint_identity=None,
        acceptance_criteria=[
            "synthetic end-to-end flow completes without production queries"
        ],
        worktree_root=worktree_root,
        registration_metadata=registration_metadata,
    )
    _git(
        worktree,
        "add",
        ".experiment/.gitignore",
        f"docs/experiments/{experiment_id}/registration.json",
    )
    _git(worktree, "commit", "-m", "synthetic Seed 641 registration")
    registration_pr_head = _git(worktree, "rev-parse", "HEAD")
    _git(repository, "merge", "--no-ff", "--no-edit", f"experiment/{experiment_id}")
    merge_commit = _git(repository, "rev-parse", "HEAD")
    _git(worktree, "merge", "--ff-only", "main")
    base_sha = base_commit
    pull = {
        "number": 641,
        "state": "closed",
        "merged_at": "2026-11-29T22:00:00Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge_commit,
        "base": {
            "ref": "main",
            "repo": {"full_name": authorization.REPOSITORY},
            "sha": base_sha,
        },
        "head": {"sha": registration_pr_head},
        "html_url": "https://example.invalid/pull/641",
    }

    def github_json(endpoint: str):
        if endpoint == f"repos/{authorization.REPOSITORY}/commits/{merge_commit}/pulls":
            return [{"number": 641}]
        if endpoint == f"repos/{authorization.REPOSITORY}/pulls/641":
            return pull
        if endpoint == f"repos/{authorization.REPOSITORY}/pulls/641/files?per_page=100":
            return [{"filename": authorization.REGISTRATION_PATH}]
        raise AssertionError(f"unexpected GitHub endpoint {endpoint}")

    monkeypatch.setattr(authorization, "_github_json", github_json)
    monkeypatch.setattr(benchmark, "FULL_BIN_COUNTS", {17: 1})
    monkeypatch.setattr(benchmark, "FULL_ACTION_COUNT", 1)
    monkeypatch.setattr(benchmark, "POPULATION_SIZE", 1)
    monkeypatch.setattr(benchmark, "CALIBRATION_OVERLAP_ROOTS", 0)
    fake_binary_bytes = b"synthetic-rebuilt-native"
    fake_binary_sha = _hash(fake_binary_bytes)
    monkeypatch.setattr(benchmark, "NATIVE_SHA256", fake_binary_sha)
    monkeypatch.setattr(
        benchmark, "_apply_execution_limits", lambda _registration: None
    )
    monkeypatch.setattr(
        benchmark,
        "_check_upstream_evidence",
        lambda *_args: {
            "population": [
                {
                    "population_index": 0,
                    **source_row,
                }
            ],
            "seed640_results": {"results": []},
            "native": native,
            "tablebase": tablebase,
        },
    )

    class FakeOracle:
        def __init__(self, _binary: Path, _tablebase: Path) -> None:
            import os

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
        if command[0] == runtime["compiler_path"] and command[1] == "-std=c++17":
            Path(command[-1]).write_bytes(fake_binary_bytes)
            return SimpleNamespace(stdout="", stderr="", returncode=0)
        return original_run(command, **kwargs)

    monkeypatch.setattr(benchmark.subprocess, "run", fake_build)
    freeze_spec = benchmark.build_freeze_spec(worktree)
    freeze_spec_path = tmp_path / "attempt-freeze-spec.json"
    _write_json(freeze_spec_path, freeze_spec)
    frozen = benchmark.freeze_benchmark(worktree, freeze_spec_path)
    attempt_dir = Path(frozen["attempt_dir"])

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
    terminal = experiment_lifecycle.execute_attempt(
        attempt_dir,
        expected_manifest_sha256=experiment_lifecycle.sha256_file(
            attempt_dir / "manifest.json"
        ),
    )
    assert terminal["status"] == "completed"
    assert experiment_lifecycle.verify_attempt(attempt_dir)["verified"] is True

    monkeypatch.setattr(verifier, "ACTION_COUNT", 1)
    monkeypatch.setattr(verifier, "POPULATION_SIZE", 1)
    monkeypatch.setattr(verifier, "BIN_COUNTS", {"17": 1})
    monkeypatch.setattr(verifier, "CALIBRATION_OVERLAP_ROOTS", 0)
    monkeypatch.setattr(verifier, "EXPECTED_BINARY_SHA256", fake_binary_sha)
    monkeypatch.setattr(verifier.resource, "setrlimit", lambda *_args: None)
    monkeypatch.setattr(
        verifier,
        "_population_from_archive",
        lambda _path: {"selection": {"states": [source_row]}},
    )
    verification_path = tmp_path / "independent-verification.json"
    frozen_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    monkeypatch.setattr(
        verifier,
        "_verification_source_identity",
        lambda _root: {
            "commit": frozen_manifest["source_commit"],
            "tree": frozen_manifest["execution_source_identity"],
            "clean": True,
        },
    )
    verifier.verify(
        attempt_dir,
        output_path=verification_path,
        physical_copy_root=tmp_path / "physical-copy",
    )
    assert json.loads(verification_path.read_text())["status"] == "passed"
    with pytest.raises(PermissionError, match="attempt_already_terminal"):
        authorization.validate_attempt(attempt_dir, purpose="execute")
    with pytest.raises(PermissionError, match="attempt_identity_or_purpose_invalid"):
        authorization.validate_attempt(
            attempt_dir.parent / "attempt-0002", purpose="execute"
        )

    # A committed source change after freezing must not be mistaken for the
    # owner-merged execution source, even when the change leaves the tree equal.
    _git(worktree, "commit", "--allow-empty", "-m", "synthetic changed source identity")
    with pytest.raises(PermissionError, match="attempt_manifest_binding_invalid"):
        authorization.validate_attempt(attempt_dir, purpose="verify")
