"""Synthetic end-to-end coverage of Seed 644 production auth and lifecycle paths."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tarfile
from typing import Any
from unittest.mock import patch

import numpy as np

from ml.alphazero_lite import experiment_lifecycle as lifecycle
from ml.alphazero_lite import seed644_historical_input_binding as binding
from ml.alphazero_lite.seed644_execution import EXPECTED_SCOPE, OUTPUT_NAMES
from ml.alphazero_lite.seed643_mcts_attribution import canonical_json
from ml.alphazero_lite.self_play import encode_state
from ml.alphazero_lite.verify_seed644_value_function_quality import verify_attempt


PR_NUMBER = 764
PULL_URL = f"https://github.com/useruby/mancala-ai/pull/{PR_NUMBER}"
SOURCE_REGISTRATION = (
    "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
)
RECOVERY_REGISTRATION = (
    "docs/experiments/seed643-post-search-recovery/registration.json"
)
SEED644_REGISTRATION = (
    "docs/experiments/seed644-retrospective-value-function-quality/registration.json"
)
SOURCE_SEARCH_ARCHIVE = (
    "seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst"
)
SOURCE_SEARCH_SIDECAR = "seed643-prospective-controlled-mcts-attribution--attempt-0002.archive-manifest.json"
SEED641_ARCHIVE = (
    "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst"
)
SEED641_SIDECAR = "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json"
RECOVERY_ARCHIVE = "seed643-post-search-recovery--recovery-0002.tar.zst"
RECOVERY_SIDECAR = "seed643-post-search-recovery--recovery-0002.archive-manifest.json"
FIXTURE_PATH = "docs/data/seed644-synthetic/synthetic-fixture.json"
SUBSET_PATH = "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/diagnostic-subset.json"
LINEAGE_PATH = "docs/data/seed644-synthetic/synthetic-training-lineage.json"
HISTORICAL_ROOT = (
    "docs/experiments/seed644-retrospective-value-function-quality/inputs/"
    "seed643-historical-worktree-inputs"
)
PROTOCOL_SNAPSHOT = (
    "docs/experiments/seed644-retrospective-value-function-quality/inputs/"
    "seed643-experiment-execution-protocol.md"
)
B512_ID = "bd181ef6c9ea99902d0a02bec1fa30b7b73c0827f5a38b06e839d1ab3375824c"
S615_ID = "cdf1e36c4c9374f28b182757b12471b3f00567eb59825bb938435cb56cf8d780"
PR_PROTOCOLS = (
    "docs/experiment-execution-protocol.md",
    "docs/experiment-execution-checklist.md",
    "docs/seed643-value-function-quality-proposal.md",
    "docs/experiments/seed644-retrospective-value-function-quality/protocol.md",
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Seed 644 synthetic test",
            "-c",
            "user.email=seed644-synthetic@example.invalid",
            "commit",
            "-m",
            message,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _write_archive(
    repository: Path,
    relative_archive: str,
    experiment_id: str,
    attempt_id: str,
    members: dict[str, bytes],
    *,
    status: str,
    source_commit: str,
) -> tuple[Path, Path]:
    archive_path = repository / relative_archive
    sidecar_path = archive_path.with_name(
        archive_path.name.removesuffix(".tar.zst") + ".archive-manifest.json"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tar_bytes = io.BytesIO()
    records = []
    with tarfile.open(fileobj=tar_bytes, mode="w") as archive:
        for member_path, payload in sorted(members.items()):
            info = tarfile.TarInfo(member_path)
            info.size = len(payload)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(payload))
            records.append(
                {
                    "path": member_path,
                    "size_bytes": len(payload),
                    "sha256": _sha(payload),
                }
            )
    compressed = subprocess.run(
        ["zstd", "-q", "-c"],
        input=tar_bytes.getvalue(),
        check=True,
        capture_output=True,
    ).stdout
    archive_path.write_bytes(compressed)
    sidecar = {
        "schema": "mancala-experiment-archive-v1",
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "source_commit": source_commit,
        "manifest_sha256": _sha(f"{experiment_id}:{attempt_id}".encode()),
        "required_artifact_inventory_sha256": lifecycle._artifact_inventory_digest(
            records
        ),
        "archive_format": "tar.zst",
        "archive_size_bytes": len(compressed),
        "archive_sha256": _sha(compressed),
        "attempt_verification": {
            "schema": "mancala-experiment-attempt-verification-v1",
            "experiment_id": experiment_id,
            "attempt_id": attempt_id,
            "status": status,
            "verified": True,
            "integrity_verified": True,
            "input_artifacts_verified": True,
            "input_artifact_mismatches": [],
            "outputs_verified": len(records),
        },
        "files": records,
    }
    sidecar_path.write_bytes(_json_bytes(sidecar))
    return archive_path, sidecar_path


def _make_states() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    quotas = {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
    population = []
    exact_rows = []
    index = 0
    for stone_bin, count in quotas.items():
        for _ in range(count):
            legal_count = 4 if index < 467 else 3
            player_pits = [0] * 6
            opponent_pits = [0] * 6
            player_pits[0] = stone_bin - legal_count
            for action in range(1, legal_count):
                player_pits[action] = 1
            opponent_pits[index % 6] = 1
            state = {
                "player_pits": player_pits,
                "opponent_pits": opponent_pits,
                "player_store": index % 48,
                "opponent_store": index // 48,
                "current_player": 0,
            }
            canonical = _sha(canonical_json(state))
            float32_identity = _sha(
                np.asarray(
                    encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
                ).tobytes()
            )
            opening = f"opening-{index % 218:03d}"
            legal_actions = list(range(legal_count))
            best_margin = (-4, -1, 0, 2, 5)[index % 5]
            action_margins = {
                str(action): best_margin if action == 0 else best_margin - 1
                for action in legal_actions
            }
            population.append(
                {
                    "population_index": index,
                    "canonical_identity": canonical,
                    "production_float32_identity": float32_identity,
                    "active_pit_stones": stone_bin,
                    "opening_identity": opening,
                    "state": state,
                    "legal_actions": legal_actions,
                }
            )
            exact_rows.append(
                {
                    "population_index": index,
                    "canonical_identity": canonical,
                    "production_float32_identity": float32_identity,
                    "state": state,
                    "legal_actions": legal_actions,
                    "action_margins": action_margins,
                    "best_margin": best_margin,
                    "optimal_actions": [0],
                    "margin_perspective": "root_side_to_move",
                    "complete_legal_action_coverage": True,
                }
            )
            index += 1
    return population, exact_rows


def _root_search_evidence(
    population: list[dict[str, Any]], exact_rows: list[dict[str, Any]]
) -> tuple[bytes, bytes, bytes]:
    search_rows = []
    expansion_rows = []
    traces = []
    for root in population:
        state_id = root["canonical_identity"]
        state = root["state"]
        state_sha256 = _sha(canonical_json(state))
        for arm in ("A", "B", "C"):
            prior_source = "B512" if arm == "A" else "S615"
            value_source = "S615" if arm == "B" else "B512"
            selected = (
                1
                if arm == "B" and root["population_index"] < 12
                else 2
                if arm == "C" and root["population_index"] < 12
                else 0
            )
            search_rows.append(
                {
                    "state_id": state_id,
                    "arm": arm,
                    "population_index": root["population_index"],
                    "canonical_identity": state_id,
                    "production_float32_identity": root["production_float32_identity"],
                    "stone_bin": root["active_pit_stones"],
                    "opening_identity": root["opening_identity"],
                    "root_state": state,
                    "legal_actions": root["legal_actions"],
                    "selected_action": selected,
                    "prior_source": prior_source,
                    "value_source": value_source,
                    "value_perspective": "side_to_move",
                }
            )
            value = ((root["population_index"] % 9) - 4) / 10.0
            if arm == "B":
                value = ((root["population_index"] % 11) - 5) / 10.0
            if arm == "C":
                value = ((root["population_index"] % 9) - 4) / 10.0
            expansion_rows.append(
                {
                    "state_id": state_id,
                    "arm": arm,
                    "expansion_index": 0,
                    "state": state,
                    "state_sha256": state_sha256,
                    "side_to_move": 0,
                    "legal_actions": root["legal_actions"],
                    "prior_source": prior_source,
                    "value_source": value_source,
                    "value_source_sha256": B512_ID
                    if value_source == "B512"
                    else S615_ID,
                    "value_perspective": "side_to_move",
                    "value": value,
                }
            )
        if root["population_index"] == 0:
            for arm, value_source, value in (("B", "S615", 0.3), ("C", "B512", 0.2)):
                expansion_rows.append(
                    {
                        "state_id": state_id,
                        "arm": arm,
                        "expansion_index": 1,
                        "state": state,
                        "state_sha256": state_sha256,
                        "side_to_move": 0,
                        "legal_actions": root["legal_actions"],
                        "prior_source": "S615",
                        "value_source": value_source,
                        "value_source_sha256": B512_ID
                        if value_source == "B512"
                        else S615_ID,
                        "value_perspective": "side_to_move",
                        "value": value,
                    }
                )
    state0_hash = _sha(canonical_json(population[0]["state"]))
    traces.extend(
        [
            {
                "arm": "B",
                "terminal_leaf": True,
                "selected_leaf_state_hash": state0_hash,
            },
            {"arm": "C", "terminal_leaf": False, "selected_leaf_state_hash": "other"},
        ]
    )

    def encoded(rows: list[dict[str, Any]]) -> bytes:
        return b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for row in rows
        )

    return encoded(search_rows), encoded(expansion_rows), encoded(traces)


def _write_fake_github_cli(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/python3.14\n"
        "import json, os, sys\n"
        "payload = json.loads(os.environ['SEED644_FAKE_GH_PAYLOAD'])\n"
        "args = sys.argv[1:]\n"
        "if '--paginate' in args:\n"
        "    print(json.dumps([payload['files']]))\n"
        "else:\n"
        "    print(json.dumps(payload['pull']))\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _make_synthetic_fixture_repository(repo: Path) -> dict[str, Any]:
    source_root = Path(__file__).resolve().parents[2]
    shutil.copytree(
        source_root / "ml" / "alphazero_lite",
        repo / "ml" / "alphazero_lite",
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    (repo / "ml" / "__init__.py").write_text("", encoding="utf-8")
    (repo / ".gitignore").write_text(
        ".worktrees/\n.experiment/\n.tmp/\n", encoding="utf-8"
    )
    for relative in PR_PROTOCOLS:
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / relative, destination)

    protocol_snapshot_path = repo / PROTOCOL_SNAPSHOT
    protocol_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / PROTOCOL_SNAPSHOT, protocol_snapshot_path)
    protocol_bytes = protocol_snapshot_path.read_bytes()
    source_historical_root, recovery_historical_root = (
        str(repo / ".synthetic-old-worktrees" / "seed643-source") + "/",
        str(repo / ".synthetic-old-worktrees" / "seed643-recovery") + "/",
    )
    historical_roots = {
        source_historical_root: [
            "seed643-prospective-controlled-mcts-attribution",
            "physical-copy/registered-source-inputs/",
        ],
        recovery_historical_root: [
            "seed643-post-search-recovery",
            "physical-copy/recovery-source-inputs/",
        ],
    }
    source_relative_paths = (
        "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0001/manifest.json",
        "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0001/failed.json",
        "ml/alphazero_lite/arena.py",
        "ml/alphazero_lite/experiment_lifecycle.py",
        "ml/alphazero_lite/kalah_rules.py",
        "ml/alphazero_lite/requirements-seed643-mcts.txt",
        "ml/alphazero_lite/self_play.py",
        "ml/alphazero_lite/seed639_policy_prior_classification.py",
        "ml/alphazero_lite/seed641_authorization.py",
        "ml/alphazero_lite/seed642_raw_policy_exact_quality.py",
    )
    recovery_relative_paths = (
        "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json",
        "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0002/manifest.json",
        "docs/data/seed643-prospective-controlled-mcts-attribution/attempt-0002/failed.json",
    )
    source_historical = {
        f"{source_historical_root}{relative}": (
            source_root
            / HISTORICAL_ROOT
            / "seed643-prospective-controlled-mcts-attribution"
            / relative
        ).read_bytes()
        if relative in {"ml/alphazero_lite/arena.py", "ml/alphazero_lite/self_play.py"}
        else f"synthetic-source-{index}".encode()
        for index, relative in enumerate(source_relative_paths)
    }
    recovery_historical = {
        f"{recovery_historical_root}{relative}": f"synthetic-recovery-{index}".encode()
        for index, relative in enumerate(recovery_relative_paths)
    }
    population, exact_rows = _make_states()
    search_raw, expansion_raw, trace_raw = _root_search_evidence(population, exact_rows)
    data_root = repo / "docs" / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    search_archive, search_sidecar = _write_archive(
        repo,
        f"{data_root.relative_to(repo)}/{SOURCE_SEARCH_ARCHIVE}",
        "seed643-prospective-controlled-mcts-attribution",
        "attempt-0002",
        {
            "search-records.jsonl": search_raw,
            "network-expansions.jsonl": expansion_raw,
            "simulation-traces.jsonl": trace_raw,
        },
        status="failed",
        source_commit="a" * 40,
    )
    exact_archive, exact_sidecar = _write_archive(
        repo,
        f"{data_root.relative_to(repo)}/{SEED641_ARCHIVE}",
        "seed641-prospective-complete-exact-oracle-benchmark",
        "attempt-0001",
        {
            "primary-results.jsonl": b"".join(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                for row in exact_rows
            )
        },
        status="completed",
        source_commit="a" * 40,
    )
    source_artifacts = {
        binding.HISTORICAL_PROTOCOL_PATH: binding.HISTORICAL_PROTOCOL_SHA256,
        **{path: _sha(payload) for path, payload in source_historical.items()},
        str(search_archive): lifecycle.sha256_file(search_archive),
        str(search_sidecar): lifecycle.sha256_file(search_sidecar),
        str(exact_archive): lifecycle.sha256_file(exact_archive),
        str(exact_sidecar): lifecycle.sha256_file(exact_sidecar),
    }
    source_registration = {
        "schema": "seed643-synthetic-source-registration-v1",
        "experiment_id": "seed643-prospective-controlled-mcts-attribution",
        "checkpoint_identity": {"B512": B512_ID, "S615": S615_ID},
        "input_artifacts": source_artifacts,
    }
    source_registration_path = repo / SOURCE_REGISTRATION
    source_registration_path.parent.mkdir(parents=True, exist_ok=True)
    source_registration_path.write_bytes(_json_bytes(source_registration))
    recovery_registration = {
        "schema": "seed643-synthetic-recovery-registration-v1",
        "experiment_id": "seed643-post-search-recovery",
        "input_artifacts": {
            path: _sha(data) for path, data in recovery_historical.items()
        },
    }
    recovery_registration_path = repo / RECOVERY_REGISTRATION
    recovery_registration_path.parent.mkdir(parents=True, exist_ok=True)
    recovery_registration_path.write_bytes(_json_bytes(recovery_registration))

    recovery_members = {binding.RECOVERY_ARCHIVE_MEMBER: protocol_bytes}
    for index, (logical_path, data) in enumerate(source_historical.items()):
        recovery_members[
            f"physical-copy/registered-source-inputs/input-{index:03d}-seed644-fixture"
        ] = data
    for index, (logical_path, data) in enumerate(recovery_historical.items()):
        recovery_members[
            f"physical-copy/recovery-source-inputs/input-{index:03d}-seed644-fixture"
        ] = data
    recovery_archive, recovery_sidecar = _write_archive(
        repo,
        f"{data_root.relative_to(repo)}/{RECOVERY_ARCHIVE}",
        "seed643-post-search-recovery",
        "recovery-0002",
        recovery_members,
        status="completed",
        source_commit="a" * 40,
    )
    historical_snapshot_root = repo / HISTORICAL_ROOT
    binding_result = binding.bind_historical_inputs(
        source_registration=source_registration,
        recovery_registration=recovery_registration,
        archive_path=recovery_archive,
        sidecar_path=recovery_sidecar,
        expected_archive_sha256=lifecycle.sha256_file(recovery_archive),
        expected_sidecar_sha256=lifecycle.sha256_file(recovery_sidecar),
        scratch_root=repo / ".tmp" / "binding-scratch",
        protocol_snapshot_path=protocol_snapshot_path,
        historical_snapshot_root=historical_snapshot_root,
        materialize=True,
        historical_worktree_roots=historical_roots,
    )

    subset_path = repo / SUBSET_PATH
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    subset_path.write_bytes(
        _json_bytes(
            {
                "selected_rows": [
                    {"canonical_identity": row["canonical_identity"]}
                    for row in population[:64]
                ]
            }
        )
    )
    lineage_path = repo / LINEAGE_PATH
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    lineage_path.write_bytes(
        _json_bytes(
            {
                "synthetic_fixture": True,
                "model_inference_performed": False,
                "historical_target_lineage_limitation": "synthetic fixture only",
            }
        )
    )
    fixture_path = repo / FIXTURE_PATH
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_bytes(
        _json_bytes(
            {
                "schema": "seed644-synthetic-input-fixture-v1",
                "source_registration_path": SOURCE_REGISTRATION,
                "recovery_registration_path": RECOVERY_REGISTRATION,
                "expected_search_records": 1536,
                "expected_root_expansions": 1536,
                "historical_worktree_roots": historical_roots,
            }
        )
    )
    fake_gh = repo / ".synthetic-bin" / "gh"
    _write_fake_github_cli(fake_gh)

    direct_inputs = [
        source_registration_path,
        recovery_registration_path,
        search_archive,
        search_sidecar,
        exact_archive,
        exact_sidecar,
        recovery_archive,
        recovery_sidecar,
        protocol_snapshot_path,
        historical_snapshot_root,
        subset_path,
        lineage_path,
        fixture_path,
        fake_gh,
    ]
    input_artifacts = {
        str(path.resolve()): lifecycle.artifact_sha256(path) for path in direct_inputs
    }
    return {
        "input_artifacts": input_artifacts,
        "fake_gh": fake_gh,
        "fixture": fixture_path,
        "files_changed_by_registration_pr": [SEED644_REGISTRATION],
        "binding_sha256": binding_result["historical_snapshot_directory_sha256"],
        "expected_rows": len(population),
    }


def test_seed644_synthetic_inputs_execute_verify_archive_and_publish() -> None:
    source_root = Path(__file__).resolve().parents[2]
    scratch_parent = source_root / ".tmp"
    with tempfile.TemporaryDirectory(
        prefix="seed644-synthetic-lifecycle-", dir=scratch_parent
    ) as temporary:
        scratch = Path(temporary)
        repo = scratch / "repo"
        repo.mkdir()
        fixture = _make_synthetic_fixture_repository(repo)

        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.name", "Seed 644 synthetic lifecycle")
        _git(repo, "config", "user.email", "seed644-lifecycle@example.invalid")
        _commit(repo, "synthetic Seed 644 inputs")
        base_commit = _git(repo, "rev-parse", "HEAD")

        protocol_documents = {
            path: _sha((repo / path).read_bytes()) for path in PR_PROTOCOLS
        }
        registration_metadata = {
            "execution_scope": EXPECTED_SCOPE,
            "protocol_documents": protocol_documents,
            "population_identity": {
                "population_size": 512,
                "synthetic_fixture_only": True,
            },
            "resource_budgets": {
                "wall_time_limit_seconds": 3600,
                "cpu_time_limit_seconds": 1800,
                "address_space_limit_bytes": 8_589_934_592,
                "output_storage_limit_bytes": 1_073_741_824,
                "scratch_storage_limit_bytes": 17_179_869_184,
                "minimum_free_disk_bytes": 0,
                "maximum_archive_members": 127,
                "maximum_root_states": 512,
                "maximum_root_arm_rows": 1536,
                "maximum_bootstrap_valid_replicates": 20_000,
                "maximum_bootstrap_resampling_attempts": 2_000_000,
            },
        }
        worktree = lifecycle.create_worktree(
            repo,
            "seed644-retrospective-value-function-quality",
            "experiment/seed644-synthetic-lifecycle",
            base_commit,
            hypothesis="Synthetic archives exercise the registered input and analysis wiring.",
            objective="Verify the actual Seed 644 command and shared lifecycle without research inputs.",
            experiment_type="synthetic_regression_test",
            random_seeds=[64320261202],
            input_artifacts=fixture["input_artifacts"],
            checkpoint_identity=None,
            acceptance_criteria=[
                "Synthetic execution, independent verification, archive and publication pass."
            ],
            worktree_root=repo / ".worktrees",
            registration_metadata=registration_metadata,
        )
        _git(worktree, "add", SEED644_REGISTRATION)
        _git(
            worktree,
            "-c",
            "user.name=Seed 644 synthetic lifecycle",
            "-c",
            "user.email=seed644-lifecycle@example.invalid",
            "commit",
            "-m",
            "register synthetic Seed 644 lifecycle",
        )
        registration_head = _git(worktree, "rev-parse", "HEAD")
        _git(repo, "checkout", "main")
        _git(
            repo,
            "merge",
            "--no-ff",
            "--no-edit",
            "experiment/seed644-synthetic-lifecycle",
        )
        merge_commit = _git(repo, "rev-parse", "HEAD")
        _git(worktree, "merge", "--ff-only", "main")

        pull = {
            "number": PR_NUMBER,
            "state": "closed",
            "merged_at": "2026-12-10T00:00:00Z",
            "merged_by": {"login": "useruby"},
            "merge_commit_sha": merge_commit,
            "changed_files": 1,
            "base": {
                "ref": "main",
                "sha": base_commit,
                "repo": {"full_name": lifecycle.EXPERIMENT_REPOSITORY},
            },
            "head": {"sha": registration_head},
            "html_url": f"https://example.invalid/pull/{PR_NUMBER}",
        }
        github_payload = {
            "pull": pull,
            "files": [{"filename": SEED644_REGISTRATION}],
        }

        attempt_dir = worktree / ".experiment/runtime/attempts/attempt-0001"
        command = [
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed644_execution",
            "--repo",
            str(worktree),
            "--attempt-dir",
            str(attempt_dir),
            "--source-commit",
            merge_commit,
            "--registration-pr-number",
            str(PR_NUMBER),
            "--scratch-root",
            str(worktree / ".tmp/seed644-synthetic-input-scratch"),
            "--synthetic-fixture",
            str(repo / FIXTURE_PATH),
        ]
        frozen = lifecycle.freeze_attempt(
            worktree,
            attempt_id="attempt-0001",
            command=command,
            configuration={
                "execution_scope": EXPECTED_SCOPE,
                "synthetic_fixture": True,
            },
            runtime_versions={"python_executable": sys.executable},
            device={"kind": "cpu"},
            worker_count=1,
            expected_runtime_seconds=600,
            wall_time_limit_seconds=3600,
            minimum_free_disk_bytes=0,
            outputs=list(OUTPUT_NAMES),
            input_artifacts=fixture["input_artifacts"],
            random_seeds=[64320261202],
            additional_resource_limits={
                "cpu_time_seconds": 1800,
                "address_space_bytes": 8_589_934_592,
                "output_storage_bytes": 1_073_741_824,
                "scratch_storage_bytes": 17_179_869_184,
            },
            publication_outputs=["analysis.json", "execution-receipt.json"],
            environment={
                "PATH": f"{worktree / '.synthetic-bin'}:/usr/bin:/bin",
                "HOME": str(scratch),
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "PYTHONPATH": str(worktree),
                "PYTHONHASHSEED": "0",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "SEED644_FAKE_GH_PAYLOAD": json.dumps(github_payload),
            },
        )
        terminal = lifecycle.execute_attempt(
            frozen,
            expected_manifest_sha256=lifecycle.sha256_file(frozen / "manifest.json"),
        )
        assert terminal["status"] == "completed", (
            terminal,
            (frozen / "stderr.log").read_text(),
        )
        analysis = json.loads((frozen / "analysis.json").read_bytes())
        assert analysis["input_binding"]["synthetic_input_fixture"] is True
        leaf_coverage = analysis["conditional_leaf_analysis"]["by_arm"]
        assert leaf_coverage["B"]["candidate_expansion_occurrences"] == 1
        assert leaf_coverage["B"]["fully_paired_exact_labeled_unique_states"] == 1
        assert (
            leaf_coverage["C"]["exact_labeled_unique_states_without_counterpart"] == 0
        )

        with patch.object(lifecycle, "github_json", side_effect=lambda endpoint: pull):
            with patch.object(
                lifecycle,
                "github_json_pages",
                side_effect=lambda endpoint: [{"filename": SEED644_REGISTRATION}],
            ):
                verifier_scratch = scratch / "verifier-scratch"
                report = verify_attempt(
                    worktree,
                    frozen,
                    scratch_root=verifier_scratch,
                    source_commit=merge_commit,
                    registration_pr_number=PR_NUMBER,
                    synthetic_fixture_path=repo / FIXTURE_PATH,
                )
        assert report["status"] == "passed"
        assert report["root_rows_reconstructed"] == 512
        assert report["verification_resource_usage"]["wall_seconds"] > 0

        archive_root = scratch / "external-archive"
        archive_reference = lifecycle.archive_attempt(frozen, archive_root)
        archive_verification = lifecycle.verify_archive(
            Path(archive_reference["archive_path"]),
            Path(archive_reference["archive_manifest_path"]),
        )
        assert archive_verification["verified"] is True
        publication = worktree / "docs/data/seed644-synthetic-publication"
        prepared = lifecycle.prepare_publication(frozen, publication)
        assert prepared["attempt_verification"]["verified"] is True
        assert (publication / "publication-manifest.json").is_file()
        assert (publication / "analysis.json").is_file()
        assert (publication / "archive-reference.json").is_file()
