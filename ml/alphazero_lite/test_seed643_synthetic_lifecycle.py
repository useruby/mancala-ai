"""Synthetic Seed 643 owner authorization and lifecycle subprocess tests."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import seed643_authorization as authorization


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = PROJECT_ROOT / authorization.REGISTRATION_PATH


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_registration_authorization_requires_owner_merge_and_bound_protocols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Seed 643 synthetic test")
    _git(repository, "config", "user.email", "seed643@example.invalid")
    registration = json.loads(REGISTRATION.read_bytes())
    registration["authorization_correction"] = authorization.AUTHORIZATION_CORRECTION
    no_correction = dict(registration)
    no_correction.pop("authorization_correction")
    with pytest.raises(PermissionError, match="scope_or_budget_invalid"):
        authorization.validate_registration(no_correction)
    for relative in registration["protocol_documents"]:
        destination = repository / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((PROJECT_ROOT / relative).read_bytes())
    (repository / "README.md").write_text("synthetic auth base\n")
    _git(repository, "add", "docs", "README.md")
    _git(repository, "commit", "-m", "synthetic Seed 643 base")
    base = _git(repository, "rev-parse", "HEAD")
    _git(repository, "checkout", "-b", "experiment/seed643-auth-fixture")
    destination = repository / authorization.REGISTRATION_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n")
    _git(repository, "add", authorization.REGISTRATION_PATH)
    _git(repository, "commit", "-m", "synthetic Seed 643 registration")
    head = _git(repository, "rev-parse", "HEAD")
    _git(repository, "checkout", "main")
    _git(repository, "merge", "--no-ff", "--no-edit", "experiment/seed643-auth-fixture")
    merge = _git(repository, "rev-parse", "HEAD")
    pull = {
        "number": 6999,
        "state": "closed",
        "merged_at": "2026-12-01T00:00:00Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge,
        "changed_files": 1,
        "base": {
            "ref": "main",
            "sha": base,
            "repo": {"full_name": authorization.REPOSITORY},
        },
        "head": {"sha": head},
        "html_url": "https://example.invalid/pull/6999",
    }
    responses = {
        f"repos/{authorization.REPOSITORY}/commits/{merge}/pulls": [],
        f"repos/{authorization.REPOSITORY}/pulls/6999": pull,
        f"repos/{authorization.REPOSITORY}/pulls/6998": pull,
        f"repos/{authorization.REPOSITORY}/pulls/6999/files?per_page=100": [
            {"filename": authorization.REGISTRATION_PATH}
        ],
    }
    monkeypatch.setattr(
        experiment_lifecycle, "github_json", lambda endpoint: responses[endpoint]
    )
    monkeypatch.setattr(
        experiment_lifecycle,
        "github_json_pages",
        lambda endpoint: responses[endpoint],
    )
    pull["merged_by"] = {"login": "other-user"}
    with pytest.raises(PermissionError, match="pr_metadata_invalid"):
        authorization.authorize_execution(destination, merge, 6999)
    pull["merged_by"] = {"login": "useruby"}
    receipt = authorization.authorize_execution(destination, merge, 6999)
    assert receipt["pull_number"] == 6999
    assert receipt["merge_commit"] == merge
    assert receipt["merged_by"] == "useruby"

    with pytest.raises(PermissionError, match="pr_metadata_invalid"):
        authorization.authorize_execution(destination, merge, 6998)
    for update in (
        {"state": "open"},
        {"merged_at": None},
        {"base": {**pull["base"], "ref": "develop"}},
        {"merge_commit_sha": head},
        {
            "base": {
                **pull["base"],
                "repo": {"full_name": "someone/else"},
            }
        },
    ):
        original = dict(pull)
        pull.update(update)
        with pytest.raises(PermissionError, match="pr_metadata_invalid"):
            authorization.authorize_execution(destination, merge, 6999)
        pull.clear()
        pull.update(original)
    responses[f"repos/{authorization.REPOSITORY}/pulls/6999/files?per_page=100"] = []
    pull["changed_files"] = 0
    with pytest.raises(PermissionError, match="does_not_change_registration"):
        authorization.authorize_execution(destination, merge, 6999)
    pull["changed_files"] = 1
    responses[f"repos/{authorization.REPOSITORY}/pulls/6999/files?per_page=100"] = [
        {"filename": authorization.REGISTRATION_PATH}
    ]
    destination.write_text(json.dumps(registration, indent=4, sort_keys=True) + "\n")
    with pytest.raises(PermissionError, match="blob_mismatch"):
        authorization.authorize_execution(destination, merge, 6999)

    _git(repository, "checkout", "-b", "experiment/protocol-hash-mismatch")
    registration["protocol_documents"][
        "docs/seed623-prospective-exact-quality-benchmark.md"
    ] = "0" * 64
    destination.write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n")
    _git(repository, "add", authorization.REGISTRATION_PATH)
    _git(repository, "commit", "-m", "synthetic incorrect protocol digest")
    mismatched_head = _git(repository, "rev-parse", "HEAD")
    _git(repository, "checkout", "main")
    _git(
        repository, "merge", "--no-ff", "--no-edit", "experiment/protocol-hash-mismatch"
    )
    mismatched_merge = _git(repository, "rev-parse", "HEAD")
    destination.write_text(
        _git(
            repository, "show", f"{mismatched_merge}:{authorization.REGISTRATION_PATH}"
        )
        + "\n"
    )
    pull.update(
        {
            "base": {**pull["base"], "sha": merge},
            "head": {"sha": mismatched_head},
            "merge_commit_sha": mismatched_merge,
        }
    )
    with pytest.raises(PermissionError, match="protocol_hash_mismatch"):
        authorization.authorize_execution(destination, mismatched_merge, 6999)


def test_seed643_adapter_rejects_mismatched_declared_execution_scope(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "scope-mismatch"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Seed 643 scope test")
    _git(repository, "config", "user.email", "seed643-scope@example.invalid")
    registration = json.loads(REGISTRATION.read_bytes())
    registration["execution_scope"] = "Tampered: " + registration["execution_scope"]
    for relative in registration["protocol_documents"]:
        target = repository / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((PROJECT_ROOT / relative).read_bytes())
    target = repository / authorization.REGISTRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n")
    _git(repository, "add", "docs")
    _git(repository, "commit", "-m", "synthetic Seed 643 scope mismatch")
    source_commit = _git(repository, "rev-parse", "HEAD")

    with pytest.raises(PermissionError, match="execution_scope_mismatch"):
        authorization.authorize_execution(target, source_commit, pull_number=7402)


def test_registration_authorizes_only_attempt_0002_bound_to_failed_attempt() -> None:
    registration = json.loads(REGISTRATION.read_bytes())
    authorization.validate_registration(registration)
    amendment = registration["corrective_attempt_authorization"]
    assert amendment["authorized_attempt_ids"] == ["attempt-0002"]
    assert amendment["maximum_corrected_attempts"] == 1
    assert amendment["failure_evidence"]["manifest_sha256"] == (
        "8f31a113cdf581054e94e4f0a4e8c6fbdbe7984d1c0eec57d348a91b8822f54b"
    )
    assert amendment["failure_evidence"]["failed_receipt_sha256"] == (
        "a3b1fd65cb2d7c829c2e01dabfe5dcba222e9b9e803e3303f939958cc99bfe40"
    )
    for unauthorized in (
        {**amendment, "authorized_attempt_ids": ["attempt-0001", "attempt-0002"]},
        {**amendment, "maximum_corrected_attempts": 2},
    ):
        changed = dict(registration)
        changed["corrective_attempt_authorization"] = unauthorized
        with pytest.raises(PermissionError, match="scope_or_budget_invalid"):
            authorization.validate_registration(changed)


def test_seed642_owner_merged_results_publication_is_bound_to_git_and_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "accepted-results"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Seed 643 accepted-results test")
    _git(repository, "config", "user.email", "seed643-results@example.invalid")
    prefix = Path(
        "docs/data/seed642-prospective-raw-policy-exact-quality-diagnostic/attempt-0001"
    )
    relative_files = {
        (prefix / name).as_posix() for name in authorization.SEED642_PUBLICATION_FILES
    }
    for relative in relative_files:
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture:{relative}\n")
    selected_manifest = (
        repository
        / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json"
    )
    selected_manifest.parent.mkdir(parents=True)
    selected_manifest.write_text("synthetic selected manifest\n")
    _git(repository, "add", "docs")
    _git(repository, "commit", "-m", "synthetic accepted Seed 642 results")
    merge = _git(repository, "rev-parse", "HEAD")
    monkeypatch.chdir(repository)
    pull = {
        "state": "closed",
        "merged_at": "2026-12-01T18:39:07Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge,
        "html_url": "https://github.com/useruby/mancala-ai/pull/651",
        "base": {
            "ref": "main",
            "repo": {"full_name": authorization.REPOSITORY},
        },
    }
    responses = {
        f"repos/{authorization.REPOSITORY}/pulls/651": pull,
        f"repos/{authorization.REPOSITORY}/pulls/651/files?per_page=100": [
            {"filename": relative} for relative in sorted(relative_files)
        ],
    }
    monkeypatch.setattr(
        authorization, "_github_json", lambda endpoint: responses[endpoint]
    )
    registration = {
        "accepted_upstream_publications": {
            "seed642_results_pr": {
                "pull_number": 651,
                "url": pull["html_url"],
                "merged_at": pull["merged_at"],
                "merged_by": "useruby",
                "merge_commit": merge,
                "publication_manifest": (
                    prefix / "publication-manifest.json"
                ).as_posix(),
            }
        },
        "input_artifacts": {str(selected_manifest): "synthetic"},
    }
    receipt = authorization.authenticate_seed642_results_publication(
        registration, merge
    )
    assert receipt["pull_number"] == 651
    pull["merged_by"] = {"login": "not-the-owner"}
    with pytest.raises(PermissionError, match="results_pr_authorization_invalid"):
        authorization.authenticate_seed642_results_publication(registration, merge)


def test_domain_freeze_binds_authorized_seed643_search_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "freeze-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Seed 643 freeze test")
    _git(repo, "config", "user.email", "seed643-freeze@example.invalid")
    registration = json.loads(REGISTRATION.read_bytes())
    for relative in registration["protocol_documents"]:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((PROJECT_ROOT / relative).read_bytes())
    (repo / "README.md").write_text("synthetic freeze base\n")
    _git(repo, "add", "docs", "README.md")
    _git(repo, "commit", "-m", "synthetic Seed 643 freeze base")
    base = _git(repo, "rev-parse", "HEAD")
    core_fields = {
        "schema",
        "experiment_id",
        "experiment_type",
        "authorization_reference",
        "hypothesis",
        "objective",
        "base_commit",
        "branch",
        "random_seeds",
        "input_artifacts",
        "checkpoint_identity",
        "acceptance_criteria",
        "registered_at",
    }
    branch = "experiment/seed643-freeze-fixture"
    worktree = experiment_lifecycle.create_worktree(
        repo,
        authorization.EXPERIMENT_ID,
        branch,
        base,
        hypothesis=registration["hypothesis"],
        objective=registration["objective"],
        experiment_type=registration["experiment_type"],
        random_seeds=registration["random_seeds"],
        input_artifacts=registration["input_artifacts"],
        checkpoint_identity=registration["checkpoint_identity"],
        acceptance_criteria=registration["acceptance_criteria"],
        worktree_root=repo / ".worktrees",
        registration_metadata={
            key: value for key, value in registration.items() if key not in core_fields
        },
    )
    _git(
        worktree,
        "add",
        ".experiment/.gitignore",
        authorization.REGISTRATION_PATH,
    )
    _git(worktree, "commit", "-m", "synthetic Seed 643 registration")
    head = _git(worktree, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "--no-edit", branch)
    merge = _git(repo, "rev-parse", "HEAD")
    _git(worktree, "merge", "--ff-only", "main")
    pull = {
        "number": 6998,
        "state": "closed",
        "merged_at": "2026-12-01T00:00:00Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge,
        "changed_files": 1,
        "base": {
            "ref": "main",
            "sha": base,
            "repo": {"full_name": authorization.REPOSITORY},
        },
        "head": {"sha": head},
        "html_url": "https://example.invalid/pull/6998",
    }
    responses = {
        f"repos/{authorization.REPOSITORY}/commits/{merge}/pulls": [],
        f"repos/{authorization.REPOSITORY}/pulls/6998": pull,
        f"repos/{authorization.REPOSITORY}/pulls/6998/files?per_page=100": [
            {"filename": authorization.REGISTRATION_PATH}
        ],
    }
    monkeypatch.setattr(
        experiment_lifecycle, "github_json", lambda endpoint: responses[endpoint]
    )
    monkeypatch.setattr(
        experiment_lifecycle,
        "github_json_pages",
        lambda endpoint: responses[endpoint],
    )
    monkeypatch.setattr(
        authorization, "_validate_registered_inputs", lambda _registration: None
    )
    monkeypatch.setattr(
        authorization,
        "authenticate_runtime_identity",
        lambda _registration: {
            "python": sys.version,
            "python_version": platform.python_version(),
        },
    )
    spec = authorization.prepare_freeze_spec(worktree, 6998)
    assert spec["attempt_id"] == "attempt-0002"
    assert (
        spec["configuration"]["registration_pr_authorization"]["merge_commit"] == merge
    )
    assert spec["configuration"]["simulations_per_state_arm"] == 128
    assert spec["configuration"]["expected_simulations"] == 196608
    assert spec["configuration"]["exact_root_solving"] is False
    assert spec["configuration"]["exact_leaf_solving"] is False
    assert spec["configuration"]["root_policy_mode"] == "visit_count"
    assert spec["configuration"]["fpu_mode"] == "zero"
    assert spec["configuration"]["root_fpu_mode"] is None
    assert spec["configuration"]["subtree_reuse"] is False
    assert spec["configuration"]["evaluation_cache_reuse"] is False
    assert "simulation-traces.jsonl" in spec["outputs"]
    assert spec["worker_count"] == 1
    assert spec["wall_time_limit_seconds"] == 14_400


def test_common_lifecycle_invokes_seed643_registered_cli_with_synthetic_data(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "-b", "main")
    _git(repository, "config", "user.name", "Seed 643 lifecycle test")
    _git(repository, "config", "user.email", "seed643-lifecycle@example.invalid")
    source = repository / "fixture-input.json"
    source.write_text('{"fixture":true}\n')
    _git(repository, "add", "fixture-input.json")
    _git(repository, "commit", "-m", "synthetic lifecycle base")
    base = _git(repository, "rev-parse", "HEAD")
    branch = "experiment/seed643-cli-lifecycle-test"
    worktree = experiment_lifecycle.create_worktree(
        repository,
        "seed643-cli-lifecycle-test",
        branch,
        base,
        hypothesis="Synthetic CLI wiring only.",
        objective="Verify common lifecycle launches the Seed 643 run subcommand.",
        experiment_type="synthetic_regression_test",
        random_seeds=[1],
        input_artifacts={str(source): experiment_lifecycle.artifact_sha256(source)},
        checkpoint_identity=None,
        acceptance_criteria=["Synthetic CLI invocation returns its receipt."],
        worktree_root=repository / ".worktrees",
    )
    _git(
        worktree,
        "add",
        ".experiment/.gitignore",
        "docs/experiments/seed643-cli-lifecycle-test/registration.json",
    )
    _git(worktree, "commit", "-m", "register synthetic CLI fixture")
    attempt = worktree / ".experiment/runtime/attempts/attempt-0002"
    freeze = experiment_lifecycle.freeze_attempt(
        worktree,
        attempt_id="attempt-0002",
        command=[
            sys.executable,
            "-m",
            "ml.alphazero_lite.seed643_mcts_attribution",
            "run",
            "--attempt-dir",
            str(attempt),
            "--synthetic-fixture",
        ],
        configuration={"synthetic_fixture": True, "production_search": False},
        runtime_versions={"python_version": platform.python_version()},
        device={"kind": "cpu"},
        worker_count=1,
        expected_runtime_seconds=120,
        wall_time_limit_seconds=600,
        minimum_free_disk_bytes=0,
        outputs=[
            "synthetic-evidence.json",
            "synthetic-analysis.json",
            "search-records.jsonl",
            "network-expansions.jsonl",
            "simulation-traces.jsonl",
        ],
        input_artifacts={str(source): experiment_lifecycle.artifact_sha256(source)},
        random_seeds=[1],
        additional_resource_limits={"cpu_time_seconds": 600},
        publication_outputs=["synthetic-evidence.json", "synthetic-analysis.json"],
        environment={
            "PYTHONPATH": str(PROJECT_ROOT),
            "PYTHONHASHSEED": "0",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
    )
    terminal = experiment_lifecycle.execute_attempt(
        freeze,
        expected_manifest_sha256=experiment_lifecycle.sha256_file(
            freeze / "manifest.json"
        ),
    )
    evidence = json.loads((freeze / "synthetic-evidence.json").read_bytes())
    assert terminal["status"] == "completed"
    assert set(evidence) == {"A", "B", "C", "independent_stream_verification"}
    assert (
        evidence["independent_stream_verification"]["simulations_reconstructed"] == 384
    )
    assert all(evidence[arm]["record"]["simulation_count"] == 128 for arm in "ABC")
    analysis = json.loads((freeze / "synthetic-analysis.json").read_bytes())
    assert analysis["exact_labels_loaded_after_search"] is True
    assert analysis["search_streams_independently_verified"] is True
    assert analysis["classification"].startswith("synthetic regression only")
