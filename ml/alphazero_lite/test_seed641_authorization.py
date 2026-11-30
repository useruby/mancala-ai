"""Synthetic Git/GitHub regressions for Seed 641 authorization."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ml.alphazero_lite import seed641_authorization as authorization


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _registration(protocol_hash: str, **extra: str) -> dict[str, object]:
    return {
        "schema": "mancala-experiment-registration-v1",
        "experiment_id": authorization.EXPERIMENT_ID,
        "experiment_type": "exact_oracle_benchmark",
        "authorization_contract": "seed641-registration-pr-authorization-v1",
        "random_seeds": [],
        "execution_scope": "Complete 512-state scope with 2,003 legal pairs.",
        "population_identity": {
            "selected_inventory_sha256": "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077",
            "full_population_legal_action_pairs": 2003,
            "stone_bin_quotas": {
                "17": 103,
                "18": 103,
                "19": 102,
                "20": 102,
                "21": 102,
            },
            "seed639_high_tv_subset_count": 64,
            "seed640_calibration_action_margins": 82,
        },
        "resource_budgets": {
            "wall_time_limit_seconds": 86400,
            "projected_full_oracle_wall_time_limit_seconds": 86400,
            "process_rss_limit_bytes": 17_179_869_184,
            "worker_count": 1,
            "execution_concurrency": 1,
            "solver_queries": 512,
            "legal_state_action_pairs": 2003,
        },
        "protocol_documents": {"docs/test-protocol.md": protocol_hash},
        **extra,
    }


def _make_owner_merge(
    root: Path,
    *,
    mode: str,
) -> tuple[Path, str, dict[str, object], dict[str, object]]:
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Synthetic Seed 641")
    _git(root, "config", "user.email", "seed641-auth@example.invalid")
    protocol = root / "docs/test-protocol.md"
    protocol.parent.mkdir(parents=True)
    protocol.write_bytes(b"synthetic exact-oracle protocol\n")
    (root / "README.md").write_text("base\n")
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    reg = _registration(protocol_hash)
    registration_path = root / authorization.REGISTRATION_PATH
    base_registration: bytes | None = None
    if mode == "unrelated":
        registration_path.parent.mkdir(parents=True)
        base_registration = (json.dumps(reg, sort_keys=True) + "\n").encode()
        registration_path.write_bytes(base_registration)
    elif mode == "amendment":
        registration_path.parent.mkdir(parents=True)
        older = {**reg, "prior_review_note": "older registered version"}
        base_registration = (json.dumps(older, sort_keys=True) + "\n").encode()
        registration_path.write_bytes(base_registration)
    _git(root, "add", "README.md", "docs")
    if base_registration is not None:
        _git(root, "add", authorization.REGISTRATION_PATH)
    _git(root, "commit", "-m", "synthetic base")
    base_commit = _git(root, "rev-parse", "HEAD")

    _git(root, "checkout", "-b", "synthetic-registration-pr")
    changed_files: list[str]
    if mode == "unrelated":
        (root / "README.md").write_text("unrelated follow-up\n")
        _git(root, "add", "README.md")
        changed_files = ["README.md"]
    else:
        registration_path.parent.mkdir(parents=True, exist_ok=True)
        registration_path.write_bytes((json.dumps(reg, sort_keys=True) + "\n").encode())
        _git(root, "add", authorization.REGISTRATION_PATH)
        changed_files = [authorization.REGISTRATION_PATH]
    _git(root, "commit", "-m", "synthetic registration change")
    head_commit = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "main")
    _git(root, "merge", "--no-ff", "--no-edit", "synthetic-registration-pr")
    merge_commit = _git(root, "rev-parse", "HEAD")
    if mode == "unrelated":
        # The registration was already in the base; this later merge changes no
        # registration object and therefore cannot authorize the experiment.
        changed_files = ["README.md"]

    pull: dict[str, object] = {
        "number": 641,
        "state": "closed",
        "merged_at": "2026-11-29T22:00:00Z",
        "merged_by": {"login": "useruby"},
        "merge_commit_sha": merge_commit,
        "base": {
            "ref": "main",
            "repo": {"full_name": authorization.REPOSITORY},
            "sha": base_commit,
        },
        "head": {"sha": head_commit},
        "html_url": "https://example.invalid/pull/641",
    }

    def fake_github(endpoint: str):
        if endpoint == f"repos/{authorization.REPOSITORY}/commits/{merge_commit}/pulls":
            return [{"number": 641}]
        if endpoint == f"repos/{authorization.REPOSITORY}/pulls/641":
            return pull
        if endpoint == f"repos/{authorization.REPOSITORY}/pulls/641/files?per_page=100":
            return [{"filename": name} for name in changed_files]
        raise AssertionError(f"unexpected GitHub endpoint: {endpoint}")

    return registration_path, merge_commit, reg, {"fake_github": fake_github}


def test_registration_blob_authentication_preserves_final_newlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registration_path, merge_commit, _registration, hooks = _make_owner_merge(
        tmp_path / "intro", mode="introduction"
    )
    monkeypatch.setattr(authorization, "_github_json", hooks["fake_github"])
    receipt = authorization.authorize_execution(registration_path, merge_commit)
    assert receipt["merged_by"] == "useruby"

    registration_path.write_bytes(registration_path.read_bytes() + b"\n")
    with pytest.raises(PermissionError, match="registration_blob_mismatch"):
        authorization.authorize_execution(registration_path, merge_commit)


def test_registration_amendment_is_accepted_but_identical_unrelated_merge_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    amended_path, amended_merge, _registration, amendment_hooks = _make_owner_merge(
        tmp_path / "amendment", mode="amendment"
    )
    monkeypatch.setattr(authorization, "_github_json", amendment_hooks["fake_github"])
    assert (
        authorization.authorize_execution(amended_path, amended_merge)["merged_by"]
        == "useruby"
    )

    unrelated_path, unrelated_merge, _registration, unrelated_hooks = _make_owner_merge(
        tmp_path / "unrelated", mode="unrelated"
    )
    monkeypatch.setattr(authorization, "_github_json", unrelated_hooks["fake_github"])
    with pytest.raises(PermissionError, match="unique_owner_merged_registration_pr"):
        authorization.authorize_execution(unrelated_path, unrelated_merge)
