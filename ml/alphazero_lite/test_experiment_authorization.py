"""Focused tests for shared explicit-PR experiment authorization."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ml.alphazero_lite import experiment_lifecycle as lifecycle


REPO = Path(__file__).resolve().parents[2]
REPOSITORY = lifecycle.EXPERIMENT_REPOSITORY
OWNER = lifecycle.EXPERIMENT_OWNER
REGISTRATION_PATH = "docs/experiments/demo-authorization/registration.json"
PROTOCOL_PATH = "docs/protocol.md"
SCOPE = "synthetic authorization test only"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def authorization_fixture(monkeypatch: pytest.MonkeyPatch):
    root = REPO / ".tmp" / "owner-authorization-tests"
    root.mkdir(parents=True, exist_ok=True)
    import tempfile

    temporary = tempfile.TemporaryDirectory(dir=root)
    repo = Path(temporary.name) / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Authorization fixture")
    _git(repo, "config", "user.email", "authorization@example.invalid")
    (repo / "README.md").write_text("base\n")
    protocol = repo / PROTOCOL_PATH
    protocol.parent.mkdir(parents=True)
    protocol.write_text("synthetic protocol\n")
    _git(repo, "add", "README.md", PROTOCOL_PATH)
    _git(repo, "commit", "-m", "authorization fixture base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "registration")

    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    registration = {
        "experiment_id": "demo-authorization",
        "execution_scope": SCOPE,
        "protocol_documents": {PROTOCOL_PATH: protocol_hash},
    }
    registration_file = repo / REGISTRATION_PATH
    registration_file.parent.mkdir(parents=True)
    registration_file.write_text(json.dumps(registration, sort_keys=True) + "\n")
    _git(repo, "add", REGISTRATION_PATH)
    _git(repo, "commit", "-m", "register synthetic authorization fixture")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "--no-edit", "registration")
    merge = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "--orphan", "unrelated-history")
    _git(repo, "commit", "--allow-empty", "-m", "unrelated PR history")
    unrelated = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")

    pull = {
        "number": 7401,
        "state": "closed",
        "merged_at": "2026-12-07T12:00:00Z",
        "merged_by": {"login": OWNER},
        "changed_files": 101,
        "merge_commit_sha": merge,
        "html_url": "https://github.com/useruby/mancala-ai/pull/7401",
        "base": {
            "ref": "main",
            "sha": base,
            "repo": {"full_name": REPOSITORY},
        },
        "head": {"sha": head},
    }
    changed_files = [
        {"filename": f"docs/irrelevant-{index:03d}.md"} for index in range(100)
    ] + [{"filename": REGISTRATION_PATH}]
    api_state = {"changed_files": changed_files}
    monkeypatch.setattr(
        lifecycle,
        "github_json",
        lambda endpoint: (
            pull
            if endpoint == f"repos/{REPOSITORY}/pulls/7401"
            else pytest.fail(f"unexpected GitHub endpoint: {endpoint}")
        ),
    )
    monkeypatch.setattr(
        lifecycle,
        "github_json_pages",
        lambda endpoint: (
            api_state["changed_files"]
            if endpoint == f"repos/{REPOSITORY}/pulls/7401/files?per_page=100"
            else pytest.fail(f"unexpected paginated endpoint: {endpoint}")
        ),
    )
    yield {
        "temporary": temporary,
        "repo": repo,
        "registration": registration,
        "pull": pull,
        "changed_files": changed_files,
        "api_state": api_state,
        "merge": merge,
        "base": base,
        "head": head,
        "unrelated": unrelated,
    }
    temporary.cleanup()


def _authorize(fixture, **overrides):
    arguments = {
        "pull_number": 7401,
        "source_commit": fixture["merge"],
        "registration_path": REGISTRATION_PATH,
        "registration": fixture["registration"],
        "expected_scope": SCOPE,
    }
    arguments.update(overrides)
    return lifecycle.authorize_owner_merged_pr(fixture["repo"], **arguments)


def test_explicit_owner_merge_authorization_binds_pr_and_git_objects(
    authorization_fixture,
) -> None:
    fixture = authorization_fixture
    receipt = _authorize(fixture)
    assert receipt == {
        "pull_number": 7401,
        "pr_url": fixture["pull"]["html_url"],
        "merge_commit": fixture["merge"],
        "merged_at": fixture["pull"]["merged_at"],
        "merged_by": OWNER,
        "registration_sha256": hashlib.sha256(
            (fixture["repo"] / REGISTRATION_PATH).read_bytes()
        ).hexdigest(),
        "registration_path": REGISTRATION_PATH,
        "execution_scope": SCOPE,
        "source_tree": _git(fixture["repo"], "rev-parse", "HEAD^{tree}"),
        "changed_files": sorted(row["filename"] for row in fixture["changed_files"]),
    }
    assert len(fixture["changed_files"]) == 101


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("merged_by", {"login": "another-user"}, "pr_metadata_invalid"),
        ("state", "open", "pr_metadata_invalid"),
        ("merged_at", None, "pr_metadata_invalid"),
        ("merge_commit_sha", "f" * 40, "pr_metadata_invalid"),
        (
            "base",
            {"ref": "develop", "sha": "", "repo": {"full_name": REPOSITORY}},
            "pr_metadata_invalid",
        ),
        (
            "base",
            {"ref": "main", "sha": "", "repo": {"full_name": "someone/else"}},
            "pr_metadata_invalid",
        ),
    ],
)
def test_explicit_pr_metadata_must_match_owner_main_and_source(
    authorization_fixture, field: str, value: object, message: str
) -> None:
    fixture = authorization_fixture
    fixture["pull"][field] = value
    with pytest.raises(PermissionError, match=message):
        _authorize(fixture)


def test_scope_and_full_changed_file_inventory_are_required(
    authorization_fixture,
) -> None:
    fixture = authorization_fixture
    with pytest.raises(PermissionError, match="execution_scope_mismatch"):
        _authorize(fixture, expected_scope="different scope")

    fixture["api_state"]["changed_files"] = fixture["changed_files"][:100]
    with pytest.raises(PermissionError, match="inventory_incomplete"):
        _authorize(fixture)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [{"filename": "docs/one.md"}, {"filename": "docs/one.md"}],
            "changed_file_duplicate",
        ),
        ([{"filename": "../outside"}], "changed_filename_invalid"),
        ([{"filename": "/absolute/path"}], "changed_filename_invalid"),
        ([{"filename": None}], "changed_filename_invalid"),
    ],
)
def test_changed_file_inventory_rejects_duplicate_and_invalid_names(
    authorization_fixture, rows: list[dict[str, object]], message: str
) -> None:
    fixture = authorization_fixture
    fixture["pull"]["changed_files"] = len(rows)
    fixture["api_state"]["changed_files"] = rows
    with pytest.raises(PermissionError, match=message):
        _authorize(fixture)


def test_changed_file_count_must_match_pull_metadata(authorization_fixture) -> None:
    fixture = authorization_fixture
    fixture["pull"]["changed_files"] = 100
    with pytest.raises(PermissionError, match="inventory_incomplete"):
        _authorize(fixture)


def test_registration_and_protocol_blobs_are_source_bound(
    authorization_fixture,
) -> None:
    fixture = authorization_fixture
    changed = dict(fixture["registration"])
    changed["execution_scope"] = "tampered"
    with pytest.raises(PermissionError, match="execution_scope_mismatch"):
        _authorize(fixture, registration=changed)
    with pytest.raises(PermissionError, match="registration_object_mismatch"):
        _authorize(fixture, registration=changed, expected_scope="tampered")

    previous_merge = fixture["merge"]
    _git(fixture["repo"], "checkout", "-b", "protocol-hash-mismatch")
    changed = dict(fixture["registration"])
    changed["protocol_documents"] = {PROTOCOL_PATH: "0" * 64}
    registration_file = fixture["repo"] / REGISTRATION_PATH
    registration_file.write_text(json.dumps(changed, sort_keys=True) + "\n")
    _git(fixture["repo"], "add", REGISTRATION_PATH)
    _git(fixture["repo"], "commit", "-m", "register stale protocol identity")
    head = _git(fixture["repo"], "rev-parse", "HEAD")
    _git(fixture["repo"], "checkout", "main")
    _git(fixture["repo"], "merge", "--no-ff", "--no-edit", "protocol-hash-mismatch")
    fixture["merge"] = _git(fixture["repo"], "rev-parse", "HEAD")
    fixture["registration"] = changed
    fixture["pull"].update(
        {
            "merge_commit_sha": fixture["merge"],
            "base": {
                "ref": "main",
                "sha": previous_merge,
                "repo": {"full_name": REPOSITORY},
            },
            "head": {"sha": head},
        }
    )
    with pytest.raises(PermissionError, match="protocol_hash_mismatch"):
        _authorize(fixture)


def test_non_commit_source_and_wrong_pr_number_are_rejected(
    authorization_fixture,
) -> None:
    fixture = authorization_fixture
    with pytest.raises(PermissionError, match="source_commit_invalid"):
        _authorize(fixture, source_commit="not-a-commit")
    with pytest.raises(PermissionError, match="pr_number_invalid"):
        _authorize(fixture, pull_number=0)


@pytest.mark.parametrize("field", ["base", "head"])
def test_pr_commits_must_be_ancestors_of_the_registration_merge(
    authorization_fixture, field: str
) -> None:
    fixture = authorization_fixture
    if field == "base":
        fixture["pull"]["base"]["sha"] = fixture["unrelated"]
    else:
        fixture["pull"]["head"]["sha"] = fixture["unrelated"]
    with pytest.raises(PermissionError, match="pr_metadata_invalid"):
        _authorize(fixture)


def test_paginated_github_adapter_requests_every_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout='[[{"filename":"a"}],[{"filename":"b"}]]', stderr=""
        )

    monkeypatch.setattr(lifecycle.subprocess, "run", run)
    assert lifecycle.github_json_pages("repos/example/project/pulls/1/files") == [
        {"filename": "a"},
        {"filename": "b"},
    ]
    assert calls == [
        ["gh", "api", "--paginate", "--slurp", "repos/example/project/pulls/1/files"]
    ]
