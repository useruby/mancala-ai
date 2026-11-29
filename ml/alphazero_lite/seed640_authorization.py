"""Owner-merge authorization for Seed 640 calibration execution."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

REPOSITORY = "useruby/mancala-ai"
PROJECT_OWNER = "useruby"
EXPERIMENT_ID = "seed640-prospective-exact-oracle-feasibility-calibration"
REGISTRATION_PATH = f"docs/experiments/{EXPERIMENT_ID}/registration.json"


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True
    ).stdout


def _github_json(endpoint: str) -> Any:
    result = subprocess.run(
        ["gh", "api", endpoint], check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return (
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "merge-base",
                "--is-ancestor",
                ancestor,
                descendant,
            ],
            capture_output=True,
        ).returncode
        == 0
    )


def _validate_registration(registration: dict[str, Any]) -> None:
    if (
        registration.get("schema") != "mancala-experiment-registration-v1"
        or registration.get("experiment_id") != EXPERIMENT_ID
        or registration.get("experiment_type") != "exact_solver_feasibility_calibration"
        or registration.get("authorization_contract")
        != "seed640-registration-pr-authorization-v1"
        or registration.get("execution_scope")
        != "Exactly 20 indexed states from the frozen Seed 636 primary population, four per active-pit-stone bin 17-21. For each selected root, query every legal root action and compute exact final-score margins from the root player's perspective, including extra turns. Repeat each full solve identically for deterministic verification. No other state may be queried."
        or registration.get("random_seeds") != []
        or registration.get("selection_indices_by_active_pit_stones")
        != {
            "17": [44, 56, 55, 11],
            "18": [148, 173, 110, 168],
            "19": [223, 230, 275, 277],
            "20": [359, 364, 314, 360],
            "21": [419, 452, 493, 458],
        }
    ):
        raise PermissionError("seed640_registration_scope_invalid")
    budgets = registration.get("resource_budgets", {})
    if (
        budgets.get("expected_runtime_seconds") != 600
        or budgets.get("wall_time_limit_seconds") != 86_400
        or budgets.get("projected_full_oracle_wall_time_limit_seconds") != 86_400
        or budgets.get("process_rss_limit_bytes") != 17_179_869_184
        or budgets.get("worker_count") != 1
        or budgets.get("execution_concurrency") != 1
        or budgets.get("cpu_time_limit_seconds") != 86_400
        or budgets.get("minimum_free_disk_bytes") != 2_147_483_648
    ):
        raise PermissionError("seed640_registered_resources_invalid")
    population = registration.get("population_identity", {})
    oracle = registration.get("oracle_identity", {})
    if (
        population.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
        or population.get("calibration_cohort_sha256")
        != "ce2cc8dfd462fb85433b8ed469bbbaec1ac20e77c89502aff8194471c124fa6b"
        or population.get("full_population_legal_action_pairs") != 2003
        or population.get("preparation_readiness_sha256")
        != "26ce428b8f150e4b8474036d72e92101518560469f5e0937f7eb6aeea196e12d"
        or population.get("freeze_spec_template_sha256")
        != "be516f5fb8eeb1c464e0352d5c93af03d9616ca9aba3ac9d93e51d90a5de0602"
        or population.get("independent_build_audit_sha256")
        != "88da32ccd46725e949904873288c5f84a670cf64eaf1908d93145af7f384f067"
        or oracle.get("native_sha256")
        != "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48"
        or oracle.get("tablebase_sha256")
        != "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7"
        or oracle.get("source_sha256")
        != "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956"
        or oracle.get("compiler") != "g++ (GCC) 16.2.1 20260810"
        or oracle.get("tablebase_format") != "KVTB1"
        or oracle.get("tablebase_identity")
        != "kalah_v1 exact tablebase, maximum supported tier 21"
        or registration.get("runtime_identity", {}).get("python_executable")
        != "/usr/bin/python"
        or registration.get("runtime_identity", {}).get("python_version") != "3.14.7"
        or registration.get("runtime_identity", {}).get("git_path") != "/usr/bin/git"
        or registration.get("runtime_identity", {}).get("git_version")
        != "git version 2.55.0"
        or registration.get("runtime_identity", {}).get("gh_path")
        != "/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin/gh"
        or registration.get("runtime_identity", {}).get("gh_version")
        != "gh version 2.93.0 (2026-05-27)"
        or registration.get("runtime_identity", {}).get("compiler_path")
        != "/usr/bin/g++"
        or registration.get("runtime_identity", {}).get("compiler_version")
        != "g++ (GCC) 16.2.1 20260810"
        or registration.get("runtime_identity", {}).get("zstd_path") != "/usr/bin/zstd"
        or registration.get("runtime_identity", {}).get("zstd_version")
        != "*** Zstandard CLI (64-bit) v1.5.7, by Yann Collet ***"
        or registration.get("runtime_identity", {}).get("platform")
        != "Linux-7.2.6-arch2-1-x86_64-with-glibc2.44"
        or registration.get("execution_environment")
        != {
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": "/home/alex",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PATH": "/home/alex/.local/share/mise/installs/gh/2.93.0/gh_2.93.0_linux_amd64/bin:/usr/bin:/bin",
            "PYTHONHASHSEED": "0",
        }
    ):
        raise PermissionError("seed640_registered_population_oracle_identity_invalid")
    protocols = registration.get("protocol_documents", {})
    if not protocols:
        raise PermissionError("seed640_protocol_bindings_missing")


def authorize_execution(registration_path: Path, source_commit: str) -> dict[str, Any]:
    """Require a unique registration PR merged by the project owner to main."""
    if registration_path.is_symlink() or not registration_path.is_file():
        raise PermissionError("seed640_registration_file_invalid")
    root = Path(
        _git(registration_path.parent, "rev-parse", "--show-toplevel").decode().strip()
    )
    registration_raw = registration_path.read_bytes()
    registration = json.loads(registration_raw)
    _validate_registration(registration)
    if registration_path.relative_to(root).as_posix() != REGISTRATION_PATH:
        raise PermissionError("seed640_registration_path_invalid")
    if _git(root, "show", f"{source_commit}:{REGISTRATION_PATH}") != registration_raw:
        raise PermissionError("seed640_registration_blob_source_mismatch")
    associations = _github_json(f"repos/{REPOSITORY}/commits/{source_commit}/pulls")
    accepted = []
    for association in associations:
        number = association.get("number")
        if type(number) is not int:
            continue
        pull = _github_json(f"repos/{REPOSITORY}/pulls/{number}")
        base = pull.get("base", {})
        if (
            pull.get("number") != number
            or pull.get("state") != "closed"
            or not pull.get("merged_at")
            or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
            or base.get("ref") != "main"
            or base.get("repo", {}).get("full_name") != REPOSITORY
            or pull.get("merge_commit_sha") != source_commit
        ):
            continue
        base_commit = base.get("sha")
        if (
            not isinstance(base_commit, str)
            or _git(root, "rev-parse", "--verify", f"{base_commit}^{{commit}}")
            .decode()
            .strip()
            != base_commit
            or not _is_ancestor(root, base_commit, source_commit)
        ):
            continue
        try:
            base_registration = _git(root, "show", f"{base_commit}:{REGISTRATION_PATH}")
        except subprocess.CalledProcessError:
            base_registration = None
        if base_registration == registration_raw:
            continue
        for path, expected in registration["protocol_documents"].items():
            if path.startswith("/") or ".." in Path(path).parts:
                raise PermissionError("seed640_protocol_path_invalid")
            blob = _git(root, "show", f"{source_commit}:{path}")
            if hashlib.sha256(blob).hexdigest() != expected:
                raise PermissionError("seed640_protocol_blob_hash_mismatch")
        accepted.append(
            {
                "pull_number": number,
                "pr_url": pull.get("html_url"),
                "merge_commit": source_commit,
                "merged_at": pull["merged_at"],
                "merged_by": PROJECT_OWNER,
                "registration_sha256": hashlib.sha256(registration_raw).hexdigest(),
                "source_tree": _git(root, "rev-parse", f"{source_commit}^{{tree}}")
                .decode()
                .strip(),
                "registration_path": REGISTRATION_PATH,
            }
        )
    if len(accepted) != 1:
        raise PermissionError("seed640_unique_owner_merged_registration_pr_required")
    return accepted[0]


def validate_attempt(attempt_dir: Path, *, purpose: str) -> dict[str, Any]:
    """Bind one authorized attempt to its frozen source, worktree, and lifecycle."""
    from ml.alphazero_lite import experiment_lifecycle as lifecycle

    if purpose not in {"execute", "verify"}:
        raise ValueError("seed640_attempt_purpose_invalid")
    if attempt_dir.name != "attempt-0001":
        raise PermissionError("seed640_attempt_identity_not_authorized")
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest_path = attempt_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise PermissionError("seed640_lifecycle_manifest_missing_or_unsafe")
    manifest = json.loads(manifest_path.read_bytes())
    worktree = Path(manifest.get("worktree_path", "")).resolve(strict=True)
    if attempt_dir != worktree / ".experiment/runtime/attempts/attempt-0001":
        raise PermissionError("seed640_lifecycle_attempt_path_mismatch")
    registration, registration_path = lifecycle.load_worktree_registration(worktree)
    lifecycle._validate_experiment_worktree(worktree)
    if registration_path != REGISTRATION_PATH:
        raise PermissionError("seed640_lifecycle_registration_path_mismatch")
    source_commit = manifest.get("source_commit")
    current_commit = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_tree = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", f"{source_commit}^{{tree}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    registration_digest = hashlib.sha256(
        (worktree / registration_path).read_bytes()
    ).hexdigest()
    authorization = authorize_execution(worktree / registration_path, source_commit)
    from ml.alphazero_lite.seed640_exact_oracle_calibration import build_freeze_spec

    expected_spec = build_freeze_spec(worktree)
    expected_spec["configuration"]["registration_pr_authorization"] = authorization
    expected_environment = registration["execution_environment"]
    expected_runtime_versions = {
        "python": sys.version,
        "platform": platform.platform(),
        **expected_spec["runtime_versions"],
    }
    expected_resource_budget = {
        "expected_runtime_seconds": expected_spec["expected_runtime_seconds"],
        "wall_time_limit_seconds": expected_spec["wall_time_limit_seconds"],
        "minimum_free_disk_bytes": expected_spec["minimum_free_disk_bytes"],
        "additional_limits": expected_spec["additional_resource_limits"],
    }
    terminal_paths = [
        attempt_dir / f"{name}.json" for name in ("completed", "failed", "interrupted")
    ]
    terminal_records = [path for path in terminal_paths if path.is_file()]
    if (
        manifest.get("schema") != lifecycle.SCHEMA
        or manifest.get("status") != "frozen"
        or manifest.get("experiment_id") != EXPERIMENT_ID
        or manifest.get("attempt_id") != "attempt-0001"
        or manifest.get("registration_path") != registration_path
        or manifest.get("registration_sha256") != registration_digest
        or manifest.get("source_commit") != authorization["merge_commit"]
        or manifest.get("execution_source_identity") != authorization["source_tree"]
        or source_tree != authorization["source_tree"]
        or current_commit != source_commit
        or manifest.get("worktree_path") != str(worktree)
        or manifest.get("command") != expected_spec["command"]
        or manifest.get("configuration") != expected_spec["configuration"]
        or manifest.get("input_artifacts")
        != {
            str(Path(path).absolute()): digest
            for path, digest in registration["input_artifacts"].items()
        }
        or manifest.get("random_seeds") != registration["random_seeds"]
        or manifest.get("worker_count") != expected_spec["worker_count"]
        or manifest.get("device") != expected_spec["device"]
        or manifest.get("runtime_versions") != expected_runtime_versions
        or manifest.get("environment") != expected_environment
        or manifest.get("resource_budget") != expected_resource_budget
        or manifest.get("output_paths") != expected_spec["outputs"]
        or manifest.get("publication_outputs") != expected_spec["publication_outputs"]
    ):
        raise PermissionError("seed640_attempt_freeze_binding_invalid")

    started_path = attempt_dir / "started.json"
    if started_path.is_symlink() or not started_path.is_file():
        raise PermissionError("seed640_lifecycle_start_receipt_missing")
    started = json.loads(started_path.read_bytes())
    if (
        not isinstance(started.get("started_at"), str)
        or type(started.get("monotonic_ns")) is not int
        or started["monotonic_ns"] <= 0
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
    ):
        raise PermissionError("seed640_lifecycle_start_receipt_invalid")
    started_sha256 = hashlib.sha256(started_path.read_bytes()).hexdigest()

    dirty = subprocess.run(
        ["git", "-C", str(worktree), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise PermissionError("seed640_source_worktree_dirty")

    lifecycle_result = None
    if purpose == "execute":
        if terminal_records:
            raise PermissionError("seed640_attempt_already_terminal")
    else:
        completed = attempt_dir / "completed.json"
        if len(terminal_records) != 1 or terminal_records[0] != completed:
            raise PermissionError("seed640_successful_terminal_attempt_required")
        lifecycle_result = lifecycle.verify_attempt(attempt_dir)
        if lifecycle_result.get("status") != "completed":
            raise PermissionError("seed640_lifecycle_completion_not_verified")
    execution_binding = {
        "registration_pr_authorization": authorization,
        "experiment_id": EXPERIMENT_ID,
        "attempt_id": "attempt-0001",
        "registration_path": registration_path,
        "registration_sha256": registration_digest,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "worktree_path": str(worktree),
        "lifecycle_start_receipt_sha256": started_sha256,
        "lifecycle_start_receipt": started,
    }
    return {
        "manifest": manifest,
        "authorization": authorization,
        "execution_binding": execution_binding,
        "lifecycle_verification": lifecycle_result,
    }
