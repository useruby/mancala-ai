"""Owner-merge authorization for Seed 640 calibration execution."""

from __future__ import annotations

import hashlib
import json
import subprocess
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
        budgets.get("wall_time_limit_seconds") != 86_400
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
        or population.get("preparation_readiness_sha256")
        != "87b91f91f937e80698b78a9ca1840de63cf83ba18b4568231c156584129084a9"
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
        if (
            pull.get("state") != "closed"
            or not pull.get("merged_at")
            or pull.get("merged_by", {}).get("login") != PROJECT_OWNER
            or pull.get("base", {}).get("ref") != "main"
            or pull.get("base", {}).get("repo", {}).get("full_name") != REPOSITORY
            or pull.get("merge_commit_sha") != source_commit
        ):
            continue
        for path, expected in registration["protocol_documents"].items():
            blob = _git(root, "show", f"{source_commit}:{path}")
            if hashlib.sha256(blob).hexdigest() != expected:
                raise PermissionError("seed640_protocol_blob_hash_mismatch")
        accepted.append(
            {
                "pull_number": number,
                "merge_commit": source_commit,
                "merged_at": pull["merged_at"],
                "merged_by": PROJECT_OWNER,
                "registration_sha256": hashlib.sha256(registration_raw).hexdigest(),
            }
        )
    if len(accepted) != 1:
        raise PermissionError("seed640_unique_owner_merged_registration_pr_required")
    return accepted[0]
