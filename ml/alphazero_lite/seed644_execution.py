"""Owner-authorized lifecycle command for the Seed 644 retrospective analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from typing import Any, Iterator


REGISTRATION_PATH = Path(
    "docs/experiments/seed644-retrospective-value-function-quality/registration.json"
)
EXPECTED_SCOPE = (
    "After owner merge only, authenticate and analyze the exactly 512 frozen Seed 636 roots "
    "using existing Seed 643 recovery-0002 A/B/C recorded expansion values and Seed 641 exact "
    "root labels; run the registered paired MAE and secondary descriptive analyses, unchanged "
    "64-state high-TV summary, 12 fixed exploratory B/C divergence cases, and only fully "
    "eligible exact-key-matched leaf analysis. No new inference, replay, solver/oracle query, "
    "MCTS, self-play, training, evaluation games, cohort changes, or promotion."
)
OUTPUT_NAMES = (
    "analysis.json",
    "per-state-results.jsonl",
    "bootstrap-replicates.jsonl",
    "execution-receipt.json",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("xb") as stream:
        stream.write(
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        stream.flush()
        os.fsync(stream.fileno())


def _write_jsonl(path: Path, rows: Iterator[dict[str, Any]]) -> None:
    with path.open("xb") as stream:
        for row in rows:
            stream.write(
                (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode(
                    "utf-8"
                )
            )
        stream.flush()
        os.fsync(stream.fileno())


def _directory_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _apply_resource_limits(registration: dict[str, Any], worktree: Path) -> None:
    budgets = registration["resource_budgets"]
    free = shutil.disk_usage(worktree).free
    if free < budgets["minimum_free_disk_bytes"]:
        raise OSError("seed644_minimum_free_disk_preflight_failed")
    cpu_seconds = budgets["cpu_time_limit_seconds"]
    # This is an RLIMIT_AS virtual-address-space ceiling, not an RSS ceiling.
    address_space = budgets["address_space_limit_bytes"]
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))


def _validate_lifecycle_invocation(
    repository_root: Path,
    attempt_dir: Path,
    registration: dict[str, Any],
    source_commit: str,
    registration_pr_number: int,
    scratch_root: Path,
    synthetic_fixture: Path | None,
) -> None:
    """Require the shared frozen attempt envelope before domain processing."""
    attempt_dir = attempt_dir.resolve(strict=True)
    manifest_path = attempt_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    expected_attempt_root = (
        repository_root / ".experiment" / "runtime" / "attempts" / attempt_dir.name
    ).resolve(strict=True)
    expected_outputs = set(OUTPUT_NAMES)
    budgets = registration["resource_budgets"]
    expected_command = [
        sys.executable,
        "-m",
        "ml.alphazero_lite.seed644_execution",
        "--repo",
        str(repository_root),
        "--attempt-dir",
        str(attempt_dir),
        "--source-commit",
        source_commit,
        "--registration-pr-number",
        str(registration_pr_number),
        "--scratch-root",
        str(scratch_root),
    ]
    if synthetic_fixture is not None:
        expected_command.extend(["--synthetic-fixture", str(synthetic_fixture)])
    additional_limits = manifest.get("resource_budget", {}).get("additional_limits", {})
    if (
        attempt_dir != expected_attempt_root
        or attempt_dir.name != "attempt-0001"
        or manifest.get("schema") != "mancala-experiment-attempt-v1"
        or manifest.get("status") != "frozen"
        or manifest.get("experiment_id") != registration["experiment_id"]
        or manifest.get("source_commit") != source_commit
        or manifest.get("worktree_path") != str(repository_root)
        or manifest.get("command") != expected_command
        or manifest.get("input_artifacts") != registration["input_artifacts"]
        or manifest.get("random_seeds") != registration["random_seeds"]
        or manifest.get("worker_count") != 1
        or set(manifest.get("output_paths", [])) != expected_outputs
        or set(manifest.get("publication_outputs", []))
        != {"analysis.json", "execution-receipt.json"}
        or manifest.get("configuration")
        != {
            "execution_scope": EXPECTED_SCOPE,
            "synthetic_fixture": synthetic_fixture is not None,
        }
        or manifest.get("resource_budget", {}).get("wall_time_limit_seconds")
        != budgets["wall_time_limit_seconds"]
        or manifest.get("resource_budget", {}).get("minimum_free_disk_bytes")
        != budgets["minimum_free_disk_bytes"]
        or additional_limits.get("cpu_time_seconds")
        != budgets["cpu_time_limit_seconds"]
        or additional_limits.get("address_space_bytes")
        != budgets["address_space_limit_bytes"]
        or additional_limits.get("output_storage_bytes")
        != budgets["output_storage_limit_bytes"]
        or additional_limits.get("scratch_storage_bytes")
        != budgets["scratch_storage_limit_bytes"]
        or not (attempt_dir / "started.json").is_file()
        or not (attempt_dir / "stdout.log").is_file()
        or not (attempt_dir / "stderr.log").is_file()
        or any(
            (attempt_dir / name).exists()
            for name in ("completed.json", "failed.json", "interrupted.json")
        )
    ):
        raise PermissionError("seed644_lifecycle_frozen_attempt_binding_invalid")


def _jsonl_rows(raw: bytes) -> Iterator[dict[str, Any]]:
    start = 0
    while start < len(raw):
        end = raw.find(b"\n", start)
        if end < 0:
            end = len(raw)
        line = raw[start:end]
        start = end + 1
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("seed644_input_jsonl_row_not_object")
        yield row


def _outcome(best_margin: int) -> int:
    return 1 if best_margin > 0 else -1 if best_margin < 0 else 0


def _build_root_rows(
    search_raw: bytes,
    expansions_raw: bytes,
    exact_rows: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]
]:
    exact_by_index = {int(row["population_index"]): row for row in exact_rows}
    searches: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _jsonl_rows(search_raw):
        key = (row["state_id"], row["arm"])
        if key in searches:
            raise ValueError("seed644_duplicate_search_row")
        searches[key] = row
    root_values: dict[tuple[str, str], dict[str, Any]] = {}
    leaf_events: list[dict[str, Any]] = []
    for event in _jsonl_rows(expansions_raw):
        if event.get("arm") not in {"A", "B", "C"}:
            continue
        if event.get("expansion_index") == 0:
            key = (event["state_id"], event["arm"])
            if key in root_values:
                raise ValueError("seed644_duplicate_root_expansion")
            root_values[key] = event
        elif event["arm"] in {"B", "C"}:
            leaf_events.append(event)

    rows = []
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    for population_index in range(512):
        label = exact_by_index[population_index]
        state_id = label["canonical_identity"]
        a = root_values.get((state_id, "A"))
        b = root_values.get((state_id, "B"))
        c = root_values.get((state_id, "C"))
        search_a = searches.get((state_id, "A"))
        if any(value is None for value in (a, b, c, search_a)):
            raise ValueError("seed644_missing_paired_root_evidence")
        if (
            search_a.get("population_index") != population_index
            or search_a.get("canonical_identity") != label["canonical_identity"]
            or search_a.get("production_float32_identity")
            != label["production_float32_identity"]
            or a["state"] != label["state"]
            or b["state"] != label["state"]
            or c["state"] != label["state"]
            or set(label["action_margins"])
            != {str(action) for action in search_a["legal_actions"]}
        ):
            raise ValueError("seed644_exact_root_join_identity_mismatch")
        best_margin = int(label["best_margin"])
        row = {
            "state_id": state_id,
            "population_index": population_index,
            "canonical_identity": label["canonical_identity"],
            "production_float32_identity": label["production_float32_identity"],
            "stone_bin": int(search_a["stone_bin"]),
            "opening_cluster_id": str(search_a["opening_identity"]),
            "exact_outcome": _outcome(best_margin),
            "best_exact_margin": best_margin,
            "exact_action_margins": label["action_margins"],
            "optimal_actions": label["optimal_actions"],
            "b512_prediction": float(a["value"]),
            "s615_prediction": float(b["value"]),
            "c_b512_routing_prediction": float(c["value"]),
            "c_vs_a_absolute_routing_difference": abs(
                float(c["value"]) - float(a["value"])
            ),
        }
        rows.append(row)
        identities[
            (label["canonical_identity"], label["production_float32_identity"])
        ] = {
            "exact_outcome": row["exact_outcome"],
            "player_perspective": "side_to_move",
        }
    return rows, identities, leaf_events


def _terminal_leaf_traces(raw: bytes) -> list[dict[str, Any]]:
    return [
        row
        for row in _jsonl_rows(raw)
        if row.get("arm") in {"B", "C"} and row.get("terminal_leaf") is True
    ]


def _write_analysis(
    output_dir: Path,
    rows: list[dict[str, Any]],
    high_tv_ids: set[str],
    divergent_ids: set[str],
    analysis: dict[str, Any],
    leaf_analysis: dict[str, Any],
    input_binding: dict[str, Any],
    authorization: dict[str, Any] | None,
    *,
    synthetic: bool,
    execution_telemetry: dict[str, Any] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_samples = analysis["opening_cluster_bootstrap"].pop("replicate_estimates")
    report = {
        "schema": "seed644-value-function-quality-results-v1",
        "experiment_id": "seed644-retrospective-value-function-quality",
        "synthetic": synthetic,
        "analysis": analysis,
        "conditional_leaf_analysis": leaf_analysis,
        "input_binding": input_binding,
        "registration_pr_authorization": authorization,
        "high_tv_state_ids_sha256": hashlib.sha256(
            "\n".join(sorted(high_tv_ids)).encode("utf-8")
        ).hexdigest(),
        "bc_divergent_state_ids_sha256": hashlib.sha256(
            "\n".join(sorted(divergent_ids)).encode("utf-8")
        ).hexdigest(),
        "prohibited_workloads_performed": [],
    }
    _write_json(output_dir / "analysis.json", report)
    _write_jsonl(output_dir / "per-state-results.jsonl", iter(rows))
    _write_jsonl(
        output_dir / "bootstrap-replicates.jsonl",
        iter(
            {"replicate_index": index, "estimate": value}
            for index, value in enumerate(bootstrap_samples)
        ),
    )
    output_bytes = _directory_bytes(output_dir)
    if output_bytes > 1_073_741_824:
        raise OSError("seed644_output_storage_limit_exceeded")
    _write_json(
        output_dir / "execution-receipt.json",
        {
            "schema": "seed644-diagnostic-execution-receipt-v1",
            "synthetic": synthetic,
            "output_bytes_before_receipt": output_bytes,
            "output_storage_limit_bytes": 1_073_741_824,
            "maximum_scratch_storage_bytes": 17_179_869_184,
            "telemetry": execution_telemetry or {},
            "resource_limits": {
                "wall_seconds": 3600,
                "cpu_seconds": 1800,
                "address_space_limit_bytes": 8_589_934_592,
                "memory_limit_mechanism": "RLIMIT_AS; virtual address space, not RSS",
                "worker_count": 1,
            },
        },
    )
    if _directory_bytes(output_dir) > 1_073_741_824:
        raise OSError("seed644_output_storage_limit_exceeded")


def run_production(args: argparse.Namespace) -> int:
    from ml.alphazero_lite import experiment_lifecycle
    from ml.alphazero_lite.seed644_readiness import (
        authenticate_diagnostic_inputs,
    )
    from ml.alphazero_lite.seed644_value_function_quality import (
        analyze_paired_exact_labeled_leaves,
        analyze_root_cohort,
    )

    repository_root = args.repo.resolve(strict=True)
    registration_path = repository_root / REGISTRATION_PATH
    registration = json.loads(registration_path.read_bytes())
    source_commit = experiment_lifecycle._git(repository_root, "rev-parse", "HEAD")
    if source_commit != args.source_commit:
        raise PermissionError("seed644_execution_source_commit_mismatch")
    authorization = experiment_lifecycle.authorize_owner_merged_pr(
        repository_root,
        pull_number=args.registration_pr_number,
        source_commit=args.source_commit,
        registration_path=REGISTRATION_PATH.as_posix(),
        registration=registration,
        expected_scope=EXPECTED_SCOPE,
    )
    _validate_lifecycle_invocation(
        repository_root,
        args.attempt_dir,
        registration,
        args.source_commit,
        args.registration_pr_number,
        args.scratch_root,
        args.synthetic_fixture,
    )
    _apply_resource_limits(registration, repository_root)
    started = time.monotonic()
    children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    scratch_root = args.scratch_root.absolute()
    bundle = authenticate_diagnostic_inputs(
        repository_root,
        scratch_root,
        synthetic_fixture_path=args.synthetic_fixture,
    )
    authenticated = bundle["authenticated"]
    rows, exact_identity_map, leaf_events = _build_root_rows(
        authenticated["search_members"]["search-records.jsonl"],
        authenticated["search_members"]["network-expansions.jsonl"],
        bundle["exact_rows"],
    )
    root_analysis = analyze_root_cohort(
        rows,
        high_tv_state_ids=bundle["high_tv_ids"],
        divergent_bc_state_ids=bundle["divergent_ids"],
    )
    for row in rows:
        row["seed639_high_tv"] = row["state_id"] in bundle["high_tv_ids"]
        row["bc_action_divergent"] = row["state_id"] in bundle["divergent_ids"]
    terminal_traces = _terminal_leaf_traces(
        authenticated["search_members"]["simulation-traces.jsonl"]
    )
    leaf_analysis = analyze_paired_exact_labeled_leaves(
        leaf_events, terminal_traces, exact_identity_map
    )
    binding = {
        "synthetic_input_fixture": args.synthetic_fixture is not None,
        "inherited_registered_input_count": authenticated["registered_input_count"],
        "historical_protocol_binding": bundle["readiness"][
            "historical_protocol_binding"
        ],
        "recovery_archive_member_count": bundle["readiness"][
            "recovery_archive_member_count"
        ],
        "resource_preflight": bundle["readiness"]["resource_preflight"],
        "root_prediction_coverage": bundle["readiness"]["root_prediction_coverage"],
        "exact_label_coverage": bundle["readiness"]["exact_label_coverage"],
        "training_lineage": bundle["readiness"]["training_lineage"],
        "historical_value_semantics": bundle["readiness"]["historical_value_semantics"],
        "input_fallback_used": False,
    }
    elapsed = time.monotonic() - started
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    _write_analysis(
        args.attempt_dir.absolute(),
        rows,
        bundle["high_tv_ids"],
        bundle["divergent_ids"],
        root_analysis,
        leaf_analysis,
        binding,
        authorization,
        synthetic=args.synthetic_fixture is not None,
        execution_telemetry={
            "wall_seconds": elapsed,
            "user_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
            "system_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "address_space_limit_bytes": registration["resource_budgets"][
                "address_space_limit_bytes"
            ],
            "memory_limit_mechanism": "RLIMIT_AS; virtual address space, not RSS",
            "child_cpu_user_seconds": children_after.ru_utime
            - children_before.ru_utime,
            "child_cpu_system_seconds": children_after.ru_stime
            - children_before.ru_stime,
            "child_max_rss_platform_units": children_after.ru_maxrss,
            "child_max_rss_scope": "process child high-water; not attempt-specific",
            "scratch_bytes_before_cleanup": _directory_bytes(scratch_root),
            "minimum_free_disk_bytes": registration["resource_budgets"][
                "minimum_free_disk_bytes"
            ],
            "scratch_storage_limit_bytes": registration["resource_budgets"][
                "scratch_storage_limit_bytes"
            ],
            "output_storage_limit_bytes": registration["resource_budgets"][
                "output_storage_limit_bytes"
            ],
        },
    )
    if elapsed > registration["resource_budgets"]["wall_time_limit_seconds"]:
        raise TimeoutError("seed644_wall_time_limit_exceeded")
    if (
        _directory_bytes(scratch_root)
        > registration["resource_budgets"]["scratch_storage_limit_bytes"]
    ):
        raise OSError("seed644_scratch_storage_limit_exceeded")
    shutil.rmtree(scratch_root)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--registration-pr-number", type=int)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--synthetic-fixture", type=Path)
    args = parser.parse_args()
    if (
        not args.source_commit
        or args.registration_pr_number is None
        or args.scratch_root is None
    ):
        parser.error(
            "production mode requires source commit, registration PR, and scratch root"
        )
    return run_production(args)


if __name__ == "__main__":
    raise SystemExit(main())
