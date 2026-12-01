"""Independent physical-copy verifier for the Seed 642 read-only diagnostic."""

from __future__ import annotations

import hashlib
import json
import math
import random
import resource
import shutil
import signal
import numpy as np
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.self_play import encode_state
from ml.alphazero_lite.seed642_authorization import validate_attempt
from ml.alphazero_lite.seed642_raw_policy_exact_quality import (
    ANALYSIS_SEED,
    BOOTSTRAP_REPLICATES,
    METRICS,
    authenticate_accepted_receipts,
    authenticate_registered_inputs,
    registered_input_path,
)

WALL_LIMIT_SECONDS = 3600
CPU_LIMIT_SECONDS = 3600
MEMORY_LIMIT_BYTES = 4_294_967_296
STORAGE_LIMIT_BYTES = 1_073_741_824
MIN_FREE_DISK_BYTES = 2_147_483_648


def _record_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in rows
    )


def _process_peak_rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("seed642_verifier_peak_rss_missing")


def _validate_verifier_resource_measurements(
    elapsed_seconds: float, cpu_seconds: float, peak_rss_bytes: int
) -> None:
    if (
        not math.isfinite(elapsed_seconds)
        or not math.isfinite(cpu_seconds)
        or elapsed_seconds > WALL_LIMIT_SECONDS
        or cpu_seconds > CPU_LIMIT_SECONDS
        or peak_rss_bytes > MEMORY_LIMIT_BYTES
    ):
        raise RuntimeError("seed642_independent_verification_resource_limit_exceeded")


def _soft_limit(current: int, maximum: int) -> int:
    """Clamp soft limits correctly when the platform reports RLIM_INFINITY as -1."""
    if current == resource.RLIM_INFINITY or current < 0:
        return maximum
    return min(current, maximum)


def _check_equal(expected: Any, actual: Any, path: str = "root") -> None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected) != set(actual):
            raise ValueError(f"seed642_independent_dict_keys_mismatch:{path}")
        for key in expected:
            _check_equal(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise ValueError(f"seed642_independent_list_length_mismatch:{path}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _check_equal(left, right, f"{path}[{index}]")
    elif type(expected) in {int, float} and type(actual) in {int, float}:
        if not math.isclose(
            float(expected), float(actual), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(
                f"seed642_independent_numeric_mismatch:{path}:{expected}:{actual}"
            )
    elif type(expected) in {int, float} or type(actual) in {int, float}:
        raise ValueError(f"seed642_independent_numeric_type_mismatch:{path}")
    elif expected != actual:
        raise ValueError(f"seed642_independent_value_mismatch:{path}")


def _population_join(
    population: list[dict[str, Any]],
    policies: list[dict[str, Any]],
    exact_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Independent keyed reconstruction; does not call the execution joiner."""
    if any(len(rows) != 512 for rows in (population, policies, exact_rows)):
        raise ValueError("seed642_independent_source_count_invalid")
    policy_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    exact_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    seen_canonical: set[str] = set()
    seen_encoded: set[str] = set()
    for index, source in enumerate(population):
        canonical = hashlib.sha256(
            json.dumps(
                source["state"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        ).hexdigest()
        encoded = hashlib.sha256(
            np.asarray(
                encode_state(source["state"], input_encoding="kalah_v3"), dtype="<f4"
            ).tobytes()
        ).hexdigest()
        if canonical != source.get("canonical_identity") or encoded != source.get(
            "production_float32_identity"
        ):
            raise ValueError(f"seed642_independent_population_hash_mismatch:{index}")
        if canonical in seen_canonical or encoded in seen_encoded:
            raise ValueError(f"seed642_independent_population_duplicate:{index}")
        seen_canonical.add(canonical)
        seen_encoded.add(encoded)
        legal = [
            int(move) for move in KalahGame.from_state(source["state"]).possible_moves()
        ]
        if legal != source.get("legal_actions"):
            raise ValueError(
                f"seed642_independent_population_legality_mismatch:{index}"
            )

    def index_records(
        records: list[dict[str, Any]], label: str
    ) -> dict[tuple[str, str, int], dict[str, Any]]:
        mapped = {}
        for row in records:
            key = (
                row.get("canonical_identity"),
                row.get("production_float32_identity"),
                row.get("population_index"),
            )
            if (
                not isinstance(key[0], str)
                or not isinstance(key[1], str)
                or type(key[2]) is not int
                or key in mapped
            ):
                raise ValueError(f"seed642_independent_{label}_identity_invalid")
            mapped[key] = row
        return mapped

    policy_map = index_records(policies, "policy")
    exact_map = index_records(exact_rows, "exact")
    expected_keys = {
        (row["canonical_identity"], row["production_float32_identity"], index)
        for index, row in enumerate(population)
    }
    if set(policy_map) != expected_keys or set(exact_map) != expected_keys:
        raise ValueError("seed642_independent_join_coverage_mismatch")

    result = []
    wdl_rank = {"loss": 0, "draw": 1, "win": 2}
    for index, source in enumerate(population):
        identity = (
            source["canonical_identity"],
            source["production_float32_identity"],
            index,
        )
        policy_record, exact_record = policy_map[identity], exact_map[identity]
        legal = [int(a) for a in source["legal_actions"]]
        for record in (policy_record, exact_record):
            if (
                record.get("state") != source["state"]
                or record.get("legal_actions") != legal
                or any(
                    record.get(field) != source.get(field)
                    for field in (
                        "active_pit_stones",
                        "opening_identity",
                        "opening_index",
                        "game_id",
                        "continuation_ply",
                    )
                )
                or record.get("side_to_move") != source["state"].get("current_player")
            ):
                raise ValueError(f"seed642_independent_source_binding_mismatch:{index}")
        margins = exact_record.get("action_margins", {})
        if set(margins) != {str(action) for action in legal} or any(
            type(x) is not int for x in margins.values()
        ):
            raise ValueError(f"seed642_independent_margin_coverage_mismatch:{index}")
        optimum = max(margins.values())
        optimal = sorted(
            int(action) for action, margin in margins.items() if margin == optimum
        )
        regrets = {str(action): optimum - margins[str(action)] for action in legal}
        classes = {
            str(action): "win"
            if margins[str(action)] > 0
            else "draw"
            if margins[str(action)] == 0
            else "loss"
            for action in legal
        }
        if (
            exact_record.get("best_margin") != optimum
            or exact_record.get("optimal_actions") != optimal
            or exact_record.get("action_regrets") != regrets
            or exact_record.get("action_wdl") != classes
        ):
            raise ValueError(f"seed642_independent_exact_labels_invalid:{index}")
        metrics_by_model = {}
        tops = {}
        for model in ("B512", "S615"):
            probabilities = policy_record.get(f"{model}_legal_probabilities")
            if not isinstance(probabilities, list) or len(probabilities) != 6:
                raise ValueError(
                    f"seed642_independent_policy_vector_invalid:{index}:{model}"
                )
            if any(
                type(p) not in {int, float} or not math.isfinite(float(p)) or p < 0
                for p in probabilities
            ):
                raise ValueError(
                    f"seed642_independent_probability_invalid:{index}:{model}"
                )
            if any(probabilities[a] != 0 for a in set(range(6)) - set(legal)):
                raise ValueError(
                    f"seed642_independent_illegal_probability_mass:{index}:{model}"
                )
            if not math.isclose(
                sum(probabilities[a] for a in legal), 1.0, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"seed642_independent_policy_not_normalized:{index}:{model}"
                )
            top = max(legal, key=lambda a: (probabilities[a], -a))
            if policy_record.get(f"{model}_top_action") != top:
                raise ValueError(
                    f"seed642_independent_top_action_mismatch:{index}:{model}"
                )
            tops[model] = top
            best_class = "win" if optimum > 0 else "draw" if optimum == 0 else "loss"
            worse = [
                a for a in legal if wdl_rank[classes[str(a)]] < wdl_rank[best_class]
            ]
            metrics_by_model[model] = {
                "raw_prior_top_action_exact_optimality_rate": float(top in optimal),
                "exact_optimal_action_probability_mass": sum(
                    probabilities[a] for a in optimal
                ),
                "top_prior_action_exact_regret": regrets[str(top)],
                "policy_weighted_expected_regret": sum(
                    probabilities[a] * regrets[str(a)] for a in legal
                ),
                "top_prior_action_wdl_inferior_rate": float(top in worse),
                "wdl_inferior_action_probability_mass": sum(
                    probabilities[a] for a in worse
                ),
                "top_prior_action_wdl_class": classes[str(top)],
            }
        result.append(
            {
                "population_index": index,
                "canonical_identity": identity[0],
                "production_float32_identity": identity[1],
                "active_pit_stones": source["active_pit_stones"],
                "opening_identity": source["opening_identity"],
                "opening_index": source["opening_index"],
                "game_id": source["game_id"],
                "continuation_ply": source["continuation_ply"],
                "state": source["state"],
                "legal_actions": legal,
                "optimal_actions": optimal,
                "action_margins": margins,
                "action_regrets": regrets,
                "action_wdl": classes,
                "metrics": metrics_by_model,
                "B512_top_action": tops["B512"],
                "S615_top_action": tops["S615"],
            }
        )
        if policy_record.get("top_action_disagreement") != (
            tops["B512"] != tops["S615"]
        ):
            raise ValueError(f"seed642_independent_disagreement_flag_mismatch:{index}")
    if sum(len(row["legal_actions"]) for row in result) != 2003:
        raise ValueError("seed642_independent_legal_action_total_invalid")
    return result


def _aggregates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[row["active_pit_stones"]].append(row)
    if set(buckets) != {17, 18, 19, 20, 21}:
        raise ValueError("seed642_independent_stone_bins_missing")
    by_bin: dict[str, Any] = {}
    pooled = {m: {metric: 0.0 for metric in METRICS} for m in ("B512", "S615")}
    per_bin_delta: dict[str, dict[str, float]] = {}
    for stone_bin, states in sorted(buckets.items()):
        by_bin[str(stone_bin)] = {
            "state_count": len(states),
            "models": {m: {} for m in ("B512", "S615")},
        }
        per_bin_delta[str(stone_bin)] = {}
        for model in ("B512", "S615"):
            for metric in METRICS:
                mean = sum(state["metrics"][model][metric] for state in states) / len(
                    states
                )
                by_bin[str(stone_bin)]["models"][model][metric] = mean
                pooled[model][metric] += mean * len(states)
        for metric in METRICS:
            per_bin_delta[str(stone_bin)][metric] = sum(
                state["metrics"]["S615"][metric] - state["metrics"]["B512"][metric]
                for state in states
            ) / len(states)
    pooled = {
        model: {metric: value / len(rows) for metric, value in metrics.items()}
        for model, metrics in pooled.items()
    }
    raw_delta = {
        metric: sum(
            row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
            for row in rows
        )
        / len(rows)
        for metric in METRICS
    }
    standardized = {
        model: {
            metric: sum(by_bin[str(b)]["models"][model][metric] for b in range(17, 22))
            / 5
            for metric in METRICS
        }
        for model in ("B512", "S615")
    }
    standardized_delta = {
        metric: sum(per_bin_delta[str(b)][metric] for b in range(17, 22)) / 5
        for metric in METRICS
    }
    return {
        "state_count": len(rows),
        "raw_pooled": {"models": pooled, "S615_minus_B512": raw_delta},
        "by_stone_bin": by_bin,
        "by_stone_bin_S615_minus_B512": per_bin_delta,
        "fixed_one_fifth_standardized": {
            "models": standardized,
            "S615_minus_B512": standardized_delta,
        },
        "state_by_canonical_identity": {row["canonical_identity"]: row for row in rows},
    }


def _disagreements(rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in rows if row["B512_top_action"] != row["S615_top_action"]]
    regret = {"improved": 0, "worsened": 0, "unchanged": 0}
    wdl = {"improved": 0, "worsened": 0, "unchanged": 0}
    transitions = {"into_exact_optimal_set": 0, "out_of_exact_optimal_set": 0}
    order = {"loss": 0, "draw": 1, "win": 2}
    for row in selected:
        b, s = row["metrics"]["B512"], row["metrics"]["S615"]
        br, sr = b["top_prior_action_exact_regret"], s["top_prior_action_exact_regret"]
        regret["improved" if sr < br else "worsened" if sr > br else "unchanged"] += 1
        bc, sc = (
            order[b["top_prior_action_wdl_class"]],
            order[s["top_prior_action_wdl_class"]],
        )
        wdl["improved" if sc > bc else "worsened" if sc < bc else "unchanged"] += 1
        bopt = b["raw_prior_top_action_exact_optimality_rate"] == 1
        sopt = s["raw_prior_top_action_exact_optimality_rate"] == 1
        transitions["into_exact_optimal_set"] += int(not bopt and sopt)
        transitions["out_of_exact_optimal_set"] += int(bopt and not sopt)
    return {
        "count": len(selected),
        "exact_regret": regret,
        "wdl_class": wdl,
        "optimal_set_transitions": transitions,
    }


def _bootstrap(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["opening_identity"]].append(row)
    clusters = list(groups.values())
    rng = random.Random(ANALYSIS_SEED)
    draws = {metric: [] for metric in METRICS}
    rejected = 0
    attempts = 0
    while len(next(iter(draws.values()))) < BOOTSTRAP_REPLICATES:
        attempts += 1
        if attempts > BOOTSTRAP_REPLICATES * 100:
            raise ValueError("seed642_independent_bootstrap_coverage_failure")
        sample = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        counts: dict[int, list[float]] = {stone_bin: [] for stone_bin in range(17, 22)}
        for cluster in sample:
            for row in cluster:
                counts[row["active_pit_stones"]].extend(
                    [
                        row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
                        for metric in METRICS
                    ]
                )
        if any(not counts[stone_bin] for stone_bin in range(17, 22)):
            rejected += 1
            continue
        for position, metric in enumerate(METRICS):
            bin_means = []
            for stone_bin in range(17, 22):
                bin_means.append(
                    sum(
                        row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
                        for cluster in sample
                        for row in cluster
                        if row["active_pit_stones"] == stone_bin
                    )
                    / (len(counts[stone_bin]) / len(METRICS))
                )
            draws[metric].append(sum(bin_means) / 5)

    def percentile(values: list[float], fraction: float) -> float:
        ordered = sorted(values)
        point = fraction * (len(ordered) - 1)
        lo, hi = math.floor(point), math.ceil(point)
        return ordered[lo] * (hi - point) + ordered[hi] * (point - lo)

    return {
        "method": "Seed 623 opening-cluster bootstrap; clusters resampled intact",
        "replicates": BOOTSTRAP_REPLICATES,
        "analysis_seed": ANALYSIS_SEED,
        "valid_replicates": BOOTSTRAP_REPLICATES,
        "rejected_draws_missing_one_or_more_stone_bins": rejected,
        "percentile_method": "linear interpolation at p*(n-1) (Type 7)",
        "opening_clusters": len(clusters),
        "largest_cluster_states": max(map(len, clusters)),
        "interpretation": "descriptive stability intervals, not confidence intervals",
        "S615_minus_B512_fixed_one_fifth_standardized": {
            metric: {
                "lower_2_5_percentile": percentile(values, 0.025),
                "upper_97_5_percentile": percentile(values, 0.975),
            }
            for metric, values in draws.items()
        },
    }


def _finite_measurement(value: Any, label: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"seed642_resource_measurement_invalid:{label}")
    return float(value)


def _validate_primary_resources(
    attempt_dir: Path,
    registration: dict[str, Any],
    execution_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Independently recompute artifact sizes and validate worker/lifecycle readings."""
    budgets = registration["resource_budgets"]
    terminal = json.loads((attempt_dir / "completed.json").read_bytes())
    domain = execution_receipt.get("domain_resource_usage", {})
    wall = _finite_measurement(domain.get("elapsed_seconds"), "worker_elapsed")
    cpu = _finite_measurement(domain.get("cpu_seconds"), "worker_cpu")
    rss = _finite_measurement(domain.get("peak_rss_bytes"), "worker_peak_rss")
    primary_storage = _finite_measurement(
        domain.get("declared_primary_output_storage_bytes"),
        "worker_primary_output_storage",
    )
    declared_storage = _finite_measurement(
        execution_receipt.get("declared_output_storage_bytes"),
        "worker_attempt_output_storage",
    )
    if domain.get("measurement_scope") != (
        "worker process plus child CPU; three primary outputs; final receipt serialization excluded"
    ):
        raise ValueError("seed642_worker_resource_measurement_scope_invalid")
    expected_primary_storage = sum(
        (attempt_dir / name).stat().st_size
        for name in ("authentication.json", "joined-results.jsonl", "results.json")
    )
    output_storage = sum(
        (attempt_dir / name).stat().st_size
        for name in (
            "authentication.json",
            "joined-results.jsonl",
            "results.json",
            "execution-receipt.json",
        )
    )
    attempt_storage = sum(
        path.stat().st_size for path in attempt_dir.rglob("*") if path.is_file()
    )
    if (
        primary_storage != expected_primary_storage
        or declared_storage != output_storage
        or output_storage > budgets["output_and_temporary_storage_limit_bytes"]
        or attempt_storage > budgets["output_and_temporary_storage_limit_bytes"]
    ):
        raise ValueError("seed642_independent_output_storage_measurement_mismatch")

    lifecycle_elapsed = _finite_measurement(
        terminal.get("elapsed_seconds"), "lifecycle_elapsed"
    )
    lifecycle_usage = terminal.get("resource_usage_delta", {})
    lifecycle_cpu = _finite_measurement(
        lifecycle_usage.get("user_cpu_seconds"), "lifecycle_user_cpu"
    ) + _finite_measurement(
        lifecycle_usage.get("system_cpu_seconds"), "lifecycle_system_cpu"
    )
    lifecycle_rss_units = _finite_measurement(
        lifecycle_usage.get("max_rss_platform_units"), "lifecycle_max_rss_units"
    )
    if lifecycle_usage.get("max_rss_scope") != (
        "supervisor_children_high_water_including_prior_children"
    ):
        raise ValueError("seed642_lifecycle_rss_scope_invalid")
    lifecycle_rss_bytes = lifecycle_rss_units * 1024
    free_disk = terminal.get("free_disk_bytes_before")
    if (
        terminal.get("status") != "completed"
        or terminal.get("exit_status") != 0
        or type(free_disk) is not int
        or free_disk < budgets["minimum_free_disk_bytes"]
        or lifecycle_elapsed > budgets["wall_time_limit_seconds"]
        or wall > budgets["wall_time_limit_seconds"]
        or lifecycle_elapsed + 1e-6 < wall
        or lifecycle_cpu > budgets["cpu_time_limit_seconds"]
        or cpu > budgets["cpu_time_limit_seconds"]
        or lifecycle_rss_bytes > budgets["process_rss_limit_bytes"]
        or rss > budgets["process_rss_limit_bytes"]
    ):
        raise ValueError("seed642_registered_execution_resource_limit_failed")
    return {
        "worker_elapsed_seconds": wall,
        "lifecycle_elapsed_seconds": lifecycle_elapsed,
        "worker_cpu_seconds": cpu,
        "lifecycle_cpu_seconds": lifecycle_cpu,
        "worker_peak_rss_bytes": int(rss),
        "lifecycle_peak_rss_bytes": int(lifecycle_rss_bytes),
        "primary_output_storage_bytes": int(primary_storage),
        "declared_output_storage_bytes": int(output_storage),
        "complete_attempt_storage_bytes": int(attempt_storage),
        "free_disk_bytes_before": free_disk,
        "registered_wall_limit_seconds": budgets["wall_time_limit_seconds"],
        "registered_cpu_limit_seconds": budgets["cpu_time_limit_seconds"],
        "registered_rss_limit_bytes": budgets["process_rss_limit_bytes"],
        "registered_storage_limit_bytes": budgets[
            "output_and_temporary_storage_limit_bytes"
        ],
    }


def verify_attempt(
    attempt_dir: Path, *, output_path: Path, physical_copy_root: Path
) -> dict[str, Any]:
    """Re-authenticate, physically copy, and independently reconstruct all results."""
    wall_started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    binding = validate_attempt(attempt_dir, purpose="verify")
    budgets = binding["registration"]["resource_budgets"]
    if (
        budgets.get("wall_time_limit_seconds") != WALL_LIMIT_SECONDS
        or budgets.get("cpu_time_limit_seconds") != CPU_LIMIT_SECONDS
        or budgets.get("process_rss_limit_bytes") != MEMORY_LIMIT_BYTES
        or budgets.get("output_and_temporary_storage_limit_bytes")
        != STORAGE_LIMIT_BYTES
        or budgets.get("minimum_free_disk_bytes") != MIN_FREE_DISK_BYTES
    ):
        raise ValueError("seed642_independent_resource_budget_mismatch")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        min(
            shutil.disk_usage(physical_copy_root.parent).free,
            shutil.disk_usage(output_path.parent).free,
        )
        < MIN_FREE_DISK_BYTES
    ):
        raise RuntimeError("seed642_independent_free_disk_below_registered_minimum")
    archives = authenticate_registered_inputs(binding["registration"])
    receipts = authenticate_accepted_receipts(binding["registration"], archives)
    pop = json.loads(archives["seed636"]["population/population.json"])["selection"][
        "states"
    ]
    policies = [
        json.loads(
            archives["seed639"][f"seed639-output/state-records/state-{i:04d}.json"]
        )
        for i in range(512)
    ]
    exact = [
        json.loads(line)
        for line in archives["seed641"]["primary-results.jsonl"].splitlines()
        if line
    ]
    subset_doc = json.loads(
        archives["seed639"]["seed639-output/diagnostic-subset.json"]
    )
    tracked_subset = registered_input_path(
        binding["registration"],
        "/docs/data/seed639-prospective-policy-prior-classification/attempt-0002/diagnostic-subset.json",
    ).read_bytes()
    if tracked_subset != archives["seed639"]["seed639-output/diagnostic-subset.json"]:
        raise ValueError("seed642_independent_archive_git_subset_mismatch")
    manifest_path = registered_input_path(
        binding["registration"],
        "/docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json",
    )
    manifest_rows = json.loads(manifest_path.read_bytes()).get("states", [])
    if len(manifest_rows) != 512:
        raise ValueError("seed642_independent_seed636_manifest_count_invalid")
    for index, (row, manifest_row) in enumerate(zip(pop, manifest_rows, strict=True)):
        if manifest_row.get("i") != index or any(
            manifest_row.get(field) != row.get(field)
            for field in (
                "canonical_identity",
                "production_float32_identity",
                "active_pit_stones",
                "game_id",
                "opening_index",
                "opening_identity",
                "continuation_ply",
            )
        ):
            raise ValueError(
                f"seed642_independent_seed636_manifest_row_mismatch:{index}"
            )
    exact_blob = archives["seed641"]["primary-results.jsonl"]
    exact_summary = json.loads(archives["seed641"]["results.json"])
    if (
        hashlib.sha256(exact_blob).hexdigest() != exact_summary.get("primary_sha256")
        or sum(len(record.get("action_margins", {})) for record in exact) != 2003
    ):
        raise ValueError("seed642_independent_seed641_result_receipt_mismatch")
    if physical_copy_root.exists():
        raise FileExistsError("seed642_physical_copy_root_must_be_new")
    physical_copy_root.mkdir(parents=True)
    inputs = physical_copy_root / "inputs"
    (inputs / "policy-records").mkdir(parents=True)
    population_copy = json.dumps({"selection": {"states": pop}}).encode()
    (inputs / "population.json").write_bytes(population_copy)
    if (
        hashlib.sha256((inputs / "population.json").read_bytes()).hexdigest()
        != hashlib.sha256(population_copy).hexdigest()
    ):
        raise ValueError("seed642_independent_population_physical_copy_mismatch")
    for index, row in enumerate(policies):
        (inputs / "policy-records" / f"state-{index:04d}.json").write_bytes(
            json.dumps(row).encode()
        )
    (inputs / "exact-results.jsonl").write_bytes(
        b"".join((json.dumps(row) + "\n").encode() for row in exact)
    )
    (inputs / "high-tv-subset.json").write_bytes(json.dumps(subset_doc).encode())
    attempt_dir = attempt_dir.resolve(strict=True)
    outputs = physical_copy_root / "outputs"
    outputs.mkdir()
    for filename in (
        "joined-results.jsonl",
        "results.json",
        "execution-receipt.json",
        "authentication.json",
    ):
        shutil.copy2(attempt_dir / filename, outputs / filename)
        if experiment_lifecycle.artifact_sha256(
            attempt_dir / filename
        ) != experiment_lifecycle.artifact_sha256(outputs / filename):
            raise ValueError(
                f"seed642_independent_output_physical_copy_mismatch:{filename}"
            )
    physical_hashes = {
        path.relative_to(
            physical_copy_root
        ).as_posix(): experiment_lifecycle.artifact_sha256(path)
        for path in sorted(physical_copy_root.rglob("*"))
        if path.is_file()
    }
    physical_storage = sum(
        path.stat().st_size for path in physical_copy_root.rglob("*") if path.is_file()
    )
    if physical_storage > STORAGE_LIMIT_BYTES:
        raise RuntimeError("seed642_independent_physical_copy_storage_limit_exceeded")
    copied_population = json.loads((inputs / "population.json").read_bytes())[
        "selection"
    ]["states"]
    copied_policy = [
        json.loads((inputs / "policy-records" / f"state-{i:04d}.json").read_bytes())
        for i in range(512)
    ]
    copied_exact = [
        json.loads(line)
        for line in (inputs / "exact-results.jsonl").read_bytes().splitlines()
        if line
    ]
    copied_subset = json.loads((inputs / "high-tv-subset.json").read_bytes())
    reconstructed = _population_join(copied_population, copied_policy, copied_exact)
    subset_rows = copied_subset.get("selected_rows", [])
    subset_indices = []
    by_policy = {row["population_index"]: row for row in copied_policy}
    seen_subset = set()
    for row in subset_rows:
        index = row.get("population_index")
        if type(index) is not int or index in seen_subset or index not in by_policy:
            raise ValueError("seed642_independent_subset_membership_invalid")
        if any(
            row.get(field) != by_policy[index].get(field)
            for field in (
                "canonical_identity",
                "production_float32_identity",
                "state",
                "legal_actions",
                "opening_identity",
                "opening_index",
                "game_id",
                "continuation_ply",
                "active_pit_stones",
            )
        ):
            raise ValueError("seed642_independent_subset_row_mismatch")
        subset_indices.append(index)
        seen_subset.add(index)
    if len(subset_indices) != 64:
        raise ValueError("seed642_independent_subset_size_invalid")
    submitted_rows = [
        json.loads(line)
        for line in (outputs / "joined-results.jsonl").read_bytes().splitlines()
        if line
    ]
    _check_equal(reconstructed, submitted_rows, "per_state_rows")
    subset = [reconstructed[index] for index in subset_indices]
    expected = json.loads((outputs / "results.json").read_bytes())
    actual = {
        "schema": "seed642-raw-policy-exact-quality-report-v1",
        "experiment_id": "seed642-prospective-raw-policy-exact-quality-diagnostic",
        "analysis_seed": ANALYSIS_SEED,
        "primary": {
            "cohort": "immutable Seed 636 selected population",
            "aggregates": _aggregates(reconstructed),
            "top_action_disagreements": _disagreements(reconstructed),
            "opening_cluster_bootstrap": _bootstrap(reconstructed),
        },
        "high_tv_diagnostic": {
            "cohort": "unchanged frozen Seed 639 high-TV subset",
            "population_indices_in_seed639_subset_order": subset_indices,
            "aggregates": _aggregates(subset),
            "top_action_disagreements": _disagreements(subset),
            "opening_cluster_bootstrap": _bootstrap(subset),
        },
        "interpretation_limits": [
            "Descriptive raw-policy exact decision quality on the frozen selected population only.",
            "Exposure classification remains known-exposure-screened; inherited P-E4 exposure unresolved.",
            "Opening-cluster intervals are descriptive stability intervals, not confidence intervals.",
            "The post-search primary decision threshold is not applied.",
            "No playing-strength, clean historical non-exposure, or candidate-qualification claim is made.",
        ],
    }
    _check_equal(actual, expected, "summary")
    if actual["primary"]["top_action_disagreements"]["count"] != 23:
        raise ValueError("seed642_independent_disagreement_count_invalid")
    receipt = json.loads((outputs / "execution-receipt.json").read_bytes())
    authentication = json.loads((outputs / "authentication.json").read_bytes())
    if (
        receipt.get("status") != "completed"
        or receipt.get("model_inference_performed") is not False
        or receipt.get("oracle_queries_performed") is not False
        or receipt.get("joined_results_sha256")
        != hashlib.sha256((outputs / "joined-results.jsonl").read_bytes()).hexdigest()
        or receipt.get("results_sha256")
        != hashlib.sha256((outputs / "results.json").read_bytes()).hexdigest()
        or authentication.get("status") != "passed"
        or authentication.get("population_records") != 512
        or authentication.get("policy_state_records") != 512
        or authentication.get("exact_state_records") != 512
        or authentication.get("joined_state_records") != 512
        or authentication.get("high_tv_subset_count") != 64
        or authentication.get("no_new_inference_oracle_queries_or_search") is not True
        or authentication.get("accepted_receipts") != receipts
        or authentication.get("archive_member_counts")
        != archives.get(
            "__verified_member_counts__",
            {name: len(members) for name, members in archives.items()},
        )
    ):
        raise ValueError("seed642_execution_receipt_mismatch")
    primary_resource_verification = _validate_primary_resources(
        attempt_dir, binding["registration"], receipt
    )
    elapsed = time.monotonic() - wall_started
    cpu_after = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_seconds = (
        cpu_after.ru_utime
        + cpu_after.ru_stime
        - cpu_before.ru_utime
        - cpu_before.ru_stime
        + child_cpu_after.ru_utime
        + child_cpu_after.ru_stime
        - child_cpu_before.ru_utime
        - child_cpu_before.ru_stime
    )
    peak_rss_bytes = _process_peak_rss_bytes()
    _validate_verifier_resource_measurements(elapsed, cpu_seconds, peak_rss_bytes)
    result = {
        "schema": "seed642-independent-verification-v1",
        "status": "passed",
        "experiment_id": "seed642-prospective-raw-policy-exact-quality-diagnostic",
        "attempt_id": attempt_dir.name,
        "input_receipts": receipts,
        "population_records_reconstructed": len(reconstructed),
        "policy_records_joined": len(copied_policy),
        "exact_records_joined": len(copied_exact),
        "high_tv_subset_records": len(subset_indices),
        "top_action_disagreements": 23,
        "all_per_state_metrics_aggregates_classifications_and_bootstraps_reproduced": True,
        "physical_copy_member_sha256": physical_hashes,
        "primary_execution_resource_reconstruction": primary_resource_verification,
        "resource_usage": {
            "elapsed_seconds": elapsed,
            "cpu_seconds": cpu_seconds,
            "cpu_scope": "verifier process and child-process deltas",
            "peak_rss_bytes": peak_rss_bytes,
            "peak_rss_scope": "verifier process lifetime high-water; standalone CLI also enforces RLIMIT_AS",
            "physical_copy_storage_bytes": physical_storage,
            "wall_time_limit_seconds": WALL_LIMIT_SECONDS,
            "cpu_time_limit_seconds": CPU_LIMIT_SECONDS,
            "process_rss_limit_bytes": MEMORY_LIMIT_BYTES,
            "output_storage_limit_bytes": STORAGE_LIMIT_BYTES,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        stream.write((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-copy-root", type=Path, required=True)
    args = parser.parse_args()
    previous_as = resource.getrlimit(resource.RLIMIT_AS)
    previous_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def limit_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError("seed642_independent_verification_wall_limit_exceeded")

    as_soft = _soft_limit(previous_as[0], MEMORY_LIMIT_BYTES)
    cpu_soft = _soft_limit(previous_cpu[0], CPU_LIMIT_SECONDS)
    resource.setrlimit(resource.RLIMIT_AS, (as_soft, previous_as[1]))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, previous_cpu[1]))
    signal.signal(signal.SIGALRM, limit_alarm)
    signal.setitimer(signal.ITIMER_REAL, WALL_LIMIT_SECONDS)
    try:
        try:
            result = verify_attempt(
                args.attempt_dir,
                output_path=args.output,
                physical_copy_root=args.physical_copy_root,
            )
        except BaseException as error:
            failure = {
                "schema": "seed642-verification-failure-v1",
                "attempt_id": args.attempt_dir.name,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "physical_copy_path": str(args.physical_copy_root),
                "independent_oracle_queries_performed": False,
                "failed_at_unix": time.time(),
            }
            failure_path = args.output.with_name("verification-failure.json")
            with failure_path.open("xb") as stream:
                stream.write(
                    (json.dumps(failure, indent=2, sort_keys=True) + "\n").encode()
                )
                stream.flush()
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        resource.setrlimit(resource.RLIMIT_AS, previous_as)
        resource.setrlimit(resource.RLIMIT_CPU, previous_cpu)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
