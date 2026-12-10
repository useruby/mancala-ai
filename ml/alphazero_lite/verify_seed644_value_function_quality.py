"""Independent scientific and lifecycle verifier for Seed 644 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Iterator

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite.seed644_readiness import authenticate_diagnostic_inputs


REGISTRATION_PATH = Path(
    "docs/experiments/seed644-retrospective-value-function-quality/registration.json"
)
BIN_ORDER = (17, 18, 19, 20, 21)
EXPECTED_BIN_COUNTS = {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}
EXPECTED_OUTPUTS = {
    "analysis.json",
    "per-state-results.jsonl",
    "bootstrap-replicates.jsonl",
    "execution-receipt.json",
}
EXPECTED_SCOPE = (
    "After owner merge only, authenticate and analyze the exactly 512 frozen Seed 636 roots "
    "using existing Seed 643 recovery-0002 A/B/C recorded expansion values and Seed 641 exact "
    "root labels; run the registered paired MAE and secondary descriptive analyses, unchanged "
    "64-state high-TV summary, 12 fixed exploratory B/C divergence cases, and only fully "
    "eligible exact-key-matched leaf analysis. No new inference, replay, solver/oracle query, "
    "MCTS, self-play, training, evaluation games, cohort changes, or promotion."
)


def _scratch_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


class _IndependentSplitMix:
    """Independent verifier implementation of the registered SplitMix64 stream."""

    def __init__(self, seed: int) -> None:
        self._cursor = seed & ((1 << 64) - 1)

    def bounded(self, size: int) -> int:
        if size <= 0:
            raise ValueError("seed644_verify_bootstrap_range_invalid")
        modulus = 1 << 64
        ceiling = (modulus // size) * size
        while True:
            self._cursor = (self._cursor + 0x9E3779B97F4A7C15) & (modulus - 1)
            word = self._cursor
            word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & (modulus - 1)
            word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & (modulus - 1)
            word ^= word >> 31
            if word < ceiling:
                return word % size


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"seed644_verify_non_object_jsonl:{line_number}")
            rows.append(row)
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("xb") as stream:
        stream.write(
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        stream.flush()


def _input_rows(raw: bytes) -> Iterator[dict[str, Any]]:
    start = 0
    while start < len(raw):
        stop = raw.find(b"\n", start)
        if stop < 0:
            stop = len(raw)
        line = raw[start:stop]
        start = stop + 1
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("seed644_verify_input_row_invalid")
            yield row


def _outcome(best_margin: int) -> int:
    if best_margin == 0:
        return 0
    return 1 if best_margin > 0 else -1


def _rebuild_rows(
    authenticated: dict[str, Any], inputs: dict[str, Any]
) -> list[dict[str, Any]]:
    exact_by_index = {int(row["population_index"]): row for row in inputs["exact_rows"]}
    root_values: dict[tuple[str, str], dict[str, Any]] = {}
    for event in _input_rows(
        authenticated["search_members"]["network-expansions.jsonl"]
    ):
        if event.get("arm") in {"A", "B", "C"} and event.get("expansion_index") == 0:
            root_values[(event["state_id"], event["arm"])] = event
    search_by_key = {
        (row["state_id"], row["arm"]): row
        for row in _input_rows(authenticated["search_members"]["search-records.jsonl"])
    }
    rebuilt = []
    for index in range(512):
        label = exact_by_index[index]
        identity = label["canonical_identity"]
        a = root_values[(identity, "A")]
        b = root_values[(identity, "B")]
        c = root_values[(identity, "C")]
        search = search_by_key[(identity, "A")]
        best = int(label["best_margin"])
        rebuilt.append(
            {
                "state_id": identity,
                "population_index": index,
                "canonical_identity": label["canonical_identity"],
                "production_float32_identity": label["production_float32_identity"],
                "stone_bin": int(search["stone_bin"]),
                "opening_cluster_id": str(search["opening_identity"]),
                "exact_outcome": _outcome(best),
                "best_exact_margin": best,
                "exact_action_margins": label["action_margins"],
                "optimal_actions": label["optimal_actions"],
                "b512_prediction": float(a["value"]),
                "s615_prediction": float(b["value"]),
                "c_b512_routing_prediction": float(c["value"]),
                "c_vs_a_absolute_routing_difference": abs(
                    float(c["value"]) - float(a["value"])
                ),
            }
        )
    high = inputs["high_tv_ids"]
    divergent = inputs["divergent_ids"]
    for row in rebuilt:
        row["seed639_high_tv"] = row["state_id"] in high
        row["bc_action_divergent"] = row["state_id"] in divergent
    return rebuilt


def _fixed_bin_mae_difference(rows: list[dict[str, Any]]) -> float:
    values = []
    for stone_bin in BIN_ORDER:
        group = [row for row in rows if row["stone_bin"] == stone_bin]
        if not group:
            raise ValueError("seed644_verify_empty_primary_bin")
        differences = [
            abs(row["s615_prediction"] - row["exact_outcome"])
            - abs(row["b512_prediction"] - row["exact_outcome"])
            for row in group
        ]
        values.append(math.fsum(differences) / len(group))
    return math.fsum(values) / 5.0


def _summary(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    errors = [row[f"{field}_prediction"] - row["exact_outcome"] for row in rows]
    return {
        "mae": math.fsum(abs(error) for error in errors) / len(errors),
        "mse": math.fsum(error * error for error in errors) / len(errors),
        "bias": math.fsum(errors) / len(errors),
    }


def _assert_tree(expected: Any, actual: Any, label: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"seed644_verify_shape_mismatch:{label}")
        for key, value in expected.items():
            actual_key = key if key in actual else str(key)
            if actual_key not in actual:
                raise ValueError(f"seed644_verify_field_missing:{label}.{key}")
            _assert_tree(value, actual[actual_key], f"{label}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"seed644_verify_list_mismatch:{label}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _assert_tree(left, right, f"{label}[{index}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(expected), float(actual), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"seed644_verify_numeric_mismatch:{label}")
    elif expected != actual:
        raise ValueError(f"seed644_verify_value_mismatch:{label}")


def _calibration_summary(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    edges = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
    bins = []
    predictions = [float(row[f"{model}_prediction"]) for row in rows]
    outcomes = [float(row["exact_outcome"]) for row in rows]
    for index, (lower, upper) in enumerate(zip(edges, edges[1:])):
        members = [
            row
            for row in rows
            if lower <= row[f"{model}_prediction"]
            and (
                row[f"{model}_prediction"] < upper
                or (index == len(edges) - 2 and row[f"{model}_prediction"] <= upper)
            )
        ]
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "mean_prediction": (
                    math.fsum(float(row[f"{model}_prediction"]) for row in members)
                    / len(members)
                    if members
                    else None
                ),
                "mean_observed_outcome": (
                    math.fsum(float(row["exact_outcome"]) for row in members)
                    / len(members)
                    if members
                    else None
                ),
            }
        )
    x_mean = math.fsum(predictions) / len(predictions)
    y_mean = math.fsum(outcomes) / len(outcomes)
    denominator = math.fsum((x - x_mean) ** 2 for x in predictions)
    if denominator == 0:
        intercept = slope = None
    else:
        slope = (
            math.fsum(
                (x - x_mean) * (y - y_mean)
                for x, y in zip(predictions, outcomes, strict=True)
            )
            / denominator
        )
        intercept = y_mean - slope * x_mean
    return {"bins": bins, "ols_intercept": intercept, "ols_slope": slope}


def _error_contrasts(rows: list[dict[str, Any]]) -> dict[str, float]:
    b = _summary(rows, "b512")
    s = _summary(rows, "s615")
    return {
        "mae_difference_s615_minus_b512": s["mae"] - b["mae"],
        "mse_difference_s615_minus_b512": s["mse"] - b["mse"],
        "bias_difference_s615_minus_b512": s["bias"] - b["bias"],
    }


def _margin_band(margin: int) -> str:
    value = abs(margin)
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value <= 3:
        return "2-3"
    return "4+"


def _subset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "b512": _summary(rows, "b512") if rows else None,
        "s615": _summary(rows, "s615") if rows else None,
        "paired_difference": _error_contrasts(rows) if rows else None,
    }


def _expected_descriptive_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_bin = {}
    for stone_bin in BIN_ORDER:
        group = [row for row in rows if row["stone_bin"] == stone_bin]
        per_bin[stone_bin] = {
            "count": len(group),
            "paired_mae_difference_s615_minus_b512": sum(
                abs(row["s615_prediction"] - row["exact_outcome"])
                - abs(row["b512_prediction"] - row["exact_outcome"])
                for row in group
            )
            / len(group),
        }
    high = [row for row in rows if row["seed639_high_tv"]]
    divergent = [row for row in rows if row["bc_action_divergent"]]
    outcomes = {
        name: _subset_summary([row for row in rows if row["exact_outcome"] == value])
        for name, value in (("loss", -1), ("draw", 0), ("win", 1))
    }
    margins = {
        band: _subset_summary(
            [row for row in rows if _margin_band(row["best_exact_margin"]) == band]
        )
        for band in ("0", "1", "2-3", "4+")
    }
    return {
        "per_stone_bin": per_bin,
        "raw_pooled_paired_differences": _error_contrasts(rows),
        "calibration": {
            "fixed_edges": [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0],
            "b512": _calibration_summary(rows, "b512"),
            "s615": _calibration_summary(rows, "s615"),
        },
        "high_tv_64_unchanged": {
            "count": len(high),
            "b512": _summary(high, "b512"),
            "s615": _summary(high, "s615"),
            "paired_difference": _error_contrasts(high),
        },
        "bc_divergent_12_exploratory": {
            "count": len(divergent),
            "cases": [
                {
                    "state_id": row["state_id"],
                    "exact_outcome": row["exact_outcome"],
                    "b512_prediction": row["b512_prediction"],
                    "s615_prediction": row["s615_prediction"],
                    "b512_absolute_error": abs(
                        row["b512_prediction"] - row["exact_outcome"]
                    ),
                    "s615_absolute_error": abs(
                        row["s615_prediction"] - row["exact_outcome"]
                    ),
                    "b512_best_exact_margin": row["best_exact_margin"],
                    "exact_action_margins": row["exact_action_margins"],
                    "optimal_actions": row["optimal_actions"],
                }
                for row in divergent
            ],
            "interpretation": "fixed exploratory cases only; no concordant comparison or causal inference",
        },
        "position_descriptors": {
            "exact_outcome_class": outcomes,
            "absolute_best_margin_band": margins,
        },
    }


def _independent_leaf_summary(
    authenticated: dict[str, Any], exact_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    import numpy as np

    from ml.alphazero_lite.self_play import encode_state

    exact_by_identity = {
        (row["canonical_identity"], row["production_float32_identity"]): {
            "exact_outcome": _outcome(int(row["best_margin"])),
            "player_perspective": "side_to_move",
        }
        for row in exact_rows
    }
    model_by_arm = {"B": "S615", "C": "B512"}
    values: dict[str, dict[tuple[str, str], float]] = {"B": {}, "C": {}}
    counts: dict[str, dict[tuple[str, str], int]] = {"B": {}, "C": {}}
    candidate_expansions = {"B": 0, "C": 0}
    for event in _input_rows(
        authenticated["search_members"]["network-expansions.jsonl"]
    ):
        arm = event.get("arm")
        if arm not in model_by_arm or event.get("expansion_index") == 0:
            continue
        candidate_expansions[arm] += 1
        state = event["state"]
        state_digest = hashlib.sha256(
            json.dumps(
                state,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        if event.get("state_sha256") != state_digest or event.get(
            "side_to_move"
        ) != state.get("current_player"):
            raise ValueError("seed644_verify_leaf_state_identity_invalid")
        canonical = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        vector = np.asarray(encode_state(state, input_encoding="kalah_v3"), dtype="<f4")
        key = (canonical, hashlib.sha256(vector.tobytes()).hexdigest())
        value = float(event["value"])
        if (
            event.get("value_source") != model_by_arm[arm]
            or event.get("value_perspective") != "side_to_move"
        ):
            raise ValueError("seed644_verify_leaf_route_invalid")
        prior = values[arm].get(key)
        if prior is not None and not math.isclose(
            prior, value, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("seed644_verify_repeated_leaf_value_mismatch")
        values[arm][key] = value
        counts[arm][key] = counts[arm].get(key, 0) + 1

    terminal_occurrences = {"B": 0, "C": 0}
    terminal_state_ids = {"B": set(), "C": set()}
    for trace in _input_rows(
        authenticated["search_members"]["simulation-traces.jsonl"]
    ):
        if (
            trace.get("arm") in terminal_occurrences
            and trace.get("terminal_leaf") is True
        ):
            terminal_occurrences[trace["arm"]] += 1
            terminal_state = trace.get("selected_leaf_state_hash")
            if isinstance(terminal_state, str):
                terminal_state_ids[trace["arm"]].add(terminal_state)
    covered = {arm: set(values[arm]).intersection(exact_by_identity) for arm in values}
    paired = covered["B"].intersection(covered["C"])
    exact_without_counterpart = {
        "B": covered["B"] - covered["C"],
        "C": covered["C"] - covered["B"],
    }
    exact_canonical_ids = {canonical for canonical, _float32 in exact_by_identity}
    terminal_exact_covered = {
        arm: len(terminal_state_ids[arm].intersection(exact_canonical_ids))
        for arm in values
    }
    by_arm = {
        arm: {
            "candidate_expansion_occurrences": candidate_expansions[arm],
            "candidate_unique_states": len(values[arm]),
            "missing_exact_label_unique_states": len(values[arm]) - len(covered[arm]),
            "exact_labeled_unique_states_without_counterpart": len(
                exact_without_counterpart[arm]
            ),
            "fully_paired_exact_labeled_unique_states": len(paired),
            "terminal_leaf_occurrences": terminal_occurrences[arm],
            "terminal_leaf_unique_states": len(terminal_state_ids[arm]),
            "terminal_exact_label_covered_unique_states": terminal_exact_covered[arm],
        }
        for arm in values
    }
    if not paired:
        return {
            "status": "unavailable",
            "reason": "no identical exact-labeled nonterminal leaf states were available in both B and C",
            "by_arm": by_arm,
            "paired_exact_labeled_unique_states": 0,
        }
    paired_rows = [
        {
            "exact_outcome": exact_by_identity[key]["exact_outcome"],
            "b512_prediction": values["C"][key],
            "s615_prediction": values["B"][key],
            "b512_expansion_occurrences": counts["C"][key],
            "s615_expansion_occurrences": counts["B"][key],
        }
        for key in sorted(paired)
    ]
    b = _summary(paired_rows, "b512")
    s = _summary(paired_rows, "s615")
    return {
        "status": "available",
        "unique_state_metric": True,
        "by_arm": by_arm,
        "paired_exact_labeled_unique_states": len(paired_rows),
        "paired_expansion_occurrences": {
            "s615": sum(row["s615_expansion_occurrences"] for row in paired_rows),
            "b512": sum(row["b512_expansion_occurrences"] for row in paired_rows),
        },
        "b512": b,
        "s615": s,
        "paired_differences_s615_minus_b512": {
            "mae": s["mae"] - b["mae"],
            "mse": s["mse"] - b["mse"],
            "bias": s["bias"] - b["bias"],
        },
    }


def _quantile_type7(values: list[float], q: float) -> float:
    ordered = sorted(values)
    h = (len(ordered) - 1) * q
    lower = math.floor(h)
    upper = math.ceil(h)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (h - lower) * (ordered[upper] - ordered[lower])


def _rebuild_bootstrap(
    rows: list[dict[str, Any]],
) -> tuple[list[float], int, list[str]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["opening_cluster_id"], []).append(row)
    clusters = sorted(grouped)
    rng = _IndependentSplitMix(64320261202)
    estimates = []
    attempts = 0
    while len(estimates) < 20_000 and attempts < 2_000_000:
        attempts += 1
        draw = []
        for _ in clusters:
            draw.extend(grouped[clusters[rng.bounded(len(clusters))]])
        observed_bins = {row["stone_bin"] for row in draw}
        if set(BIN_ORDER).issubset(observed_bins):
            estimates.append(_fixed_bin_mae_difference(draw))
    if len(estimates) != 20_000:
        raise ValueError("seed644_verify_bootstrap_attempt_budget_exhausted")
    return estimates, attempts, clusters


def verify_attempt(
    repository_root: Path,
    attempt_dir: Path,
    *,
    scratch_root: Path,
    source_commit: str,
    registration_pr_number: int,
    synthetic_fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Verify lifecycle integrity and independently reconstruct all root summaries."""
    repository_root = repository_root.resolve(strict=True)
    attempt_dir = attempt_dir.resolve(strict=True)
    verification_started = time.monotonic()
    process_usage_before = resource.getrusage(resource.RUSAGE_SELF)
    child_usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    lifecycle_report = experiment_lifecycle.verify_attempt(attempt_dir)
    registration = json.loads((repository_root / REGISTRATION_PATH).read_bytes())
    terminal_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    if terminal_manifest.get("source_commit") != source_commit:
        raise ValueError("seed644_verify_source_commit_mismatch")
    results = json.loads((attempt_dir / "analysis.json").read_bytes())
    authorization = experiment_lifecycle.authorize_owner_merged_pr(
        repository_root,
        pull_number=registration_pr_number,
        source_commit=source_commit,
        registration_path=REGISTRATION_PATH.as_posix(),
        registration=registration,
        expected_scope=EXPECTED_SCOPE,
    )
    if results.get("registration_pr_authorization") != authorization:
        raise ValueError("seed644_verify_owner_authorization_binding_mismatch")

    input_bundle = authenticate_diagnostic_inputs(
        repository_root,
        scratch_root,
        synthetic_fixture_path=synthetic_fixture_path,
    )
    expected_rows = _rebuild_rows(input_bundle["authenticated"], input_bundle)
    published_rows = _read_jsonl(attempt_dir / "per-state-results.jsonl")
    if len(published_rows) != 512 or published_rows != expected_rows:
        raise ValueError("seed644_verify_root_rows_or_joins_mismatch")
    expected_high_ids = sorted(
        row["state_id"] for row in expected_rows if row["seed639_high_tv"]
    )
    expected_divergent_ids = sorted(
        row["state_id"] for row in expected_rows if row["bc_action_divergent"]
    )
    for field, identities in (
        ("high_tv_state_ids_sha256", expected_high_ids),
        ("bc_divergent_state_ids_sha256", expected_divergent_ids),
    ):
        expected_digest = hashlib.sha256(
            "\n".join(identities).encode("utf-8")
        ).hexdigest()
        if results.get(field) != expected_digest:
            raise ValueError(f"seed644_verify_fixed_membership_digest_mismatch:{field}")
    if results.get("prohibited_workloads_performed") != []:
        raise ValueError("seed644_verify_prohibited_workload_receipt_invalid")
    if {
        row["stone_bin"]: sum(
            r["stone_bin"] == row["stone_bin"] for r in published_rows
        )
        for row in published_rows
    } != EXPECTED_BIN_COUNTS:
        raise ValueError("seed644_verify_stone_bin_quota_mismatch")

    estimate = _fixed_bin_mae_difference(published_rows)
    classification = (
        "S615_practically_worse"
        if estimate > 0.02
        else "S615_practically_better"
        if estimate < -0.02
        else "no_practically_meaningful_difference"
    )
    analysis = results["analysis"]
    primary = analysis["primary"]
    if (
        not math.isclose(primary["estimate"], estimate, rel_tol=0.0, abs_tol=1e-14)
        or primary["classification"] != classification
        or primary["threshold"] != 0.02
        or primary["classification_uses_bootstrap"] is not False
        or primary.get("interpretation")
        != (
            "finite-cohort signed heuristic agreement with common exact W/D/L outcomes; "
            "not historical-target accuracy, calibrated probability, or playing strength"
        )
    ):
        raise ValueError("seed644_verify_primary_estimand_or_classification_mismatch")

    b512 = _summary(published_rows, "b512")
    s615 = _summary(published_rows, "s615")
    for model, expected in (("b512", b512), ("s615", s615)):
        for metric, value in expected.items():
            if not math.isclose(
                analysis[model][metric], value, rel_tol=0.0, abs_tol=1e-13
            ):
                raise ValueError(
                    f"seed644_verify_secondary_metric_mismatch:{model}:{metric}"
                )

    bootstrap, attempts, clusters = _rebuild_bootstrap(published_rows)
    saved_bootstrap = _read_jsonl(attempt_dir / "bootstrap-replicates.jsonl")
    bootstrap_mismatch = len(saved_bootstrap) != 20_000
    if not bootstrap_mismatch:
        for index, (row, expected) in enumerate(
            zip(saved_bootstrap, bootstrap, strict=True)
        ):
            observed = row.get("estimate")
            if (
                row.get("replicate_index") != index
                or not isinstance(observed, (int, float))
                or not math.isclose(
                    float(observed), expected, rel_tol=0.0, abs_tol=1e-14
                )
            ):
                bootstrap_mismatch = True
                break
    if bootstrap_mismatch:
        raise ValueError("seed644_verify_bootstrap_reconstruction_mismatch")
    interval = [_quantile_type7(bootstrap, 0.025), _quantile_type7(bootstrap, 0.975)]
    if any(
        not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-14)
        for actual, expected in zip(
            analysis["opening_cluster_bootstrap"]["interval_95"], interval, strict=True
        )
    ):
        raise ValueError("seed644_verify_bootstrap_interval_mismatch")
    if (
        analysis["opening_cluster_bootstrap"].get("cluster_order") != clusters
        or analysis["opening_cluster_bootstrap"].get("attempts") != attempts
        or analysis["opening_cluster_bootstrap"].get("valid_replicates") != 20_000
        or analysis["opening_cluster_bootstrap"].get("maximum_attempts") != 2_000_000
    ):
        raise ValueError("seed644_verify_bootstrap_contract_mismatch")
    _assert_tree(_expected_descriptive_summaries(published_rows), analysis, "analysis")
    _assert_tree(
        input_bundle["readiness"]["training_lineage"],
        results["input_binding"]["training_lineage"],
        "input_binding.training_lineage",
    )
    _assert_tree(
        input_bundle["readiness"]["historical_value_semantics"],
        results["input_binding"]["historical_value_semantics"],
        "input_binding.historical_value_semantics",
    )
    for field in (
        "historical_protocol_binding",
        "recovery_archive_member_count",
        "resource_preflight",
        "root_prediction_coverage",
        "exact_label_coverage",
    ):
        _assert_tree(
            input_bundle["readiness"][field],
            results["input_binding"][field],
            f"input_binding.{field}",
        )
    _assert_tree(
        _independent_leaf_summary(
            input_bundle["authenticated"], input_bundle["exact_rows"]
        ),
        results["conditional_leaf_analysis"],
        "conditional_leaf_analysis",
    )

    process_usage_after = resource.getrusage(resource.RUSAGE_SELF)
    child_usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "schema": "seed644-independent-verification-v1",
        "status": "passed",
        "experiment_id": "seed644-retrospective-value-function-quality",
        "attempt_id": terminal_manifest["attempt_id"],
        "source_commit": source_commit,
        "lifecycle_verification": lifecycle_report,
        "root_rows_reconstructed": len(expected_rows),
        "primary_estimate_reconstructed": estimate,
        "primary_classification_reconstructed": classification,
        "bootstrap_replicates_reconstructed": len(bootstrap),
        "bootstrap_interval_reconstructed": interval,
        "high_tv_membership_count": sum(
            row["seed639_high_tv"] for row in expected_rows
        ),
        "bc_divergent_membership_count": sum(
            row["bc_action_divergent"] for row in expected_rows
        ),
        "scientific_prohibitions_observed": results["prohibited_workloads_performed"],
        "verification_resource_usage": {
            "wall_seconds": time.monotonic() - verification_started,
            "process_user_cpu_seconds": (
                process_usage_after.ru_utime - process_usage_before.ru_utime
            ),
            "process_system_cpu_seconds": (
                process_usage_after.ru_stime - process_usage_before.ru_stime
            ),
            "process_max_rss_bytes": process_usage_after.ru_maxrss * 1024,
            "child_user_cpu_seconds": child_usage_after.ru_utime
            - child_usage_before.ru_utime,
            "child_system_cpu_seconds": child_usage_after.ru_stime
            - child_usage_before.ru_stime,
            "child_max_rss_platform_units": child_usage_after.ru_maxrss,
            "child_max_rss_scope": "process child high-water; not attempt-specific",
            "scratch_bytes_after_input_authentication": _scratch_bytes(scratch_root),
            "resource_preflight": input_bundle["readiness"]["resource_preflight"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--registration-pr-number", type=int)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--synthetic-fixture", type=Path)
    args = parser.parse_args()
    if (
        not args.source_commit
        or args.registration_pr_number is None
        or args.scratch_root is None
    ):
        parser.error(
            "verification requires source commit, registration PR, and scratch root"
        )
    report = verify_attempt(
        args.repo,
        args.attempt_dir,
        scratch_root=args.scratch_root,
        source_commit=args.source_commit,
        registration_pr_number=args.registration_pr_number,
        synthetic_fixture_path=args.synthetic_fixture,
    )
    _write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
