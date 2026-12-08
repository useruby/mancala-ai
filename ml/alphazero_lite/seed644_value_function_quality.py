"""Scientific methods for the registered Seed 644 retrospective diagnostic.

This module contains no model loading or inference code. Its scientific entry
point is called only by the lifecycle-frozen command after owner-merge
authorization and production input authentication.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

import numpy as np


EXPECTED_STONE_BINS = (17, 18, 19, 20, 21)
PRACTICAL_THRESHOLD = 0.02
BOOTSTRAP_SEED = 64320261202
BOOTSTRAP_REPLICATES = 20_000
MAX_BOOTSTRAP_ATTEMPTS = 2_000_000
CALIBRATION_EDGES = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)


class _SplitMix64:
    """Version-independent SplitMix64 stream used for cluster resampling."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return value ^ (value >> 31)

    def randbelow(self, upper: int) -> int:
        if upper <= 0:
            raise ValueError("seed644_bootstrap_upper_bound_invalid")
        span = 1 << 64
        limit = (span // upper) * upper
        while True:
            value = self.next_u64()
            if value < limit:
                return value % upper


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"seed644_non_numeric_value:{label}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"seed644_non_finite_value:{label}")
    return result


def _group_by_bin(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    groups = {stone_bin: [] for stone_bin in EXPECTED_STONE_BINS}
    for row in rows:
        stone_bin = row.get("stone_bin")
        if type(stone_bin) is not int or stone_bin not in groups:
            raise ValueError("seed644_stone_bin_invalid")
        groups[stone_bin].append(row)
    if any(not members for members in groups.values()):
        raise ValueError("seed644_stone_bin_empty")
    return groups


def _paired_mae_difference(rows: Iterable[dict[str, Any]]) -> float:
    rows = list(rows)
    groups = _group_by_bin(rows)
    bin_differences = []
    for stone_bin in EXPECTED_STONE_BINS:
        members = groups[stone_bin]
        total = 0.0
        for row in members:
            target = _finite(row["exact_outcome"], "exact_outcome")
            b512 = _finite(row["b512_prediction"], "b512_prediction")
            s615 = _finite(row["s615_prediction"], "s615_prediction")
            total += abs(s615 - target) - abs(b512 - target)
        bin_differences.append(total / len(members))
    return math.fsum(bin_differences) / len(EXPECTED_STONE_BINS)


def _type7_percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered or not 0.0 <= probability <= 1.0:
        raise ValueError("seed644_percentile_input_invalid")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def opening_cluster_bootstrap(
    rows: list[dict[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
    valid_replicates: int = BOOTSTRAP_REPLICATES,
    maximum_attempts: int = MAX_BOOTSTRAP_ATTEMPTS,
) -> dict[str, Any]:
    """Compute deterministic fixed-bin paired MAE stability intervals.

    Opening IDs are sorted lexicographically before draws. Each draw samples
    exactly the observed cluster count with replacement and includes every
    state of each sampled cluster. Replicates missing a stone bin are rejected.
    """
    if not rows or valid_replicates <= 0 or maximum_attempts < valid_replicates:
        raise ValueError("seed644_bootstrap_configuration_invalid")
    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cluster = row.get("opening_cluster_id")
        if not isinstance(cluster, str) or not cluster:
            raise ValueError("seed644_opening_cluster_id_invalid")
        clusters.setdefault(cluster, []).append(row)
    cluster_ids = sorted(clusters)
    if len(cluster_ids) < len(EXPECTED_STONE_BINS):
        raise ValueError("seed644_bootstrap_cluster_count_invalid")

    rng = _SplitMix64(seed)
    estimates: list[float] = []
    attempts = 0
    while len(estimates) < valid_replicates and attempts < maximum_attempts:
        attempts += 1
        sample: list[dict[str, Any]] = []
        for _draw in range(len(cluster_ids)):
            sample.extend(clusters[cluster_ids[rng.randbelow(len(cluster_ids))]])
        bin_presence = {row["stone_bin"] for row in sample}
        if set(EXPECTED_STONE_BINS).issubset(bin_presence):
            estimates.append(_paired_mae_difference(sample))
    if len(estimates) != valid_replicates:
        raise ValueError("seed644_bootstrap_valid_replicates_not_reached")
    return {
        "method": "opening-cluster percentile stability bootstrap",
        "rng": "SplitMix64 modulo-rejection stream; unsigned 64-bit arithmetic",
        "seed": seed,
        "cluster_order": cluster_ids,
        "cluster_count": len(cluster_ids),
        "valid_replicates": len(estimates),
        "attempts": attempts,
        "maximum_attempts": maximum_attempts,
        "rejected_missing_bin": attempts - len(estimates),
        "percentile_type": "Type-7 linear interpolation",
        "interval_95": [
            _type7_percentile(estimates, 0.025),
            _type7_percentile(estimates, 0.975),
        ],
        "replicate_estimates": estimates,
        "interpretation": "descriptive stability interval; not a confidence interval and not a classification gate",
    }


def _classify_primary(estimate: float) -> str:
    if estimate > PRACTICAL_THRESHOLD:
        return "S615_practically_worse"
    if estimate < -PRACTICAL_THRESHOLD:
        return "S615_practically_better"
    return "no_practically_meaningful_difference"


def _model_secondary(rows: list[dict[str, Any]], model: str) -> dict[str, float]:
    errors = [
        _finite(row[f"{model}_prediction"], f"{model}_prediction")
        - _finite(row["exact_outcome"], "exact_outcome")
        for row in rows
    ]
    return {
        "mae": math.fsum(abs(error) for error in errors) / len(errors),
        "mse": math.fsum(error * error for error in errors) / len(errors),
        "bias": math.fsum(errors) / len(errors),
    }


def _calibration(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    bins = []
    for index, (lower, upper) in enumerate(
        zip(CALIBRATION_EDGES, CALIBRATION_EDGES[1:])
    ):
        selected = [
            row
            for row in rows
            if lower <= row[f"{model}_prediction"]
            and (
                row[f"{model}_prediction"] < upper
                or (
                    index == len(CALIBRATION_EDGES) - 2
                    and row[f"{model}_prediction"] <= upper
                )
            )
        ]
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "mean_prediction": (
                    math.fsum(float(row[f"{model}_prediction"]) for row in selected)
                    / len(selected)
                    if selected
                    else None
                ),
                "mean_observed_outcome": (
                    math.fsum(float(row["exact_outcome"]) for row in selected)
                    / len(selected)
                    if selected
                    else None
                ),
            }
        )
    x_values = [float(row[f"{model}_prediction"]) for row in rows]
    y_values = [float(row["exact_outcome"]) for row in rows]
    x_mean = math.fsum(x_values) / len(x_values)
    y_mean = math.fsum(y_values) / len(y_values)
    denominator = math.fsum((x - x_mean) ** 2 for x in x_values)
    if denominator == 0.0:
        intercept = slope = None
    else:
        slope = (
            math.fsum(
                (x - x_mean) * (y - y_mean)
                for x, y in zip(x_values, y_values, strict=True)
            )
            / denominator
        )
        intercept = y_mean - slope * x_mean
    return {"bins": bins, "ols_intercept": intercept, "ols_slope": slope}


def _paired_error_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    b = _model_secondary(rows, "b512")
    s = _model_secondary(rows, "s615")
    return {
        "mae_difference_s615_minus_b512": s["mae"] - b["mae"],
        "mse_difference_s615_minus_b512": s["mse"] - b["mse"],
        "bias_difference_s615_minus_b512": s["bias"] - b["bias"],
    }


def _subset_summary(rows: list[dict[str, Any]], predicate) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    return {
        "count": len(selected),
        "b512": _model_secondary(selected, "b512") if selected else None,
        "s615": _model_secondary(selected, "s615") if selected else None,
        "paired_difference": _paired_error_summary(selected) if selected else None,
    }


def analyze_root_cohort(
    rows: list[dict[str, Any]],
    *,
    high_tv_state_ids: set[str],
    divergent_bc_state_ids: set[str],
) -> dict[str, Any]:
    """Compute the registered root metrics for already authenticated paired rows."""
    if len(rows) != 512 or len({row.get("state_id") for row in rows}) != 512:
        raise ValueError("seed644_primary_cohort_must_be_exactly_512_unique_states")
    if len(high_tv_state_ids) != 64:
        raise ValueError("seed644_high_tv_membership_must_remain_64")
    if len(divergent_bc_state_ids) != 12:
        raise ValueError("seed644_divergent_case_membership_must_remain_12")
    state_ids = {row["state_id"] for row in rows}
    if not high_tv_state_ids.issubset(state_ids) or not divergent_bc_state_ids.issubset(
        state_ids
    ):
        raise ValueError("seed644_fixed_subset_membership_outside_primary_cohort")
    groups = _group_by_bin(rows)
    if {stone_bin: len(members) for stone_bin, members in groups.items()} != {
        17: 103,
        18: 103,
        19: 102,
        20: 102,
        21: 102,
    }:
        raise ValueError("seed644_frozen_stone_bin_quota_mismatch")
    if len({row.get("opening_cluster_id") for row in rows}) != 218:
        raise ValueError("seed644_frozen_opening_cluster_count_mismatch")
    for row in rows:
        outcome = row.get("exact_outcome")
        if type(outcome) is not int or outcome not in {-1, 0, 1}:
            raise ValueError("seed644_exact_outcome_not_common_wdl_label")
        for model in ("b512", "s615"):
            prediction = _finite(row.get(f"{model}_prediction"), f"{model}_prediction")
            if not -1.0 <= prediction <= 1.0:
                raise ValueError("seed644_root_prediction_outside_registered_scale")

    primary = _paired_mae_difference(rows)
    per_bin = {}
    for stone_bin, members in _group_by_bin(rows).items():
        values = [
            abs(float(row["s615_prediction"]) - float(row["exact_outcome"]))
            - abs(float(row["b512_prediction"]) - float(row["exact_outcome"]))
            for row in members
        ]
        per_bin[stone_bin] = {
            "count": len(members),
            "paired_mae_difference_s615_minus_b512": math.fsum(values) / len(values),
        }
    raw_pooled = _paired_error_summary(rows)
    bootstrap = opening_cluster_bootstrap(rows)
    high_tv_rows = [row for row in rows if row["state_id"] in high_tv_state_ids]
    divergent_rows = [row for row in rows if row["state_id"] in divergent_bc_state_ids]
    return {
        "cohort_count": len(rows),
        "primary": {
            "estimand": "fixed one-fifth-bin standardized paired MAE difference (S615−B512)",
            "estimate": primary,
            "threshold": PRACTICAL_THRESHOLD,
            "classification": _classify_primary(primary),
            "classification_uses_bootstrap": False,
        },
        "per_stone_bin": per_bin,
        "raw_pooled_paired_differences": raw_pooled,
        "b512": _model_secondary(rows, "b512"),
        "s615": _model_secondary(rows, "s615"),
        "calibration": {
            "fixed_edges": list(CALIBRATION_EDGES),
            "b512": _calibration(rows, "b512"),
            "s615": _calibration(rows, "s615"),
        },
        "opening_cluster_bootstrap": bootstrap,
        "high_tv_64_unchanged": {
            "count": len(high_tv_rows),
            "b512": _model_secondary(high_tv_rows, "b512"),
            "s615": _model_secondary(high_tv_rows, "s615"),
            "paired_difference": _paired_error_summary(high_tv_rows),
        },
        "bc_divergent_12_exploratory": {
            "count": len(divergent_rows),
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
                for row in divergent_rows
            ],
            "interpretation": "fixed exploratory cases only; no concordant comparison or causal inference",
        },
        "position_descriptors": {
            "exact_outcome_class": {
                label: _subset_summary(
                    rows, lambda row, value=value: row["exact_outcome"] == value
                )
                for label, value in (("loss", -1), ("draw", 0), ("win", 1))
            },
            "absolute_best_margin_band": {
                band: _subset_summary(
                    rows,
                    lambda row, band=band: (
                        _margin_band(row["best_exact_margin"]) == band
                    ),
                )
                for band in ("0", "1", "2-3", "4+")
            },
        },
        "limitations": [
            "Finite-cohort optimal-play outcome agreement is not historical target accuracy or playing strength.",
            "Opening-cluster intervals are descriptive stability intervals, not confidence intervals.",
            "B/C divergence is post-search and descriptive only.",
        ],
    }


def analyze_paired_exact_labeled_leaves(
    expansion_events: list[dict[str, Any]],
    simulation_traces: list[dict[str, Any]],
    exact_root_labels: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Conditionally compare exact-key-matched B/C network leaf predictions."""
    expected_value_sources = {"B": "S615", "C": "B512"}
    values: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        arm: {} for arm in expected_value_sources
    }
    occurrences: dict[str, dict[tuple[str, str], int]] = {
        arm: {} for arm in expected_value_sources
    }
    candidate_expansions = {arm: 0 for arm in expected_value_sources}
    for event in expansion_events:
        arm = event.get("arm")
        if arm not in expected_value_sources or event.get("expansion_index") == 0:
            continue
        candidate_expansions[arm] += 1
        state = event.get("state")
        if not isinstance(state, dict):
            raise ValueError("seed644_leaf_state_missing")
        state_sha256 = hashlib.sha256(
            json.dumps(
                state,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        if event.get("state_sha256") != state_sha256 or event.get(
            "side_to_move"
        ) != state.get("current_player"):
            raise ValueError("seed644_leaf_state_identity_or_player_mismatch")
        canonical = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        from ml.alphazero_lite.self_play import encode_state

        encoded = np.asarray(
            encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
        )
        float32_identity = hashlib.sha256(encoded.tobytes()).hexdigest()
        key = (canonical, float32_identity)
        value = _finite(event.get("value"), "leaf_value")
        if (
            event.get("value_source") != expected_value_sources[arm]
            or event.get("value_perspective") != "side_to_move"
            or not -1.0 <= value <= 1.0
        ):
            raise ValueError("seed644_leaf_route_or_perspective_mismatch")
        existing = values[arm].get(key)
        if existing is not None:
            if existing["state"] != state or not math.isclose(
                existing["prediction"], value, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError("seed644_repeated_leaf_prediction_inconsistent")
            occurrences[arm][key] += 1
        else:
            values[arm][key] = {"state": state, "prediction": value}
            occurrences[arm][key] = 1

    terminal_occurrences = {
        arm: sum(
            1
            for trace in simulation_traces
            if trace.get("arm") == arm and trace.get("terminal_leaf") is True
        )
        for arm in expected_value_sources
    }
    terminal_state_ids = {
        arm: {
            str(trace["selected_leaf_state_hash"])
            for trace in simulation_traces
            if trace.get("arm") == arm
            and trace.get("terminal_leaf") is True
            and isinstance(trace.get("selected_leaf_state_hash"), str)
        }
        for arm in expected_value_sources
    }
    exact_canonical_ids = {canonical for canonical, _float32 in exact_root_labels}
    terminal_exact_covered = {
        arm: len(terminal_state_ids[arm].intersection(exact_canonical_ids))
        for arm in expected_value_sources
    }
    exact_covered = {
        arm: set(values[arm]).intersection(exact_root_labels)
        for arm in expected_value_sources
    }
    paired_keys = exact_covered["B"].intersection(exact_covered["C"])
    if not paired_keys:
        return {
            "status": "unavailable",
            "reason": "no identical exact-labeled nonterminal leaf states were available in both B and C",
            "by_arm": {
                arm: {
                    "candidate_expansion_occurrences": candidate_expansions[arm],
                    "candidate_unique_states": len(values[arm]),
                    "exact_label_covered_unique_states": len(exact_covered[arm]),
                    "unmatched_unique_states": len(values[arm])
                    - len(exact_covered[arm]),
                    "terminal_leaf_occurrences": terminal_occurrences[arm],
                    "terminal_leaf_unique_states": len(terminal_state_ids[arm]),
                    "terminal_exact_label_covered_unique_states": terminal_exact_covered[
                        arm
                    ],
                }
                for arm in expected_value_sources
            },
            "paired_exact_labeled_unique_states": 0,
        }

    paired_rows = []
    for key in sorted(paired_keys):
        label = exact_root_labels[key]
        if label.get("player_perspective") != "side_to_move":
            raise ValueError("seed644_leaf_exact_label_perspective_mismatch")
        paired_rows.append(
            {
                "exact_outcome": label["exact_outcome"],
                "b512_prediction": values["C"][key]["prediction"],
                "s615_prediction": values["B"][key]["prediction"],
                "b512_expansion_occurrences": occurrences["C"][key],
                "s615_expansion_occurrences": occurrences["B"][key],
            }
        )
    b512 = _model_secondary(paired_rows, "b512")
    s615 = _model_secondary(paired_rows, "s615")
    return {
        "status": "available",
        "unique_state_metric": True,
        "by_arm": {
            arm: {
                "candidate_expansion_occurrences": candidate_expansions[arm],
                "candidate_unique_states": len(values[arm]),
                "exact_label_covered_unique_states": len(exact_covered[arm]),
                "unmatched_unique_states": len(values[arm]) - len(exact_covered[arm]),
                "terminal_leaf_occurrences": terminal_occurrences[arm],
                "terminal_leaf_unique_states": len(terminal_state_ids[arm]),
                "terminal_exact_label_covered_unique_states": terminal_exact_covered[
                    arm
                ],
            }
            for arm in expected_value_sources
        },
        "paired_exact_labeled_unique_states": len(paired_rows),
        "paired_expansion_occurrences": {
            "s615": sum(row["s615_expansion_occurrences"] for row in paired_rows),
            "b512": sum(row["b512_expansion_occurrences"] for row in paired_rows),
        },
        "b512": b512,
        "s615": s615,
        "paired_differences_s615_minus_b512": {
            "mae": s615["mae"] - b512["mae"],
            "mse": s615["mse"] - b512["mse"],
            "bias": s615["bias"] - b512["bias"],
        },
    }


def _margin_band(margin: Any) -> str:
    value = abs(int(margin))
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value <= 3:
        return "2-3"
    return "4+"
