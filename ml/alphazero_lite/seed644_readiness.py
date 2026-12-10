"""Read-only real-input readiness for the Seed 644 registered diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ml.alphazero_lite import experiment_lifecycle
from ml.alphazero_lite import experiment_readiness
from ml.alphazero_lite.seed642_raw_policy_exact_quality import authenticate_archive
from ml.alphazero_lite.seed643_mcts_attribution import (
    canonical_json,
    registered_input_digest,
    registered_input_path,
)
from ml.alphazero_lite.seed643_post_search_recovery import (
    authenticate_registered_inputs,
)
from ml.alphazero_lite.seed644_historical_input_binding import bind_historical_inputs
from ml.alphazero_lite.self_play import encode_state


EXPERIMENT_ID = "seed644-retrospective-value-function-quality"
SOURCE_REGISTRATION = Path(
    "docs/experiments/seed643-prospective-controlled-mcts-attribution/registration.json"
)
RECOVERY_REGISTRATION = Path(
    "docs/experiments/seed643-post-search-recovery/registration.json"
)
DIAGNOSTIC_REGISTRATION = Path(
    "docs/experiments/seed644-retrospective-value-function-quality/registration.json"
)
HISTORICAL_SOURCE_ROOT = Path(
    "docs/experiments/seed644-retrospective-value-function-quality/inputs/"
    "seed643-historical-worktree-inputs/seed643-prospective-controlled-mcts-attribution/"
)
EXPECTED_ARMS = {
    "A": ("B512", "B512"),
    "B": ("S615", "S615"),
    "C": ("S615", "B512"),
}
EXPECTED_ROWS = {"search-records.jsonl": 1536, "network-expansions.jsonl": 161637}
TRAINING_INPUTS = {
    "b512_config": Path("docs/data/seed599-replay-coverage/training-B.json"),
    "b512_receipt": Path(
        "docs/data/seed599-replay-coverage/training-run-B/training-receipt.json"
    ),
    "b512_model": Path(
        "docs/data/seed599-replay-coverage/training-run-B/seed599-arm-B-update-512.npz"
    ),
    "s615_registration": Path(
        "docs/data/seed615-source-opening-diversity/registration.json"
    ),
    "s615_freeze": Path(
        "docs/data/seed615-source-opening-diversity/training-execution-freeze-v3.json"
    ),
    "s615_integrity": Path(
        "docs/data/seed615-source-opening-diversity/training-run-S615/training-integrity-report.json"
    ),
    "s615_receipt": Path(
        "docs/data/seed615-source-opening-diversity/training-run-S615/training-receipt.json"
    ),
    "s615_model": Path(
        "docs/data/seed615-source-opening-diversity/training-run-S615/seed615-S615-update-512.npz"
    ),
    "parent_model": Path(
        "docs/data/seed552-c108-serving-p/runtime-artifacts/P-E4/model.npz"
    ),
}


def _rows(raw: bytes, label: str) -> Iterator[dict[str, Any]]:
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"seed644_readiness_invalid_jsonl:{label}:{line_number}"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(
                f"seed644_readiness_non_object_jsonl:{label}:{line_number}"
            )
        yield row


def _unique_input(registration: dict[str, Any], suffix: str) -> tuple[Path, str]:
    matches = [
        (Path(path), digest)
        for path, digest in registration["input_artifacts"].items()
        if path.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed644_registered_input_not_unique:{suffix}")
    return matches[0]


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(
            member.stat().st_size for member in path.rglob("*") if member.is_file()
        )
    raise FileNotFoundError(f"seed644_registered_input_not_file_or_directory:{path}")


def _resource_preflight(registration: dict[str, Any]) -> dict[str, int]:
    copied_bytes = 0
    expanded_archive_bytes = 0
    for raw_path, expected_digest in registration["input_artifacts"].items():
        path = Path(raw_path)
        if experiment_lifecycle.artifact_sha256(path) != expected_digest:
            if raw_path.endswith("docs/experiment-execution-protocol.md"):
                continue
            raise ValueError(
                f"seed644_resource_preflight_input_digest_mismatch:{raw_path}"
            )
        copied_bytes += _size(path)
        if path.name.endswith("archive-manifest.json"):
            sidecar = json.loads(path.read_bytes())
            expanded_archive_bytes += sum(
                int(member["size_bytes"]) for member in sidecar.get("files", [])
            )
    additional_copy_reserve = copied_bytes
    execution_peak = copied_bytes + additional_copy_reserve + expanded_archive_bytes
    verification_peak = copied_bytes + additional_copy_reserve + expanded_archive_bytes
    maximum_live_scratch = max(execution_peak, verification_peak)
    budgets = registration["resource_budgets"]
    scratch_limit = budgets["scratch_storage_limit_bytes"]
    if maximum_live_scratch > scratch_limit:
        raise OSError("seed644_scratch_storage_estimate_exceeds_registered_limit")
    return {
        "registered_input_copy_bytes": copied_bytes,
        "additional_physical_copy_reserve_bytes": additional_copy_reserve,
        "archive_extraction_member_bytes": expanded_archive_bytes,
        "execution_authentication_peak_scratch_estimate_bytes": execution_peak,
        "independent_verification_peak_scratch_estimate_bytes": verification_peak,
        "maximum_live_scratch_estimate_bytes": maximum_live_scratch,
        "scratch_storage_limit_bytes": scratch_limit,
        "minimum_free_disk_bytes": budgets["minimum_free_disk_bytes"],
        "output_storage_limit_bytes": budgets["output_storage_limit_bytes"],
        "peak_estimate_excludes_output_directory": True,
        "independent_verification_runs_separately": True,
    }


def verify_root_prediction_coverage(
    search_records: bytes,
    network_expansions: bytes,
    model_identities: dict[str, str],
) -> dict[str, Any]:
    """Check root record and routing completeness without calculating errors."""
    searches: dict[tuple[str, str], dict[str, Any]] = {}
    population_indices: dict[int, str] = {}
    canonical_identities: set[str] = set()
    for row in _rows(search_records, "search-records.jsonl"):
        key = (str(row.get("state_id")), str(row.get("arm")))
        state = row.get("root_state")
        if (
            key in searches
            or row.get("arm") not in EXPECTED_ARMS
            or not isinstance(state, dict)
            or row.get("state_id") != row.get("canonical_identity")
            or row.get("canonical_identity")
            != hashlib.sha256(canonical_json(state)).hexdigest()
            or row.get("production_float32_identity")
            != hashlib.sha256(
                np.asarray(
                    encode_state(state, input_encoding="kalah_v3"), dtype="<f4"
                ).tobytes()
            ).hexdigest()
            or type(row.get("population_index")) is not int
            or not isinstance(row.get("legal_actions"), list)
            or len(set(row["legal_actions"])) != len(row["legal_actions"])
            or any(
                type(action) is not int or action < 0 for action in row["legal_actions"]
            )
        ):
            raise ValueError("seed644_root_search_duplicate_or_arm_invalid")
        population_index = row["population_index"]
        previous_id = population_indices.setdefault(population_index, row["state_id"])
        if previous_id != row["state_id"]:
            raise ValueError("seed644_population_index_identity_mismatch")
        canonical_identities.add(row["canonical_identity"])
        searches[key] = row
    if (
        len(searches) != 1536
        or len(population_indices) != 512
        or set(population_indices) != set(range(512))
        or len(canonical_identities) != 512
    ):
        raise ValueError("seed644_root_search_coverage_invalid")

    roots: dict[tuple[str, str], dict[str, Any]] = {}
    for event in _rows(network_expansions, "network-expansions.jsonl"):
        if event.get("expansion_index") != 0:
            continue
        key = (str(event.get("state_id")), str(event.get("arm")))
        if key in roots or key not in searches:
            raise ValueError("seed644_root_expansion_identity_invalid")
        prior_source, value_source = EXPECTED_ARMS[key[1]]
        search = searches[key]
        value = event.get("value")
        if (
            event.get("state") != search.get("root_state")
            or event.get("state_sha256")
            != hashlib.sha256(canonical_json(event.get("state"))).hexdigest()
            or event.get("side_to_move") != event["state"].get("current_player")
            or event.get("prior_source") != prior_source
            or event.get("value_source") != value_source
            or event.get("value_source_sha256") != model_identities[value_source]
            or search.get("prior_source") != prior_source
            or search.get("value_source") != value_source
            or search.get("value_perspective") != "side_to_move"
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not -1.0 <= float(value) <= 1.0
            or event.get("value_perspective") != "side_to_move"
        ):
            raise ValueError("seed644_root_expansion_route_or_semantics_invalid")
        roots[key] = event
    if set(roots) != set(searches) or len({state for state, _arm in roots}) != 512:
        raise ValueError("seed644_paired_root_coverage_incomplete")

    c_a_max_abs_difference = 0.0
    for state_id in sorted({state for state, _arm in roots}):
        a = roots[(state_id, "A")]
        b = roots[(state_id, "B")]
        c = roots[(state_id, "C")]
        if not (a["state"] == b["state"] == c["state"]):
            raise ValueError("seed644_cross_arm_root_state_mismatch")
        delta = abs(float(c["value"]) - float(a["value"]))
        c_a_max_abs_difference = max(c_a_max_abs_difference, delta)
        if delta > 1e-6:
            raise ValueError("seed644_c_arm_b512_routing_consistency_failed")
    return {
        "states": 512,
        "root_predictions_by_arm": {arm: 512 for arm in EXPECTED_ARMS},
        "root_search_rows": len(searches),
        "root_expansion_rows": len(roots),
        "c_vs_a_b512_routing_max_abs_difference": c_a_max_abs_difference,
        "scientific_error_contrasts_calculated": False,
    }


def authenticate_exact_label_coverage(
    registration: dict[str, Any],
    search_records: bytes,
    accepted_members: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str], set[str]]:
    """Authenticate structural exact-label coverage without error calculations."""
    archive_path = registered_input_path(
        registration,
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst",
    )
    sidecar_path = registered_input_path(
        registration,
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json",
    )
    exact_members = authenticate_archive(
        archive_path,
        sidecar_path,
        expected_archive_sha256=registered_input_digest(registration, archive_path),
        expected_sidecar_sha256=registered_input_digest(registration, sidecar_path),
        expected_experiment_id="seed641-prospective-complete-exact-oracle-benchmark",
        expected_attempt_id="attempt-0001",
        retained_members={"primary-results.jsonl"},
    )
    exact_rows = list(
        _rows(exact_members["primary-results.jsonl"], "seed641-primary-results")
    )
    if len(exact_rows) != 512:
        raise ValueError("seed644_exact_root_label_count_invalid")
    by_index = {row.get("population_index"): row for row in exact_rows}
    identities = {row.get("canonical_identity") for row in exact_rows}
    margins = 0
    for row in exact_rows:
        action_margins = row.get("action_margins")
        if (
            not isinstance(action_margins, dict)
            or not action_margins
            or any(type(value) is not int for value in action_margins.values())
            or row.get("margin_perspective") != "root_side_to_move"
            or row.get("complete_legal_action_coverage") is not True
            or type(row.get("best_margin")) is not int
            or row["best_margin"] != max(action_margins.values())
            or row.get("optimal_actions")
            != sorted(
                int(action)
                for action, value in action_margins.items()
                if value == row.get("best_margin")
            )
        ):
            raise ValueError("seed644_exact_root_label_semantics_invalid")
        margins += len(action_margins)
    if set(by_index) != set(range(512)) or len(identities) != 512 or margins != 2003:
        raise ValueError("seed644_exact_label_population_completeness_invalid")

    search_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in _rows(search_records, "search-records.jsonl"):
        search_by_id.setdefault(row["state_id"], {})[row["arm"]] = row
    if set(search_by_id) != identities or any(
        set(arms) != {"A", "B", "C"} for arms in search_by_id.values()
    ):
        raise ValueError("seed644_exact_label_to_root_search_join_invalid")
    for row in exact_rows:
        root = search_by_id[row["canonical_identity"]]["A"]
        exact_actions = {str(action) for action in row["action_margins"]}
        if (
            row.get("state") != root.get("root_state")
            or row.get("production_float32_identity")
            != root.get("production_float32_identity")
            or row.get("population_index") != root.get("population_index")
            or set(map(int, row.get("legal_actions", [])))
            != set(map(int, root.get("legal_actions", [])))
            or exact_actions
            != {str(action) for action in root.get("legal_actions", [])}
        ):
            raise ValueError("seed644_exact_label_legal_action_join_mismatch")

    subset_payload = json.loads(
        accepted_members["seed639"]["seed639-output/diagnostic-subset.json"]
    )
    high_tv_ids = {row["canonical_identity"] for row in subset_payload["selected_rows"]}
    divergent_ids = {
        state_id
        for state_id, arms in search_by_id.items()
        if arms["B"].get("selected_action") != arms["C"].get("selected_action")
    }
    if (
        len(high_tv_ids) != 64
        or not high_tv_ids.issubset(identities)
        or len(divergent_ids) != 12
    ):
        raise ValueError("seed644_frozen_secondary_membership_invalid")
    summary = {
        "exact_root_states": len(exact_rows),
        "exact_legal_action_margins": margins,
        "exact_root_identity_join_count": len(identities),
        "high_tv_subset_count_unchanged": len(high_tv_ids),
        "bc_action_divergent_case_count": len(divergent_ids),
        "bc_action_divergent_state_ids": sorted(divergent_ids),
        "scientific_error_contrasts_calculated": False,
    }
    return summary, exact_rows, high_tv_ids, divergent_ids


def authenticate_training_lineage(repository_root: Path) -> dict[str, Any]:
    """Authenticate update scope and parameter identity without model inference."""
    artifacts = {
        name: json.loads((repository_root / path).read_bytes())
        for name, path in TRAINING_INPUTS.items()
        if name.endswith(("config", "receipt", "registration", "freeze", "integrity"))
    }

    b_config = artifacts["b512_config"]
    b_receipt = artifacts["b512_receipt"]
    s_registration = artifacts["s615_registration"]
    s_freeze = artifacts["s615_freeze"]
    s_integrity = artifacts["s615_integrity"]
    s_receipt = artifacts["s615_receipt"]
    common_parent = "2ecc98ac7e7cd3968d08b599be96da883387b62f9c47b134b9ff11b2ac3edbad"
    if (
        b_config.get("parent_checkpoint_sha256") != common_parent
        or b_config.get("updates") != 512
        or b_config.get("loss") != "masked policy cross-entropy only; no value loss"
        or not b_receipt.get("frozen_parameters_unchanged")
        or b_receipt.get("parent_checkpoint_sha256") != common_parent
        or s_registration.get("treatment", {}).get("initial_checkpoint_sha256")
        != common_parent
        or s_registration.get("treatment", {}).get("loss")
        != "masked policy cross-entropy only; no value loss"
        or s_registration.get("treatment", {}).get("updates") != 512
        or s_freeze.get("bindings", {}).get("parent_checkpoint_sha256") != common_parent
        or s_integrity.get("frozen_parameters_unchanged") is not True
        or s_receipt.get("frozen_parameters_unchanged") is not True
        or s_receipt.get("parent_checkpoint_sha256") != common_parent
    ):
        raise ValueError("seed644_training_lineage_receipt_mismatch")

    models = {
        name: np.load(repository_root / TRAINING_INPUTS[name], allow_pickle=False)
        for name in ("b512_model", "s615_model", "parent_model")
    }
    names = set(models["b512_model"].files)
    if any(set(model.files) != names for model in models.values()):
        raise ValueError("seed644_checkpoint_tensor_inventory_mismatch")
    value_head_names = {"w_value", "b_value", "w_value_hidden", "b_value_hidden"}
    trunk_names = {
        name
        for name in names
        if name in {"w_input", "b_input"}
        or name.startswith(("w_residual_", "b_residual_"))
    }
    if not value_head_names.issubset(names) or not trunk_names:
        raise ValueError("seed644_checkpoint_tensor_roles_unrecognized")

    equal_to_parent = {
        model_name: {
            name: bool(
                np.array_equal(models[model_name][name], models["parent_model"][name])
            )
            for name in sorted(names)
        }
        for model_name in ("b512_model", "s615_model")
    }
    equal_between = {
        name: bool(
            np.array_equal(models["b512_model"][name], models["s615_model"][name])
        )
        for name in sorted(names)
    }
    if (
        any(
            not any(not equal_to_parent[model][name] for name in trunk_names)
            for model in equal_to_parent
        )
        or any(
            equal_to_parent[model][name] is False
            for model in equal_to_parent
            for name in value_head_names
        )
        or any(not equal_between[name] for name in value_head_names)
    ):
        raise ValueError("seed644_checkpoint_tensor_change_contract_mismatch")

    return {
        "authenticated_parent_checkpoint_sha256": common_parent,
        "b512_and_s615_updates": 512,
        "value_loss_used_at_b512_update": False,
        "value_loss_used_at_s615_update": False,
        "shared_trunk_tensor_count": len(trunk_names),
        "shared_trunk_tensors_changed_from_parent": {
            model: sorted(
                name for name in trunk_names if not equal_to_parent[model][name]
            )
            for model in equal_to_parent
        },
        "value_head_tensor_names": sorted(value_head_names),
        "value_head_unchanged_from_parent": {
            model: all(equal_to_parent[model][name] for name in value_head_names)
            for model in equal_to_parent
        },
        "value_head_identical_between_b512_and_s615": all(
            equal_between[name] for name in value_head_names
        ),
        "all_tensor_equality_to_parent": equal_to_parent,
        "all_tensor_equality_between_models": equal_between,
        "historical_target_lineage_limitation": (
            "B512 and S615 share the authenticated frozen P-E4 value head and neither 512-update policy-only run optimized value loss. The Seed 622 provenance audit records missing P-E4 training-state ancestry; the historical target recipe/transform before this shared parent is therefore incomplete. Do not attribute any contrast to particular training updates or call it historical-target accuracy."
        ),
        "model_inference_performed": False,
    }


def authenticate_historical_value_semantics(repository_root: Path) -> dict[str, Any]:
    """Bind value interpretation to the archived evaluator and search source."""
    arena_path = repository_root / HISTORICAL_SOURCE_ROOT / "ml/alphazero_lite/arena.py"
    self_play_path = (
        repository_root / HISTORICAL_SOURCE_ROOT / "ml/alphazero_lite/self_play.py"
    )
    arena = arena_path.read_text(encoding="utf-8")
    self_play = self_play_path.read_text(encoding="utf-8")
    checks = {
        "arena_terminal_evaluator": (
            "# PUCT owns exact terminal outcomes; never compose model outputs here."
            in arena
        ),
        "terminal_outcome_perspective": (
            "return 1.0 if game.winner == game.current_player else -1.0" in self_play
        ),
        "backup_perspective": (
            "if child.game.current_player != node.game.current_player:\n            value = -value"
            in self_play
        ),
    }
    if not all(checks.values()):
        raise ValueError("seed644_historical_value_semantics_evidence_missing")
    return {
        "historical_evaluator_terminal_handling": (
            "Terminal games are handled by PUCT's exact game outcome, not a model-value substitution."
        ),
        "terminal_outcome_perspective": (
            "The exact terminal scalar is signed from the current player to move."
        ),
        "value_backup_perspective": (
            "Recursive backups negate only when current-player identity changes, including Kalah extra turns."
        ),
        "signed_heuristic_agreement_interpretation": (
            "The primary absolute-error contrast is finite-cohort agreement between signed heuristic values and common exact W/D/L outcomes; it is not historical-target accuracy, calibrated probability, or playing strength."
        ),
        "source_sha256": {
            "arena.py": hashlib.sha256(arena.encode("utf-8")).hexdigest(),
            "self_play.py": hashlib.sha256(self_play.encode("utf-8")).hexdigest(),
        },
        "checks": checks,
        "model_inference_performed": False,
    }


def authenticate_diagnostic_inputs(
    repository_root: Path,
    scratch_root: Path,
    *,
    synthetic_fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Authenticate the registered inputs and return raw, uncontrasted evidence."""
    repository_root = repository_root.resolve(strict=True)
    if synthetic_fixture_path is not None:
        return authenticate_synthetic_diagnostic_inputs(
            repository_root,
            scratch_root,
            synthetic_fixture_path=synthetic_fixture_path,
        )
    scratch_root = scratch_root.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("seed644_readiness_scratch_must_be_new")
    scratch_root.mkdir(parents=True)

    source_path = repository_root / SOURCE_REGISTRATION
    recovery_path = repository_root / RECOVERY_REGISTRATION
    diagnostic_path = repository_root / DIAGNOSTIC_REGISTRATION
    source_registration = json.loads(source_path.read_bytes())
    recovery_registration = json.loads(recovery_path.read_bytes())
    diagnostic_registration = json.loads(diagnostic_path.read_bytes())
    resource_preflight = _resource_preflight(diagnostic_registration)
    archive_path, archive_digest = _unique_input(
        diagnostic_registration, "seed643-post-search-recovery--recovery-0002.tar.zst"
    )
    sidecar_path, sidecar_digest = _unique_input(
        diagnostic_registration,
        "seed643-post-search-recovery--recovery-0002.archive-manifest.json",
    )
    binding = bind_historical_inputs(
        source_registration=source_registration,
        recovery_registration=recovery_registration,
        archive_path=archive_path,
        sidecar_path=sidecar_path,
        expected_archive_sha256=archive_digest,
        expected_sidecar_sha256=sidecar_digest,
        scratch_root=scratch_root / "historical-binding",
        protocol_snapshot_path=repository_root
        / "docs/experiments/seed644-retrospective-value-function-quality/inputs/seed643-experiment-execution-protocol.md",
        historical_snapshot_root=repository_root
        / "docs/experiments/seed644-retrospective-value-function-quality/inputs/seed643-historical-worktree-inputs",
    )
    if (
        binding["recovery_archive_member_count"]
        > diagnostic_registration["resource_budgets"]["maximum_archive_members"]
    ):
        raise ValueError("seed644_recovery_archive_member_budget_exceeded")
    rebound_registration_inputs = experiment_lifecycle.copy_registered_inputs(
        diagnostic_registration,
        scratch_root / "registered-input-inventory",
    )
    authenticated = authenticate_registered_inputs(
        source_path,
        recovery_path,
        scratch_root / "production-input-copies",
        source_input_overrides={
            path: source
            for path, source in binding["source_overrides"].items()
            if path in source_registration["input_artifacts"]
        },
    )

    rows = {
        name: sum(1 for _row in _rows(authenticated["search_members"][name], name))
        for name in EXPECTED_ROWS
    }
    if rows != EXPECTED_ROWS:
        raise ValueError("seed644_search_archive_row_counts_invalid")
    model_identities = {
        model: digest
        for model, digest in source_registration["checkpoint_identity"].items()
    }
    root_coverage = verify_root_prediction_coverage(
        authenticated["search_members"]["search-records.jsonl"],
        authenticated["search_members"]["network-expansions.jsonl"],
        model_identities,
    )
    training_lineage = authenticate_training_lineage(repository_root)
    value_semantics = authenticate_historical_value_semantics(repository_root)
    exact_coverage, exact_rows, high_tv_ids, divergent_ids = (
        authenticate_exact_label_coverage(
            authenticated["registration"],
            authenticated["search_members"]["search-records.jsonl"],
            authenticated["accepted_members"],
        )
    )
    source_input_paths = [
        experiment_lifecycle.registered_input_path(authenticated["registration"], raw)
        for raw in authenticated["registration"]["input_artifacts"]
    ]
    if any(not path.is_relative_to(scratch_root) for path in source_input_paths):
        raise ValueError("seed644_production_input_copy_fallback_detected")

    readiness_summary = {
        "schema": "seed644-real-input-readiness-v1",
        "status": "passed",
        "experiment_id": EXPERIMENT_ID,
        "source_commit": experiment_lifecycle._git(
            repository_root, "rev-parse", "HEAD"
        ),
        "registered_inputs": len(diagnostic_registration["input_artifacts"]),
        "authenticated_registration_inputs": len(rebound_registration_inputs),
        "inherited_registered_input_count": authenticated["registered_input_count"],
        "historical_protocol_binding": {
            key: value
            for key, value in binding.items()
            if key not in {"source_overrides", "binding_manifest"}
        }
        | {"binding_manifest": binding["binding_manifest"]},
        "recovery_archive_member_count": binding["recovery_archive_member_count"],
        "search_archive_row_counts": rows,
        "root_prediction_coverage": root_coverage,
        "exact_label_coverage": exact_coverage,
        "training_lineage": training_lineage,
        "historical_value_semantics": value_semantics,
        "resource_preflight": resource_preflight,
        "input_fallback_used": False,
        "scientific_workloads_performed": [],
    }
    return {
        "authenticated": authenticated,
        "exact_rows": exact_rows,
        "high_tv_ids": high_tv_ids,
        "divergent_ids": divergent_ids,
        "readiness": readiness_summary,
    }


def authenticate_synthetic_diagnostic_inputs(
    repository_root: Path,
    scratch_root: Path,
    *,
    synthetic_fixture_path: Path,
) -> dict[str, Any]:
    """Authenticate synthetic archive fixtures through shared production consumers.

    This test-only fixture adapter intentionally substitutes synthetic artifact
    registrations and archives, but still uses the shared lifecycle copier,
    historical-member binder, archive verifier and the same structural root
    join checks as real readiness and execution.
    """
    repository_root = repository_root.resolve(strict=True)
    scratch_root = scratch_root.absolute()
    if scratch_root.exists() or scratch_root.is_symlink():
        raise FileExistsError("seed644_synthetic_input_scratch_must_be_new")
    scratch_root.mkdir(parents=True)

    diagnostic_path = repository_root / DIAGNOSTIC_REGISTRATION
    diagnostic_registration = json.loads(diagnostic_path.read_bytes())
    fixture_path = synthetic_fixture_path.resolve(strict=True)
    fixture_key = str(fixture_path)
    if fixture_key not in diagnostic_registration["input_artifacts"]:
        raise PermissionError("seed644_synthetic_fixture_not_registered")
    copied_inputs = experiment_lifecycle.copy_registered_inputs(
        diagnostic_registration,
        scratch_root / "registered-input-copies",
    )
    fixture = json.loads(copied_inputs[fixture_key].read_bytes())
    if (
        fixture.get("schema") != "seed644-synthetic-input-fixture-v1"
        or diagnostic_registration.get("experiment_id") != EXPERIMENT_ID
        or fixture.get("source_registration_path") != SOURCE_REGISTRATION.as_posix()
        or fixture.get("recovery_registration_path") != RECOVERY_REGISTRATION.as_posix()
        or fixture.get("expected_search_records") != 1536
        or fixture.get("expected_root_expansions") != 1536
        or not isinstance(fixture.get("historical_worktree_roots"), dict)
    ):
        raise ValueError("seed644_synthetic_fixture_schema_invalid")
    source_path = repository_root / SOURCE_REGISTRATION
    recovery_path = repository_root / RECOVERY_REGISTRATION
    source_registration = json.loads(source_path.read_bytes())
    recovery_registration = json.loads(recovery_path.read_bytes())

    archive_path, archive_digest = _unique_input(
        diagnostic_registration, "seed643-post-search-recovery--recovery-0002.tar.zst"
    )
    sidecar_path, sidecar_digest = _unique_input(
        diagnostic_registration,
        "seed643-post-search-recovery--recovery-0002.archive-manifest.json",
    )
    binding = bind_historical_inputs(
        source_registration=source_registration,
        recovery_registration=recovery_registration,
        archive_path=archive_path,
        sidecar_path=sidecar_path,
        expected_archive_sha256=archive_digest,
        expected_sidecar_sha256=sidecar_digest,
        scratch_root=scratch_root / "historical-binding",
        protocol_snapshot_path=repository_root
        / "docs/experiments/seed644-retrospective-value-function-quality/inputs/seed643-experiment-execution-protocol.md",
        historical_snapshot_root=repository_root
        / "docs/experiments/seed644-retrospective-value-function-quality/inputs/seed643-historical-worktree-inputs",
        historical_worktree_roots=fixture["historical_worktree_roots"],
    )
    source_copies = experiment_lifecycle.copy_registered_inputs(
        source_registration,
        scratch_root / "source-registration-copies",
        source_overrides={
            path: source
            for path, source in binding["source_overrides"].items()
            if path in source_registration["input_artifacts"]
        },
    )
    recovery_copies = experiment_lifecycle.copy_registered_inputs(
        recovery_registration,
        scratch_root / "recovery-registration-copies",
        source_overrides={
            path: source
            for path, source in binding["source_overrides"].items()
            if path in recovery_registration["input_artifacts"]
        },
    )
    if len(recovery_copies) != len(recovery_registration["input_artifacts"]):
        raise ValueError("seed644_synthetic_recovery_input_copy_count_invalid")
    source_copy_registration = dict(source_registration)
    source_copy_registration["require_physical_input_copies"] = True
    source_copy_registration["physical_input_path_map"] = {
        original: str(physical) for original, physical in source_copies.items()
    }

    search_archive = registered_input_path(
        source_copy_registration,
        "seed643-prospective-controlled-mcts-attribution--attempt-0002.tar.zst",
    )
    search_sidecar = registered_input_path(
        source_copy_registration,
        "seed643-prospective-controlled-mcts-attribution--attempt-0002.archive-manifest.json",
    )
    search_members = authenticate_archive(
        search_archive,
        search_sidecar,
        expected_archive_sha256=registered_input_digest(
            source_copy_registration, search_archive
        ),
        expected_sidecar_sha256=registered_input_digest(
            source_copy_registration, search_sidecar
        ),
        expected_experiment_id="seed643-prospective-controlled-mcts-attribution",
        expected_attempt_id="attempt-0002",
        expected_status="failed",
        retained_members={
            "search-records.jsonl",
            "network-expansions.jsonl",
            "simulation-traces.jsonl",
        },
    )
    subset_path, _subset_digest = _unique_input(
        diagnostic_registration, "diagnostic-subset.json"
    )
    copied_subset = copied_inputs[str(subset_path)]
    accepted_members = {
        "seed639": {"seed639-output/diagnostic-subset.json": copied_subset.read_bytes()}
    }
    rows = {
        name: sum(1 for _row in _rows(search_members[name], name))
        for name in ("search-records.jsonl", "network-expansions.jsonl")
    }
    if (
        rows["search-records.jsonl"] != fixture["expected_search_records"]
        or sum(
            1
            for event in _rows(
                search_members["network-expansions.jsonl"], "network-expansions.jsonl"
            )
            if event.get("expansion_index") == 0
        )
        != fixture["expected_root_expansions"]
    ):
        raise ValueError("seed644_synthetic_search_archive_row_counts_invalid")
    model_identities = source_registration["checkpoint_identity"]
    root_coverage = verify_root_prediction_coverage(
        search_members["search-records.jsonl"],
        search_members["network-expansions.jsonl"],
        model_identities,
    )
    exact_coverage, exact_rows, high_tv_ids, divergent_ids = (
        authenticate_exact_label_coverage(
            source_copy_registration,
            search_members["search-records.jsonl"],
            accepted_members,
        )
    )
    lineage_path, _lineage_digest = _unique_input(
        diagnostic_registration, "synthetic-training-lineage.json"
    )
    training_lineage = json.loads(copied_inputs[str(lineage_path)].read_bytes())
    value_semantics = authenticate_historical_value_semantics(repository_root)
    resource_preflight = _resource_preflight(diagnostic_registration)
    if (
        binding["recovery_archive_member_count"]
        > diagnostic_registration["resource_budgets"]["maximum_archive_members"]
    ):
        raise ValueError("seed644_synthetic_archive_member_limit_exceeded")
    binding_summary = {
        key: value for key, value in binding.items() if key != "source_overrides"
    }
    return {
        "authenticated": {
            "registration": source_copy_registration,
            "recovery_registration": recovery_registration,
            "registered_input_count": len(
                set(source_registration["input_artifacts"])
                | set(recovery_registration["input_artifacts"])
            ),
            "search_members": search_members,
            "accepted_members": accepted_members,
        },
        "exact_rows": exact_rows,
        "high_tv_ids": high_tv_ids,
        "divergent_ids": divergent_ids,
        "readiness": {
            "schema": "seed644-real-input-readiness-v1",
            "status": "passed",
            "synthetic_fixture": True,
            "registered_inputs": len(diagnostic_registration["input_artifacts"]),
            "authenticated_registration_inputs": len(copied_inputs),
            "inherited_registered_input_count": len(
                set(source_registration["input_artifacts"])
                | set(recovery_registration["input_artifacts"])
            ),
            "historical_protocol_binding": binding_summary,
            "recovery_archive_member_count": binding["recovery_archive_member_count"],
            "search_archive_row_counts": rows,
            "root_prediction_coverage": root_coverage,
            "exact_label_coverage": exact_coverage,
            "training_lineage": training_lineage,
            "historical_value_semantics": value_semantics,
            "resource_preflight": resource_preflight,
            "input_fallback_used": False,
            "scientific_workloads_performed": [],
        },
    }


def run_readiness(repository_root: Path, scratch_root: Path) -> dict[str, Any]:
    """Run the same input consumer as execution without calculating error contrasts."""
    return authenticate_diagnostic_inputs(repository_root, scratch_root)["readiness"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result = experiment_readiness.check_readiness(
        args.repo,
        args.scratch,
        args.report,
        lambda scratch: run_readiness(args.repo, scratch),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
