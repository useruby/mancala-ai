"""Independent verifier for the Seed 640 exact-oracle calibration."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from ml.alphazero_lite.experiment_lifecycle import (
    artifact_sha256,
    load_worktree_registration,
)
from ml.alphazero_lite.kalah_rules import KalahGame
from ml.alphazero_lite.seed640_authorization import authorize_execution

EXPECTED_NATIVE_SHA256 = (
    "d898ed68e5d8a5aade35c2f148efd758478ef1c27bed934ba601b9aa353b1e48"
)
EXPECTED_TABLEBASE_SHA256 = (
    "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7"
)
EXPECTED_SOURCE_SHA256 = (
    "15547ffccaecf940c02fd9e74fc2f52db15dca9718cadbe455e08ea1f4e20956"
)
MEMORY_LIMIT_BYTES = 17_179_869_184
WALL_LIMIT_SECONDS = 86_400
SELECTION_INDICES = {
    17: [44, 56, 55, 11],
    18: [148, 173, 110, 168],
    19: [223, 230, 275, 277],
    20: [359, 364, 314, 360],
    21: [419, 452, 493, 458],
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _exact_optima(action_margins: dict[int, int]) -> list[int]:
    if not action_margins:
        raise ValueError("independent_verifier_empty_action_map")
    best = max(action_margins.values())
    return sorted(move for move, margin in action_margins.items() if margin == best)


def _require_complete_action_map(
    game: KalahGame, action_margins: dict[int, int]
) -> None:
    if set(action_margins) != set(game.possible_moves()) or any(
        type(value) is not int for value in action_margins.values()
    ):
        raise ValueError("independent_verifier_action_coverage_or_type_error")


def _write_report_exclusive(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write((json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
        stream.flush()


def _load_population(archive: Path) -> dict[str, Any]:
    compressed = subprocess.run(
        ["zstd", "-q", "-d", "-c", str(archive)],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:") as bundle:
        member = bundle.extractfile("population/population.json")
        if member is None:
            raise ValueError("seed636_population_member_missing")
        raw = member.read()
    if (
        _sha256(raw)
        != "689269182824d86d55261b8c89141bbc578867339cc1adce695f57da2c7fc6fc"
    ):
        raise ValueError("seed636_population_member_hash_mismatch")
    return json.loads(raw)


def _reconstruct_selection(
    cohort: dict[str, Any], manifest_path: Path, archive_path: Path
) -> None:
    manifest = json.loads(manifest_path.read_bytes())
    population = _load_population(archive_path)
    selected = population["selection"]["states"]
    manifest_states = manifest["states"]
    observed_indices = []
    for stones, indexes in SELECTION_INDICES.items():
        for index in indexes:
            source = selected[index]
            binding = manifest_states[index]
            row = cohort["states"][len(observed_indices)]
            state = source["state"]
            game = KalahGame.from_state(state)
            canonical = _sha256(
                json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
            )
            if (
                row.get("population_index") != index
                or row.get("active_pit_stones") != stones
                or source.get("active_pit_stones") != stones
                or binding.get("i") != index
                or binding.get("canonical_identity") != source.get("canonical_identity")
                or canonical != source.get("canonical_identity")
                or row.get("canonical_identity") != canonical
                or row.get("state") != state
                or row.get("legal_actions") != game.possible_moves()
                or row.get("legal_actions") != source.get("legal_actions")
                or row.get("production_float32_identity")
                != source.get("production_float32_identity")
                or row.get("active_pit_stones") != sum(game.pits)
                or row.get("side_to_move") != game.current_player
                or game.over()
            ):
                raise ValueError(
                    f"independent_selection_reconstruction_mismatch:{index}"
                )
            observed_indices.append(index)
    if len(observed_indices) != 20 or len(set(observed_indices)) != 20:
        raise ValueError("independent_selection_size_or_uniqueness_mismatch")


def _fresh_solver_probe(
    binary: Path, tablebase: Path, cohort: dict[str, Any]
) -> list[dict[str, Any]]:
    from ml.alphazero_lite.native_exact_root_tablebase import NativeExactRootTablebase

    output = []
    with NativeExactRootTablebase(binary, tablebase) as oracle:
        oracle.warm()
        for row in cohort["states"]:
            game = KalahGame.from_state(row["state"])
            observed = oracle.root_action_margins(game, game.current_player)
            _require_complete_action_map(game, observed)
            output.append(
                {
                    "population_index": row["population_index"],
                    "canonical_identity": row["canonical_identity"],
                    "action_margins": {
                        str(move): observed[move] for move in sorted(observed)
                    },
                    "optimal_actions": _exact_optima(observed),
                }
            )
    return output


def verify(
    attempt_dir: Path,
    *,
    output_path: Path,
    tablebase: Path,
    historical_native: Path,
    archive: Path,
    selected_manifest: Path,
) -> dict[str, Any]:
    attempt_dir = attempt_dir.resolve(strict=True)
    worktree = attempt_dir.parents[3]
    registration, registration_path = load_worktree_registration(worktree)
    source_commit = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if (
        registration_path
        != "docs/experiments/seed640-prospective-exact-oracle-feasibility-calibration/registration.json"
    ):
        raise PermissionError("seed640_verifier_registration_path_mismatch")
    authorization = authorize_execution(worktree / registration_path, source_commit)
    for raw_path, expected_hash in registration["input_artifacts"].items():
        if artifact_sha256(Path(raw_path)) != expected_hash:
            raise ValueError(f"seed640_verifier_input_hash_mismatch:{raw_path}")

    source = worktree / "native/kalah_v1_tablebase/kalah_v1_tablebase.cc"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED_SOURCE_SHA256
        or hashlib.sha256(historical_native.read_bytes()).hexdigest()
        != EXPECTED_NATIVE_SHA256
        or hashlib.sha256(tablebase.read_bytes()).hexdigest()
        != EXPECTED_TABLEBASE_SHA256
    ):
        raise ValueError("seed640_verifier_native_identity_mismatch")
    cohort_path = (
        worktree
        / "docs/data/seed640-prospective-exact-oracle-feasibility-calibration/calibration-cohort.json"
    )
    cohort = json.loads(cohort_path.read_bytes())
    if (
        len(cohort.get("states", [])) != 20
        or _sha256(cohort_path.read_bytes())
        != registration["population_identity"]["calibration_cohort_sha256"]
    ):
        raise ValueError("seed640_verifier_cohort_binding_invalid")
    seed636_verification = json.loads(
        (
            worktree
            / "docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest-verification.json"
        ).read_bytes()
    )
    seed639_verification = json.loads(
        (
            worktree
            / "docs/data/seed639-prospective-policy-prior-classification/attempt-0002/verification.json"
        ).read_bytes()
    )
    if (
        seed636_verification.get("status") != "verified"
        or seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != 512
        or seed639_verification.get("selected_inventory_sha256")
        != registration["population_identity"]["selected_inventory_sha256"]
    ):
        raise ValueError("seed640_verifier_upstream_provenance_invalid")
    _reconstruct_selection(cohort, selected_manifest, archive)
    result_path = attempt_dir / "calibration-output/results.json"
    result = json.loads(result_path.read_bytes())
    authorization_record = json.loads((attempt_dir / "authorization.json").read_bytes())
    attempt_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    if (
        result.get("state_count") != 20
        or result.get("cohort_sha256") != _sha256(cohort_path.read_bytes())
        or result.get("deterministic_repeated_results") is not True
        or result.get("independent_solver_agreement") is not True
        or result.get("authorization") != authorization
        or authorization_record != authorization
        or attempt_manifest.get("source_commit") != source_commit
        or len(result.get("results", [])) != 20
    ):
        raise ValueError("seed640_result_identity_or_coverage_invalid")

    rebuilt = attempt_dir / "verification-rebuild/kalah_v1_tablebase"
    rebuilt.parent.mkdir(exist_ok=False)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(rebuilt),
        ],
        check=True,
        capture_output=True,
    )
    if hashlib.sha256(rebuilt.read_bytes()).hexdigest() != EXPECTED_NATIVE_SHA256:
        raise ValueError("seed640_verifier_rebuild_identity_mismatch")
    compiler_version = subprocess.run(
        ["g++", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    if (
        compiler_version != registration["oracle_identity"]["compiler"]
        or platform.platform() != registration["oracle_identity"]["platform"]
    ):
        raise ValueError("seed640_verifier_compiler_or_platform_identity_mismatch")
    independently_solved = _fresh_solver_probe(rebuilt, tablebase, cohort)
    for stored, checked in zip(result["results"], independently_solved, strict=True):
        if (
            stored["population_index"] != checked["population_index"]
            or stored["canonical_identity"] != checked["canonical_identity"]
            or stored["action_margins"] != checked["action_margins"]
            or stored["optimal_actions"] != checked["optimal_actions"]
            or stored["optimal_actions"]
            != _exact_optima(
                {int(k): int(v) for k, v in stored["action_margins"].items()}
            )
        ):
            raise ValueError("seed640_independent_solver_margin_or_tie_mismatch")
        legal = set(stored["legal_actions"])
        if {int(key) for key in stored["action_margins"]} != legal:
            raise ValueError("seed640_verifier_legal_action_coverage_mismatch")

    projection = result["full_512_state_projection"]
    if (
        projection.get("within_24_hour_budget") is not True
        or projection.get("projected_wall_seconds", WALL_LIMIT_SECONDS + 1)
        > WALL_LIMIT_SECONDS
        or result.get("peak_rss_bytes", MEMORY_LIMIT_BYTES + 1) > MEMORY_LIMIT_BYTES
        or projection.get("within_memory_budget") is not True
    ):
        raise ValueError("seed640_resource_acceptance_gate_failed")
    report = {
        "schema": "seed640-independent-verification-v1",
        "status": "passed",
        "experiment_id": registration["experiment_id"],
        "attempt_id": attempt_dir.name,
        "source_commit": source_commit,
        "states_verified": 20,
        "legal_action_margin_maps_verified": 20,
        "independent_rebuild_sha256": hashlib.sha256(rebuilt.read_bytes()).hexdigest(),
        "selection_reconstructed_from_seed636_archive": True,
        "deterministic_results_and_optimal_ties_verified": True,
        "full_512_state_projection_within_24_hours": True,
        "peak_rss_within_registered_limit": True,
        "no_state_outside_registered_calibration_cohort_queried": True,
    }
    _write_report_exclusive(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tablebase", type=Path, required=True)
    parser.add_argument("--historical-native", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--selected-manifest", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                args.attempt_dir,
                output_path=args.output,
                tablebase=args.tablebase,
                historical_native=args.historical_native,
                archive=args.archive,
                selected_manifest=args.selected_manifest,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
