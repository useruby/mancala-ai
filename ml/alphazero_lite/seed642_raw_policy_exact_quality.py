"""Pure aggregation primitives for the Seed 642 raw-policy diagnostic."""

from __future__ import annotations

import random
from collections import defaultdict
from contextlib import contextmanager
import math
import hashlib
import json
import resource
import shutil
import signal
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

METRICS = (
    "raw_prior_top_action_exact_optimality_rate",
    "exact_optimal_action_probability_mass",
    "top_prior_action_exact_regret",
    "policy_weighted_expected_regret",
    "top_prior_action_wdl_inferior_rate",
    "wdl_inferior_action_probability_mass",
)
ANALYSIS_SEED = 64220261130
BOOTSTRAP_REPLICATES = 20_000
POPULATION_SIZE = 512
HIGH_TV_SIZE = 64
STONE_BINS = (17, 18, 19, 20, 21)
EXPECTED_DISAGREEMENTS = 23
EXPERIMENT_ID = "seed642-prospective-raw-policy-exact-quality-diagnostic"
WALL_LIMIT_SECONDS = 3600
CPU_LIMIT_SECONDS = 3600
ADDRESS_SPACE_LIMIT_BYTES = 4_294_967_296
OUTPUT_STORAGE_LIMIT_BYTES = 1_073_741_824
MIN_FREE_DISK_BYTES = 2_147_483_648


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def registered_input_path(registration: dict[str, Any], suffix: str) -> Path:
    """Resolve one unambiguous preregistered input by its stable path suffix."""
    matches = [
        Path(raw)
        for raw in registration.get("input_artifacts", {})
        if raw.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"seed642_registered_input_path_not_unique:{suffix}")
    return matches[0]


def _limited_soft(current: int, hard: int, limit: int) -> int:
    values = [limit]
    if current != resource.RLIM_INFINITY and current >= 0:
        values.append(current)
    if hard != resource.RLIM_INFINITY and hard >= 0:
        values.append(hard)
    return min(values)


@contextmanager
def _execution_resource_limits() -> Iterator[None]:
    """Apply the registered CPU/address-space/wall limits for one worker process."""
    old_as = resource.getrlimit(resource.RLIMIT_AS)
    old_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    old_handler = signal.getsignal(signal.SIGALRM)

    def alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError("seed642_execution_wall_time_limit_exceeded")

    resource.setrlimit(
        resource.RLIMIT_AS,
        (_limited_soft(old_as[0], old_as[1], ADDRESS_SPACE_LIMIT_BYTES), old_as[1]),
    )
    resource.setrlimit(
        resource.RLIMIT_CPU,
        (_limited_soft(old_cpu[0], old_cpu[1], CPU_LIMIT_SECONDS), old_cpu[1]),
    )
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, WALL_LIMIT_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *old_timer)
        signal.signal(signal.SIGALRM, old_handler)
        resource.setrlimit(resource.RLIMIT_AS, old_as)
        resource.setrlimit(resource.RLIMIT_CPU, old_cpu)


def _process_peak_rss_bytes() -> int:
    """Read Linux VmHWM in bytes rather than relying on platform-specific ru_maxrss units."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("seed642_process_peak_rss_missing")


def _cpu_seconds(start: tuple[Any, Any]) -> float:
    self_before, children_before = start
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        self_after.ru_utime
        + self_after.ru_stime
        - self_before.ru_utime
        - self_before.ru_stime
        + children_after.ru_utime
        + children_after.ru_stime
        - children_before.ru_utime
        - children_before.ru_stime
    )


def _archive_directory_digest(members: dict[str, bytes], prefix: str) -> str:
    digest = hashlib.sha256()
    marker = prefix.rstrip("/") + "/"
    selected = sorted(path for path in members if path.startswith(marker))
    if not selected:
        raise ValueError(f"seed642_archive_directory_empty:{prefix}")
    for path in selected:
        relative = path[len(marker) :].encode()
        member_sha = hashlib.sha256(members[path]).hexdigest().encode()
        digest.update(relative + b"\0" + member_sha + b"\n")
    return digest.hexdigest()


def state_metrics(policy: dict[int, float], labels: dict[str, Any]) -> dict[str, Any]:
    """Compute raw prior quality, preserving the complete exact-optimal tie set."""
    actions = sorted(policy)
    if not actions or set(map(str, actions)) != set(labels["action_regrets"]):
        raise ValueError("seed642_policy_exact_action_coverage_mismatch")
    if any(
        type(p) not in {int, float} or not math.isfinite(float(p)) or p < 0
        for p in policy.values()
    ):
        raise ValueError("seed642_policy_probability_invalid")
    if abs(sum(policy.values()) - 1.0) > 1e-12:
        raise ValueError("seed642_policy_probability_normalization_invalid")
    best_action = max(actions, key=lambda action: (policy[action], -action))
    best_margin = labels["best_margin"]
    wdl_rank = {"loss": 0, "draw": 1, "win": 2}
    best_class = "win" if best_margin > 0 else "draw" if best_margin == 0 else "loss"
    wdl = labels["action_wdl"]
    if set(wdl) != set(labels["action_regrets"]):
        raise ValueError("seed642_exact_wdl_action_coverage_mismatch")
    if set(labels["optimal_actions"]) != {
        int(action)
        for action, regret in labels["action_regrets"].items()
        if regret == 0
    }:
        raise ValueError("seed642_exact_optimal_ties_invalid")
    inferior = {
        action
        for action in actions
        if wdl_rank[wdl[str(action)]] < wdl_rank[best_class]
    }
    optimal = set(labels["optimal_actions"])
    regret = labels["action_regrets"]
    result: dict[str, Any] = {
        "raw_prior_top_action_exact_optimality_rate": float(best_action in optimal),
        "exact_optimal_action_probability_mass": sum(
            policy[action] for action in sorted(optimal)
        ),
        "top_prior_action_exact_regret": regret[str(best_action)],
        "policy_weighted_expected_regret": sum(
            policy[a] * regret[str(a)] for a in actions
        ),
        "top_prior_action_wdl_inferior_rate": float(best_action in inferior),
        "wdl_inferior_action_probability_mass": sum(
            policy[action] for action in sorted(inferior)
        ),
        "top_prior_action_wdl_class": wdl[str(best_action)],
    }
    return result


def join_records(
    population: list[dict[str, Any]],
    policy_records: list[dict[str, Any]],
    exact_records: list[dict[str, Any]],
    *,
    expected_count: int = 512,
) -> list[dict[str, Any]]:
    """Strictly join frozen population, Seed 639 priors, and Seed 641 labels."""
    from ml.alphazero_lite.kalah_rules import KalahGame
    from ml.alphazero_lite.self_play import encode_state
    import numpy as np

    def key(row: dict[str, Any], index_field: str) -> tuple[str, str, int]:
        index = row.get(index_field)
        canonical = row.get("canonical_identity")
        float32 = row.get("production_float32_identity")
        if (
            type(index) is not int
            or not isinstance(canonical, str)
            or not isinstance(float32, str)
        ):
            raise ValueError("seed642_join_identity_fields_invalid")
        return canonical, float32, index

    if not (
        len(population) == len(policy_records) == len(exact_records) == expected_count
    ):
        raise ValueError("seed642_join_record_count_mismatch")
    population_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    policy_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    exact_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    canonical_seen: set[str] = set()
    float32_seen: set[str] = set()
    for index, row in enumerate(population):
        canonical = hashlib.sha256(canonical_json(row["state"])).hexdigest()
        if canonical != row.get("canonical_identity"):
            raise ValueError(f"seed642_population_canonical_identity_mismatch:{index}")
        encoded = np.asarray(
            encode_state(row["state"], input_encoding="kalah_v3"), dtype="<f4"
        )
        float32 = hashlib.sha256(encoded.tobytes()).hexdigest()
        if float32 != row.get("production_float32_identity"):
            raise ValueError(f"seed642_population_float32_identity_mismatch:{index}")
        if canonical in canonical_seen or float32 in float32_seen:
            raise ValueError(f"seed642_duplicate_population_identity:{index}")
        canonical_seen.add(canonical)
        float32_seen.add(float32)
        game = KalahGame.from_state(row["state"])
        legal = [int(action) for action in game.possible_moves()]
        if row.get("legal_actions") != legal:
            raise ValueError(f"seed642_population_legal_actions_mismatch:{index}")
        if row.get("side_to_move") != game.current_player:
            raise ValueError(f"seed642_population_side_to_move_mismatch:{index}")
        population_by_key[(canonical, float32, index)] = row

    for name, records, index_field, target in (
        ("policy", policy_records, "population_index", policy_by_key),
        ("exact", exact_records, "population_index", exact_by_key),
    ):
        for row in records:
            identity = key(row, index_field)
            if identity in target or identity[2] >= expected_count or identity[2] < 0:
                raise ValueError(f"seed642_{name}_duplicate_or_invalid_identity")
            target[identity] = row
    if set(population_by_key) != set(policy_by_key) or set(population_by_key) != set(
        exact_by_key
    ):
        raise ValueError("seed642_join_identity_coverage_mismatch")

    joined: list[dict[str, Any]] = []
    for index in range(expected_count):
        pop_row = population[index]
        identity = (
            pop_row["canonical_identity"],
            pop_row["production_float32_identity"],
            index,
        )
        policy_row = policy_by_key[identity]
        exact_row = exact_by_key[identity]
        legal = pop_row["legal_actions"]
        for source_name, source in (("policy", policy_row), ("exact", exact_row)):
            if (
                source.get("legal_actions") != legal
                or source.get("state") != pop_row["state"]
            ):
                raise ValueError(
                    f"seed642_{source_name}_state_or_legal_set_mismatch:{index}"
                )
            for field in (
                "active_pit_stones",
                "opening_identity",
                "opening_index",
                "game_id",
                "continuation_ply",
            ):
                if source.get(field) != pop_row.get(field):
                    raise ValueError(
                        f"seed642_{source_name}_provenance_mismatch:{index}:{field}"
                    )
            if source.get("side_to_move") != pop_row["state"].get("current_player"):
                raise ValueError(f"seed642_{source_name}_side_to_move_mismatch:{index}")
        action_margins = exact_row.get("action_margins")
        if not isinstance(action_margins, dict) or set(action_margins) != {
            str(action) for action in legal
        }:
            raise ValueError(f"seed642_exact_action_coverage_mismatch:{index}")
        margins = {str(action): action_margins[str(action)] for action in legal}
        if any(type(margin) is not int for margin in margins.values()):
            raise ValueError(f"seed642_exact_margin_not_integer:{index}")
        best = max(margins.values())
        optimal = sorted(
            int(action) for action, margin in margins.items() if margin == best
        )
        regrets = {action: best - margin for action, margin in margins.items()}
        action_wdl = {
            action: "win" if margin > 0 else "draw" if margin == 0 else "loss"
            for action, margin in margins.items()
        }
        if (
            exact_row.get("best_margin") != best
            or exact_row.get("optimal_actions") != optimal
            or exact_row.get("action_regrets") != regrets
            or exact_row.get("action_wdl") != action_wdl
        ):
            raise ValueError(f"seed642_exact_labels_inconsistent:{index}")

        model_metrics = {}
        top_actions = {}
        for model in ("B512", "S615"):
            vector = policy_row.get(f"{model}_legal_probabilities")
            if not isinstance(vector, list) or len(vector) != 6:
                raise ValueError(f"seed642_policy_vector_invalid:{index}:{model}")
            if any(
                type(p) not in {int, float} or not math.isfinite(float(p)) or p < 0
                for p in vector
            ):
                raise ValueError(f"seed642_policy_probability_invalid:{index}:{model}")
            illegal = set(range(6)) - set(legal)
            if any(vector[action] != 0 for action in illegal):
                raise ValueError(f"seed642_policy_illegal_mass:{index}:{model}")
            policy = {action: float(vector[action]) for action in legal}
            model_metrics[model] = state_metrics(
                policy,
                {
                    "best_margin": best,
                    "optimal_actions": optimal,
                    "action_regrets": regrets,
                    "action_wdl": action_wdl,
                },
            )
            top = max(legal, key=lambda action: (policy[action], -action))
            if policy_row.get(f"{model}_top_action") != top:
                raise ValueError(f"seed642_policy_top_action_mismatch:{index}:{model}")
            top_actions[model] = top
        joined.append(
            {
                "population_index": index,
                "canonical_identity": identity[0],
                "production_float32_identity": identity[1],
                "active_pit_stones": pop_row["active_pit_stones"],
                "opening_identity": pop_row["opening_identity"],
                "opening_index": pop_row["opening_index"],
                "game_id": pop_row["game_id"],
                "continuation_ply": pop_row["continuation_ply"],
                "state": pop_row["state"],
                "legal_actions": legal,
                "optimal_actions": optimal,
                "action_margins": margins,
                "action_regrets": regrets,
                "action_wdl": action_wdl,
                "metrics": model_metrics,
                "B512_top_action": top_actions["B512"],
                "S615_top_action": top_actions["S615"],
            }
        )
        if policy_row.get("top_action_disagreement") != (
            top_actions["B512"] != top_actions["S615"]
        ):
            raise ValueError(f"seed642_policy_disagreement_flag_mismatch:{index}")
    if expected_count == POPULATION_SIZE:
        bin_counts = {
            stone_bin: sum(row["active_pit_stones"] == stone_bin for row in joined)
            for stone_bin in STONE_BINS
        }
        if bin_counts != {17: 103, 18: 103, 19: 102, 20: 102, 21: 102}:
            raise ValueError("seed642_population_stone_bin_quota_mismatch")
        if sum(len(row["legal_actions"]) for row in joined) != 2003:
            raise ValueError("seed642_population_action_pair_count_mismatch")
    return joined


def frozen_subset_indices(
    policy_records: list[dict[str, Any]], subset_artifact: dict[str, Any]
) -> list[int]:
    """Authenticate the exact existing 64-row subset; never select or reorder it."""
    if (
        subset_artifact.get("available") is not True
        or subset_artifact.get("selected_count") != 64
    ):
        raise ValueError("seed642_frozen_subset_not_available")
    rows = subset_artifact.get("selected_rows")
    if not isinstance(rows, list) or len(rows) != 64:
        raise ValueError("seed642_frozen_subset_row_count_invalid")
    full = {row.get("population_index"): row for row in policy_records}
    if len(full) != 512 or set(full) != set(range(512)):
        raise ValueError("seed642_policy_population_indices_invalid")
    indices = []
    seen: set[int] = set()
    for selected in rows:
        index = selected.get("population_index")
        if type(index) is not int or index in seen or index not in full:
            raise ValueError("seed642_frozen_subset_duplicate_or_unknown_row")
        source = full[index]
        for field in (
            "canonical_identity",
            "production_float32_identity",
            "legal_actions",
            "state",
            "opening_identity",
            "opening_index",
            "game_id",
            "continuation_ply",
            "active_pit_stones",
        ):
            if selected.get(field) != source.get(field):
                raise ValueError(
                    f"seed642_frozen_subset_membership_mismatch:{index}:{field}"
                )
        seen.add(index)
        indices.append(index)
    return indices


def build_report(
    joined: list[dict[str, Any]], subset_indices: list[int], *, seed: int
) -> dict[str, Any]:
    """Create primary and unchanged high-TV descriptive reports and intervals."""
    if seed != ANALYSIS_SEED:
        raise ValueError("seed642_fixed_analysis_seed_mismatch")
    if (
        len(joined) != POPULATION_SIZE
        or len(subset_indices) != HIGH_TV_SIZE
        or len(set(subset_indices)) != HIGH_TV_SIZE
    ):
        raise ValueError("seed642_report_cohort_sizes_invalid")
    subset = [joined[index] for index in subset_indices]
    if len(subset) != 64:
        raise ValueError("seed642_subset_join_coverage_mismatch")
    all_disagreements = disagreement_report(joined)
    if all_disagreements["count"] != 23:
        raise ValueError("seed642_registered_top_action_disagreement_count_mismatch")
    return {
        "schema": "seed642-raw-policy-exact-quality-report-v1",
        "experiment_id": "seed642-prospective-raw-policy-exact-quality-diagnostic",
        "analysis_seed": seed,
        "primary": {
            "cohort": "immutable Seed 636 selected population",
            "aggregates": paired_report(joined),
            "top_action_disagreements": all_disagreements,
            "opening_cluster_bootstrap": opening_cluster_bootstrap(
                joined, replicates=BOOTSTRAP_REPLICATES, seed=seed
            ),
        },
        "high_tv_diagnostic": {
            "cohort": "unchanged frozen Seed 639 high-TV subset",
            "population_indices_in_seed639_subset_order": subset_indices,
            "aggregates": paired_report(subset),
            "top_action_disagreements": disagreement_report(subset),
            "opening_cluster_bootstrap": opening_cluster_bootstrap(
                subset, replicates=BOOTSTRAP_REPLICATES, seed=seed
            ),
        },
        "interpretation_limits": [
            "Descriptive raw-policy exact decision quality on the frozen selected population only.",
            "Exposure classification remains known-exposure-screened; inherited P-E4 exposure unresolved.",
            "Opening-cluster intervals are descriptive stability intervals, not confidence intervals.",
            "The post-search primary decision threshold is not applied.",
            "No playing-strength, clean historical non-exposure, or candidate-qualification claim is made.",
        ],
    }


def authenticate_archive(
    archive_path: Path,
    sidecar_path: Path,
    *,
    expected_archive_sha256: str,
    expected_sidecar_sha256: str,
    expected_experiment_id: str,
    expected_attempt_id: str,
    retained_members: set[str] | None = None,
    expected_status: str = "completed",
) -> dict[str, bytes]:
    """Verify compressed archive identity, safe member inventory, sizes and hashes."""
    from ml.alphazero_lite.experiment_lifecycle import artifact_sha256

    if artifact_sha256(archive_path) != expected_archive_sha256:
        raise ValueError(f"seed642_archive_hash_mismatch:{archive_path}")
    if artifact_sha256(sidecar_path) != expected_sidecar_sha256:
        raise ValueError(f"seed642_archive_sidecar_hash_mismatch:{sidecar_path}")
    sidecar = json.loads(sidecar_path.read_bytes())
    attempt_receipt = sidecar.get("attempt_verification", {})
    if (
        sidecar.get("archive_sha256") != expected_archive_sha256
        or sidecar.get("experiment_id") != expected_experiment_id
        or sidecar.get("attempt_id") != expected_attempt_id
        or attempt_receipt.get("verified") is not True
        or attempt_receipt.get("integrity_verified") is not True
    ):
        raise ValueError("seed642_sidecar_archive_binding_mismatch")
    if expected_attempt_id == "attempt-0001-verification-recovery":
        if (
            attempt_receipt.get("verification_only") is not True
            or attempt_receipt.get("execution_authorized") is not False
        ):
            raise ValueError("seed642_recovery_archive_scope_invalid")
    elif expected_status == "failed":
        if (
            attempt_receipt.get("status") != "failed"
            or attempt_receipt.get("input_artifacts_verified") is not True
            or attempt_receipt.get("input_artifact_mismatches") != []
        ):
            raise ValueError("seed642_failed_archive_terminal_receipt_invalid")
    elif expected_status != "completed" or (
        attempt_receipt.get("status") != expected_status
        or attempt_receipt.get("input_artifacts_verified") is not True
        or attempt_receipt.get("input_artifact_mismatches") != []
    ):
        raise ValueError("seed642_success_archive_terminal_receipt_invalid")
    if sidecar.get("archive_size_bytes") != archive_path.stat().st_size:
        raise ValueError("seed642_archive_size_mismatch")
    member_specs = sidecar.get("files")
    if not isinstance(member_specs, list):
        raise ValueError("seed642_archive_member_manifest_invalid")
    expected = {item["path"]: item for item in member_specs}
    if len(expected) != len(member_specs):
        raise ValueError("seed642_archive_member_manifest_duplicate")
    members: dict[str, bytes] = {}
    seen: set[str] = set()
    process = subprocess.Popen(
        ["zstd", "-q", "-d", "-c", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or member.name in seen:
                    raise ValueError("seed642_archive_unsafe_or_duplicate_member")
                if member.isdir():
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError("seed642_archive_nonregular_member")
                seen.add(member.name)
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError("seed642_archive_member_unreadable")
                digest = hashlib.sha256()
                retained = (
                    bytearray()
                    if retained_members is None or member.name in retained_members
                    else None
                )
                size = 0
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                    size += len(block)
                    if retained is not None:
                        retained.extend(block)
                spec = expected.get(member.name)
                if (
                    spec is None
                    or spec.get("size_bytes") != size
                    or spec.get("sha256") != digest.hexdigest()
                ):
                    raise ValueError(
                        f"seed642_archive_member_hash_mismatch:{member.name}"
                    )
                if retained is not None:
                    members[member.name] = bytes(retained)
        _, error = process.communicate()
        if process.returncode != 0:
            raise RuntimeError(
                f"seed642_zstd_decompression_failed:{error.decode(errors='replace')}"
            )
    except BaseException:
        process.kill()
        process.communicate()
        raise
    if seen != set(expected):
        raise ValueError("seed642_archive_member_inventory_mismatch")
    if retained_members is not None and not retained_members.issubset(members):
        raise ValueError("seed642_required_archive_member_missing")
    return members


def authenticate_registered_inputs(
    registration: dict[str, Any],
) -> dict[str, Any]:
    """Rehash all preregistered files/directories and authenticate three archives."""
    from ml.alphazero_lite.experiment_lifecycle import artifact_sha256

    paths = {
        Path(raw): expected for raw, expected in registration["input_artifacts"].items()
    }
    for path, expected in paths.items():
        if artifact_sha256(path) != expected:
            raise ValueError(f"seed642_registered_input_hash_mismatch:{path}")
    archive_paths = (
        (
            "seed636",
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.tar.zst"
            ),
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.archive-manifest.json"
            ),
            "seed636-prospective-population",
            "attempt-0001",
            {"population/population.json"},
        ),
        (
            "seed639",
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed639-prospective-policy-prior-classification--attempt-0002.tar.zst"
            ),
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed639-prospective-policy-prior-classification--attempt-0002.archive-manifest.json"
            ),
            "seed639-prospective-policy-prior-classification",
            "attempt-0002",
            {
                f"seed639-output/state-records/state-{index:04d}.json"
                for index in range(512)
            }
            | {
                "seed639-output/preflight-receipt.json",
                "seed639-output/runtime.json",
                "seed639-output/diagnostic-subset.json",
                "seed639-output/authentication.json",
                "seed639-output/summary.json",
                "seed639-output/subset-relationship.json",
                "seed639-output/results.json",
                "completed.json",
            },
        ),
        (
            "seed641",
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.tar.zst"
            ),
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json"
            ),
            "seed641-prospective-complete-exact-oracle-benchmark",
            "attempt-0001",
            {
                "primary-results.jsonl",
                "authorization.json",
                "manifest.json",
                "completed.json",
                "execution-receipt.json",
                "results.json",
            },
        ),
        (
            "seed641_recovery",
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.tar.zst"
            ),
            Path(
                "/home/alex/mancala-ai-experiment-archives/seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json"
            ),
            "seed641-prospective-complete-exact-oracle-benchmark",
            "attempt-0001-verification-recovery",
            set(),
        ),
    )
    authenticated: dict[str, Any] = {}
    verified_member_counts: dict[str, int] = {}
    for (
        label,
        archive,
        sidecar,
        expected_experiment_id,
        expected_attempt_id,
        retained,
    ) in archive_paths:
        try:
            archive_hash = paths[archive]
            sidecar_hash = paths[sidecar]
        except KeyError as error:
            raise ValueError("seed642_archive_not_registered") from error
        authenticated[label] = authenticate_archive(
            archive,
            sidecar,
            expected_archive_sha256=archive_hash,
            expected_sidecar_sha256=sidecar_hash,
            expected_experiment_id=expected_experiment_id,
            expected_attempt_id=expected_attempt_id,
            retained_members=retained,
        )
        verified_member_counts[label] = len(
            json.loads(sidecar.read_bytes()).get("files", [])
        )
    authenticated["__verified_member_counts__"] = verified_member_counts
    return authenticated


def authenticate_accepted_receipts(
    registration: dict[str, Any], archive_members: dict[str, dict[str, bytes]]
) -> dict[str, Any]:
    """Bind accepted Seed 636/639/641 receipts and model/owner identities."""
    from ml.alphazero_lite import experiment_lifecycle

    def input_path(relative: str) -> Path:
        suffix = Path(relative).as_posix().lstrip("/")
        exact = [
            path
            for path in registration["input_artifacts"]
            if Path(path).as_posix().endswith(suffix)
        ]
        if len(exact) == 1:
            return experiment_lifecycle.registered_input_path(registration, exact[0])
        if exact:
            raise ValueError(f"seed642_receipt_input_not_unique:{relative}")
        parts = Path(suffix).parts
        descendants: list[Path] = []
        for raw in registration["input_artifacts"]:
            source_text = Path(raw).as_posix().lstrip("/")
            for split in range(len(parts) - 1, 0, -1):
                parent_suffix = Path(*parts[:split]).as_posix()
                if not source_text.endswith(parent_suffix):
                    continue
                physical_root = experiment_lifecycle.registered_input_path(
                    registration, raw
                )
                if physical_root.is_dir():
                    target = physical_root.joinpath(*parts[split:])
                    if target.is_file() and not target.is_symlink():
                        descendants.append(target)
                break
        if len(descendants) != 1:
            raise ValueError(f"seed642_receipt_physical_copy_missing:{relative}")
        return descendants[0]

    seed636_dir = input_path("docs/data/seed636-prospective-population/attempt-0001")
    seed639_dir = input_path(
        "docs/data/seed639-prospective-policy-prior-classification/attempt-0002"
    )
    seed641_dir = input_path(
        "docs/data/seed641-prospective-complete-exact-oracle-benchmark/attempt-0001"
    )
    seed636_verification = json.loads(
        (seed636_dir / "selected-state-manifest-verification.json").read_bytes()
    )
    seed636_manifest_path = seed636_dir / "selected-state-manifest.json"
    seed636_manifest_raw = seed636_manifest_path.read_bytes()
    seed636_manifest = json.loads(seed636_manifest_raw)
    seed639_verification = json.loads((seed639_dir / "verification.json").read_bytes())
    seed639_preflight = json.loads(
        (seed639_dir / "preflight-receipt.json").read_bytes()
    )
    seed639_manifest = json.loads((seed639_dir / "manifest.json").read_bytes())
    seed639_registration = json.loads(
        input_path(
            "docs/experiments/seed639-prospective-policy-prior-classification/registration.json"
        ).read_bytes()
    )
    seed641_verification = json.loads(
        (seed641_dir / "verification-recovery/verification.json").read_bytes()
    )
    seed641_recovery = seed641_verification.get("verification_only_recovery", {})
    seed641_authorization = json.loads(archive_members["seed641"]["authorization.json"])
    seed641_results = json.loads(archive_members["seed641"]["results.json"])
    seed641_original_archive_reference = json.loads(
        (seed641_dir / "archive-reference.json").read_bytes()
    )
    seed641_recovery_archive_reference = json.loads(
        (seed641_dir / "verification-recovery/archive-reference.json").read_bytes()
    )
    seed641_original_sidecar_path = input_path(
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001.archive-manifest.json"
    )
    seed641_recovery_sidecar_path = input_path(
        "seed641-prospective-complete-exact-oracle-benchmark--attempt-0001-verification-recovery.archive-manifest.json"
    )
    seed641_original_sidecar = json.loads(seed641_original_sidecar_path.read_bytes())
    seed641_recovery_sidecar = json.loads(seed641_recovery_sidecar_path.read_bytes())
    from ml.alphazero_lite.experiment_lifecycle import artifact_sha256

    seed639_completed = json.loads((seed639_dir / "completed.json").read_bytes())
    seed641_manifest = json.loads(archive_members["seed641"]["manifest.json"])
    seed641_completed = json.loads(archive_members["seed641"]["completed.json"])
    seed641_execution_receipt = json.loads(
        archive_members["seed641"]["execution-receipt.json"]
    )
    seed639_output_hashes = seed639_completed.get("output_sha256", {})
    seed639_member_bytes = archive_members["seed639"]
    seed641_output_hashes = seed641_completed.get("output_sha256", {})
    seed641_member_bytes = archive_members["seed641"]

    if (
        seed636_verification.get("status") != "verified"
        or seed636_verification.get("selected_count") != POPULATION_SIZE
        or seed636_verification.get("manifest_sha256")
        != hashlib.sha256(seed636_manifest_raw).hexdigest()
        or seed636_verification.get("selected_inventory_sha256")
        != seed636_manifest.get("selected_inventory_sha256")
        or seed636_manifest.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
        or seed636_manifest.get("archive_sha256")
        != registration["input_artifacts"][
            "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.tar.zst"
        ]
        or seed636_manifest.get("archive_manifest_sha256")
        != registration["input_artifacts"][
            "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.archive-manifest.json"
        ]
    ):
        raise ValueError("seed642_seed636_acceptance_receipt_invalid")
    if (
        seed639_verification.get("passed") is not True
        or seed639_verification.get("states_verified") != POPULATION_SIZE
        or seed639_verification.get("model_state_evaluations_reproduced") != 1024
        or seed639_verification.get("subset_verification", {}).get("passed") is not True
        or seed639_verification.get("subset_verification", {}).get("available")
        is not True
        or seed639_verification.get("subset_verification", {}).get("selected_count")
        != HIGH_TV_SIZE
        or seed639_preflight.get("checks", {}).get("owner_merge_authorized") is not True
        or seed639_preflight.get("checks", {}).get("registered_inputs_rehashed")
        is not True
        or seed639_preflight.get("checks", {}).get("historical_authentication_passed")
        is not True
        or seed639_preflight.get("checks", {}).get("archive_reading_verified")
        is not True
        or seed639_preflight.get("checks", {}).get("population_validated") is not True
        or seed639_preflight.get("authorization", {}).get("merged_by") != "useruby"
        or seed639_preflight.get("authorization", {}).get("pr_number") != 642
        or seed639_preflight.get("checkpoint_identity")
        != seed639_registration.get("checkpoint_identity")
        or seed639_manifest.get("checkpoint_identity")
        != seed639_registration.get("checkpoint_identity")
        or seed639_completed.get("status") != "completed"
        or seed639_completed.get("exit_status") != 0
        or seed639_completed.get("manifest_sha256")
        != hashlib.sha256((seed639_dir / "manifest.json").read_bytes()).hexdigest()
        or seed639_output_hashes.get("seed639-output/state-records")
        != _archive_directory_digest(
            seed639_member_bytes, "seed639-output/state-records"
        )
        or any(
            seed639_output_hashes.get(name) != hashlib.sha256(content).hexdigest()
            for name, content in seed639_member_bytes.items()
            if name
            in {
                "seed639-output/preflight-receipt.json",
                "seed639-output/runtime.json",
                "seed639-output/diagnostic-subset.json",
                "seed639-output/authentication.json",
                "seed639-output/summary.json",
                "seed639-output/subset-relationship.json",
                "seed639-output/results.json",
            }
        )
    ):
        raise ValueError("seed642_seed639_acceptance_receipt_invalid")
    model_ids = seed639_registration.get("checkpoint_identity", {})
    auth_metadata = json.loads(
        archive_members["seed639"]["seed639-output/authentication.json"]
    )
    approved_sources = auth_metadata.get("approved_model_source_bindings", {})
    for relative, expected_hash in approved_sources.items():
        if artifact_sha256(input_path(relative)) != expected_hash:
            raise ValueError(f"seed642_approved_model_source_hash_mismatch:{relative}")
    if (
        auth_metadata.get("checkpoint_identity", {}).get("B512")
        != model_ids.get("B512")
        or auth_metadata.get("checkpoint_identity", {}).get("S615")
        != model_ids.get("S615")
        or auth_metadata.get("numpy_artifact_bindings", {})
        .get("B512", {})
        .get("model.npz")
        != model_ids.get("B512")
        or auth_metadata.get("numpy_artifact_bindings", {})
        .get("S615", {})
        .get("model.npz")
        != model_ids.get("S615")
        or auth_metadata.get("input_sha256", {}).get("selected_manifest")
        != hashlib.sha256(seed636_manifest_raw).hexdigest()
        or auth_metadata.get("input_sha256", {}).get("selected_verification")
        != registration["input_artifacts"][
            "/home/alex/Mancala/ai/docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest-verification.json"
        ]
        or auth_metadata.get("input_sha256", {}).get("archive")
        != registration["input_artifacts"][
            "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.tar.zst"
        ]
        or auth_metadata.get("input_sha256", {}).get("archive_manifest")
        != registration["input_artifacts"][
            "/home/alex/mancala-ai-experiment-archives/seed636-prospective-population--attempt-0001.archive-manifest.json"
        ]
        or auth_metadata.get("population_member_sha256")
        != hashlib.sha256(
            archive_members["seed636"]["population/population.json"]
        ).hexdigest()
    ):
        raise ValueError("seed642_seed639_model_identity_mismatch")
    if (
        seed641_verification.get("status") != "passed"
        or seed641_verification.get("all_margins_reproduced") is not True
        or seed641_verification.get("states_verified") != POPULATION_SIZE
        or seed641_verification.get("legal_action_margins_verified") != 2003
        or seed641_recovery.get("execution_authorized") is not False
        or seed641_recovery.get("mode") != "verification_only"
        or seed641_recovery.get("attempt_0002_authorized") is not False
        or seed641_recovery_sidecar.get("attempt_verification", {}).get(
            "execution_authorized"
        )
        is not False
        or seed641_recovery_sidecar.get("attempt_verification", {}).get(
            "verification_only"
        )
        is not True
        or seed641_recovery.get("owner_merged_corrective_pr", {}).get("merged_by")
        != "useruby"
        or seed641_recovery.get("owner_merged_corrective_pr", {}).get("pull_number")
        != 647
    ):
        raise ValueError("seed642_seed641_recovery_receipt_invalid")
    if (
        seed641_authorization.get("registration_pr_authorization", {}).get("merged_by")
        != "useruby"
        or seed641_authorization.get("registration_pr_authorization", {}).get(
            "pull_number"
        )
        != 646
        or seed641_authorization.get("registration_pr_authorization", {}).get(
            "registration_sha256"
        )
        != "a32134aba4a7034d893db7d3265597d6fad29bb6388a8983a99aa9ba3050f58e"
        or seed641_results.get("state_count") != POPULATION_SIZE
        or seed641_results.get("legal_action_margin_count") != 2003
        or seed641_results.get("complete_coverage") is not True
        or seed641_manifest.get("experiment_id")
        != "seed641-prospective-complete-exact-oracle-benchmark"
        or seed641_manifest.get("attempt_id") != "attempt-0001"
        or seed641_completed.get("status") != "completed"
        or seed641_completed.get("exit_status") != 0
        or seed641_completed.get("manifest_sha256")
        != seed641_original_sidecar.get("attempt_verification", {}).get(
            "manifest_sha256"
        )
        or seed641_execution_receipt.get("status") != "completed"
        or seed641_execution_receipt.get("state_count") != POPULATION_SIZE
        or seed641_execution_receipt.get("legal_action_margin_count") != 2003
        or any(
            seed641_output_hashes.get(name) != hashlib.sha256(content).hexdigest()
            for name, content in seed641_member_bytes.items()
            if name
            in {
                "primary-results.jsonl",
                "authorization.json",
                "execution-receipt.json",
                "results.json",
            }
        )
    ):
        raise ValueError("seed642_seed641_execution_receipt_invalid")
    if (
        seed641_original_archive_reference.get("archive_sha256")
        != seed641_original_sidecar.get("archive_sha256")
        or seed641_original_archive_reference.get("archive_manifest_sha256")
        != hashlib.sha256(seed641_original_sidecar_path.read_bytes()).hexdigest()
        or seed641_recovery_archive_reference.get("archive_sha256")
        != seed641_recovery_sidecar.get("archive_sha256")
        or seed641_recovery_archive_reference.get("archive_manifest_sha256")
        != hashlib.sha256(seed641_recovery_sidecar_path.read_bytes()).hexdigest()
        or seed641_recovery_sidecar.get("attempt_verification", {}).get("verified")
        is not True
    ):
        raise ValueError("seed642_seed641_archive_receipt_binding_invalid")
    return {
        "seed636": {
            "verification_status": seed636_verification["status"],
            "selected_count": seed636_verification["selected_count"],
            "selected_inventory_sha256": seed636_manifest["selected_inventory_sha256"],
        },
        "seed639": {
            "verification_passed": True,
            "verified_states": POPULATION_SIZE,
            "model_identity": model_ids,
            "registration_pr": seed639_preflight["authorization"],
            "completion_receipt": seed639_completed,
        },
        "seed641": {
            "verification_status": seed641_verification["status"],
            "verified_states": POPULATION_SIZE,
            "verified_action_margins": 2003,
            "execution_pr": seed641_authorization["registration_pr_authorization"],
            "verification_recovery_pr": seed641_recovery["owner_merged_corrective_pr"],
            "verification_recovery_receipt": seed641_recovery,
        },
    }


def load_authenticated_records(
    registration: dict[str, Any], archive_members: dict[str, dict[str, bytes]]
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]
]:
    """Load only the authenticated frozen population and accepted record artifacts."""
    population_document = json.loads(
        archive_members["seed636"]["population/population.json"]
    )
    population = population_document.get("selection", {}).get("states")
    if not isinstance(population, list):
        raise ValueError("seed642_seed636_population_member_invalid")
    from ml.alphazero_lite.seed639_policy_prior_classification import (
        validate_population,
    )

    validate_population(population)
    policy = [
        json.loads(
            archive_members["seed639"][
                f"seed639-output/state-records/state-{index:04d}.json"
            ]
        )
        for index in range(POPULATION_SIZE)
    ]
    exact_blob = archive_members["seed641"]["primary-results.jsonl"]
    exact = [json.loads(line) for line in exact_blob.splitlines() if line]
    if len(exact) != POPULATION_SIZE:
        raise ValueError("seed642_seed641_record_count_invalid")
    exact_action_count = sum(len(row.get("action_margins", {})) for row in exact)
    if exact_action_count != 2003 or hashlib.sha256(
        exact_blob
    ).hexdigest() != json.loads(archive_members["seed641"]["results.json"]).get(
        "primary_sha256"
    ):
        raise ValueError(
            "seed642_seed641_primary_result_digest_or_action_count_mismatch"
        )
    seed639_subset_archived = archive_members["seed639"][
        "seed639-output/diagnostic-subset.json"
    ]
    subset_path = registered_input_path(
        registration,
        "/docs/data/seed639-prospective-policy-prior-classification/attempt-0002/diagnostic-subset.json",
    )
    if seed639_subset_archived != subset_path.read_bytes():
        raise ValueError("seed642_seed639_frozen_subset_archive_git_mismatch")
    subset = json.loads(seed639_subset_archived)
    if subset.get("selected_count") != HIGH_TV_SIZE:
        raise ValueError("seed642_seed639_subset_count_invalid")
    seed636_manifest_path = registered_input_path(
        registration,
        "/docs/data/seed636-prospective-population/attempt-0001/selected-state-manifest.json",
    )
    seed636_manifest = json.loads(seed636_manifest_path.read_bytes())
    manifest_states = seed636_manifest.get("states", [])
    if (
        len(manifest_states) != len(population)
        or seed636_manifest.get("selected_inventory_sha256")
        != "6c6b1f680b2177cb67c79a9a642216703f160131034fbf8fe86e8130910ed077"
    ):
        raise ValueError("seed642_seed636_manifest_population_binding_invalid")
    for index, (source, manifest_row) in enumerate(
        zip(population, manifest_states, strict=True)
    ):
        if manifest_row.get("i") != index or any(
            manifest_row.get(field) != source.get(field)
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
            raise ValueError(f"seed642_seed636_manifest_row_mismatch:{index}")
    return population, policy, exact, subset


def _write_create_only(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()


def execute_attempt(attempt_dir: Path) -> dict[str, Any]:
    """Authenticate the approved freeze, then analyze existing immutable records."""
    from ml.alphazero_lite.seed642_authorization import validate_attempt

    attempt_dir = attempt_dir.resolve(strict=True)
    frozen_manifest = json.loads((attempt_dir / "manifest.json").read_bytes())
    resource_budget = frozen_manifest.get("resource_budget", {})
    additional_limits = resource_budget.get("additional_limits", {})
    if (
        resource_budget.get("wall_time_limit_seconds") != WALL_LIMIT_SECONDS
        or resource_budget.get("minimum_free_disk_bytes") != MIN_FREE_DISK_BYTES
        or additional_limits.get("cpu_time_seconds") != CPU_LIMIT_SECONDS
        or additional_limits.get("address_space_bytes") != ADDRESS_SPACE_LIMIT_BYTES
        or additional_limits.get("output_storage_bytes") != OUTPUT_STORAGE_LIMIT_BYTES
    ):
        raise ValueError("seed642_execution_resource_freeze_mismatch")
    free_disk_before = shutil.disk_usage(attempt_dir).free
    if free_disk_before < MIN_FREE_DISK_BYTES:
        raise RuntimeError("seed642_execution_free_disk_below_registered_minimum")
    execution_started = time.monotonic()
    cpu_before = (
        resource.getrusage(resource.RUSAGE_SELF),
        resource.getrusage(resource.RUSAGE_CHILDREN),
    )
    with _execution_resource_limits():
        binding = validate_attempt(attempt_dir, purpose="execute")
        registration = binding["registration"]
        archives = authenticate_registered_inputs(registration)
        accepted_receipts = authenticate_accepted_receipts(registration, archives)
        population, policy_records, exact_records, subset_artifact = (
            load_authenticated_records(registration, archives)
        )
        joined = join_records(population, policy_records, exact_records)
        subset_indices = frozen_subset_indices(policy_records, subset_artifact)
        report = build_report(joined, subset_indices, seed=ANALYSIS_SEED)
        auth_report = {
            "schema": "seed642-input-authentication-v1",
            "status": "passed",
            "accepted_receipts": accepted_receipts,
            "archive_member_counts": archives.get(
                "__verified_member_counts__",
                {name: len(members) for name, members in archives.items()},
            ),
            "policy_state_records": len(policy_records),
            "exact_state_records": len(exact_records),
            "population_records": len(population),
            "joined_state_records": len(joined),
            "high_tv_subset_count": len(subset_indices),
            "models": accepted_receipts["seed639"]["model_identity"],
            "no_new_inference_oracle_queries_or_search": True,
        }
        joined_bytes = b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for row in joined
        )
        report_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
        authentication_bytes = (
            json.dumps(auth_report, indent=2, sort_keys=True) + "\n"
        ).encode()
        planned_primary_output_storage = (
            len(authentication_bytes) + len(joined_bytes) + len(report_bytes)
        )
        if planned_primary_output_storage + 65_536 > OUTPUT_STORAGE_LIMIT_BYTES:
            raise RuntimeError("seed642_primary_output_storage_preflight_exceeded")
        _write_create_only(attempt_dir / "authentication.json", authentication_bytes)
        _write_create_only(attempt_dir / "joined-results.jsonl", joined_bytes)
        _write_create_only(attempt_dir / "results.json", report_bytes)
        primary_output_storage = sum(
            (attempt_dir / name).stat().st_size
            for name in ("authentication.json", "joined-results.jsonl", "results.json")
        )
        elapsed = time.monotonic() - execution_started
        cpu_seconds = _cpu_seconds(cpu_before)
        peak_rss_bytes = _process_peak_rss_bytes()
        if (
            elapsed > WALL_LIMIT_SECONDS
            or cpu_seconds > CPU_LIMIT_SECONDS
            or peak_rss_bytes > ADDRESS_SPACE_LIMIT_BYTES
            or primary_output_storage > OUTPUT_STORAGE_LIMIT_BYTES
        ):
            raise RuntimeError(
                "seed642_primary_execution_resource_limit_exceeded:"
                f"elapsed={elapsed}:cpu={cpu_seconds}:rss={peak_rss_bytes}:"
                f"storage={primary_output_storage}"
            )
        receipt = {
            "schema": "seed642-execution-receipt-v1",
            "status": "completed",
            "experiment_id": EXPERIMENT_ID,
            "attempt_id": attempt_dir.name,
            "state_count": len(joined),
            "high_tv_state_count": len(subset_indices),
            "analysis_seed": ANALYSIS_SEED,
            "bootstrap_replicates_per_cohort": BOOTSTRAP_REPLICATES,
            "joined_results_sha256": hashlib.sha256(joined_bytes).hexdigest(),
            "results_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "domain_resource_usage": {
                "elapsed_seconds": elapsed,
                "cpu_seconds": cpu_seconds,
                "peak_rss_bytes": peak_rss_bytes,
                "declared_primary_output_storage_bytes": primary_output_storage,
                "measurement_scope": "worker process plus child CPU; three primary outputs; final receipt serialization excluded",
                "free_disk_bytes_before": free_disk_before,
                "wall_time_limit_seconds": WALL_LIMIT_SECONDS,
                "cpu_time_limit_seconds": CPU_LIMIT_SECONDS,
                "address_space_limit_bytes": ADDRESS_SPACE_LIMIT_BYTES,
                "output_storage_limit_bytes": OUTPUT_STORAGE_LIMIT_BYTES,
            },
            "model_inference_performed": False,
            "oracle_queries_performed": False,
            "mcts_training_or_games_performed": False,
        }
        attempt_output_bytes = primary_output_storage
        for _ in range(8):
            receipt["declared_output_storage_bytes"] = attempt_output_bytes
            receipt_bytes = (
                json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            ).encode()
            updated_bytes = primary_output_storage + len(receipt_bytes)
            if updated_bytes == attempt_output_bytes:
                break
            attempt_output_bytes = updated_bytes
        receipt["declared_output_storage_bytes"] = attempt_output_bytes
        receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
        _write_create_only(attempt_dir / "execution-receipt.json", receipt_bytes)
        actual_output_bytes = sum(
            (attempt_dir / name).stat().st_size
            for name in (
                "authentication.json",
                "joined-results.jsonl",
                "results.json",
                "execution-receipt.json",
            )
        )
        if (
            actual_output_bytes != attempt_output_bytes
            or actual_output_bytes > OUTPUT_STORAGE_LIMIT_BYTES
        ):
            raise RuntimeError("seed642_primary_output_storage_measurement_mismatch")
    return receipt


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("entrypoint-check", help=argparse.SUPPRESS)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "entrypoint-check":
        required = (
            "join_records",
            "paired_report",
            "disagreement_report",
            "opening_cluster_bootstrap",
            "build_report",
            "execute_attempt",
        )
        missing = [name for name in required if not callable(globals().get(name))]
        if missing:
            raise RuntimeError(f"seed642_module_entrypoints_unavailable:{missing}")
        result = {"status": "module_ready", "entrypoints": list(required)}
    elif args.action == "run":
        print(json.dumps(execute_attempt(args.attempt_dir), indent=2, sort_keys=True))
        return
    else:
        parser.error("unknown_action")
    print(json.dumps(result, indent=2, sort_keys=True))


def paired_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate paired records by raw pooling and fixed equal-bin standardization."""
    if not rows:
        raise ValueError("seed642_empty_cohort")
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pooled: dict[str, dict[str, list[float]]] = {
        model: {metric: [] for metric in METRICS} for model in ("B512", "S615")
    }
    by_state: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["canonical_identity"] in by_state:
            raise ValueError("seed642_duplicate_canonical_state")
        metrics = row["metrics"]
        bins[row["active_pit_stones"]].append(row)
        by_state[row["canonical_identity"]] = row
        for metric in METRICS:
            for model in ("B512", "S615"):
                pooled[model][metric].append(metrics[model][metric])
    if set(bins) != {17, 18, 19, 20, 21} or any(not bins[b] for b in range(17, 22)):
        raise ValueError("seed642_stone_bins_incomplete")
    raw = {
        model: {
            metric: sum(values) / len(values)
            for metric, values in values_by_metric.items()
        }
        for model, values_by_metric in pooled.items()
    }
    raw_diff = {metric: raw["S615"][metric] - raw["B512"][metric] for metric in METRICS}
    per_bin: dict[str, Any] = {}
    standardized = {model: {} for model in ("B512", "S615")}
    standardized_diff: dict[str, float] = {}
    bin_differences: dict[str, dict[str, float]] = {}
    for stone_bin, bin_rows in sorted(bins.items()):
        per_bin[str(stone_bin)] = {
            "state_count": len(bin_rows),
            "models": {model: {} for model in ("B512", "S615")},
        }
        for model in ("B512", "S615"):
            for metric in METRICS:
                values = [r["metrics"][model][metric] for r in bin_rows]
                mean = sum(values) / len(values)
                per_bin[str(stone_bin)]["models"][model][metric] = mean
                standardized[model].setdefault(metric, []).append(mean)
        bin_differences[str(stone_bin)] = {
            metric: sum(
                row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
                for row in bin_rows
            )
            / len(bin_rows)
            for metric in METRICS
        }
    for model in standardized:
        standardized[model] = {m: sum(v) / 5 for m, v in standardized[model].items()}
    for metric in METRICS:
        standardized_diff[metric] = (
            sum(bin_differences[str(stone_bin)][metric] for stone_bin in range(17, 22))
            / 5
        )
        raw_diff[metric] = sum(
            row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
            for row in rows
        ) / len(rows)
    return {
        "state_count": len(rows),
        "raw_pooled": {"models": raw, "S615_minus_B512": raw_diff},
        "by_stone_bin": per_bin,
        "by_stone_bin_S615_minus_B512": bin_differences,
        "fixed_one_fifth_standardized": {
            "models": standardized,
            "S615_minus_B512": standardized_diff,
        },
        "state_by_canonical_identity": by_state,
    }


def disagreement_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify the frozen 23 top-action disagreements without changing membership."""
    selected = [row for row in rows if row["B512_top_action"] != row["S615_top_action"]]
    exact = {"improved": 0, "worsened": 0, "unchanged": 0}
    wdl = {"improved": 0, "worsened": 0, "unchanged": 0}
    transitions = {"into_exact_optimal_set": 0, "out_of_exact_optimal_set": 0}
    for row in selected:
        b, s = row["metrics"]["B512"], row["metrics"]["S615"]
        b_regret, s_regret = (
            b["top_prior_action_exact_regret"],
            s["top_prior_action_exact_regret"],
        )
        exact[
            "improved"
            if s_regret < b_regret
            else "worsened"
            if s_regret > b_regret
            else "unchanged"
        ] += 1
        wdl_rank = {"loss": 0, "draw": 1, "win": 2}
        b_class = wdl_rank[b["top_prior_action_wdl_class"]]
        s_class = wdl_rank[s["top_prior_action_wdl_class"]]
        wdl[
            "improved"
            if s_class > b_class
            else "worsened"
            if s_class < b_class
            else "unchanged"
        ] += 1
        b_opt = b["raw_prior_top_action_exact_optimality_rate"] == 1.0
        s_opt = s["raw_prior_top_action_exact_optimality_rate"] == 1.0
        transitions["into_exact_optimal_set"] += int(not b_opt and s_opt)
        transitions["out_of_exact_optimal_set"] += int(b_opt and not s_opt)
    return {
        "count": len(selected),
        "exact_regret": exact,
        "wdl_class": wdl,
        "optimal_set_transitions": transitions,
    }


def opening_cluster_bootstrap(
    rows: list[dict[str, Any]], *, replicates: int, seed: int
) -> dict[str, Any]:
    """Descriptive cluster stability intervals for fixed 1/5-bin paired contrasts."""
    if type(replicates) is not int or replicates < 1 or type(seed) is not int:
        raise ValueError("seed642_bootstrap_contract_invalid")
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[row["opening_identity"]].append(row)
    cluster_rows = list(clusters.values())
    if len(cluster_rows) < 2:
        raise ValueError("seed642_bootstrap_cluster_coverage_invalid")
    randomizer = random.Random(seed)
    samples: dict[str, list[float]] = {metric: [] for metric in METRICS}
    rejected = 0
    attempts = 0
    while len(next(iter(samples.values()))) < replicates:
        attempts += 1
        if attempts > replicates * 100:
            raise ValueError("seed642_bootstrap_stone_bin_coverage_unattainable")
        sampled = [
            cluster_rows[randomizer.randrange(len(cluster_rows))] for _ in cluster_rows
        ]
        by_bin: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for cluster in sampled:
            for row in cluster:
                by_bin[row["active_pit_stones"]].append(row)
        if set(by_bin) != {17, 18, 19, 20, 21}:
            rejected += 1
            continue
        for metric in METRICS:
            bin_effects = []
            for stone_bin in range(17, 22):
                values = [
                    row["metrics"]["S615"][metric] - row["metrics"]["B512"][metric]
                    for row in by_bin[stone_bin]
                ]
                bin_effects.append(sum(values) / len(values))
            samples[metric].append(sum(bin_effects) / 5)

    def percentile(sorted_values: list[float], probability: float) -> float:
        position = probability * (len(sorted_values) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight

    intervals = {}
    for metric, values in samples.items():
        ordered = sorted(values)
        intervals[metric] = {
            "lower_2_5_percentile": percentile(ordered, 0.025),
            "upper_97_5_percentile": percentile(ordered, 0.975),
        }
    return {
        "method": "Seed 623 opening-cluster bootstrap; clusters resampled intact",
        "replicates": replicates,
        "analysis_seed": seed,
        "valid_replicates": replicates,
        "rejected_draws_missing_one_or_more_stone_bins": rejected,
        "percentile_method": "linear interpolation at p*(n-1) (Type 7)",
        "opening_clusters": len(cluster_rows),
        "largest_cluster_states": max(map(len, cluster_rows)),
        "interpretation": "descriptive stability intervals, not confidence intervals",
        "S615_minus_B512_fixed_one_fifth_standardized": intervals,
    }


if __name__ == "__main__":
    main()
