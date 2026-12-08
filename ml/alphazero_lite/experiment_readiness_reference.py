"""Shared synthetic input authenticator and lifecycle consumer reference."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from ml.alphazero_lite import experiment_lifecycle


def authenticate_registered_inputs(
    input_artifacts: dict[str, str], scratch_root: Path
) -> dict[str, Any]:
    """Copy, physically resolve, and parse the frozen synthetic dependencies."""
    registration = {"input_artifacts": input_artifacts}
    copies = experiment_lifecycle.copy_registered_inputs(registration, scratch_root)
    physical_registration = {
        **registration,
        "require_physical_input_copies": True,
        "physical_input_path_map": {
            source: str(destination) for source, destination in copies.items()
        },
    }
    manifests = [Path(raw) for raw in input_artifacts if Path(raw).name == "input.json"]
    if len(manifests) != 1:
        raise ValueError("reference_input_manifest_not_unique")
    manifest_path = experiment_lifecycle.registered_input_path(
        physical_registration, str(manifests[0])
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dependency_raw = manifest.get("dependency")
    if not isinstance(dependency_raw, str):
        raise ValueError("reference_transitive_dependency_missing")
    dependency_path = experiment_lifecycle.registered_input_path(
        physical_registration, dependency_raw
    )
    rows = [
        json.loads(line)
        for line in dependency_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("reference_dependency_rows_invalid")
    return {
        "manifest": manifest,
        "dependency_rows": rows,
        "physical_inputs": len(copies),
    }


def consume_attempt_manifest(manifest_path: Path, output_path: Path) -> None:
    """Frozen-command consumer; deliberately calls the shared authenticator."""
    attempt = json.loads(manifest_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="experiment-readiness-consumer-") as temp:
        authenticated = authenticate_registered_inputs(
            attempt["input_artifacts"], Path(temp) / "physical-inputs"
        )
    result = {
        "answer": 42,
        "dependency_rows": len(authenticated["dependency_rows"]),
        "physical_inputs": authenticated["physical_inputs"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    consume_attempt_manifest(args.manifest, args.output)


if __name__ == "__main__":
    main()
