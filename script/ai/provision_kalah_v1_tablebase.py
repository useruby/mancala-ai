#!/usr/bin/env python3
"""Provision the authenticated Kalah v1 tier-21 tablebase from GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


SHA256 = "f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7"
SIZE = 709_635_072
RELEASE_TAG = "kalah-v1-tablebase-v1"
ASSET = "kalah_v1_21.kvtb"
URL = f"https://github.com/useruby/mancala-ai/releases/download/{RELEASE_TAG}/{ASSET}"


def authenticate(path: Path) -> None:
    if path.stat().st_size != SIZE:
        raise ValueError(f"tablebase size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"tablebase SHA-256 mismatch: {path}")


def download(cache_file: Path) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{ASSET}.", dir=cache_file.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urlopen(URL, timeout=120) as response:
                shutil.copyfileobj(response, temporary, length=1024 * 1024)
            temporary.flush()
            authenticate(temporary_path)
            os.replace(temporary_path, cache_file)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise


def provision(destination: Path, cache_dir: Path) -> None:
    cache_file = cache_dir / SHA256 / ASSET
    if cache_file.exists():
        authenticate(cache_file)
    else:
        download(cache_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.", dir=destination.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with cache_file.open("rb") as source:
                shutil.copyfileobj(source, temporary, length=1024 * 1024)
            temporary.flush()
            authenticate(temporary_path)
            temporary_path.chmod(0o644)
            os.replace(temporary_path, destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=Path("model-artifact/runtime") / ASSET
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".tmp/tablebase-cache"))
    args = parser.parse_args()
    provision(args.destination, args.cache_dir)


if __name__ == "__main__":
    main()
