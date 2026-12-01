"""Tests for authenticated Kalah v1 tablebase provisioning."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from script.ai import provision_kalah_v1_tablebase as provisioner


class ProvisionTablebaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = b"authenticated tablebase fixture"
        original_size, original_sha = provisioner.SIZE, provisioner.SHA256
        self.addCleanup(setattr, provisioner, "SIZE", original_size)
        self.addCleanup(setattr, provisioner, "SHA256", original_sha)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "cache"
        self.destination = self.root / "runtime" / provisioner.ASSET

    def configure_fixture_identity(self) -> None:
        provisioner.SIZE = len(self.payload)
        provisioner.SHA256 = hashlib.sha256(self.payload).hexdigest()

    def test_cold_download_and_warm_cache_materialize_authenticated_bytes(self) -> None:
        self.configure_fixture_identity()
        with patch.object(
            provisioner, "urlopen", return_value=BytesIO(self.payload)
        ) as open_url:
            provisioner.provision(self.destination, self.cache)
            self.assertEqual(self.payload, self.destination.read_bytes())
            self.assertEqual(0o644, stat.S_IMODE(self.destination.stat().st_mode))
            self.destination.unlink()
            provisioner.provision(self.destination, self.cache)

        open_url.assert_called_once_with(provisioner.URL, timeout=120)
        self.assertEqual(self.payload, self.destination.read_bytes())

    def test_corrupt_cached_artifact_is_rejected(self) -> None:
        self.configure_fixture_identity()
        cache_file = self.cache / provisioner.SHA256 / provisioner.ASSET
        cache_file.parent.mkdir(parents=True)
        cache_file.write_bytes(b"corrupt")

        with (
            patch.object(provisioner, "urlopen") as open_url,
            self.assertRaisesRegex(ValueError, "size mismatch"),
        ):
            provisioner.provision(self.destination, self.cache)

        open_url.assert_not_called()
        self.assertFalse(self.destination.exists())

    def test_corrupt_release_download_is_rejected_without_cache_file(self) -> None:
        self.configure_fixture_identity()
        with (
            patch.object(provisioner, "urlopen", return_value=BytesIO(b"wrong")),
            self.assertRaisesRegex(ValueError, "size mismatch"),
        ):
            provisioner.provision(self.destination, self.cache)

        self.assertFalse((self.cache / provisioner.SHA256 / provisioner.ASSET).exists())
        self.assertFalse(self.destination.exists())

    def test_same_size_corrupt_release_response_fails_sha256_authentication(
        self,
    ) -> None:
        self.configure_fixture_identity()
        response = b"X" * len(self.payload)

        with (
            patch.object(provisioner, "urlopen", return_value=BytesIO(response)),
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            provisioner.provision(self.destination, self.cache)

        self.assertFalse((self.cache / provisioner.SHA256 / provisioner.ASSET).exists())
        self.assertFalse(self.destination.exists())

    def test_interrupted_download_cleans_temporary_file_and_preserves_destination(
        self,
    ) -> None:
        self.configure_fixture_identity()
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"existing destination")

        class InterruptedResponse:
            def __init__(self) -> None:
                self.read_count = 0

            def __enter__(self) -> InterruptedResponse:
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

            def read(self, size: int | None = -1) -> bytes:
                del size
                if self.read_count:
                    raise OSError("simulated interrupted download")
                self.read_count += 1
                return self.payload[:4]

            payload = self.payload

        with (
            patch.object(
                provisioner,
                "urlopen",
                return_value=InterruptedResponse(),
            ),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            provisioner.provision(self.destination, self.cache)

        self.assertEqual(b"existing destination", self.destination.read_bytes())
        self.assertEqual([], list((self.cache / provisioner.SHA256).iterdir()))

    def test_failed_download_preserves_existing_destination(self) -> None:
        self.configure_fixture_identity()
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"existing destination")

        with (
            patch.object(provisioner, "urlopen", return_value=BytesIO(b"invalid")),
            self.assertRaisesRegex(ValueError, "size mismatch"),
        ):
            provisioner.provision(self.destination, self.cache)

        self.assertEqual(b"existing destination", self.destination.read_bytes())

    def test_same_size_corrupt_cached_artifact_fails_sha256_authentication(
        self,
    ) -> None:
        self.configure_fixture_identity()
        cache_file = self.cache / provisioner.SHA256 / provisioner.ASSET
        cache_file.parent.mkdir(parents=True)
        cache_file.write_bytes(b"X" * len(self.payload))

        with (
            patch.object(provisioner, "urlopen") as open_url,
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            provisioner.provision(self.destination, self.cache)

        open_url.assert_not_called()
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
