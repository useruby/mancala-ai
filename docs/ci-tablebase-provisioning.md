# Kalah v1 tablebase provisioning

CI and local checks that require the tier-21 tablebase use the immutable
`kalah-v1-tablebase-v1` GitHub Release asset. The provisioner validates both its
709,635,072-byte size and SHA-256
`f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7` before
using it. The authenticated file is materialized at
`model-artifact/runtime/kalah_v1_21.kvtb`, preserving existing repository
references and manifests.

GitHub Actions shares a cache keyed by the SHA-256. Cache contents are
authenticated on every invocation; a cache miss downloads the versioned
release asset and verifies it before publishing the cache file. Only a push to
`main` saves the shared cache.

For local development, run from the repository root:

```bash
python3 script/ai/provision_kalah_v1_tablebase.py
```

The local cache defaults to `.tmp/tablebase-cache`. Git LFS checkout is not
required. Optional `--destination` and `--cache-dir` arguments support isolated
workspaces.
