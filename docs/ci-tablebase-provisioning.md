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

PR workflows can restore a cache created on `main`, but do not save into the
trusted `main` cache. Since PR #650 is intentionally not being merged during
this verification, its cold-cache run cannot establish a trusted warm cache.
After merge, verify that a `main` run saves the cache, then rerun both affected
workflows and confirm they report a cache hit and still authenticate the
cached object before materialization.

For local development, run from the repository root:

```bash
python3 script/ai/provision_kalah_v1_tablebase.py
```

The local cache defaults to `.tmp/tablebase-cache`. Git LFS checkout is not
required. Optional `--destination` and `--cache-dir` arguments support isolated
workspaces.

For new clones, suppress the initial LFS smudge:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:useruby/mancala-ai.git
```

For an existing clone, set skip-smudge only in that repository:

```bash
git lfs install --local --skip-smudge
```

Then provision through the authenticated release/cache path above. These
settings do not alter global Git configuration.

## Owner-approved release publication procedure

Do not run these publication steps without explicit owner approval. Before
creating a draft, verify the local source and repository setting:

```bash
TABLEBASE=model-artifact/runtime/kalah_v1_21.kvtb
VERIFY_DIR=.tmp/kalah-v1-tablebase-release-verification
RELEASE_TARGET=5c4ccce32eb8535c430fb72c3e73f9e8355ba57b
test "$(stat -c '%s' "$TABLEBASE")" = 709635072
test "$(sha256sum "$TABLEBASE" | cut -d' ' -f1)" = f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7
gh api repos/useruby/mancala-ai/immutable-releases
```

After the owner confirms the required immutable-release policy, create a draft
on the versioned tag, attach the already-verified file, verify the draft asset
metadata, and only then publish:

```bash
gh release create kalah-v1-tablebase-v1 --draft --target "$RELEASE_TARGET" \
  --title "Kalah v1 tier-21 tablebase" \
  --notes "Authenticated tier-21 tablebase; SHA-256 f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7."
gh release upload kalah-v1-tablebase-v1 "$TABLEBASE#kalah_v1_21.kvtb"
gh release view kalah-v1-tablebase-v1 --json isDraft,tagName,assets
mkdir -p "$VERIFY_DIR"
gh release download kalah-v1-tablebase-v1 --pattern kalah_v1_21.kvtb --dir "$VERIFY_DIR"
test "$(stat -c '%s' "$VERIFY_DIR/kalah_v1_21.kvtb")" = 709635072
test "$(sha256sum "$VERIFY_DIR/kalah_v1_21.kvtb" | cut -d' ' -f1)" = f126f64be2010abae6bd5f3b369b40a1cb7497b5f6903914c7ba9be0037a41a7
```

Publish with `gh release edit kalah-v1-tablebase-v1 --draft=false` only after
the downloaded draft asset passes both checks above and owner authorization.
Never replace the asset or reuse the tag for different bytes.
