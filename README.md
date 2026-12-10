# cortext.py

Pure-Python (`ctypes`) bindings for [Cortext](https://github.com/augmem/cortext.cpp).

`augmem.cortext` ships CMake-built native libraries for five platforms plus the
authoritative `cortext/models/manifest.json` (`augmem.cortext.models.v2`).
Verified EmbeddingGemma-2 Q8_0 (`embeddinggemma-2-Q8_0.gguf` +
`mmproj-embeddinggemma-2-Q8_0.gguf`, Apache-2.0 from
`ggml-org/embeddinggemma-2-GGUF`) weights download automatically on first engine
creation — or reassemble from local 48 MiB shards when vendored.

## Install from PyPI

```bash
pip install augmem.cortext==3.0.0
# or
uv pip install augmem.cortext==3.0.0
```

On first `Cortext(...)` creation, the binding verifies and caches
`embeddinggemma-2-Q8_0.gguf` (text backbone) and
`mmproj-embeddinggemma-2-Q8_0.gguf` (multimodal projector for image and audio)
in the same `embeddinggemma-2-GGUF/` directory. For offline or pre-staged runs,
set `CORTEXT_MODEL_DIR` or `CORTEXT_GEMMA2_MODEL_PATH` (and optionally
`CORTEXT_GEMMA2_MMPROJ_PATH`).

## Install (GitHub Releases wheelhouse)

```bash
# Replace version as needed
export CORTEXT_VERSION=3.0.0
export CORTEXT_INDEX="https://github.com/augmem/cortext.py/releases/download/v${CORTEXT_VERSION}/index.html"

pip install "augmem.cortext==${CORTEXT_VERSION}" --find-links "${CORTEXT_INDEX}"
# or
uv pip install "augmem.cortext==${CORTEXT_VERSION}" --find-links "${CORTEXT_INDEX}"

# one-liner
curl -fsSL "https://github.com/augmem/cortext.py/releases/download/v${CORTEXT_VERSION}/install.sh" \
  | bash -s -- "v${CORTEXT_VERSION}"
```

Pip/uv selects the matching `py3-none-<platform>` slim wheel (~10–20 MiB)
automatically.

### Private / mirror simple index (optional)

GitHub Releases are flat files, so a live `…/simple/augmem-cortext/` URL is not
available on the release itself. Each release includes `simple-index.tar.gz`
(PEP 503 layout with absolute wheel URLs) for hosting on Pages, S3, or an
internal index:

```bash
tar -xzf simple-index.tar.gz
# serve the extracted simple/ directory, then:
pip install augmem.cortext==3.0.0 --index-url https://your-mirror.example/simple/
```

### Local wheelhouse / editable checkout

```bash
# After scripts/build_wheels.py
pip install augmem.cortext==3.0.0 --find-links dist/wheels --no-index

# Dev checkout (vendor natives + shards locally; binaries are gitignored)
python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force
uv sync
pip install -e .
```

## Quickstart

```python
import cortext

print(cortext.version())

with cortext.Cortext(":memory:") as memory:
    ctx = memory.process_text("Bailey likes tennis balls.", "chat/main")
    emb = memory.embed_text("embed without storing")
    print(len(emb))  # 512 by default (CORTEXT_EMBEDDING_DIM)
```

For binary attachments, pass `Media(data, mimetype)` or raw bytes with
`media_mimetype` to `process_text_with_media` (or the audio / image
`*_with_media` variants). The text is still what gets encoded; the media bytes
are what the memory stores, under their MIME type. Empty media stores the
canonical text. A payload is treated as text (keyword index, standing
directives, evidence charged by its bytes) only when its MIME type is `text/*`.

```python
memory.process_text_with_media(
    "Boarding pass for the ferry, gate B12.", "chat/pass",
    cortext.Media(pdf_bytes, "application/pdf"),
)
```

A query context leads with `standing_memory` (standing directives such as
"Always ...", outside the retrieved ranking; show it ahead of
`retrieved_memory` and do not count it against a cut of the retrieved list),
then `retrieved_memory`.

Every `process_*` call takes `evidence_budget_bytes`: `None` (default) returns
recalled memories whole (there is no per-memory size cap); a positive byte count
fits `standing_memory` plus `retrieved_memory` (with attached neighbours) within
it, text counted by its UTF-8 bytes and other payloads as 480 bytes each.
Convert a token budget with your reader's tokenizer rate (8,000 tokens at 4.35
chars/token is 34,800).

```python
ctx = memory.process_text(
    "When is the marathon long run?", "query/main",
    retention=cortext.Retention.EPHEMERAL, evidence_budget_bytes=34_800,
)
evidence = ctx["standing_memory"] + ctx["retrieved_memory"]
```

A query (`Retention.EPHEMERAL`) call also takes a reference time: keyword-only
`reference_time`, an aware `datetime` or an `int` of milliseconds since the
Unix epoch (past or future), and `as_of`. Unset, retrieval is unchanged. Set,
the long-term memories nearest that time join the candidates; nothing is
dropped for being later. With `as_of=True`, memories that start after the
reference time are hidden ("what did I know then?"). `as_of` needs
`reference_time`; naive datetimes are rejected. Other retentions ignore both.

```python
from datetime import datetime, timezone

ctx = memory.process_text(
    "Where was I staying?", "query/main",
    retention=cortext.Retention.EPHEMERAL,
    reference_time=datetime(2026, 3, 1, tzinfo=timezone.utc), as_of=True,
)
```

Each memory in `standing_memory` / `retrieved_memory` / `working_memory` carries
`content`: every signal payload of the memory as
`{size_bytes, mimetype, base64, timestamp}`, in signal order, where `timestamp`
is that payload's time in ms (0 = unknown). `modality` is the modality its
signals share, or `"mixed"` when they differ; the memory's own `mimetype` is
that of its first signal.

Python 3.10+. Binding **3.0.0** tracks engine **v3.0.0** (the C ABI changed
from 2.x; see `CHANGELOG.md`).

## Distribution channels

All v3.0.0 wheels are slim (no 825 MiB model shards embedded) and stay well
under PyPI's 100 MiB file limit.

| Channel | Contents |
| --- | --- |
| GitHub Release `vX.Y.Z` | Five slim platform wheels (~10–20 MiB each) + `index.html` + `install.sh` |
| pypi.org | Universal slim wheel with all five CMake natives + `models/manifest.json` |
| git checkout | Sources + tracked JSON manifests only (no binaries or `.part-*` shards committed) |

Local full tree after clone:

```bash
python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force
uv sync && uv run pytest -q
```

## What each platform wheel ships

```text
cortext/
  native/<this-platform-only>/libcortext.* | cortext.dll
  models/manifest.json   # authoritative augmem.cortext.models.v2 checksums
  *.py                   # ctypes binding
```

| Package tag | Wheel platform tag |
| --- | --- |
| `linux-x86_64` | `manylinux_2_17_x86_64` / `manylinux2014_x86_64` |
| `linux-aarch64` | `manylinux_2_17_aarch64` / `manylinux2014_aarch64` |
| `macos-x86_64` | `macosx_11_0_x86_64` |
| `macos-aarch64` | `macosx_11_0_arm64` |
| `windows-x86_64` | `win_amd64` |

## Resolution at runtime

| Priority | Source |
| --- | --- |
| 1 | `CORTEXT_LIBRARY_PATH` / `CORTEXT_GEMMA2_MODEL_PATH` / `CORTEXT_GEMMA2_MMPROJ_PATH` |
| 2 | `CORTEXT_MODEL_DIR` / `CORTEXT_ASSETS_DIR` |
| 3 | Shipped package `native/` + local chunk reassembly (when shards present) or verified HTTPS download from `ggml-org/embeddinggemma-2-GGUF` |

No sibling checkouts are searched. When `CORTEXT_GEMMA2_MODEL_PATH`,
`CORTEXT_GEMMA2_MMPROJ_PATH`, or `CORTEXT_MODEL_DIR` is set to a missing path,
`Cortext(...)` fails fast with `CortextError`. Leading `~` is expanded before
the engine sees the path and restored in `os.environ` afterward.

## Environment (optional)

| Variable | Role |
| --- | --- |
| `CORTEXT_LIBRARY_PATH` | Override shared library |
| `CORTEXT_ASSETS_DIR` | Override entire assets root |
| `CORTEXT_GEMMA2_MODEL_PATH` | Explicit `embeddinggemma-2-Q8_0.gguf` path (must exist when set) |
| `CORTEXT_GEMMA2_MMPROJ_PATH` | Explicit `mmproj-embeddinggemma-2-Q8_0.gguf` path (must exist when set) |
| `CORTEXT_MODEL_DIR` | Directory containing EmbeddingGemma-2 GGUF files |
| `CORTEXT_MODEL_CACHE_DIR` | Materialize / download cache directory |
| `CORTEXT_EMBEDDING_DIM` | Matryoshka embedding dimension (`128`, `256`, `512` default, `768`) |
| `CORTEXT_GEMMA2_GPU_LAYERS` | GPU offload layer count (`0` forces CPU fallback, e.g. on macOS CI VMs) |
| `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` | Optional Hugging Face token for first-use downloads (stripped on cross-origin redirects) |

## Maintainer release flow

```bash
# 1) Vendor engine assets from augmem/cortext.cpp release (or --from-tarball)
python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force

# 2) Build five slim platform wheels + local indexes
python3 scripts/build_wheels.py

# 3) Build the PyPI sdist + wheel directly from the five CMake natives
python3 scripts/build_pypi.py

# 4) Tag + push — CI (.github/workflows/release-wheels.yml) builds, writes
#    absolute-URL indexes, and uploads everything to the GitHub Release
git tag v3.0.0
git push origin v3.0.0

# 5) Upload dist/pypi/* to PyPI with a configured API token
```

## API

- `Config`, `Media`, `Retention`, `ReferenceTime`, `Cortext`, `CortextError`
- `version()`, `last_error()`, `load_library()`, `package_assets_ready()`
- `process_*` / `embed_*` / `consolidate` / `flush` / `reset`
- `materialize_model`, `resolve_model`, `resolve_mmproj`, `clear_materialize_cache`

## Develop / test

```bash
python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force
uv sync
uv run pytest -q

# Or against a locally built engine and pre-staged EmbeddingGemma-2 GGUFs:
CORTEXT_LIBRARY_PATH=/path/to/libcortext.dylib \
CORTEXT_MODEL_DIR=/path/to/models \
uv run pytest -q
```
