# Changelog

## 3.0.0 - 2026-12-10

Tracks engine **v3.0.0** (EmbeddingGemma-2 Q8_0 + multimodal projector `mmproj`,
CMake-built native libraries without embedded weights, trimmed `cortext_config`
C ABI) and **requires engine v3.0.0**: 2.x natives must not be used with this
binding.

### Breaking

- **C ABI `cortext_config` (64B → 48B on 64-bit):** removed `affect_retrieval`,
  `reinforcement_enabled`, and `sequential_edges_enabled` from `Config` and
  `_NativeConfig` to match `cortext.cpp@v3.0.0`.
- **JSON response pruning:** the engine dropped top-level `threshold` and
  per-memory fields `mismatch`, `surprise`, `rarity`, `drift`, `contradiction`,
  `utility`, `periphery`, `coverage`, `valence`, and `threshold_t` (retains
  `relevance`, `salience`, `arousal`, and `composite_score`).
- **Model cutover to EmbeddingGemma-2 Q8_0 + `mmproj`:** removed AIST-87M /
  late-interaction (`AIST-87M-LI`) / `mdbr-leaf-ir` assets, helpers
  (`resolve_aist_model`, `resolve_li_model`), and `CORTEXT_AIST_*` /
  `CORTEXT_LI_*` env vars. Replaced with `resolve_model`, `resolve_mmproj`, and
  `CORTEXT_GEMMA2_MODEL_PATH`, `CORTEXT_GEMMA2_MMPROJ_PATH`,
  `CORTEXT_MODEL_DIR`, `CORTEXT_EMBEDDING_DIM` (default 512), and
  `CORTEXT_GEMMA2_GPU_LAYERS`.
- **Target matrix (5 platforms):** dropped `windows-aarch64`; ships
  `linux-x86_64`, `linux-aarch64`, `macos-x86_64`, `macos-aarch64`, and
  `windows-x86_64`.

### Changed

- **No binary blobs in Git:** removed tracked v2 model shards and vocab from
  Git; tracked manifests (`cortext/models/manifest.json` using
  `augmem.cortext.models.v2`, `cortext/native/manifest.json` using
  `augmem.cortext.native.v2`, `cortext/assets-manifest.json`) are now the
  authoritative schema and checksum source of truth.
- **Slim wheels by default:** both platform wheels (`scripts/build_wheels.py`)
  and PyPI distributions (`scripts/build_pypi.py`) ship CMake native libraries
  plus `cortext/models/manifest.json` without 825 MiB model chunks (all wheels
  stay well under PyPI's 100 MiB limit; pass `--include-model-chunks` to
  `build_wheels.py` for offline wheels).
- **Verified model loader (`cortext/model.py`):** reads asset specs and chunk
  digests from `cortext/models/manifest.json`; supports both local 48 MiB chunk
  reassembly (verifying every chunk size + SHA-256 and final size + SHA-256)
  and streaming HTTPS download from `ggml-org/embeddinggemma-2-GGUF` with
  `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` support, cross-origin `Authorization`
  header stripping, atomic temp-file writes, and streaming verification.
- **Local tarball vendoring:** `scripts/vendor_release_assets.py` now supports
  `--from-tarball <path>` alongside `--from-release <tag>`.

## 2.0.0 - 2026-10-20

Tracks engine **v2.0.0** (engine v5, per-blob content timestamps and
reference-time retrieval) and **requires engine v2.0.0**: the C ABI changed,
so 1.x natives must not be used with this binding. The package version follows
the engine major.

### Breaking

- `Config.procedural_enabled` is removed, and the `cortext_config` ctypes
  mirror drops the field to match the engine's C struct layout.
- Soft Anchors are gone from the engine (config stats, memory fields and JSON
  keys). The binding never exposed them, but code reading those keys from the
  returned context must stop.
- Memories are no longer trimmed to 3 KiB each: recalled memories come back
  whole unless `evidence_budget_bytes` is set.
- The engine now requires the late-interaction reranker `AIST-87M-LI.gguf`
  whenever an AIST model is present; see "LI model" below.

### Added

- `evidence_budget_bytes` on every `process_*` call: `None` returns memories
  whole; a positive byte count fits `standing_memory` plus `retrieved_memory`
  within it (text by its UTF-8 bytes, other payloads 480 bytes each).
- `standing_memory`: query contexts return standing directives in their own
  block, outside (and not counted against) the retrieved ranking.
- Mixed modality: a memory's `modality` can be `"mixed"`, each `content[]`
  entry carries its own `mimetype`, and the memory `mimetype` is that of its
  first signal.
- Per-blob content timestamps: each `content[]` entry carries `timestamp`
  (ms; 0 = unknown).
- Reference-time retrieval: keyword-only `reference_time` (aware `datetime` or
  int ms since the epoch) and `as_of` on every `process_*` call, read by
  `Retention.EPHEMERAL` calls. The `cortext_process_json_options` mirror gains
  `has_reference_ms`, `as_of` and `reference_ms`. `ReferenceTime` type alias.
- Text with caller media (`process_text_with_media[_json]`) documented and
  tested against the engine: empty media stores the canonical text, and a
  payload counts as text only when its MIME type is `text/*`.
- LI model: the binding reassembles `AIST-87M-LI.gguf` beside the AIST model
  from shipped chunks when the models manifest declares it, downloads the
  pinned, checksummed shard on the slim PyPI path, and honors
  `CORTEXT_LI_MODEL_PATH` (`~` expanded; a missing path fails fast).
  `resolve_li_model()` reports the path the engine will load. The package
  models tree vendors the engine's LI shard and manifest entry; the next
  engine v2.0.0 asset tarball carries the same shard and manifest entry, which
  CI and release builds re-vendor `models/` from.
- Tests: engine-v5 behavior tests skip when the loaded native predates it;
  `CORTEXT_REQUIRE_ENGINE_V5=1` (set in CI) turns the skip into a failure.
- Engine pin moves to `v2.0.0` (release assets, LI download source).

## 1.3.0

- First PyPI release of `augmem.cortext`, tracking engine v1.3.0.
