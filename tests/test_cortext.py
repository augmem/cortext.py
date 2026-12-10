"""Unit and real-path tests for cortext v3.0.0 (EmbeddingGemma-2 + CMake natives)."""
from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_WORKSPACE = Path(__file__).resolve().parents[1]
_PKG = _WORKSPACE / "cortext"

_EXPECTED_TARGETS = {
    "linux-x86_64": "libcortext.so",
    "linux-aarch64": "libcortext.so",
    "macos-x86_64": "libcortext.dylib",
    "macos-aarch64": "libcortext.dylib",
    "windows-x86_64": "cortext.dll",
}

_BACKBONE_SHA256 = "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"
_BACKBONE_SIZE = 309855456
_MMPROJ_SHA256 = "0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8"
_MMPROJ_SIZE = 554821056

_DROPPED_MEMORY_FIELDS = {
    "mismatch",
    "surprise",
    "rarity",
    "drift",
    "contradiction",
    "utility",
    "periphery",
    "coverage",
    "valence",
    "threshold_t",
}
_RETAINED_MEMORY_FIELDS = {"relevance", "salience", "arousal", "composite_score"}


@pytest.fixture(scope="module", autouse=True)
def _reset_library_cache():
    """Keep CORTEXT_LIBRARY_PATH / CORTEXT_MODEL_DIR if caller set them."""
    import cortext as ct

    ct._LIB = None  # type: ignore[attr-defined]
    yield
    ct._LIB = None  # type: ignore[attr-defined]


@pytest.fixture(scope="session")
def shared_model_cache(tmp_path_factory):
    """Share one materialized cache across live engine tests to avoid re-copying 865 MiB."""
    from cortext.model import clear_materialize_cache

    cache = tmp_path_factory.mktemp("gemma2-cache")
    prev = os.environ.get("CORTEXT_MODEL_CACHE_DIR")
    if not (
        os.environ.get("CORTEXT_GEMMA2_MODEL_PATH")
        or os.environ.get("CORTEXT_MODEL_DIR")
        or prev
    ):
        os.environ["CORTEXT_MODEL_CACHE_DIR"] = str(cache)
    clear_materialize_cache()
    try:
        yield cache
    finally:
        if prev is None:
            os.environ.pop("CORTEXT_MODEL_CACHE_DIR", None)
        else:
            os.environ["CORTEXT_MODEL_CACHE_DIR"] = prev
        clear_materialize_cache()


def _live_native_available() -> bool:
    from cortext.assets import package_assets_ready

    if os.environ.get("CORTEXT_LIBRARY_PATH"):
        return Path(os.environ["CORTEXT_LIBRARY_PATH"]).expanduser().is_file()
    if os.environ.get("CORTEXT_ASSETS_DIR"):
        from cortext.assets import host_native_present

        return host_native_present(Path(os.environ["CORTEXT_ASSETS_DIR"]).expanduser())
    return package_assets_ready()


def _require_live_native() -> None:
    if not _live_native_available():
        pytest.skip(
            "no v3.0.0 native library available "
            "(vendor assets or set CORTEXT_LIBRARY_PATH)"
        )


def test_tracked_manifests_match_v3_contract():
    models_manifest = json.loads(
        (_PKG / "models" / "manifest.json").read_text(encoding="utf-8")
    )
    assert models_manifest["schema"] == "augmem.cortext.models.v2"
    assert models_manifest["cortext_version"] == "3.0.0"
    assert models_manifest["model_family"] == "embeddinggemma-2"
    assert models_manifest["source_repo"] == "ggml-org/embeddinggemma-2-GGUF"
    assets = {a["filename"]: a for a in models_manifest["assets"]}
    assert set(assets) == {
        "embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf",
        "embeddinggemma-2-GGUF/mmproj-embeddinggemma-2-Q8_0.gguf",
    }
    backbone = assets["embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf"]
    assert backbone["size"] == _BACKBONE_SIZE
    assert backbone["sha256"] == _BACKBONE_SHA256
    assert len(backbone["chunks"]) == 7

    mmproj = assets["embeddinggemma-2-GGUF/mmproj-embeddinggemma-2-Q8_0.gguf"]
    assert mmproj["size"] == _MMPROJ_SIZE
    assert mmproj["sha256"] == _MMPROJ_SHA256
    assert len(mmproj["chunks"]) == 12

    native_manifest = json.loads(
        (_PKG / "native" / "manifest.json").read_text(encoding="utf-8")
    )
    assert native_manifest["schema"] == "augmem.cortext.native.v2"
    assert native_manifest["build_system"] == "cmake"
    target_map = {t["package_tag"]: t["artifact"] for t in native_manifest["targets"]}
    assert target_map == _EXPECTED_TARGETS
    assert "windows-aarch64" not in target_map

    top_manifest = json.loads(
        (_PKG / "assets-manifest.json").read_text(encoding="utf-8")
    )
    assert top_manifest["schema"] == "augmem.cortext.release_assets.v2"
    assert top_manifest["cortext_version"] == "3.0.0"

    pyproject = (_WORKSPACE / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "3.0.0"' in pyproject
    assert "native/**/*" in pyproject
    assert "models/**/*" in pyproject


def test_supported_native_targets_drop_windows_aarch64():
    from cortext.assets import SUPPORTED_NATIVE_TARGETS

    assert SUPPORTED_NATIVE_TARGETS == frozenset(_EXPECTED_TARGETS)
    assert "windows-aarch64" not in SUPPORTED_NATIVE_TARGETS


def test_package_ships_all_five_platform_natives_when_vendored():
    if os.environ.get("CORTEXT_LIBRARY_PATH"):
        pytest.skip("CORTEXT_LIBRARY_PATH set; skipping in-tree vendored binary check")

    for tag, artifact in _EXPECTED_TARGETS.items():
        path = _PKG / "native" / tag / artifact
        assert path.is_file(), f"missing vendored native {path}"
        assert path.stat().st_size > 1_000_000

    assert not (_PKG / "native" / "windows-aarch64").exists()


def test_package_assets_ready_and_load():
    _require_live_native()
    import cortext
    from cortext.assets import PACKAGE_DIR, assets_root, host_library_path

    if not os.environ.get("CORTEXT_LIBRARY_PATH") and not os.environ.get(
        "CORTEXT_ASSETS_DIR"
    ):
        assert cortext.package_assets_ready()
        root = assets_root()
        assert root == PACKAGE_DIR
        assert host_library_path(root).is_file()

    lib = cortext.load_library()
    assert lib is not None
    v = cortext.version()
    assert isinstance(v, str) and v.startswith("3.0")


def test_materialize_model_from_shipped_chunks(tmp_path, monkeypatch):
    from cortext.model import (
        chunks_ready,
        clear_materialize_cache,
        materialize_model,
        sha256_file,
    )

    if not chunks_ready():
        pytest.skip("local EmbeddingGemma-2 chunks not present under models root")

    cache = tmp_path / "model-cache"
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(cache))
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH", raising=False)
    clear_materialize_cache()
    try:
        model = materialize_model(":memory:")
        path = Path(model)
        assert path.is_file()
        assert path.stat().st_size == _BACKBONE_SIZE
        assert sha256_file(path) == _BACKBONE_SHA256

        mmproj = path.parent / "mmproj-embeddinggemma-2-Q8_0.gguf"
        assert mmproj.is_file()
        assert mmproj.stat().st_size == _MMPROJ_SIZE
        assert sha256_file(mmproj) == _MMPROJ_SHA256
    finally:
        clear_materialize_cache()


def test_native_struct_layouts_match_capi():
    """Mirrors of cortext_config (48B) / cortext_process_json_options (48B)."""
    import cortext

    config_fields = [name for name, _ in cortext._NativeConfig._fields_]
    assert config_fields == [
        "struct_size",
        "focus",
        "sensitivity",
        "stability",
        "affect_interrupt",
        "signal_filter_audio_enabled",
        "signal_filter_image_enabled",
        "signal_filter_text_enabled",
    ]
    for removed in (
        "procedural_enabled",
        "affect_retrieval",
        "reinforcement_enabled",
        "sequential_edges_enabled",
    ):
        assert removed not in config_fields
        assert not hasattr(cortext.Config(), removed)

    if ctypes.sizeof(ctypes.c_size_t) == 8:
        assert ctypes.sizeof(cortext._NativeConfig) == 48
        assert cortext._NativeConfig.struct_size.offset == 0
        assert cortext._NativeConfig.focus.offset == 8
        assert cortext._NativeConfig.sensitivity.offset == 16
        assert cortext._NativeConfig.stability.offset == 24
        assert cortext._NativeConfig.affect_interrupt.offset == 32
        assert cortext._NativeConfig.signal_filter_audio_enabled.offset == 36
        assert cortext._NativeConfig.signal_filter_image_enabled.offset == 40
        assert cortext._NativeConfig.signal_filter_text_enabled.offset == 44

        options = cortext._NativeProcessJsonOptions
        assert ctypes.sizeof(options) == 48
        assert options.evidence_budget_bytes.offset == 24
        assert options.has_reference_ms.offset == 32
        assert options.as_of.offset == 36
        assert options.reference_ms.offset == 40


def test_build_scripts_map_five_targets():
    """Structural: build_wheels and build_pypi declare the five v3.0.0 targets."""
    wheels_script = (_WORKSPACE / "scripts" / "build_wheels.py").read_text(
        encoding="utf-8"
    )
    pypi_script = (_WORKSPACE / "scripts" / "build_pypi.py").read_text(
        encoding="utf-8"
    )
    for tag in _EXPECTED_TARGETS:
        assert tag in wheels_script
        assert tag in pypi_script
    assert "windows-aarch64" not in wheels_script
    assert "windows-aarch64" not in pypi_script
    assert "win_arm64" not in wheels_script
    for plat in (
        "manylinux_2_17_x86_64",
        "manylinux_2_17_aarch64",
        "macosx_11_0_x86_64",
        "macosx_11_0_arm64",
        "win_amd64",
    ):
        assert plat in wheels_script


def test_augmem_namespace_compatibility():
    import augmem.cortext as compat
    import cortext

    assert compat.Cortext is cortext.Cortext
    assert compat.Media is cortext.Media
    assert compat.resolve_model is cortext.resolve_model
    assert compat.resolve_mmproj is cortext.resolve_mmproj
    assert not hasattr(cortext, "resolve_aist_model")
    assert not hasattr(cortext, "resolve_li_model")


def test_text_media_capability_only_requires_options_symbol():
    import cortext

    class FakeFunction:
        pass

    class FakeLibrary:
        def __init__(self):
            self.functions = {}

        def __getattr__(self, name):
            if name == "cortext_process_text_with_media_json":
                raise AttributeError(name)
            function = self.functions.setdefault(name, FakeFunction())
            return function

    lib = cortext._configure_library(FakeLibrary())

    assert lib._cortext_text_media_json_available is True
    assert "cortext_process_text_with_media_json_with_options" in lib.functions


def test_process_text_with_media_forwards_binary_bytes_and_mimetype():
    import cortext

    native_fn = object()
    fake_lib = type(
        "FakeLib",
        (),
        {
            "cortext_process_text_with_media_json_with_options": native_fn,
            "_cortext_text_media_json_available": True,
        },
    )()
    engine = object.__new__(cortext.Cortext)
    engine._lib = fake_lib
    engine._handle = None
    captured = {}

    def call_json(fn, *args):
        captured["fn"] = fn
        captured["text"] = args[0]
        captured["source_id"] = args[1]
        media = ctypes.cast(args[2], ctypes.POINTER(cortext._NativeMedia)).contents
        captured["media"] = ctypes.string_at(media.data, media.size)
        captured["mimetype"] = ctypes.string_at(media.mimetype)
        return '{"ok": true}'

    engine._call_json = call_json
    payload = b"\x00\xff\x01"

    assert engine.process_text_with_media(
        "text", "source", payload, "application/octet-stream"
    ) == {"ok": True}
    assert captured == {
        "fn": native_fn,
        "text": b"text",
        "source_id": b"source",
        "media": payload,
        "mimetype": b"application/octet-stream",
    }


def test_process_json_options_carry_the_evidence_budget():
    import cortext

    unset = cortext._native_process_json_options(True)
    assert unset.struct_size == ctypes.sizeof(cortext._NativeProcessJsonOptions)
    assert unset.evidence_budget_bytes == 0
    budgeted = cortext._native_process_json_options(
        False, cortext.Retention.EPHEMERAL, 34_800
    )
    assert budgeted.evidence_budget_bytes == 34_800
    assert budgeted.retention == int(cortext.Retention.EPHEMERAL)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            cortext._native_process_json_options(True, None, bad)
    with pytest.raises(TypeError):
        cortext._native_process_json_options(True, None, 1.5)


def test_process_json_options_carry_the_reference_time():
    import cortext

    unset = cortext._native_process_json_options(True)
    assert (unset.has_reference_ms, unset.as_of, unset.reference_ms) == (0, 0, 0)

    at_ms = cortext._native_process_json_options(
        True, cortext.Retention.EPHEMERAL, reference_time=1_700_000_000_123
    )
    assert (at_ms.has_reference_ms, at_ms.as_of, at_ms.reference_ms) == (
        1,
        0,
        1_700_000_000_123,
    )

    moment = datetime(2023, 11, 14, 22, 13, 20, 123000, tzinfo=timezone.utc)
    as_of = cortext._native_process_json_options(
        True, cortext.Retention.EPHEMERAL, reference_time=moment, as_of=True
    )
    assert (as_of.has_reference_ms, as_of.as_of, as_of.reference_ms) == (
        1,
        1,
        1_700_000_000_123,
    )
    offset = moment.astimezone(timezone(timedelta(hours=-5)))
    assert (
        cortext._native_process_json_options(True, reference_time=offset).reference_ms
        == 1_700_000_000_123
    )

    with pytest.raises(ValueError):
        cortext._native_process_json_options(True, as_of=True)
    with pytest.raises(ValueError):
        cortext._native_process_json_options(True, reference_time=-1)
    with pytest.raises(ValueError):
        cortext._native_process_json_options(
            True, reference_time=datetime(2023, 11, 14)
        )
    with pytest.raises(TypeError):
        cortext._native_process_json_options(True, reference_time=1.5)
    with pytest.raises(TypeError):
        cortext._native_process_json_options(True, reference_time=True)


def _fake_v2_models_tree(
    root: Path,
    *,
    with_mmproj: bool = True,
    mmproj_chunk_sha: str | None = None,
    mmproj_chunk_size: int | None = None,
    schema: str = "augmem.cortext.models.v2",
) -> tuple[bytes, bytes]:
    """Build a tiny models/ tree matching augmem.cortext.models.v2."""

    def sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    backbone_parts = [b"gemma2-backbone-0|", b"gemma2-backbone-1"]
    backbone_bytes = b"".join(backbone_parts)
    mmproj_parts = [b"gemma2-mmproj-0|", b"gemma2-mmproj-1"]
    mmproj_bytes = b"".join(mmproj_parts)

    chunks_dir = root / "embeddinggemma-2-GGUF" / "chunks"
    chunks_dir.mkdir(parents=True)
    for i, part in enumerate(backbone_parts):
        (chunks_dir / f"embeddinggemma-2-Q8_0.gguf.part-{i:03d}").write_bytes(part)

    assets = [
        {
            "filename": "embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf",
            "role": "text_backbone",
            "required_for": ["text", "image", "audio"],
            "sha256": sha(backbone_bytes),
            "size": len(backbone_bytes),
            "chunks": [
                {
                    "filename": f"embeddinggemma-2-GGUF/chunks/embeddinggemma-2-Q8_0.gguf.part-{i:03d}",
                    "size": len(part),
                    "sha256": sha(part),
                }
                for i, part in enumerate(backbone_parts)
            ],
        }
    ]
    if with_mmproj:
        for i, part in enumerate(mmproj_parts):
            (chunks_dir / f"mmproj-embeddinggemma-2-Q8_0.gguf.part-{i:03d}").write_bytes(
                part
            )
        assets.append(
            {
                "filename": "embeddinggemma-2-GGUF/mmproj-embeddinggemma-2-Q8_0.gguf",
                "role": "multimodal_projector",
                "required_for": ["image", "audio"],
                "sha256": sha(mmproj_bytes),
                "size": len(mmproj_bytes),
                "chunks": [
                    {
                        "filename": f"embeddinggemma-2-GGUF/chunks/mmproj-embeddinggemma-2-Q8_0.gguf.part-{i:03d}",
                        "size": (
                            mmproj_chunk_size
                            if (i == 0 and mmproj_chunk_size is not None)
                            else len(part)
                        ),
                        "sha256": (
                            mmproj_chunk_sha
                            if (i == 0 and mmproj_chunk_sha is not None)
                            else sha(part)
                        ),
                    }
                    for i, part in enumerate(mmproj_parts)
                ],
            }
        )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema": schema,
                "cortext_version": "3.0.0",
                "model_family": "embeddinggemma-2",
                "source_repo": "ggml-org/embeddinggemma-2-GGUF",
                "assets": assets,
            }
        ),
        encoding="utf-8",
    )
    return backbone_bytes, mmproj_bytes


def test_materialize_places_mmproj_beside_backbone(monkeypatch, tmp_path):
    import cortext.model as model

    models = tmp_path / "models"
    backbone, mmproj = _fake_v2_models_tree(models)
    cache = tmp_path / "cache"
    monkeypatch.setattr(model, "models_root", lambda: models)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(cache))
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH", raising=False)
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH", raising=False)
    monkeypatch.delenv("CORTEXT_MODEL_DIR", raising=False)
    model.clear_materialize_cache()
    try:
        backbone_path = Path(model.materialize_model())
        mmproj_path = backbone_path.parent / "mmproj-embeddinggemma-2-Q8_0.gguf"
        assert backbone_path.read_bytes() == backbone
        assert mmproj_path.read_bytes() == mmproj
        assert model.resolve_mmproj() == str(mmproj_path)
    finally:
        model.clear_materialize_cache()


def test_materialize_rejects_corrupt_chunk_sha_and_size(monkeypatch, tmp_path):
    import cortext.model as model

    models_bad_sha = tmp_path / "models-sha"
    _fake_v2_models_tree(models_bad_sha, mmproj_chunk_sha="0" * 64)
    monkeypatch.setattr(model, "models_root", lambda: models_bad_sha)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(tmp_path / "cache-sha"))
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH", raising=False)
    model.clear_materialize_cache()
    try:
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            model.materialize_model()
    finally:
        model.clear_materialize_cache()

    models_bad_size = tmp_path / "models-size"
    _fake_v2_models_tree(models_bad_size, mmproj_chunk_size=9999)
    monkeypatch.setattr(model, "models_root", lambda: models_bad_size)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(tmp_path / "cache-size"))
    model.clear_materialize_cache()
    try:
        with pytest.raises(RuntimeError, match="size mismatch"):
            model.materialize_model()
    finally:
        model.clear_materialize_cache()


def test_manifest_schema_v1_rejected(monkeypatch, tmp_path):
    import cortext.model as model

    models = tmp_path / "models-v1"
    _fake_v2_models_tree(models, schema="augmem.cortext.models.v1")
    with pytest.raises(RuntimeError, match="schema mismatch"):
        model.load_model_manifest(models)


def test_mmproj_override_skips_chunk_reassembly(monkeypatch, tmp_path):
    import cortext.model as model

    models = tmp_path / "models"
    _fake_v2_models_tree(models, mmproj_chunk_sha="0" * 64)  # would fail if read
    override = tmp_path / "custom-mmproj.gguf"
    override.write_bytes(b"caller-supplied projector")
    monkeypatch.setattr(model, "models_root", lambda: models)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CORTEXT_GEMMA2_MMPROJ_PATH", str(override))
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH", raising=False)
    monkeypatch.delenv("CORTEXT_MODEL_DIR", raising=False)
    model.clear_materialize_cache()
    try:
        backbone_path = Path(model.materialize_model())
        assert not (backbone_path.parent / "mmproj-embeddinggemma-2-Q8_0.gguf").exists()
        assert model.resolve_mmproj() == str(override)
    finally:
        model.clear_materialize_cache()


def test_materialize_memo_replaces_missing_mmproj(monkeypatch, tmp_path):
    import cortext.model as model

    models = tmp_path / "models"
    _, mmproj = _fake_v2_models_tree(models)
    monkeypatch.setattr(model, "models_root", lambda: models)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH", raising=False)
    monkeypatch.delenv("CORTEXT_MODEL_DIR", raising=False)
    model.clear_materialize_cache()
    try:
        monkeypatch.setenv("CORTEXT_GEMMA2_MMPROJ_PATH", str(tmp_path / "custom.gguf"))
        mmproj_path = (
            Path(model.materialize_model()).parent / "mmproj-embeddinggemma-2-Q8_0.gguf"
        )
        assert not mmproj_path.exists()

        monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH")
        model.materialize_model()
        assert mmproj_path.read_bytes() == mmproj

        mmproj_path.unlink()
        model.materialize_model()
        assert mmproj_path.read_bytes() == mmproj
    finally:
        model.clear_materialize_cache()


def test_remote_bootstrap_reads_manifest_and_downloads_both(monkeypatch, tmp_path):
    import cortext.model as model

    calls = []

    def fake_download(url, dest, sha256, size):
        calls.append((url, dest, sha256, size))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"downloaded")

    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH", raising=False)
    monkeypatch.setattr(model, "chunks_ready", lambda: False)
    monkeypatch.setattr(model, "_verified_file", lambda *_args: False)
    monkeypatch.setattr(model, "_download_verified", fake_download)
    monkeypatch.setenv("CORTEXT_MODEL_CACHE_DIR", str(tmp_path))
    model.clear_materialize_cache()
    try:
        backbone_path = Path(model.resolve_model())
    finally:
        model.clear_materialize_cache()

    by_url = {url: (dest, sha, size) for url, dest, sha, size in calls}
    expected_backbone_url = (
        "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/"
        "resolve/main/embeddinggemma-2-Q8_0.gguf?download=1"
    )
    expected_mmproj_url = (
        "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/"
        "resolve/main/mmproj-embeddinggemma-2-Q8_0.gguf?download=1"
    )
    assert set(by_url) == {expected_backbone_url, expected_mmproj_url}
    assert by_url[expected_backbone_url] == (
        backbone_path,
        _BACKBONE_SHA256,
        _BACKBONE_SIZE,
    )
    assert by_url[expected_mmproj_url] == (
        backbone_path.parent / "mmproj-embeddinggemma-2-Q8_0.gguf",
        _MMPROJ_SHA256,
        _MMPROJ_SIZE,
    )


def test_remote_bootstrap_skips_mmproj_when_override_set(monkeypatch, tmp_path):
    import cortext.model as model

    calls = []

    def fake_download(url, dest, sha256, size):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"downloaded")

    monkeypatch.setenv("CORTEXT_GEMMA2_MMPROJ_PATH", str(tmp_path / "override.gguf"))
    monkeypatch.setattr(model, "_verified_file", lambda *_args: False)
    monkeypatch.setattr(model, "_download_verified", fake_download)

    model._remote_model_path(tmp_path)
    assert len(calls) == 1
    assert calls[0].endswith("/embeddinggemma-2-Q8_0.gguf?download=1")


def test_strip_auth_redirect_handler_drops_auth_cross_origin():
    import cortext.model as model

    handler = model._StripAuthRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf?download=1",
        headers={"Authorization": "Bearer secret-token", "User-Agent": "test"},
    )
    cross = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://cas-bridge.xethub.hf.co/signed-blob?sig=abc",
    )
    assert cross is not None
    assert "Authorization" not in cross.headers
    assert "Authorization" not in cross.unredirected_hdrs

    same = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://huggingface.co/other/path",
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret-token"


def test_download_verified_streams_checks_hash_and_uses_hf_token(monkeypatch, tmp_path):
    import cortext.model as model

    payload = b"verified-gguf-payload"
    want_sha = hashlib.sha256(payload).hexdigest()
    captured = {}

    class FakeOpener:
        def open(self, request, timeout=None):
            captured["url"] = request.full_url
            captured["auth"] = request.get_header("Authorization")
            captured["timeout"] = timeout
            return io.BytesIO(payload)

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_args: FakeOpener())

    dest = tmp_path / "embeddinggemma-2-GGUF" / "test.gguf"
    model._download_verified("https://huggingface.co/example", dest, want_sha, len(payload))
    assert dest.read_bytes() == payload
    assert captured["auth"] == "Bearer hf_test_token"
    assert captured["timeout"] == model._DOWNLOAD_TIMEOUT_SECONDS

    bad_dest = tmp_path / "embeddinggemma-2-GGUF" / "bad.gguf"
    with pytest.raises(RuntimeError, match="failed verification"):
        model._download_verified("https://huggingface.co/example", bad_dest, "0" * 64, len(payload))
    assert not bad_dest.exists()
    assert not list(bad_dest.parent.glob("*.tmp"))


def test_resolve_mmproj_looks_beside_model_override_or_model_dir(monkeypatch, tmp_path):
    import cortext.model as model

    def unexpected(*_args):
        raise AssertionError("must not resolve packaged/remote model")

    monkeypatch.setattr(model, "resolve_model", unexpected)
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH", raising=False)

    custom = tmp_path / "custom" / "embeddinggemma-2-Q8_0.gguf"
    custom.parent.mkdir()
    custom.write_bytes(b"backbone")
    monkeypatch.setenv("CORTEXT_GEMMA2_MODEL_PATH", str(custom))
    monkeypatch.delenv("CORTEXT_MODEL_DIR", raising=False)
    assert model.resolve_mmproj() is None

    beside = custom.parent / "mmproj-embeddinggemma-2-Q8_0.gguf"
    beside.write_bytes(b"mmproj")
    assert model.resolve_mmproj() == str(beside)

    # Also resolves via CORTEXT_MODEL_DIR without downloading
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH")
    monkeypatch.setenv("CORTEXT_MODEL_DIR", str(custom.parent))
    assert model.resolve_mmproj() == str(beside)


def test_missing_model_overrides_fail_fast(monkeypatch, tmp_path):
    _require_live_native()
    import cortext

    monkeypatch.setenv("CORTEXT_GEMMA2_MODEL_PATH", str(tmp_path / "missing.gguf"))
    with pytest.raises(cortext.CortextError, match="CORTEXT_GEMMA2_MODEL_PATH"):
        cortext.Cortext(":memory:")
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH")

    monkeypatch.setenv("CORTEXT_GEMMA2_MMPROJ_PATH", str(tmp_path / "missing-mmproj.gguf"))
    with pytest.raises(cortext.CortextError, match="CORTEXT_GEMMA2_MMPROJ_PATH"):
        cortext.Cortext(":memory:")
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH")

    monkeypatch.setenv("CORTEXT_MODEL_DIR", str(tmp_path / "missing-dir"))
    with pytest.raises(cortext.CortextError, match="CORTEXT_MODEL_DIR"):
        cortext.Cortext(":memory:")


def test_tilde_overrides_expand_and_restore_env(monkeypatch, tmp_path, shared_model_cache):
    _require_live_native()
    import cortext
    from cortext.model import model_in_effect

    # Resolve real files once so we can symlink them into a fake $HOME
    real_model = Path(model_in_effect(":memory:"))
    real_mmproj = real_model.parent / "mmproj-embeddinggemma-2-Q8_0.gguf"
    assert real_model.is_file() and real_mmproj.is_file()

    home = tmp_path / "home"
    home.mkdir()
    (home / "embeddinggemma-2-Q8_0.gguf").symlink_to(real_model)
    (home / "mmproj-embeddinggemma-2-Q8_0.gguf").symlink_to(real_mmproj)

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CORTEXT_MODEL_DIR", raising=False)
    monkeypatch.setenv("CORTEXT_GEMMA2_MODEL_PATH", "~/embeddinggemma-2-Q8_0.gguf")
    monkeypatch.setenv(
        "CORTEXT_GEMMA2_MMPROJ_PATH", "~/mmproj-embeddinggemma-2-Q8_0.gguf"
    )
    assert cortext.resolve_mmproj() == str(home / "mmproj-embeddinggemma-2-Q8_0.gguf")
    with cortext.Cortext(":memory:") as engine:
        emb = engine.embed_text("tilde override path")
        assert len(emb) == 512
    assert os.environ["CORTEXT_GEMMA2_MODEL_PATH"] == "~/embeddinggemma-2-Q8_0.gguf"
    assert (
        os.environ["CORTEXT_GEMMA2_MMPROJ_PATH"] == "~/mmproj-embeddinggemma-2-Q8_0.gguf"
    )

    # Also test CORTEXT_MODEL_DIR with tilde
    monkeypatch.delenv("CORTEXT_GEMMA2_MODEL_PATH")
    monkeypatch.delenv("CORTEXT_GEMMA2_MMPROJ_PATH")
    monkeypatch.setenv("CORTEXT_MODEL_DIR", "~")
    with cortext.Cortext(":memory:") as engine:
        emb = engine.embed_text("tilde model dir")
        assert len(emb) == 512
    assert os.environ["CORTEXT_MODEL_DIR"] == "~"


def test_process_text_embed_text_and_v3_json_shape(shared_model_cache):
    _require_live_native()
    import cortext

    cfg = cortext.Config(
        focus=0.6,
        sensitivity=0.5,
        stability=0.5,
        affect_interrupt=True,
        signal_filter_audio_enabled=True,
        signal_filter_image_enabled=True,
        signal_filter_text_enabled=False,
    )
    with cortext.Cortext(":memory:", config=cfg) as engine:
        engine.process_text(
            "Bailey likes chasing yellow tennis balls at the park.",
            "chat/main",
            retention=cortext.Retention.DURABLE,
        )
        ctx = engine.process_text(
            "What does Bailey like to chase?",
            "query/main",
            retention=cortext.Retention.EPHEMERAL,
        )
        assert isinstance(ctx, dict) and len(ctx) > 0
        for key in (
            "should_interrupt",
            "standing_memory",
            "retrieved_memory",
            "working_memory",
        ):
            assert key in ctx, f"missing {key}: {sorted(ctx)}"
        assert "threshold" not in ctx

        assert ctx["retrieved_memory"], "expected at least one retrieved memory"
        for mem in ctx["retrieved_memory"]:
            assert _RETAINED_MEMORY_FIELDS <= set(mem), sorted(mem)
            assert not (_DROPPED_MEMORY_FIELDS & set(mem)), sorted(mem)

        emb = engine.embed_text("embed without storing")
        assert isinstance(emb, list) and len(emb) == 512
        assert all(math.isfinite(v) for v in emb)
        engine.flush()
        engine.reset()


def test_embed_image_and_audio_multimodal(shared_model_cache):
    _require_live_native()
    import cortext

    # 16x16 RGB gradient + 0.5s 16 kHz mono sine wave
    img = bytes((x * 16 + y) % 256 for y in range(16) for x in range(16) for _ in range(3))
    pcm = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(8000)]

    with cortext.Cortext(":memory:") as engine:
        img_emb = engine.embed_image(img, 16, 16, 3)
        assert isinstance(img_emb, list) and len(img_emb) == 512
        assert all(math.isfinite(v) for v in img_emb)

        aud_emb = engine.embed_audio(pcm)
        assert isinstance(aud_emb, list) and len(aud_emb) == 512
        assert all(math.isfinite(v) for v in aud_emb)


def test_embedding_length_stable(shared_model_cache):
    _require_live_native()
    import cortext

    dims = []
    for _ in range(2):
        with cortext.Cortext(":memory:") as engine:
            dims.append(len(engine.embed_text("consistent length check")))
    assert dims == [512, 512]


def test_mixed_memory_returns_every_payload_with_its_mimetype(
    tmp_path, shared_model_cache
):
    _require_live_native()
    import cortext

    photo = b"\xff\xd8\xff\xe0fake-jpeg\xff\xd9"
    with cortext.Cortext(str(tmp_path / "mixed.db")) as engine:
        engine.process_text(
            "The parking garage ticket says level 4 spot 27.",
            "chat/user/turn1",
            retention=cortext.Retention.NATURAL,
        )
        engine.process_image_with_media(
            bytes([128]) * (8 * 8 * 3),
            8,
            8,
            3,
            "chat/user/turn1",
            photo,
            "image/jpeg",
            retention=cortext.Retention.DURABLE,
        )
        ctx = engine.process_text(
            "parking garage level spot",
            "query/public",
            retention=cortext.Retention.EPHEMERAL,
        )
    mixed = [
        m
        for m in ctx["retrieved_memory"] + ctx["working_memory"]
        if m["modality"] == "mixed"
    ]
    assert mixed, [m["modality"] for m in ctx["retrieved_memory"]]
    for memory in mixed:
        mimes = [c["mimetype"] for c in memory["content"]]
        assert memory["mimetype"] == mimes[0]
        assert sorted(mimes) == ["image/jpeg", "text/plain"]
        blobs = {
            c["mimetype"]: base64.b64decode(c["base64"]) for c in memory["content"]
        }
        assert blobs["image/jpeg"] == photo


def test_evidence_budget_bounds_standing_and_retrieved(tmp_path, shared_model_cache):
    _require_live_native()
    import cortext

    def evidence(ctx):
        return sum(
            len(base64.b64decode(c["base64"]))
            if c["mimetype"].startswith("text/")
            else 480
            for m in ctx["standing_memory"] + ctx["retrieved_memory"]
            for c in m["content"]
        )

    with cortext.Cortext(str(tmp_path / "budget.db")) as engine:
        engine.process_text(
            _STANDING_DIRECTIVE,
            "chat/rules",
            retention=cortext.Retention.DURABLE,
        )
        for i in range(6):
            engine.process_text(
                f"The ferry to the island leaves at {6 + i} from pier four.",
                f"chat/ferry/{i}",
                retention=cortext.Retention.DURABLE,
            )
        query = "When does the ferry leave?"
        whole = engine.process_text(
            query, "query/public", retention=cortext.Retention.EPHEMERAL
        )
        assert "standing_memory" in whole
        assert len(whole["retrieved_memory"]) >= 2
        budget = evidence(whole) // 2
        budgeted = engine.process_text(
            query,
            "query/public",
            retention=cortext.Retention.EPHEMERAL,
            evidence_budget_bytes=budget,
        )
    assert evidence(budgeted) <= budget < evidence(whole)


_STANDING_DIRECTIVE = "Always answer in metric units."


def _store_ferry_timetable(engine):
    import cortext

    engine.process_text(
        _STANDING_DIRECTIVE,
        "chat/rules",
        retention=cortext.Retention.DURABLE,
    )
    for i in range(3):
        engine.process_text(
            f"The ferry to the island leaves at {6 + i} from pier four.",
            f"chat/ferry/{i}",
            retention=cortext.Retention.DURABLE,
        )


def test_reference_time_with_and_without_as_of(tmp_path, shared_model_cache):
    _require_live_native()
    import cortext

    query = "When does the ferry leave?"
    with cortext.Cortext(str(tmp_path / "reftime.db")) as engine:
        stored_at = datetime.now(timezone.utc)
        _store_ferry_timetable(engine)
        before = stored_at - timedelta(days=1)
        after = datetime.now(timezone.utc) + timedelta(days=1)

        def ask(**kwargs):
            return engine.process_text(
                query,
                "query/public",
                retention=cortext.Retention.EPHEMERAL,
                **kwargs,
            )

        unchanged = ask()
        past = ask(reference_time=before)
        past_as_of = ask(reference_time=before, as_of=True)
        future_as_of = ask(reference_time=after, as_of=True)
        past_ms_as_of = ask(
            reference_time=int(before.timestamp() * 1000), as_of=True
        )

    assert unchanged["retrieved_memory"]
    assert unchanged["standing_memory"]
    assert past["retrieved_memory"]
    assert past_as_of["retrieved_memory"] == []
    assert past_as_of["standing_memory"] == []
    assert past_ms_as_of["retrieved_memory"] == []
    assert future_as_of["retrieved_memory"]
    assert future_as_of["standing_memory"]


def test_content_entries_carry_their_timestamps(tmp_path, shared_model_cache):
    _require_live_native()
    import cortext

    with cortext.Cortext(str(tmp_path / "ts.db")) as engine:
        start_ms = int(time.time() * 1000)
        _store_ferry_timetable(engine)
        end_ms = int(time.time() * 1000)
        ctx = engine.process_text(
            "When does the ferry leave?",
            "query/public",
            retention=cortext.Retention.EPHEMERAL,
        )
    memories = ctx["standing_memory"] + ctx["retrieved_memory"]
    assert memories
    for memory in memories:
        assert memory["content"]
        for entry in memory["content"]:
            assert isinstance(entry["timestamp"], int)
            assert start_ms <= entry["timestamp"] <= end_ms


def test_standing_memory_is_separate_from_retrieved(tmp_path, shared_model_cache):
    _require_live_native()
    import cortext

    with cortext.Cortext(str(tmp_path / "standing.db")) as engine:
        _store_ferry_timetable(engine)
        ctx = engine.process_text(
            "When does the ferry leave?",
            "query/public",
            retention=cortext.Retention.EPHEMERAL,
        )

    def texts(memories):
        return [
            base64.b64decode(c["base64"]).decode("utf-8")
            for m in memories
            for c in m["content"]
        ]

    assert texts(ctx["standing_memory"]) == [_STANDING_DIRECTIVE]
    assert any("ferry" in t for t in texts(ctx["retrieved_memory"]))


def test_text_with_media_stores_caller_bytes_or_canonical_text(
    tmp_path, shared_model_cache
):
    _require_live_native()
    import cortext

    pdf = b"%PDF-1.7 fake boarding pass"
    markdown = "# Boarding\n\nGate **B12** for the ferry to the island."
    with cortext.Cortext(str(tmp_path / "media.db")) as engine:
        engine.process_text_with_media(
            "Boarding pass for the ferry to the island, gate B12.",
            "chat/pass",
            cortext.Media(pdf, "application/pdf"),
            retention=cortext.Retention.DURABLE,
        )
        engine.process_text_with_media(
            "The ferry snack bar opens at noon.",
            "chat/snacks",
            b"",
            retention=cortext.Retention.DURABLE,
        )
        engine.process_text_with_media(
            "Boarding notes for the island ferry gate.",
            "chat/notes",
            markdown.encode("utf-8"),
            "text/markdown",
            retention=cortext.Retention.DURABLE,
            evidence_budget_bytes=None,
        )
        ctx = engine.process_text(
            "ferry island boarding gate snack bar",
            "query/public",
            retention=cortext.Retention.EPHEMERAL,
        )
    by_source = {
        m["source_id"]: m["content"]
        for m in ctx["retrieved_memory"] + ctx["working_memory"]
    }
    assert {"chat/pass", "chat/snacks", "chat/notes"} <= set(by_source)
    (pass_entry,) = by_source["chat/pass"]
    assert pass_entry["mimetype"] == "application/pdf"
    assert base64.b64decode(pass_entry["base64"]) == pdf
    (snack_entry,) = by_source["chat/snacks"]
    assert snack_entry["mimetype"].startswith("text/plain")
    assert (
        base64.b64decode(snack_entry["base64"]).decode("utf-8")
        == "The ferry snack bar opens at noon."
    )
    (notes_entry,) = by_source["chat/notes"]
    assert notes_entry["mimetype"] == "text/markdown"
    assert base64.b64decode(notes_entry["base64"]).decode("utf-8") == markdown
