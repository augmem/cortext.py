"""EmbeddingGemma-2 + mmproj model materialization and verified remote bootstrap.

Authoritative filenames, sizes, SHA-256 digests, chunk manifests, and upstream
``source_repo`` are read from ``cortext/models/manifest.json``
(``augmem.cortext.models.v2``).

Resolution modes:

1. Explicit overrides: ``CORTEXT_GEMMA2_MODEL_PATH``, ``CORTEXT_GEMMA2_MMPROJ_PATH``,
   or an existing model under ``CORTEXT_MODEL_DIR``.
2. Local 48 MiB chunk reassembly when chunks are present under ``cortext/models/``
   or ``CORTEXT_ASSETS_DIR/models/``, verifying every chunk size + SHA-256 and
   the final assembled size + SHA-256.
3. Streaming remote HTTPS download from Hugging Face
   (``https://huggingface.co/<source_repo>/resolve/main/<basename>?download=1``)
   on first use when local chunks are not bundled, with cross-origin
   ``Authorization`` stripping, ``HF_TOKEN`` / ``HUGGINGFACE_HUB_TOKEN`` support,
   atomic temp-file writes, and streaming size + SHA-256 verification.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .assets import models_root as _assets_models_root

MODELS_MANIFEST_SCHEMA = "augmem.cortext.models.v2"
MODEL_ASSET_NAME = "embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf"
MMPROJ_ASSET_NAME = "embeddinggemma-2-GGUF/mmproj-embeddinggemma-2-Q8_0.gguf"
MODEL_ENV = "CORTEXT_GEMMA2_MODEL_PATH"
MMPROJ_ENV = "CORTEXT_GEMMA2_MMPROJ_PATH"
MODEL_DIR_ENV = "CORTEXT_MODEL_DIR"

_DEFAULT_SOURCE_REPO = "ggml-org/embeddinggemma-2-GGUF"
_CANDIDATE_MODEL_NAMES = (
    "embeddinggemma-2-Q8_0.gguf",
    "embeddinggemma-2-BF16.gguf",
    "embeddinggemma-2-F16.gguf",
    "embeddinggemma-2.gguf",
)
_DOWNLOAD_TIMEOUT_SECONDS = 300

_materialize_lock = threading.Lock()
# cache_dir -> (model path, mmproj path or None)
_materialized_cache: dict[str, tuple[str, str | None]] = {}


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers on cross-origin redirects (e.g. HF -> CDN)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_origin = _url_origin(req.full_url)
        new_origin = _url_origin(new_req.full_url)
        if old_origin != new_origin:
            for header_dict in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(header_dict):
                    if key.lower() == "authorization":
                        del header_dict[key]
        return new_req


def _url_origin(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme.lower(), parsed.netloc.lower()


def models_root() -> Path:
    return _assets_models_root()


def load_model_manifest(models: Path | None = None) -> dict[str, Any]:
    models = models if models is not None else models_root()
    path = models / "manifest.json"
    try:
        data = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"cortext model manifest unreadable: {path}") from exc
    try:
        manifest = json.loads(data)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"cortext model manifest invalid: {path}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(f"cortext model manifest invalid root object: {path}")
    schema = manifest.get("schema")
    if schema != MODELS_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"cortext model manifest schema mismatch: got {schema!r}, "
            f"expected {MODELS_MANIFEST_SCHEMA!r}"
        )
    return manifest


def _declared_model_asset(
    manifest: dict[str, Any], filename: str
) -> dict[str, Any] | None:
    for asset in manifest.get("assets") or []:
        if asset.get("filename") == filename:
            return asset
    return None


def find_model_asset(manifest: dict[str, Any], filename: str) -> dict[str, Any]:
    asset = _declared_model_asset(manifest, filename)
    if asset is None:
        raise RuntimeError(f"cortext model asset not declared: {filename}")
    return asset


def asset_download_url(manifest: dict[str, Any], asset: dict[str, Any]) -> str:
    source_repo = str(manifest.get("source_repo") or _DEFAULT_SOURCE_REPO).strip("/")
    basename = Path(str(asset["filename"])).name
    return f"https://huggingface.co/{source_repo}/resolve/main/{basename}?download=1"


def _asset_chunks_present(models: Path, asset: dict[str, Any]) -> bool:
    chunks = asset.get("chunks") or []
    if not chunks:
        return False
    return all((models / Path(str(chunk["filename"]))).is_file() for chunk in chunks)


def chunks_ready(root: Path | None = None) -> bool:
    """Return True when all required local shards are present under models root."""
    try:
        models = root if root is not None else models_root()
        manifest = load_model_manifest(models)
    except RuntimeError:
        return False
    backbone = _declared_model_asset(manifest, MODEL_ASSET_NAME)
    if backbone is None or not _asset_chunks_present(models, backbone):
        return False
    if mmproj_override() is None:
        mmproj = _declared_model_asset(manifest, MMPROJ_ASSET_NAME)
        if mmproj is not None and not _asset_chunks_present(models, mmproj):
            return False
    return True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_has_sha256(path: Path, want: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, ""
    got = sha256_file(path)
    return got == want, got


def _verified_file(path: Path, sha256: str, size: int | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    return sha256_file(path) == sha256


def model_override() -> Path | None:
    """``CORTEXT_GEMMA2_MODEL_PATH`` when set, with ``~`` expanded."""
    value = os.environ.get(MODEL_ENV)
    return Path(value).expanduser() if value else None


def mmproj_override() -> Path | None:
    """``CORTEXT_GEMMA2_MMPROJ_PATH`` when set, with ``~`` expanded."""
    value = os.environ.get(MMPROJ_ENV)
    return Path(value).expanduser() if value else None


def model_dir_override() -> Path | None:
    """``CORTEXT_MODEL_DIR`` when set, with ``~`` expanded."""
    value = os.environ.get(MODEL_DIR_ENV)
    return Path(value).expanduser() if value else None


def find_model_in_dir(model_dir: Path) -> Path | None:
    """Search ``model_dir`` using the same root order as ``cortext.cpp``."""
    roots = (
        model_dir / "embeddinggemma-2-GGUF",
        model_dir / "embeddinggemma-2",
        model_dir,
    )
    for root in roots:
        for name in _CANDIDATE_MODEL_NAMES:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return None


def model_cache_dir(db_path: str = ":memory:") -> Path:
    """Where reassembled or downloaded GGUF files land.

    1. ``CORTEXT_MODEL_CACHE_DIR``
    2. ``<dir(dbPath)>/.cortext-assets`` (``:memory:`` -> process cwd)
    3. OS user cache under ``augmem/cortext/models``
    """
    override = os.environ.get("CORTEXT_MODEL_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()

    if db_path and db_path != ":memory:":
        try:
            return Path(db_path).expanduser().resolve().parent / ".cortext-assets"
        except OSError:
            pass

    try:
        return Path.cwd() / ".cortext-assets"
    except OSError:
        pass

    return default_user_model_cache()


def default_user_model_cache() -> Path:
    system = platform.system().lower()
    home = Path.home()
    if system == "darwin":
        return home / "Library" / "Caches" / "augmem" / "cortext" / "models"
    if system == "windows":
        base = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(base).expanduser() / "augmem" / "cortext" / "models"
    base = os.environ.get("XDG_CACHE_HOME") or str(home / ".cache")
    return Path(base).expanduser() / "augmem" / "cortext" / "models"


def _download_verified(url: str, dest: Path, sha256: str, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    headers = {"User-Agent": "augmem.cortext/3.0.0 model bootstrap"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    try:
        hasher = hashlib.sha256()
        written = 0
        with opener.open(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
            with tmp.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    hasher.update(block)
                    written += len(block)
        actual_sha256 = hasher.hexdigest()
        if written != size or actual_sha256 != sha256:
            raise RuntimeError(
                f"downloaded {dest.name} failed verification: "
                f"size={written} (want {size}) sha256={actual_sha256} (want {sha256})"
            )
        tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"could not download Cortext model asset {dest.name}: HTTP {exc.code}. "
            f"Set {MODEL_ENV} or {MODEL_DIR_ENV} to local EmbeddingGemma-2 GGUF files "
            "or retry later."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"could not download Cortext model asset {dest.name}: {exc.reason}. "
            f"Set {MODEL_ENV} or {MODEL_DIR_ENV} to local EmbeddingGemma-2 GGUF files "
            "or retry later."
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)


def _reassemble_asset(models: Path, asset: dict[str, Any], dest: Path) -> None:
    """Concatenate an asset's verified chunks into ``dest`` (idempotent)."""
    name = str(asset["filename"])
    chunks = asset.get("chunks") or []
    if not chunks:
        raise RuntimeError(f"cortext model asset {name} has no chunks declared")
    want_sha = str(asset["sha256"])
    want_size = int(asset["size"]) if "size" in asset else None
    if _verified_file(dest, want_sha, want_size):
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}-",
        suffix=".tmp",
        dir=os.fspath(dest.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    file_hasher = hashlib.sha256()
    total_written = 0
    try:
        with tmp_path.open("wb") as out:
            for chunk in chunks:
                rel = str(chunk["filename"])
                chunk_path = models / Path(rel)
                if not chunk_path.is_file():
                    raise RuntimeError(f"cortext model chunk missing: {rel}")
                want_chunk_size = int(chunk["size"]) if "size" in chunk else None
                if want_chunk_size is not None:
                    actual_chunk_size = chunk_path.stat().st_size
                    if actual_chunk_size != want_chunk_size:
                        raise RuntimeError(
                            f"cortext model chunk size mismatch: {rel} "
                            f"(got {actual_chunk_size} want {want_chunk_size})"
                        )
                want_chunk_sha = str(chunk["sha256"])
                chunk_hasher = hashlib.sha256()
                chunk_written = 0
                with chunk_path.open("rb") as handle:
                    while True:
                        block = handle.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)
                        chunk_hasher.update(block)
                        file_hasher.update(block)
                        chunk_written += len(block)
                        total_written += len(block)
                if want_chunk_size is not None and chunk_written != want_chunk_size:
                    raise RuntimeError(
                        f"cortext model chunk size mismatch: {rel} "
                        f"(got {chunk_written} want {want_chunk_size})"
                    )
                actual_chunk_sha = chunk_hasher.hexdigest()
                if actual_chunk_sha != want_chunk_sha:
                    raise RuntimeError(
                        f"cortext model chunk checksum mismatch: {rel} "
                        f"(got {actual_chunk_sha})"
                    )
        if want_size is not None and total_written != want_size:
            raise RuntimeError(
                f"cortext reassembled {name} size mismatch: "
                f"got {total_written} want {want_size}"
            )
        actual_sha = file_hasher.hexdigest()
        if actual_sha != want_sha:
            raise RuntimeError(
                f"cortext reassembled {name} checksum mismatch: "
                f"got {actual_sha} want {want_sha}"
            )
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _cached_materialized(cache_dir: Path) -> str | None:
    key = str(cache_dir)
    entry = _materialized_cache.get(key)
    if not entry:
        return None
    path, mmproj_path = entry
    mmproj_missing = (
        mmproj_path is not None
        and mmproj_override() is None
        and not Path(mmproj_path).is_file()
    )
    if not Path(path).is_file() or mmproj_missing:
        _materialized_cache.pop(key, None)
        return None
    return path


def _materialize_model_locked(cache_dir: Path) -> tuple[str, str | None]:
    models = models_root()
    manifest = load_model_manifest(models)
    backbone = find_model_asset(manifest, MODEL_ASSET_NAME)
    model_path = cache_dir / Path(MODEL_ASSET_NAME)
    _reassemble_asset(models, backbone, model_path)
    mmproj_path = _ensure_mmproj_beside(model_path, manifest, models)
    return os.fspath(model_path), mmproj_path


def _ensure_mmproj_beside(
    model_path: Path, manifest: dict[str, Any], models: Path
) -> str | None:
    """Reassemble ``mmproj`` beside the backbone when declared in the manifest.

    Placement is skipped when ``CORTEXT_GEMMA2_MMPROJ_PATH`` explicitly names
    an override.
    """
    asset = _declared_model_asset(manifest, MMPROJ_ASSET_NAME)
    if asset is None:
        return None
    mmproj_path = model_path.parent / Path(MMPROJ_ASSET_NAME).name
    if mmproj_override() is None:
        _reassemble_asset(models, asset, mmproj_path)
    return os.fspath(mmproj_path)


def _remote_model_path(
    cache_dir: Path, manifest: dict[str, Any] | None = None
) -> tuple[str, str | None]:
    manifest = manifest if manifest is not None else load_model_manifest()
    backbone = find_model_asset(manifest, MODEL_ASSET_NAME)
    model_path = cache_dir / Path(MODEL_ASSET_NAME)
    backbone_sha = str(backbone["sha256"])
    backbone_size = int(backbone["size"])
    if not _verified_file(model_path, backbone_sha, backbone_size):
        _download_verified(
            asset_download_url(manifest, backbone),
            model_path,
            backbone_sha,
            backbone_size,
        )

    mmproj_asset = _declared_model_asset(manifest, MMPROJ_ASSET_NAME)
    mmproj_path_str: str | None = None
    if mmproj_asset is not None:
        mmproj_path = model_path.parent / Path(MMPROJ_ASSET_NAME).name
        mmproj_path_str = os.fspath(mmproj_path)
        mmproj_sha = str(mmproj_asset["sha256"])
        mmproj_size = int(mmproj_asset["size"])
        if mmproj_override() is None and not _verified_file(
            mmproj_path, mmproj_sha, mmproj_size
        ):
            _download_verified(
                asset_download_url(manifest, mmproj_asset),
                mmproj_path,
                mmproj_sha,
                mmproj_size,
            )

    return os.fspath(model_path), mmproj_path_str


def materialize_model(db_path: str = ":memory:") -> str:
    """Reassemble local EmbeddingGemma-2 (+ mmproj) chunks into a local cache.

    Never downloads. Verifies every chunk size + SHA-256 and each reassembled
    GGUF's size + SHA-256 against ``cortext/models/manifest.json``.
    """
    cache_dir = model_cache_dir(db_path)
    cached = _cached_materialized(cache_dir)
    if cached is not None:
        return cached

    with _materialize_lock:
        cached = _cached_materialized(cache_dir)
        if cached is not None:
            return cached
        path, mmproj_path = _materialize_model_locked(cache_dir)
        _materialized_cache[str(cache_dir)] = (path, mmproj_path)
        return path


def resolve_model(db_path: str = ":memory:") -> str:
    """Resolve EmbeddingGemma-2 from local chunks or verified HTTPS download.

    When local shards exist under ``cortext/models/`` (or
    ``CORTEXT_ASSETS_DIR/models/``), reassembles them into the cache. Otherwise
    streams verified weights from Hugging Face on first use.
    """
    cache_dir = model_cache_dir(db_path)
    cached = _cached_materialized(cache_dir)
    if cached is not None:
        return cached

    with _materialize_lock:
        cached = _cached_materialized(cache_dir)
        if cached is not None:
            return cached
        if chunks_ready():
            path, mmproj_path = _materialize_model_locked(cache_dir)
        else:
            path, mmproj_path = _remote_model_path(cache_dir)
        _materialized_cache[str(cache_dir)] = (path, mmproj_path)
        return path


def model_in_effect(db_path: str = ":memory:") -> str:
    """The EmbeddingGemma-2 backbone path ``Cortext`` will hand the engine.

    Checks ``CORTEXT_GEMMA2_MODEL_PATH``, then ``CORTEXT_MODEL_DIR``, otherwise
    resolves (reassembling local chunks or downloading on first use).
    """
    override = model_override()
    if override is not None and override.is_file():
        return os.fspath(override)
    model_dir = model_dir_override()
    if model_dir is not None:
        found = find_model_in_dir(model_dir)
        if found is not None:
            return os.fspath(found)
    return resolve_model(db_path)


def resolve_mmproj(db_path: str = ":memory:") -> str | None:
    """Path of the EmbeddingGemma-2 multimodal projector the engine will load.

    Returns ``CORTEXT_GEMMA2_MMPROJ_PATH`` (tilde-expanded) when set; otherwise
    ``mmproj-embeddinggemma-2-Q8_0.gguf`` beside the active backbone model, or
    ``None`` if no projector file sits beside an explicit model override.
    """
    override = mmproj_override()
    if override is not None:
        return os.fspath(override)
    beside = Path(model_in_effect(db_path)).parent / Path(MMPROJ_ASSET_NAME).name
    return os.fspath(beside) if beside.is_file() else None


def clear_materialize_cache(cache_dir: Path | str | None = None) -> None:
    """Drop memoized materialize/resolve paths (used by tests with temp caches)."""
    if cache_dir is None:
        _materialized_cache.clear()
        return
    _materialized_cache.pop(str(Path(cache_dir)), None)
