#!/usr/bin/env python3
"""Build the slim ``augmem.cortext`` PyPI distribution.

PyPI artifacts consume the five CMake-built v3.0.0 native libraries directly
from ``cortext/native/<tag>/<artifact>`` (or ``--native-root``) plus
``cortext/models/manifest.json`` (without the 825 MiB model chunks). Verified
EmbeddingGemma-2 + ``mmproj`` weights are downloaded on first engine creation.

Example::

    python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force
    python3 scripts/build_pypi.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "cortext"

TARGETS: dict[str, str] = {
    "linux-x86_64": "libcortext.so",
    "linux-aarch64": "libcortext.so",
    "macos-x86_64": "libcortext.dylib",
    "macos-aarch64": "libcortext.dylib",
    "windows-x86_64": "cortext.dll",
}


def project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("could not parse version from pyproject.toml")
    return match.group(1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_python_package(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name in {"native", "models", "__pycache__"}:
            continue
        if path.suffix == ".pyc":
            continue
        target = destination / path.name
        if path.is_dir():
            shutil.copytree(
                path,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            shutil.copy2(path, target)


def resolve_native_artifact(native_root: Path, tag: str, artifact: str) -> Path:
    candidates = [
        native_root / tag / artifact,
        native_root / "native" / tag / artifact,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f"missing CMake native for {tag}: checked {', '.join(str(p) for p in candidates)}"
    )


def stage_tree(staging: Path, native_root: Path, version: str) -> list[Path]:
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in", ".gitattributes"):
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, staging / name)

    copy_python_package(PACKAGE, staging / "cortext")
    copy_python_package(ROOT / "augmem", staging / "augmem")

    # Include authoritative models/manifest.json without 48 MiB chunks
    models_manifest_src = PACKAGE / "models" / "manifest.json"
    if not models_manifest_src.is_file():
        raise SystemExit(f"missing models/manifest.json at {models_manifest_src}")
    models_destination = staging / "cortext" / "models"
    models_destination.mkdir(parents=True)
    shutil.copy2(models_manifest_src, models_destination / "manifest.json")
    models_manifest = json.loads(models_manifest_src.read_text(encoding="utf-8"))

    native_destination = staging / "cortext" / "native"
    native_destination.mkdir(parents=True)
    manifest_targets: list[dict[str, object]] = []
    for tag, artifact in TARGETS.items():
        source = resolve_native_artifact(native_root, tag, artifact)
        destination = native_destination / tag
        destination.mkdir(parents=True)
        target = destination / artifact
        shutil.copy2(source, target)
        manifest_targets.append(
            {
                "package_tag": tag,
                "artifact": artifact,
                "size": target.stat().st_size,
                "sha256": sha256_file(target),
            }
        )

    native_manifest = {
        "schema": "augmem.cortext.native.v2",
        "cortext_version": version,
        "build_system": "cmake",
        "build_type": "Release",
        "embedded_model": False,
        "targets": manifest_targets,
    }
    (native_destination / "manifest.json").write_text(
        json.dumps(native_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    (staging / "cortext" / "assets-manifest.json").write_text(
        json.dumps(
            {
                "schema": "augmem.cortext.pypi_assets.v2",
                "cortext_version": version,
                "build_system": "cmake",
                "native": native_manifest,
                "models": {
                    "schema": models_manifest.get("schema", "augmem.cortext.models.v2"),
                    "model_family": models_manifest.get("model_family", "embeddinggemma-2"),
                    "source_repo": models_manifest.get(
                        "source_repo", "ggml-org/embeddinggemma-2-GGUF"
                    ),
                    "download": "first engine creation (streaming HTTPS, sha256 + size verified)",
                    "overrides": [
                        "CORTEXT_GEMMA2_MODEL_PATH",
                        "CORTEXT_GEMMA2_MMPROJ_PATH",
                        "CORTEXT_MODEL_DIR",
                    ],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return [native_destination / tag / artifact for tag, artifact in TARGETS.items()]


def build(native_root: Path, out_dir: Path) -> list[Path]:
    version = project_version()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="augmem-cortext-pypi-") as temp:
        staging = Path(temp) / "source"
        stage_tree(staging, native_root, version)
        if importlib.util.find_spec("build") is not None:
            command = [sys.executable, "-m", "build"]
            output_flag = "--outdir"
        elif shutil.which("uv"):
            command = ["uv", "build"]
            output_flag = "--out-dir"
        else:
            raise SystemExit("install build or uv to create PyPI artifacts")
        subprocess.run(
            command
            + [
                "--wheel",
                "--sdist",
                output_flag,
                str(out_dir),
                str(staging),
            ],
            check=True,
        )
    artifacts = sorted(out_dir.glob(f"*{version}*"))
    if not artifacts:
        raise SystemExit(f"no {version} artifacts written to {out_dir}")
    for artifact in artifacts:
        size_mib = artifact.stat().st_size / (1024 * 1024)
        print(f"built {artifact.name} ({size_mib:.1f} MiB)", flush=True)
    return artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-root",
        type=Path,
        default=PACKAGE / "native",
        help="Root containing <platform>/<artifact> CMake natives (default: cortext/native).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "pypi",
        help="Artifact directory (default: dist/pypi).",
    )
    args = parser.parse_args()
    build(args.native_root.expanduser().resolve(), args.out.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
