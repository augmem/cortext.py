#!/usr/bin/env python3
"""Vendor cortext release assets into this checkout for local tests or wheel builds.

Downloads ``cortext-assets-<version>.tar.gz`` from augmem/cortext.cpp (or
extracts a local tarball with ``--from-tarball``) and installs ``native/`` +
``models/`` under ``cortext/``. Never commit vendored binaries or chunks to Git.

Examples:
  python3 scripts/vendor_release_assets.py
  python3 scripts/vendor_release_assets.py --from-release v3.0.0 --force
  python3 scripts/vendor_release_assets.py --from-tarball /path/to/cortext-assets-3.0.0.tar.gz --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from cortext.assets import PACKAGE_DIR  # noqa: E402
from cortext.release import (  # noqa: E402
    DEFAULT_RELEASE_REPO,
    DEFAULT_RELEASE_TAG,
    download_release_assets,
    ensure_release_assets,
    extract_release_tarball,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-release",
        default=DEFAULT_RELEASE_TAG,
        help=f"Release tag (default {DEFAULT_RELEASE_TAG}).",
    )
    parser.add_argument(
        "--from-tarball",
        type=Path,
        default=None,
        help="Extract from a local cortext-assets-<version>.tar.gz instead of GitHub.",
    )
    parser.add_argument("--repo", default=DEFAULT_RELEASE_REPO)
    parser.add_argument(
        "--dest",
        type=Path,
        default=PACKAGE_DIR,
        help="Package directory to vendor into (default: cortext/).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dest = args.dest.expanduser().resolve()
    print(f"dest={dest}", flush=True)

    if args.from_tarball is not None:
        tarball = args.from_tarball.expanduser().resolve()
        print(f"tarball={tarball}", flush=True)
        path = extract_release_tarball(tarball, dest=dest)
    else:
        print(f"release={args.from_release} repo={args.repo}", flush=True)
        if args.force:
            path = download_release_assets(
                tag=args.from_release, dest=dest, repo=args.repo
            )
        else:
            path = ensure_release_assets(
                tag=args.from_release, dest=dest, force=False
            )

    print(
        f"\nVendored into package.\n"
        f"  native/ and models/ under {path}\n"
        f"  (Untracked binaries/chunks are gitignored; do not commit them.)\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
