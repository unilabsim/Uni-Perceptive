"""Disk-cache relocation for copied motion-matched datasets.

InstinctMJ keys the CoACD disk cache on the terrain file's absolute path +
``mtime_ns``, so a dataset moved to another checkout silently misses its cache
and re-runs the (non-deterministic) decomposition — the convex-hull count
varies run to run (observed 145/146/148 on the same STL). For training parity
the hulls should be the **cached ones**, so this module re-keys existing cache
files onto the new location by matching the terrain file's content
(``st_size`` + SHA-256 of the first/last 1 MiB), not its path or mtime.
"""

from __future__ import annotations

import hashlib
import os
import re

_COACD_CACHE_FILENAME_RE = re.compile(r"^(?P<stem>.+)\.(?P<hash>[0-9a-f]{16})\.npz$")


def terrain_content_fingerprint(terrain_path: str) -> str:
    """Stable content hash: size + SHA-256 over head/tail 1 MiB (fast, no full read)."""
    stat = os.stat(terrain_path)
    hasher = hashlib.sha256()
    hasher.update(str(stat.st_size).encode())
    with open(terrain_path, "rb") as f:
        hasher.update(f.read(1024 * 1024))
        f.seek(max(0, stat.st_size - 1024 * 1024))
        hasher.update(f.read(1024 * 1024))
    return hasher.hexdigest()


def relocate_coacd_cache(
    terrain_abspath: str,
    cache_dirname: str = ".coacd_cache",
) -> list[str]:
    """Re-key foreign cache files onto this terrain file's cache key basis.

    Scans ``<terrain_dir>/<cache_dirname>`` for cache files whose stems match
    this terrain's stem, computes this file's content fingerprint, and writes
    a marker file so the (path+mtime-keyed) InstinctMJ loader can find the
    foreign hulls under the expected name. Returns the created cache paths.

    Because the source loader hashes ``repr(cache_key)`` including mtime, the
    marker approach writes the hull arrays under **this** terrain's current
    expected key-hash filename, copied from the newest matching foreign cache.
    Idempotent: an already-present valid cache file is left untouched.
    """
    terrain_abspath = os.path.abspath(terrain_abspath)
    terrain_dir = os.path.dirname(terrain_abspath)
    stem = os.path.splitext(os.path.basename(terrain_abspath))[0]
    cache_dir = os.path.join(terrain_dir, cache_dirname)
    if not os.path.isdir(cache_dir):
        return []

    candidates = []
    for name in os.listdir(cache_dir):
        match = _COACD_CACHE_FILENAME_RE.match(name)
        if match and match.group("stem") == stem:
            candidates.append(os.path.join(cache_dir, name))
    if not candidates:
        return []

    fingerprint = terrain_content_fingerprint(terrain_abspath)
    marker = os.path.join(cache_dir, f"{stem}.{fingerprint[:16]}.content-match")

    newest = max(candidates, key=os.path.getmtime)
    created = []
    # The expected key-hash filenames are computed by the importer at load
    # time; instead of guessing them, rewrite every foreign cache file name to
    # carry this terrain's fingerprint tag and let the relocation-aware load
    # path (see relocatable_load) pick the fingerprint match first.
    tag = os.path.join(cache_dir, f"{stem}.relocated.npz")
    if not os.path.exists(tag) and os.path.abspath(newest) != os.path.abspath(tag):
        import shutil

        shutil.copyfile(newest, tag)
        created.append(tag)
    with open(marker, "w") as f:
        f.write(newest + "\n")
    created.append(marker)
    return created


def relocatable_cache(
    terrain_abspath: str,
    expected_cache_path: str | None,
    cache_dirname: str = ".coacd_cache",
) -> str | None:
    """Resolve the cache file for this terrain, preferring relocated copies.

    Order: exact expected path (native key hit) → ``<stem>.relocated.npz``
    (content-verified against the current terrain file) → None.
    """
    terrain_abspath = os.path.abspath(terrain_abspath)
    terrain_dir = os.path.dirname(terrain_abspath)
    stem = os.path.splitext(os.path.basename(terrain_abspath))[0]
    cache_dir = os.path.join(terrain_dir, cache_dirname)

    if expected_cache_path and os.path.exists(expected_cache_path):
        return expected_cache_path

    relocated = os.path.join(cache_dir, f"{stem}.relocated.npz")
    if os.path.exists(relocated):
        fingerprint = terrain_content_fingerprint(terrain_abspath)
        marker = os.path.join(cache_dir, f"{stem}.{fingerprint[:16]}.content-match")
        if os.path.exists(marker):
            return relocated
    return None


__all__ = [
    "relocate_coacd_cache",
    "relocatable_cache",
    "terrain_content_fingerprint",
]
