"""Migrate legacy UniLab-core navigation run configs to the downstream package.

Checkpoints trained while the navigation task lived in ``unilab.tasks.navigation``
snapshot Hydra ``func``/``_target_`` import paths under the core namespace. The
sim2sim contract compares those strings verbatim, so playing such a checkpoint
against the ``perceptive_unilab`` owner tree fails the strict preflight even
though the task code is semantically identical.

This tool rewrites the module paths inside ``run_config.json`` (both the
recorded ``.config`` tree and the ``.contract_snapshot``) in place. Weights,
observation shapes, and registry names are untouched.

Usage::

    uv run perceptive-migrate-run logs/rsl_rl_ppo/G1NavigationRayCastUnitree/<run-dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_LEGACY_PREFIX = "unilab.tasks.navigation."
_DOWNSTREAM_PREFIX = "perceptive_unilab.tasks.navigation."


def _rewrite(value):
    if isinstance(value, str):
        return value.replace(_LEGACY_PREFIX, _DOWNSTREAM_PREFIX)
    if isinstance(value, dict):
        return {key: _rewrite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    return value


def migrate_run_config(run_dir: Path) -> bool:
    path = run_dir / "run_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"run_config.json not found under {run_dir}")
    payload = json.loads(path.read_text())
    migrated = _rewrite(payload)
    if migrated == payload:
        print(f"[migrate] {path}: already on perceptive_unilab module paths")
        return False
    path.write_text(json.dumps(migrated, indent=2) + "\n")
    print(f"[migrate] {path}: rewrote unilab.tasks.navigation -> perceptive_unilab.tasks.navigation")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="perceptive-migrate-run")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for run_dir in args.run_dirs:
        migrate_run_config(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["migrate_run_config", "main"]