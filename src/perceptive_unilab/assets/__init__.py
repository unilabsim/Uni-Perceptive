"""Cold-path asset ownership for the perceptive navigation task.

Robot XML, meshes, textures, and the frozen ONNX low-level policy are package
assets in this repository. This module rewrites the repo-relative asset paths
declared in the Hydra owner YAML (``src/perceptive_unilab/assets/...``) onto
real filesystem locations: the checkout when running from the repository root,
otherwise the installed package directory. It is deliberately called only from
the environment factory; step/reset never touch asset metadata.
"""

from __future__ import annotations

import dataclasses
from collections.abc import MutableMapping, Sequence
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

_PATH_FIELD_NAMES = frozenset(
    {
        "model_file",
        "visual_model_file",
        "fragment_files",
        "source_model_file",
        "ground_texture_file",
        "motion_file",
    }
)

_ASSET_PREFIX = "src/perceptive_unilab/assets/"


def _package_asset_root() -> Path:
    """Filesystem path of the packaged ``perceptive_unilab/assets`` tree."""
    with as_file(files("perceptive_unilab").joinpath("assets")) as resource:
        return Path(resource).resolve()


def _resolve_path_value(value: str | Sequence[str]) -> str | list[str]:
    if isinstance(value, str):
        path_value = value
    else:
        values: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError(f"Path sequences must contain strings, got {type(item).__name__}")
            resolved = _resolve_path_value(item)
            if not isinstance(resolved, str):
                raise TypeError("Nested path sequences are not supported")
            values.append(resolved)
        return values

    normalized = path_value.replace("\\", "/")
    if not normalized.startswith(_ASSET_PREFIX):
        # Absolute or foreign paths pass through unchanged.
        return path_value

    relative = Path(normalized[len(_ASSET_PREFIX) :])
    supplied = Path(path_value)
    if supplied.is_absolute() and supplied.is_file():
        return str(supplied.resolve())
    checkout = Path.cwd() / normalized
    if checkout.is_file():
        return str(checkout.resolve())
    packaged = _package_asset_root() / relative
    if packaged.is_file():
        return str(packaged)
    raise FileNotFoundError(f"perceptive_unilab asset not found: {path_value}")


def _resolve_paths(value: Any) -> None:
    if isinstance(value, MutableMapping):
        for key, item in value.items():
            if key in _PATH_FIELD_NAMES and isinstance(item, (str, list, tuple)):
                value[key] = _resolve_path_value(item)
            else:
                _resolve_paths(item)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            if field.name in _PATH_FIELD_NAMES and isinstance(item, (str, list, tuple)):
                object.__setattr__(value, field.name, _resolve_path_value(item))
            else:
                _resolve_paths(item)


def prepare_task_config(cfg: Any) -> None:
    """Resolve all perceptive_unilab-owned scene and fragment paths in *cfg*."""
    _resolve_paths(cfg)


__all__ = ["prepare_task_config"]