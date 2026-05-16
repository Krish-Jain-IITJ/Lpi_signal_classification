# src/utils/config_parser.py
"""
YAML configuration loader with dot-access and merge support.

Purpose:
    Loads one or more YAML config files and exposes them through a
    :class:`Config` object that supports both dict-style and attribute-style
    access.  Config values are never hardcoded in project modules — they
    are always read through this utility.

DRDO Deliverable: Configuration management (all modules).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from src.utils.logger import get_logger

log = get_logger(__name__)


class Config:
    """Recursive dot-access config wrapper around a plain dict.

    Parameters
    ----------
    data:
        Dictionary (typically loaded from YAML).
    """

    def __init__(self, data: Dict[str, Any]) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
        self._data = data

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict representation (deep)."""
        result: Dict[str, Any] = {}
        for key, value in self._data.items():
            if isinstance(value, dict):
                result[key] = Config(value).to_dict()
            else:
                result[key] = value
        return result

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config({self._data})"


def load_config(*paths: Union[str, Path]) -> Config:
    """Load and merge one or more YAML config files.

    Later files override earlier ones (shallow key merge at the top level).

    Parameters
    ----------
    *paths:
        One or more paths to ``.yaml`` files.

    Returns
    -------
    Config
        Merged configuration object.

    Raises
    ------
    FileNotFoundError
        If any provided path does not exist.
    """
    merged: Dict[str, Any] = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p.resolve()}")
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        log.debug("Loaded config: %s", p)
        merged.update(data)
    return Config(merged)


def save_config(cfg: Config, path: Union[str, Path]) -> None:
    """Serialize a :class:`Config` back to YAML.

    Parameters
    ----------
    cfg:
        Config object to serialise.
    path:
        Destination ``.yaml`` file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(cfg.to_dict(), f, default_flow_style=False, sort_keys=False)
    log.info("Config saved to %s", path)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import tempfile, os
    sample = {"project": {"name": "lpi"}, "seed": 42, "snr_min": -20}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(sample, f)
        tmp = f.name
    cfg = load_config(tmp)
    assert cfg.seed == 42
    assert cfg.project.name == "lpi"
    print("Config loaded OK:", cfg.to_dict())
    os.unlink(tmp)
