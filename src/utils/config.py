"""Configuration loader with dot notation access."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import yaml

class Config:
    """Hierarchical configuration manager with dot-notation access."""
    def __init__(self, config_path: str = "config.yaml") -> None:
        """Load YAML configuration and create configured directories."""
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        self._config = self._load()
        self._create_directories()
    def _load(self) -> Dict[str, Any]:
        """Load YAML config."""
        data = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("Config root must be a mapping")
        return data
    def _create_directories(self) -> None:
        """Create directories declared in paths config."""
        for key, path in self._config.get("paths", {}).items():
            if key.endswith("_dir") or key == "data_dir":
                Path(path).mkdir(parents=True, exist_ok=True)
    def get(self, key: str, default: Any = None) -> Any:
        """Get config value using dot notation."""
        value: Any = self._config
        for part in key.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default
        return value
    def as_dict(self) -> Dict[str, Any]:
        """Return raw config dictionary."""
        return self._config
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._config.get(name, {})
