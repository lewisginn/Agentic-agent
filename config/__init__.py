"""Config package — exposes the singleton ConfigManager."""
from .config_manager import ConfigManager, get_config

__all__ = ["ConfigManager", "get_config"]
