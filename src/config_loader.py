"""Configuration loader for Hautbois-Transformer."""
import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def get_instrument_ranges(config: Dict[str, Any]) -> Dict[str, tuple]:
    """Extract instrument ranges from config."""
    return config.get('dataset', {}).get('instrument_ranges', {})


def get_target_voice(config: Dict[str, Any]) -> str:
    """Get target voice name from config."""
    return config.get('dataset', {}).get('target_voice', 'Hautbois')


def get_track_order(config: Dict[str, Any]) -> list:
    """Get expected track order from config."""
    return config.get('dataset', {}).get('order_of_tracks', [])
