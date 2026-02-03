"""
MediNet Core - Model Builder

Factory functions for building models from JSON configuration.
"""

import json
from typing import Dict, Any, Union

from medinet_core.shared.models.dynamic_model import DynamicModel
from medinet_core.shared.models.sequential_model import SequentialModel


def build_model_from_json(
    config: Union[str, Dict[str, Any]],
    model_type: str = "auto"
) -> Union[DynamicModel, SequentialModel]:
    """
    Build a PyTorch model from JSON configuration.

    Args:
        config: Either a path to JSON file or a config dictionary
        model_type: "dynamic", "sequential", or "auto" (default)
            - "dynamic": Use DynamicModel for complex architectures
            - "sequential": Use SequentialModel for linear architectures
            - "auto": Automatically detect based on architecture

    Returns:
        A PyTorch model instance (DynamicModel or SequentialModel)
    """
    # Load config if it's a path
    if isinstance(config, str):
        with open(config) as f:
            config = json.load(f)

    if model_type == "sequential":
        return SequentialModel(config)
    elif model_type == "dynamic":
        return DynamicModel(config)
    elif model_type == "auto":
        # Auto-detect based on architecture complexity
        if _is_sequential_architecture(config):
            return SequentialModel(config)
        else:
            return DynamicModel(config)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'dynamic', 'sequential', or 'auto'")


def _is_sequential_architecture(config: Dict[str, Any]) -> bool:
    """
    Detect if the architecture is sequential (no branching/merging).

    Returns True if the architecture can be represented as nn.Sequential.
    """
    # Get layers
    layers = config.get("architecture", {}).get("layers", [])
    if not layers:
        layers = config.get("layers", [])
        if not layers and "model" in config:
            layers = config["model"].get("layers", [])

    if not layers:
        return True  # Empty config defaults to sequential

    # Check for branching indicators
    for layer in layers:
        layer_type = layer.get("type", "")

        # Add/Concat operations indicate non-sequential architecture
        if layer_type in ["Add", "Concat"]:
            return False

        # Multiple inputs indicate merging
        inputs = layer.get("inputs", [])
        if len(inputs) > 1:
            return False

    return True


def load_model_config(path: str) -> Dict[str, Any]:
    """Load model configuration from JSON file"""
    with open(path) as f:
        return json.load(f)
