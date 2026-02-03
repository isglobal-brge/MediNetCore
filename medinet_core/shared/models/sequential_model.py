"""
MediNet Core - Sequential Model

Fast sequential model builder for linear layer architectures.
No graph traversal needed - just builds nn.Sequential from ordered layers.
"""

import json
from typing import Dict, List, Any, Union

import torch
import torch.nn as nn

from medinet_core.shared.models.json_cleaner import ModelConfigCleaner


class SequentialModel(nn.Module):
    """
    Fast sequential model builder for linear layer architectures.
    No graph traversal needed - just builds nn.Sequential from ordered layers.
    """

    def __init__(self, config: Union[str, dict, List[dict]]):
        super(SequentialModel, self).__init__()

        # Load configuration
        if isinstance(config, str):
            with open(config) as f:
                loaded_config = json.load(f)
        elif isinstance(config, list):
            loaded_config = {"layers": config}
        else:
            loaded_config = config

        # Handle different JSON structures
        if "model" in loaded_config and "config_json" in loaded_config["model"]:
            self.config = loaded_config["model"]["config_json"]
        elif "model" in loaded_config and "layers" in loaded_config["model"]:
            self.config = loaded_config["model"]
        else:
            self.config = loaded_config

        # Clean the configuration
        self.cleaned_config = ModelConfigCleaner.clean_model_config(self.config)

        # Safety check: If no layers after cleaning, use original config
        cleaned_layers = self.cleaned_config.get("layers") or self.cleaned_config.get(
            "architecture", {}
        ).get("layers")
        if not cleaned_layers:
            print("[WARNING] No layers found after cleaning, using original config")
            self.cleaned_config = self.config

        # Build sequential model
        self.model = self._build_sequential()

    def _build_sequential(self) -> nn.Sequential:
        """Build nn.Sequential from layer list"""
        layers = self.cleaned_config.get("architecture", {}).get("layers", [])
        if not layers:
            layers = self.cleaned_config.get("layers", [])

        pytorch_layers = []

        for layer_config in layers:
            layer_type = layer_config.get("type", "")
            layer_name = layer_config.get("name", "")

            # Skip input and output placeholder layers
            if layer_type in ["input", "output"]:
                continue
            if layer_name == "Output Layer":
                continue

            # Get layer parameters
            layer_params = layer_config.get("params", {})

            # Use layer_type directly as PyTorch class name
            layer_class = layer_type if layer_type else layer_name

            # Filter parameters for PyTorch
            filtered_params = self._filter_pytorch_params(layer_class, layer_params)

            try:
                # Create PyTorch layer
                layer = getattr(nn, layer_class)(**filtered_params)
                pytorch_layers.append(layer)
            except Exception as e:
                raise ValueError(
                    f"Error creating layer {layer_config.get('id')} of type {layer_type}: {str(e)}"
                )

        return nn.Sequential(*pytorch_layers)

    def _filter_pytorch_params(self, layer_class: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Filter out parameters that are for display only, not valid PyTorch parameters"""
        # Remove display-only parameters
        filtered = {
            k: v for k, v in params.items() if k not in ["features", "inputs", "type", "category"]
        }

        # Layer-specific parameter filtering
        valid_keys_map = {
            "Linear": ["in_features", "out_features", "bias", "device", "dtype"],
            "Conv1d": [
                "in_channels", "out_channels", "kernel_size", "stride", "padding",
                "dilation", "groups", "bias", "padding_mode", "device", "dtype",
            ],
            "Conv2d": [
                "in_channels", "out_channels", "kernel_size", "stride", "padding",
                "dilation", "groups", "bias", "padding_mode", "device", "dtype",
            ],
            "Conv3d": [
                "in_channels", "out_channels", "kernel_size", "stride", "padding",
                "dilation", "groups", "bias", "padding_mode", "device", "dtype",
            ],
            "BatchNorm1d": [
                "num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"
            ],
            "BatchNorm2d": [
                "num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"
            ],
            "BatchNorm3d": [
                "num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"
            ],
            "Dropout": ["p", "inplace"],
            "MaxPool1d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "MaxPool2d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "MaxPool3d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "AvgPool1d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "AvgPool2d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "AvgPool3d": ["kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"],
            "AdaptiveAvgPool1d": ["output_size"],
            "AdaptiveAvgPool2d": ["output_size"],
            "AdaptiveAvgPool3d": ["output_size"],
            "ReLU": ["inplace"],
            "Sigmoid": [],
            "Tanh": [],
            "Softmax": ["dim"],
            "LeakyReLU": ["negative_slope", "inplace"],
            "LSTM": [
                "input_size", "hidden_size", "num_layers", "bias", "batch_first",
                "dropout", "bidirectional", "proj_size", "device", "dtype",
            ],
            "GRU": [
                "input_size", "hidden_size", "num_layers", "bias", "batch_first",
                "dropout", "bidirectional", "proj_size", "device", "dtype",
            ],
            "Flatten": ["start_dim", "end_dim"],
        }

        if layer_class in valid_keys_map:
            valid_keys = valid_keys_map[layer_class]
            filtered = {k: v for k, v in filtered.items() if k in valid_keys}

        # Handle kernel_size_2 for 2D convolutions
        if "kernel_size_2" in params and layer_class == "Conv2d":
            filtered["kernel_size"] = (filtered.get("kernel_size", 3), params["kernel_size_2"])

        return filtered

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through sequential model"""
        return self.model(x)
