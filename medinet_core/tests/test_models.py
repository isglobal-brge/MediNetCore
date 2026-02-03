"""
MediNet Core - Model Tests

Unit tests for DynamicModel and SequentialModel.
"""

import pytest
import torch

from medinet_core.shared.models import (
    DynamicModel,
    SequentialModel,
    build_model_from_json,
)


class TestSequentialModel:
    """Tests for SequentialModel."""

    def test_simple_linear_model(self):
        """Test creating a simple linear model."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 10, "out_features": 5}},
                {"type": "ReLU"},
                {"type": "Linear", "params": {"in_features": 5, "out_features": 1}},
            ]
        }

        model = SequentialModel(config)

        # Test forward pass
        x = torch.randn(4, 10)
        output = model(x)

        assert output.shape == (4, 1)

    def test_with_dropout(self):
        """Test model with dropout layers."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 20, "out_features": 10}},
                {"type": "ReLU"},
                {"type": "Dropout", "params": {"p": 0.5}},
                {"type": "Linear", "params": {"in_features": 10, "out_features": 2}},
            ]
        }

        model = SequentialModel(config)
        x = torch.randn(8, 20)
        output = model(x)

        assert output.shape == (8, 2)

    def test_batch_norm(self):
        """Test model with batch normalization."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 16, "out_features": 8}},
                {"type": "BatchNorm1d", "params": {"num_features": 8}},
                {"type": "ReLU"},
                {"type": "Linear", "params": {"in_features": 8, "out_features": 1}},
            ]
        }

        model = SequentialModel(config)
        x = torch.randn(16, 16)  # Need batch size > 1 for BatchNorm
        output = model(x)

        assert output.shape == (16, 1)


class TestDynamicModel:
    """Tests for DynamicModel."""

    def test_simple_model(self):
        """Test creating a simple dynamic model."""
        config = {
            "architecture": {
                "layers": [
                    {"id": "input_data", "type": "input", "params": {}},
                    {"id": "fc1", "type": "Linear", "params": {"in_features": 10, "out_features": 5}, "inputs": ["input_data"]},
                    {"id": "relu1", "type": "ReLU", "params": {}, "inputs": ["fc1"]},
                    {"id": "fc2", "type": "Linear", "params": {"in_features": 5, "out_features": 1}, "inputs": ["relu1"]},
                ]
            }
        }

        model = DynamicModel(config)
        x = torch.randn(4, 10)
        output = model(x)

        assert output.shape == (4, 1)

    def test_model_parameters(self):
        """Test that model has trainable parameters."""
        config = {
            "architecture": {
                "layers": [
                    {"id": "input_data", "type": "input", "params": {}},
                    {"id": "fc1", "type": "Linear", "params": {"in_features": 10, "out_features": 5}, "inputs": ["input_data"]},
                    {"id": "fc2", "type": "Linear", "params": {"in_features": 5, "out_features": 1}, "inputs": ["fc1"]},
                ]
            }
        }

        model = DynamicModel(config)

        # Should have parameters
        params = list(model.parameters())
        assert len(params) > 0

        # Check parameter shapes
        total_params = sum(p.numel() for p in params)
        assert total_params > 0


class TestBuildModelFromJson:
    """Tests for build_model_from_json function."""

    def test_auto_detect_sequential(self):
        """Test auto-detection of sequential architecture."""
        config = {
            "architecture": {
                "layers": [
                    {"id": "layer_0", "type": "Linear", "params": {"in_features": 10, "out_features": 5}},
                    {"id": "layer_1", "type": "ReLU", "params": {}},
                    {"id": "layer_2", "type": "Linear", "params": {"in_features": 5, "out_features": 1}},
                ]
            }
        }

        model = build_model_from_json(config, model_type="auto")

        # Should create a model that works
        x = torch.randn(4, 10)
        output = model(x)
        assert output.shape == (4, 1)

    def test_explicit_sequential(self):
        """Test explicit sequential model type."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 8, "out_features": 4}},
                {"type": "Sigmoid"},
            ]
        }

        model = build_model_from_json(config, model_type="sequential")
        assert isinstance(model, SequentialModel)

    def test_explicit_dynamic(self):
        """Test explicit dynamic model type."""
        config = {
            "architecture": {
                "layers": [
                    {"id": "input_data", "type": "input", "params": {}},
                    {"id": "fc1", "type": "Linear", "params": {"in_features": 8, "out_features": 4}, "inputs": ["input_data"]},
                    {"id": "act1", "type": "Sigmoid", "params": {}, "inputs": ["fc1"]},
                ]
            }
        }

        model = build_model_from_json(config, model_type="dynamic")
        assert isinstance(model, DynamicModel)


class TestModelTraining:
    """Tests for model training capabilities."""

    def test_backward_pass(self):
        """Test that gradient computation works."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 10, "out_features": 5}},
                {"type": "ReLU"},
                {"type": "Linear", "params": {"in_features": 5, "out_features": 1}},
            ]
        }

        model = SequentialModel(config)
        x = torch.randn(4, 10)
        y = torch.randn(4, 1)

        # Forward pass
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)

        # Backward pass
        loss.backward()

        # Check gradients exist
        for param in model.parameters():
            assert param.grad is not None

    def test_parameter_update(self):
        """Test that parameters can be updated."""
        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 10, "out_features": 1}},
            ]
        }

        model = SequentialModel(config)

        # Get initial parameters
        initial_params = [p.clone() for p in model.parameters()]

        # Training step
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(4, 10)
        y = torch.randn(4, 1)

        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        optimizer.step()

        # Check parameters changed
        for initial, current in zip(initial_params, model.parameters()):
            assert not torch.equal(initial, current)
