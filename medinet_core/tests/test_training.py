"""
MediNet Core - Training Function Tests

Unit tests for training functions.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from medinet_core.shared.training import train, test, compute_metrics


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self, input_size=10, output_size=1):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.linear(x)


def create_test_dataloader(n_samples=100, input_size=10, batch_size=16):
    """Create a test dataloader with random data."""
    X = torch.randn(n_samples, input_size)
    y = torch.randint(0, 2, (n_samples,))

    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


class TestTrainFunction:
    """Tests for train function."""

    def test_basic_training(self):
        """Test basic training loop."""
        model = SimpleModel(input_size=10)
        trainloader = create_test_dataloader(n_samples=64, input_size=10, batch_size=16)

        config = {
            "train": {
                "epochs": 1,
            },
            "model": {
                "training": {
                    "optimizer": {
                        "learning_rate": 0.01,
                    }
                }
            }
        }

        result = train(model, trainloader, config, partition_id=0, device="cpu")

        # Should return 5 values
        assert len(result) == 5
        loss, accuracy, precision, recall, f1 = result

        # Values should be valid
        assert isinstance(loss, float)
        assert isinstance(accuracy, float)
        assert 0 <= accuracy <= 1

    def test_multiple_epochs(self):
        """Test training with multiple epochs."""
        model = SimpleModel(input_size=10)
        trainloader = create_test_dataloader(n_samples=64, input_size=10, batch_size=16)

        config = {
            "train": {
                "epochs": 3,
            },
            "model": {
                "training": {
                    "optimizer": {
                        "learning_rate": 0.01,
                    }
                }
            }
        }

        loss, accuracy, _, _, _ = train(model, trainloader, config, device="cpu")

        assert isinstance(loss, float)
        assert isinstance(accuracy, float)


class TestTestFunction:
    """Tests for test/evaluate function."""

    def test_basic_evaluation(self):
        """Test basic model evaluation."""
        model = SimpleModel(input_size=10)
        testloader = create_test_dataloader(n_samples=32, input_size=10, batch_size=8)

        loss, accuracy = test(model, testloader, device="cpu")

        assert isinstance(loss, float)
        assert isinstance(accuracy, float)
        assert loss >= 0  # Loss should be non-negative
        assert 0 <= accuracy <= 1

    def test_eval_mode(self):
        """Test that model is in eval mode during testing."""
        model = SimpleModel(input_size=10)
        testloader = create_test_dataloader(n_samples=32, input_size=10, batch_size=8)

        # Add a check that model training mode is restored
        model.train()
        assert model.training

        test(model, testloader, device="cpu")

        # Model should still be in eval mode after test
        assert not model.training


class TestComputeMetrics:
    """Tests for compute_metrics function."""

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        import numpy as np

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])

        metrics = compute_metrics(
            preds=y_pred,
            targets=y_true,
            metrics_list=["accuracy", "precision", "recall", "f1"],
            problem_type="binary_classification",
        )

        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

    def test_all_wrong_predictions(self):
        """Test metrics with all wrong predictions."""
        import numpy as np

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])

        metrics = compute_metrics(
            preds=y_pred,
            targets=y_true,
            metrics_list=["accuracy"],
            problem_type="binary_classification",
        )

        assert metrics["accuracy"] == 0.0

    def test_partial_correct(self):
        """Test metrics with partially correct predictions."""
        import numpy as np

        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0])  # 50% correct

        metrics = compute_metrics(
            preds=y_pred,
            targets=y_true,
            metrics_list=["accuracy"],
            problem_type="binary_classification",
        )

        assert metrics["accuracy"] == 0.5

    def test_segmentation_metrics(self):
        """Test segmentation-specific metrics."""
        import numpy as np

        preds = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]])
        targets = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])

        metrics = compute_metrics(
            preds=preds,
            targets=targets,
            metrics_list=["iou", "dice_score", "pixel_accuracy"],
            problem_type="segmentation",
        )

        assert "iou" in metrics
        assert "dice_score" in metrics
        assert "pixel_accuracy" in metrics
        assert 0 <= metrics["pixel_accuracy"] <= 1


class TestDeviceHandling:
    """Tests for device handling in training."""

    def test_cpu_training(self):
        """Test training on CPU."""
        model = SimpleModel(input_size=10)
        trainloader = create_test_dataloader(n_samples=32, input_size=10, batch_size=8)

        config = {
            "train": {"epochs": 1},
            "model": {"training": {"optimizer": {"learning_rate": 0.01}}}
        }

        # Should work on CPU
        result = train(model, trainloader, config, device="cpu")
        assert len(result) == 5

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_training(self):
        """Test training on CUDA if available."""
        model = SimpleModel(input_size=10)
        trainloader = create_test_dataloader(n_samples=32, input_size=10, batch_size=8)

        config = {
            "train": {"epochs": 1},
            "model": {"training": {"optimizer": {"learning_rate": 0.01}}}
        }

        result = train(model, trainloader, config, device="cuda")
        assert len(result) == 5
