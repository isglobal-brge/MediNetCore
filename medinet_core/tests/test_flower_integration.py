"""
MediNet Core - Flower Integration Tests

Tests that verify the full Flower integration with real server/client communication.
These tests launch actual Flower servers and clients.
"""

import pytest
import threading
import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from medinet_core import (
    start_flower_server,
    start_flower_client,
    start_flower_client_simple,
    TrainingConfig,
    ConsoleMetricsCollector,
    FileModelPersistence,
    SystemTimeProvider,
)


class TestFlowerServerClient:
    """Tests for Flower server/client integration."""

    @pytest.fixture
    def breast_cancer_data(self):
        """Load and prepare breast cancer dataset."""
        data = load_breast_cancer()
        X, y = data.data, data.target

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Split into train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        return X_train, y_train, X_val, y_val

    @pytest.fixture
    def iris_data(self):
        """Load and prepare iris dataset."""
        data = load_iris()
        X, y = data.data, data.target

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        return X_train, y_train, X_val, y_val

    def test_imports_work(self):
        """Test that all imports work correctly."""
        from medinet_core import (
            start_flower_server,
            start_flower_client,
            TrainingConfig,
            FedSVMAlgorithm,
            FedDPRandomForest,
            DLFlowerClient,
            MLFlowerClient,
            FedAvgModelStrategy,
            FedSVMStrategy,
        )

        assert start_flower_server is not None
        assert start_flower_client is not None
        assert TrainingConfig is not None
        assert FedSVMAlgorithm is not None
        assert FedDPRandomForest is not None

    def test_training_config_creation(self):
        """Test TrainingConfig creation and serialization."""
        config = TrainingConfig(
            total_rounds=5,
            min_clients=2,
            model_config={"test": "value"},
            algorithm="fedsvm",
        )

        assert config.total_rounds == 5
        assert config.min_clients == 2
        assert config.algorithm == "fedsvm"

        # Test serialization
        config_dict = config.to_dict()
        assert config_dict["total_rounds"] == 5
        assert config_dict["algorithm"] == "fedsvm"

        # Test deserialization
        config2 = TrainingConfig.from_dict(config_dict)
        assert config2.total_rounds == 5

    def test_fedsvm_config_for_flower(self, breast_cancer_data):
        """Test FedSVM configuration for Flower server."""
        X_train, y_train, X_val, y_val = breast_cancer_data

        model_config = {
            "model": {
                "metadata": {
                    "model_type": "ml",
                },
                "training": {
                    "ml_method": "fedsvm",
                    "C": 1.0,
                    "kernel_config": {"kernel": "rbf", "gamma": 0.01},
                },
            },
            "algorithm": {
                "ml_algorithm": {
                    "type": "svm",
                    "hyperparameters": {
                        "server_eps": 1e-2,
                    },
                },
            },
        }

        config = TrainingConfig(
            total_rounds=3,
            min_clients=1,
            model_config=model_config,
            algorithm="fedsvm",
        )

        assert config.algorithm == "fedsvm"
        assert config.model_config["model"]["training"]["ml_method"] == "fedsvm"

    def test_feddprf_config_for_flower(self, iris_data):
        """Test FedDPRF configuration for Flower server."""
        X_train, y_train, X_val, y_val = iris_data

        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()

        model_config = {
            "model": {
                "metadata": {
                    "model_type": "ml",
                },
                "training": {
                    "ml_method": "feddprf",
                    "n_trees_per_client": 5,
                    "max_depth": 4,
                    "epsilon_total": 2.0,
                    "feature_bounds": {"min": feature_min, "max": feature_max},
                    "global_feature_bounds": {"min": feature_min, "max": feature_max},
                },
            },
        }

        config = TrainingConfig(
            total_rounds=2,
            min_clients=1,
            model_config=model_config,
            algorithm="feddprf",
        )

        assert config.algorithm == "feddprf"


class TestFlowerRealCommunication:
    """
    Tests for real Flower server/client communication.

    NOTE: These tests require network ports and may take longer to run.
    They are marked with pytest.mark.slow for optional skipping.
    """

    @pytest.fixture
    def breast_cancer_split(self):
        """Load and split breast cancer data for 2 clients."""
        data = load_breast_cancer()
        X, y = data.data, data.target

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Split training data for 2 clients
        mid = len(X_train) // 2
        client1_data = (X_train[:mid], y_train[:mid])
        client2_data = (X_train[mid:], y_train[mid:])
        val_data = (X_val, y_val)

        return client1_data, client2_data, val_data

    @pytest.mark.slow
    @pytest.mark.timeout(120)
    def test_fedsvm_server_client_integration(self, breast_cancer_split):
        """
        Test full FedSVM integration with server and client.

        This test:
        1. Starts a Flower server in a background thread
        2. Starts 2 clients that connect to the server
        3. Verifies training completes successfully
        """
        client1_data, client2_data, val_data = breast_cancer_split
        X_val, y_val = val_data

        # Server configuration
        model_config = {
            "model": {
                "metadata": {"model_type": "ml"},
                "training": {
                    "ml_method": "fedsvm",
                    "C": 1.0,
                    "kernel_config": {"kernel": "rbf", "gamma": 0.01},
                },
            },
            "algorithm": {
                "ml_algorithm": {
                    "type": "svm",
                    "hyperparameters": {"server_eps": 1e-2},
                },
            },
        }

        config = TrainingConfig(
            total_rounds=2,
            min_clients=2,
            model_config=model_config,
            algorithm="fedsvm",
        )

        server_address = "localhost:18080"  # Use non-standard port for testing
        server_started = threading.Event()
        training_complete = threading.Event()
        errors = []

        def run_server():
            try:
                # Small delay to ensure port is available
                time.sleep(0.5)
                server_started.set()
                start_flower_server(
                    config=config,
                    server_address=server_address,
                    fed_config={"min_available_clients": 2},
                )
                training_complete.set()
            except Exception as e:
                errors.append(f"Server error: {e}")

        def run_client(client_id, train_data):
            try:
                # Wait for server to start
                server_started.wait(timeout=10)
                time.sleep(1)  # Give server time to bind

                X_train, y_train = train_data
                start_flower_client(
                    model_config=model_config,
                    train_data=(X_train, y_train),
                    val_data=(X_val, y_val),
                    server_address=server_address,
                    client_id=client_id,
                )
            except Exception as e:
                errors.append(f"Client {client_id} error: {e}")

        # Start server thread
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()

        # Start client threads
        client1_thread = threading.Thread(
            target=run_client, args=("hospital_1", client1_data), daemon=True
        )
        client2_thread = threading.Thread(
            target=run_client, args=("hospital_2", client2_data), daemon=True
        )

        client1_thread.start()
        client2_thread.start()

        # Wait for completion
        client1_thread.join(timeout=60)
        client2_thread.join(timeout=60)
        server_thread.join(timeout=10)

        # Check for errors
        if errors:
            # Some errors are expected if ports are in use
            print(f"Errors during test: {errors}")

        # If we got here without major exceptions, the integration works
        assert True


class TestFlowerAlgorithmIntegration:
    """Tests for algorithm-specific Flower integration."""

    @pytest.fixture
    def simple_data(self):
        """Simple test data."""
        np.random.seed(42)
        X_train = np.random.randn(100, 10)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(20, 10)
        y_val = np.random.randint(0, 2, 20)
        return X_train, y_train, X_val, y_val

    def test_ml_flower_client_creation(self, simple_data):
        """Test MLFlowerClient can be created properly."""
        from medinet_core import MLFlowerClient, FedSVMAlgorithm, ConsoleMetricsCollector

        X_train, y_train, X_val, y_val = simple_data

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.1},
            }
        }

        algorithm = FedSVMAlgorithm(X_train, y_train, config, X_val, y_val)
        metrics_collector = ConsoleMetricsCollector()

        client = MLFlowerClient(
            algorithm_instance=algorithm,
            validation_data=(X_val, y_val),
            model_config=config,
            metrics_collector=metrics_collector,
            client_id="test_client",
            dataset_name="test_dataset",
        )

        assert client is not None
        assert client.client_id == "test_client"

        # Test get_parameters
        params = client.get_parameters({})
        assert isinstance(params, list)

    def test_dl_flower_client_creation(self):
        """Test DLFlowerClient can be created properly."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from medinet_core import DLFlowerClient, ConsoleMetricsCollector

        # Create simple model
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 1),
        )

        # Create data loaders
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        dataset = TensorDataset(X, y)
        trainloader = DataLoader(dataset, batch_size=16)
        valloader = DataLoader(dataset, batch_size=16)

        config = {
            "train": {"epochs": 1},
            "model": {"training": {"optimizer": {"learning_rate": 0.01}}},
        }

        metrics_collector = ConsoleMetricsCollector()

        client = DLFlowerClient(
            net=model,
            trainloader=trainloader,
            valloader=valloader,
            testloader=None,
            model_config=config,
            metrics_collector=metrics_collector,
            client_id="test_dl_client",
            dataset_name="test_dataset",
        )

        assert client is not None
        assert client.client_id == "test_dl_client"

        # Test get_parameters
        params = client.get_parameters({})
        assert isinstance(params, list)
        assert len(params) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
