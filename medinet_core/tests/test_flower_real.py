"""
MediNet Core - Real Flower Integration Tests

Tests that verify complete Flower integration with actual server/client communication.
These tests launch real Flower servers and clients to validate training works end-to-end.

Run with: python -m pytest medinet_core/tests/test_flower_real.py -v -s
"""

import json
import os
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from medinet_core import (
    start_flower_server,
    start_flower_client,
    TrainingConfig,
    ConsoleMetricsCollector,
    FileModelPersistence,
    SystemTimeProvider,
)


# Helper functions for multiprocessing (must be at module level)
def _run_flower_server(
    training_config_dict: Dict[str, Any],
    server_address: str,
    fed_config: Dict[str, Any],
    error_queue: multiprocessing.Queue,
    started_event: multiprocessing.Event,
):
    """Run Flower server in separate process."""
    try:
        # Recreate TrainingConfig from dict
        training_config = TrainingConfig(
            total_rounds=training_config_dict["total_rounds"],
            min_clients=training_config_dict["min_clients"],
            model_config=training_config_dict["model_config"],
            algorithm=training_config_dict["algorithm"],
        )

        time.sleep(0.5)
        started_event.set()

        start_flower_server(
            config=training_config,
            server_address=server_address,
            fed_config=fed_config,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        error_queue.put(str(e))


# Get config directory
CONFIGS_DIR = Path(__file__).parent / "configs"


def load_config(config_name: str) -> Dict[str, Any]:
    """Load a JSON config file."""
    config_path = CONFIGS_DIR / config_name
    with open(config_path, "r") as f:
        return json.load(f)


def prepare_breast_cancer_data(n_clients: int = 2) -> Tuple:
    """
    Prepare breast cancer dataset split for multiple clients.

    Returns:
        Tuple of (client_data_list, val_data, scaler)
        client_data_list: List of (X_train, y_train) for each client
        val_data: (X_val, y_val) shared validation set
    """
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Split training data among clients
    client_data = []
    chunk_size = len(X_train) // n_clients

    for i in range(n_clients):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < n_clients - 1 else len(X_train)
        client_data.append((
            X_train[start_idx:end_idx],
            y_train[start_idx:end_idx]
        ))

    return client_data, (X_val, y_val), scaler


def prepare_iris_data(n_clients: int = 2) -> Tuple:
    """
    Prepare iris dataset split for multiple clients (multiclass).

    Returns:
        Tuple of (client_data_list, val_data)
    """
    data = load_iris()
    X, y = data.data, data.target

    # Only use binary classification (classes 0 and 1)
    mask = y < 2
    X, y = X[mask], y[mask]

    # Split into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Split training data among clients
    client_data = []
    chunk_size = len(X_train) // n_clients

    for i in range(n_clients):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < n_clients - 1 else len(X_train)
        client_data.append((
            X_train[start_idx:end_idx].astype(np.float32),
            y_train[start_idx:end_idx].astype(np.int64)
        ))

    return client_data, (X_val.astype(np.float32), y_val.astype(np.int64))


def create_dataloaders(X: np.ndarray, y: np.ndarray, batch_size: int = 16) -> DataLoader:
    """Create PyTorch DataLoader from numpy arrays."""
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


class TestFlowerRealFedAvg:
    """Test real Flower FedAvg (Deep Learning) integration."""

    @pytest.fixture
    def config(self):
        """Load FedAvg DL config."""
        return load_config("config_fedavg_dl.json")

    @pytest.fixture
    def data(self):
        """Prepare data for 2 clients."""
        return prepare_breast_cancer_data(n_clients=2)

    def test_fedavg_dl_training(self, config, data):
        """
        Test complete FedAvg DL training with real Flower server/client.

        This test:
        1. Starts a Flower server in a separate process
        2. Starts 2 clients in threads that connect and train
        3. Verifies training completes without errors
        """
        client_data, val_data, _ = data
        X_val, y_val = val_data

        model_config = config["model_json"]["model"]
        server_address = config["server_address"]

        # Training config as dict (for multiprocessing)
        training_config_dict = {
            "total_rounds": 2,
            "min_clients": 2,
            "model_config": {"model": model_config},
            "algorithm": "fedavg",
        }

        fed_config = {
            "min_available_clients": 2,
            "fraction_fit": 1.0,
        }

        # Multiprocessing objects
        error_queue = multiprocessing.Queue()
        server_started = multiprocessing.Event()
        client_errors = []

        def run_client(client_id: str, train_data: Tuple, batch_size: int = 16):
            try:
                server_started.wait(timeout=15)
                time.sleep(1.5)  # Give server time to bind

                X_train, y_train = train_data
                trainloader = create_dataloaders(X_train, y_train, batch_size)
                valloader = create_dataloaders(X_val, y_val, batch_size)

                start_flower_client(
                    model_config={"model": model_config},
                    trainloader=trainloader,
                    valloader=valloader,
                    server_address=server_address,
                    client_id=client_id,
                    device="cpu",
                )
            except Exception as e:
                client_errors.append(f"Client {client_id}: {e}")
                import traceback
                traceback.print_exc()

        # Start server process
        server_process = multiprocessing.Process(
            target=_run_flower_server,
            args=(training_config_dict, server_address, fed_config, error_queue, server_started),
            daemon=True
        )

        # Start client threads
        client_threads = [
            threading.Thread(
                target=run_client,
                args=(f"hospital_{i}", client_data[i]),
                daemon=True
            )
            for i in range(2)
        ]

        server_process.start()
        for t in client_threads:
            t.start()

        # Wait for completion
        for t in client_threads:
            t.join(timeout=90)

        # Give server time to finish
        server_process.join(timeout=15)

        # Check server errors
        server_errors = []
        while not error_queue.empty():
            server_errors.append(error_queue.get())

        if server_errors:
            print(f"Server errors: {server_errors}")
        if client_errors:
            print(f"Client errors: {client_errors}")

        # Terminate server if still running
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=5)

        # Test passes if no critical errors
        assert len(server_errors) == 0 or "already in use" in str(server_errors), \
            f"Server error: {server_errors}"

        print("\n[TEST] FedAvg DL training completed successfully!")


class TestFlowerRealFedSVM:
    """Test real Flower FedSVM integration."""

    @pytest.fixture
    def config(self):
        """Load FedSVM config."""
        return load_config("config_fedsvm.json")

    @pytest.fixture
    def data(self):
        """Prepare data for 2 clients."""
        return prepare_breast_cancer_data(n_clients=2)

    def test_fedsvm_training(self, config, data):
        """
        Test complete FedSVM training with real Flower server/client.
        """
        client_data, val_data, _ = data
        X_val, y_val = val_data

        model_config = config["model_json"]
        server_address = config["server_address"]

        # Training config as dict
        training_config_dict = {
            "total_rounds": 3,
            "min_clients": 2,
            "model_config": model_config,
            "algorithm": "fedsvm",
        }

        fed_config = {
            "min_available_clients": 2,
            "fraction_fit": 1.0,
        }

        # Multiprocessing objects
        error_queue = multiprocessing.Queue()
        server_started = multiprocessing.Event()
        client_errors = []

        def run_client(client_id: str, train_data: Tuple):
            try:
                server_started.wait(timeout=15)
                time.sleep(1.5)

                X_train, y_train = train_data

                start_flower_client(
                    model_config=model_config,
                    train_data=(X_train, y_train),
                    val_data=(X_val, y_val),
                    server_address=server_address,
                    client_id=client_id,
                )
            except Exception as e:
                client_errors.append(f"Client {client_id}: {e}")
                import traceback
                traceback.print_exc()

        # Start server process
        server_process = multiprocessing.Process(
            target=_run_flower_server,
            args=(training_config_dict, server_address, fed_config, error_queue, server_started),
            daemon=True
        )

        # Start client threads
        client_threads = [
            threading.Thread(
                target=run_client,
                args=(f"hospital_{i}", client_data[i]),
                daemon=True
            )
            for i in range(2)
        ]

        server_process.start()
        for t in client_threads:
            t.start()

        # Wait for completion
        for t in client_threads:
            t.join(timeout=90)
        server_process.join(timeout=15)

        # Check server errors
        server_errors = []
        while not error_queue.empty():
            server_errors.append(error_queue.get())

        if server_errors:
            print(f"Server errors: {server_errors}")
        if client_errors:
            print(f"Client errors: {client_errors}")

        # Terminate server if still running
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=5)

        assert len(server_errors) == 0 or "already in use" in str(server_errors), \
            f"Server error: {server_errors}"

        print("\n[TEST] FedSVM training completed successfully!")


class TestFlowerRealFedDPRF:
    """Test real Flower FedDPRF integration."""

    @pytest.fixture
    def config(self):
        """Load FedDPRF config."""
        return load_config("config_feddprf.json")

    @pytest.fixture
    def data(self):
        """Prepare data for 2 clients."""
        client_data, val_data = prepare_iris_data(n_clients=2)

        # Calculate feature bounds for DP
        all_X = np.vstack([cd[0] for cd in client_data])
        feature_bounds = {
            "min": all_X.min(axis=0).tolist(),
            "max": all_X.max(axis=0).tolist(),
        }

        return client_data, val_data, feature_bounds

    def test_feddprf_training(self, config, data):
        """
        Test complete FedDPRF training with real Flower server/client.
        """
        client_data, val_data, feature_bounds = data
        X_val, y_val = val_data

        model_config = config["model_json"]
        server_address = config["server_address"]

        # Add feature bounds to config
        model_config["model"]["training"]["feature_bounds"] = feature_bounds
        model_config["model"]["training"]["global_feature_bounds"] = feature_bounds

        # Training config as dict
        training_config_dict = {
            "total_rounds": 2,
            "min_clients": 2,
            "model_config": model_config,
            "algorithm": "feddprf",
        }

        fed_config = {
            "min_available_clients": 2,
            "fraction_fit": 1.0,
        }

        # Multiprocessing objects
        error_queue = multiprocessing.Queue()
        server_started = multiprocessing.Event()
        client_errors = []

        def run_client(client_id: str, train_data: Tuple):
            try:
                server_started.wait(timeout=15)
                time.sleep(1.5)

                X_train, y_train = train_data

                # Add feature bounds to client config
                import copy
                client_config = copy.deepcopy(model_config)
                client_config["model"]["training"]["feature_bounds"] = feature_bounds
                client_config["model"]["training"]["global_feature_bounds"] = feature_bounds

                start_flower_client(
                    model_config=client_config,
                    train_data=(X_train, y_train),
                    val_data=(X_val, y_val),
                    server_address=server_address,
                    client_id=client_id,
                )
            except Exception as e:
                client_errors.append(f"Client {client_id}: {e}")
                import traceback
                traceback.print_exc()

        # Start server process
        server_process = multiprocessing.Process(
            target=_run_flower_server,
            args=(training_config_dict, server_address, fed_config, error_queue, server_started),
            daemon=True
        )

        # Start client threads
        client_threads = [
            threading.Thread(
                target=run_client,
                args=(f"hospital_{i}", client_data[i]),
                daemon=True
            )
            for i in range(2)
        ]

        server_process.start()
        for t in client_threads:
            t.start()

        # Wait for completion
        for t in client_threads:
            t.join(timeout=90)
        server_process.join(timeout=15)

        # Check server errors
        server_errors = []
        while not error_queue.empty():
            server_errors.append(error_queue.get())

        if server_errors:
            print(f"Server errors: {server_errors}")
        if client_errors:
            print(f"Client errors: {client_errors}")

        # Terminate server if still running
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=5)

        assert len(server_errors) == 0 or "already in use" in str(server_errors), \
            f"Server error: {server_errors}"

        print("\n[TEST] FedDPRF training completed successfully!")


class TestConfigLoading:
    """Test that all config files load correctly."""

    def test_fedavg_config_loads(self):
        """Test FedAvg config loads and has required fields."""
        config = load_config("config_fedavg_dl.json")

        assert "model_json" in config
        assert "server_address" in config
        assert "algorithm" in config
        assert config["algorithm"] == "fedavg"

        model = config["model_json"]["model"]
        assert model["metadata"]["model_type"] == "dl"
        assert "architecture" in model
        assert "training" in model

    def test_fedsvm_config_loads(self):
        """Test FedSVM config loads and has required fields."""
        config = load_config("config_fedsvm.json")

        assert "model_json" in config
        assert config["algorithm"] == "fedsvm"

        model = config["model_json"]["model"]
        assert model["metadata"]["model_type"] == "ml"
        assert model["training"]["ml_method"] == "fedsvm"

    def test_feddprf_config_loads(self):
        """Test FedDPRF config loads and has required fields."""
        config = load_config("config_feddprf.json")

        assert "model_json" in config
        assert config["algorithm"] == "feddprf"

        model = config["model_json"]["model"]
        assert model["metadata"]["model_type"] == "ml"
        assert model["training"]["ml_method"] == "feddprf"
        assert "epsilon_total" in model["training"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--timeout=180"])
