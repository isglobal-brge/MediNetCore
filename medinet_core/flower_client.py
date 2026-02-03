"""
MediNet Core - Flower Client Entry Point

Entry point for starting a Flower federated learning client.
This is Django-independent and uses dependency injection.

Usage:
    from medinet_core import start_flower_client

    start_flower_client(
        model_config=model_config_dict,
        train_data=(X_train, y_train),
        val_data=(X_val, y_val),
        server_address="localhost:8080",
        client_id="hospital_1",
    )
"""

import sys
import socket
from typing import Dict, Any, Optional, Tuple, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

import flwr as fl
from flwr.client import start_client
from flwr.common import Context

from medinet_core.client.dl_client import DLFlowerClient
from medinet_core.client.ml_client import MLFlowerClient
from medinet_core.shared.models import DynamicModel, SequentialModel
from medinet_core.shared.algorithms import get_algorithm
from medinet_core.shared.interfaces.metrics import MetricsCollector
from medinet_core.shared.implementations.console_metrics import ConsoleMetricsCollector


# Global state for client_fn callback
_CLIENT_STATE = {
    "model_config": None,
    "train_data": None,
    "val_data": None,
    "client_id": None,
    "dataset_name": None,
    "metrics_collector": None,
    "device": "cpu",
    "trainloader": None,
    "valloader": None,
}


def _create_ml_client(partition_id: int = 0) -> MLFlowerClient:
    """Create ML Flower client from global state."""
    model_config = _CLIENT_STATE["model_config"]
    X_train, y_train = _CLIENT_STATE["train_data"]
    X_val, y_val = _CLIENT_STATE["val_data"]
    client_id = _CLIENT_STATE["client_id"]
    dataset_name = _CLIENT_STATE["dataset_name"]
    metrics_collector = _CLIENT_STATE["metrics_collector"]

    # Get algorithm type
    training_config = model_config.get('model', {}).get('training', {})
    if not training_config:
        training_config = model_config.get('training', {})

    ml_method = training_config.get('ml_method', 'fedsvm').lower()
    print(f"[CLIENT] ML Algorithm: {ml_method}")

    # Get algorithm class
    AlgorithmClass = get_algorithm(ml_method)
    print(f"[CLIENT] Algorithm class: {AlgorithmClass.__name__}")

    # Initialize algorithm
    algorithm_instance = AlgorithmClass(X_train, y_train, model_config, X_val, y_val)
    print(f"[CLIENT] Algorithm initialized with {len(X_train)} training samples")

    # Create ML Flower client
    flower_client = MLFlowerClient(
        algorithm_instance=algorithm_instance,
        validation_data=(X_val, y_val),
        model_config=model_config,
        metrics_collector=metrics_collector,
        client_id=client_id,
        dataset_name=dataset_name,
        partition_id=partition_id,
    )

    return flower_client


def _create_dl_client(partition_id: int = 0) -> DLFlowerClient:
    """Create DL Flower client from global state."""
    model_config = _CLIENT_STATE["model_config"]
    client_id = _CLIENT_STATE["client_id"]
    dataset_name = _CLIENT_STATE["dataset_name"]
    metrics_collector = _CLIENT_STATE["metrics_collector"]
    device = _CLIENT_STATE["device"]
    trainloader = _CLIENT_STATE["trainloader"]
    valloader = _CLIENT_STATE["valloader"]

    # Get model architecture
    arch_config = model_config.get('model', {}).get('architecture', {})
    if not arch_config:
        arch_config = model_config.get('architecture', {})

    # Create model
    model_type = model_config.get('model', {}).get('metadata', {}).get('model_type', '')
    if not model_type:
        model_type = model_config.get('metadata', {}).get('model_type', '')

    if model_type == 'dl_linear':
        net = SequentialModel(arch_config)
    else:
        net = DynamicModel(arch_config)

    net = net.to(device)
    print(f"[CLIENT] DL Model created with {sum(p.numel() for p in net.parameters())} parameters")

    # Create DL Flower client
    flower_client = DLFlowerClient(
        net=net,
        trainloader=trainloader,
        valloader=valloader,
        testloader=None,
        model_config=model_config,
        metrics_collector=metrics_collector,
        client_id=client_id,
        dataset_name=dataset_name,
        device=device,
        partition_id=partition_id,
    )

    return flower_client


def client_fn(context: Context):
    """
    Create a Flower client instance.

    This is the callback function used by Flower's start_client.

    Args:
        context: Flower Context

    Returns:
        FlowerClient instance
    """
    partition_id = int(context.node_config.get("partition-id", 0))

    model_config = _CLIENT_STATE["model_config"]

    # Determine model type
    model_type = model_config.get('model', {}).get('metadata', {}).get('model_type', 'dl')
    if not model_type:
        model_type = model_config.get('metadata', {}).get('model_type', 'dl')

    print(f"\n{'='*70}")
    print(f"  MEDINET CORE - Flower Client")
    print(f"{'='*70}")
    print(f"[CLIENT] Model type: {model_type}")
    print(f"[CLIENT] Client ID: {_CLIENT_STATE['client_id']}")
    print(f"[CLIENT] Partition ID: {partition_id}")

    if model_type == 'ml':
        print(f"[CLIENT] Creating ML Client...")
        return _create_ml_client(partition_id)
    else:
        print(f"[CLIENT] Creating DL Client...")
        return _create_dl_client(partition_id)


def start_flower_client(
    model_config: Dict[str, Any],
    server_address: str = "localhost:8080",
    client_id: Optional[str] = None,
    dataset_name: str = "default",
    # ML client data (numpy arrays)
    train_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    # DL client data (DataLoaders)
    trainloader: Optional[DataLoader] = None,
    valloader: Optional[DataLoader] = None,
    # Options
    device: str = "cpu",
    metrics_collector: Optional[MetricsCollector] = None,
    ca_cert: Optional[str] = None,
) -> None:
    """
    Start a Flower federated learning client.

    For ML algorithms (FedSVM, FedDPRF):
        Provide train_data and val_data as (X, y) numpy array tuples.

    For DL models (PyTorch):
        Provide trainloader and valloader as PyTorch DataLoaders.

    Args:
        model_config: Model configuration dictionary
        server_address: Server address (default: "localhost:8080")
        client_id: Unique client identifier (auto-generated if None)
        dataset_name: Name/ID of the dataset
        train_data: Training data as (X, y) tuple for ML algorithms
        val_data: Validation data as (X, y) tuple for ML algorithms
        trainloader: Training DataLoader for DL models
        valloader: Validation DataLoader for DL models
        device: Device for DL training ("cpu" or "cuda")
        metrics_collector: Optional MetricsCollector (default: ConsoleMetricsCollector)
        ca_cert: CA certificate for SSL/TLS (PEM format string)

    Example (ML):
        start_flower_client(
            model_config=config,
            train_data=(X_train, y_train),
            val_data=(X_val, y_val),
            server_address="localhost:8080",
            client_id="hospital_1",
        )

    Example (DL):
        start_flower_client(
            model_config=config,
            trainloader=train_loader,
            valloader=val_loader,
            server_address="localhost:8080",
            client_id="hospital_1",
        )
    """
    global _CLIENT_STATE

    print(f"\n{'='*70}")
    print(f"  MEDINET CORE - Starting Flower Client")
    print(f"{'='*70}")

    # Auto-generate client_id if not provided
    if client_id is None:
        import uuid
        client_id = f"client_{uuid.uuid4().hex[:8]}"

    # Detect client IP
    try:
        host = server_address.split(':')[0]
        port = int(server_address.split(':')[1])
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host if host != "0.0.0.0" else "8.8.8.8", port))
            client_ip = s.getsockname()[0]
    except Exception:
        client_ip = "localhost"

    print(f"[CLIENT] Client ID: {client_id}")
    print(f"[CLIENT] Client IP: {client_ip}")
    print(f"[CLIENT] Server: {server_address}")
    print(f"[CLIENT] Dataset: {dataset_name}")

    # Default metrics collector
    if metrics_collector is None:
        metrics_collector = ConsoleMetricsCollector()

    # Store in global state for client_fn callback
    _CLIENT_STATE["model_config"] = model_config
    _CLIENT_STATE["train_data"] = train_data
    _CLIENT_STATE["val_data"] = val_data
    _CLIENT_STATE["client_id"] = client_id
    _CLIENT_STATE["dataset_name"] = dataset_name
    _CLIENT_STATE["metrics_collector"] = metrics_collector
    _CLIENT_STATE["device"] = device
    _CLIENT_STATE["trainloader"] = trainloader
    _CLIENT_STATE["valloader"] = valloader

    # Determine model type
    model_type = model_config.get('model', {}).get('metadata', {}).get('model_type', 'dl')
    if not model_type:
        model_type = model_config.get('metadata', {}).get('model_type', 'dl')

    print(f"[CLIENT] Model type: {model_type}")

    # Validate data
    if model_type == 'ml':
        if train_data is None or val_data is None:
            raise ValueError("ML algorithms require train_data and val_data")
        print(f"[CLIENT] Training samples: {len(train_data[0])}")
        print(f"[CLIENT] Validation samples: {len(val_data[0])}")
    else:
        if trainloader is None or valloader is None:
            raise ValueError("DL models require trainloader and valloader")
        print(f"[CLIENT] Training batches: {len(trainloader)}")
        print(f"[CLIENT] Validation batches: {len(valloader)}")

    print(f"{'='*70}\n")

    try:
        # SSL configuration
        root_certificates = ca_cert.encode() if ca_cert else None

        if root_certificates:
            print(f"[CLIENT] Starting with SSL/TLS")
        else:
            print(f"[CLIENT] Starting without SSL (insecure)")

        # Start client
        start_client(
            server_address=server_address,
            client_fn=client_fn,
            root_certificates=root_certificates,
        )

        print(f"\n[CLIENT] Training completed successfully")
        metrics_collector.on_training_complete(None)

    except Exception as e:
        print(f"\n[CLIENT] Error: {e}")
        metrics_collector.on_training_failed(str(e), None)
        raise


def start_flower_client_simple(
    algorithm: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    server_address: str = "localhost:8080",
    client_id: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    ca_cert: Optional[str] = None,
) -> None:
    """
    Simplified interface for starting an ML Flower client.

    Args:
        algorithm: Algorithm name ("fedsvm" or "feddprf")
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        server_address: Server address
        client_id: Client identifier
        config: Optional algorithm configuration
        ca_cert: CA certificate for SSL

    Example:
        start_flower_client_simple(
            algorithm="fedsvm",
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            server_address="localhost:8080",
            client_id="hospital_1",
        )
    """
    # Build model config
    if config is None:
        config = {}

    model_config = {
        "model": {
            "metadata": {
                "model_type": "ml",
            },
            "training": {
                "ml_method": algorithm,
                **config,
            },
        },
        "training": config,
    }

    start_flower_client(
        model_config=model_config,
        train_data=(X_train, y_train),
        val_data=(X_val, y_val),
        server_address=server_address,
        client_id=client_id,
        ca_cert=ca_cert,
    )
