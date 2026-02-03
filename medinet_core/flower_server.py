"""
MediNet Core - Flower Server Entry Point

Entry point for starting a Flower federated learning server.
This is Django-independent and uses dependency injection.

Usage:
    from medinet_core import start_flower_server

    start_flower_server(
        config=training_config,
        server_address="0.0.0.0:8080",
        ssl_certificates=None,  # or (ca_cert, server_cert, server_key)
    )
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import flwr as fl
from flwr.server.client_manager import SimpleClientManager

from medinet_core.server.server_manager import CoreServerManager, TrainingConfig
from medinet_core.server.strategies import (
    FedAvgModelStrategy,
    FedSVMStrategy,
    FedDPRandomForestStrategy,
)
from medinet_core.shared.interfaces.metrics import MetricsCollector, RoundMetrics, ClientInfo
from medinet_core.shared.interfaces.persistence import ModelPersistence
from medinet_core.shared.interfaces.time import TimeProvider
from medinet_core.shared.implementations.console_metrics import ConsoleMetricsCollector
from medinet_core.shared.implementations.file_persistence import FileModelPersistence
from medinet_core.shared.implementations.system_time import SystemTimeProvider


def create_fit_metrics_aggregation_fn(server_manager: CoreServerManager, strategy_instance):
    """Create a fit metrics aggregation function with access to server manager."""

    def fit_metrics_aggregation_fn(metrics: List[Tuple[int, Dict]]) -> Dict:
        """Aggregate fit metrics from multiple clients."""
        print(f"[AGGREGATE] Processing {len(metrics)} client metrics")

        if not metrics:
            return {}

        # Extract metrics and weights
        accuracies = []
        losses = []
        precisions = []
        recalls = []
        f1_scores = []
        total_examples = 0

        for num_examples, client_metrics in metrics:
            total_examples += num_examples
            accuracies.append(num_examples * client_metrics.get("accuracy", 0.0))
            losses.append(num_examples * client_metrics.get("loss", 1.0))
            precisions.append(num_examples * client_metrics.get("precision", 0.0))
            recalls.append(num_examples * client_metrics.get("recall", 0.0))
            f1_scores.append(num_examples * client_metrics.get("f1", 0.0))

        if total_examples == 0:
            return {}

        # Calculate weighted averages
        aggregated = {
            "accuracy": sum(accuracies) / total_examples,
            "loss": sum(losses) / total_examples,
            "precision": sum(precisions) / total_examples,
            "recall": sum(recalls) / total_examples,
            "f1": sum(f1_scores) / total_examples,
        }

        print(f"[AGGREGATE] Aggregated metrics: acc={aggregated['accuracy']:.4f}, loss={aggregated['loss']:.4f}")

        # Save metrics
        current_round = getattr(strategy_instance, 'current_round', 0)
        if current_round > 0:
            clients_info = {
                'active_clients': len(metrics),
            }
            server_manager.save_metrics(aggregated, current_round, clients_info=clients_info)

            # Update client status
            client_status_info = {}
            for i, (num_examples, client_metrics) in enumerate(metrics):
                client_id = client_metrics.get('client_id', f'client_{i}')
                client_status_info[client_id] = {
                    'name': client_metrics.get('client_name', f'Client {i+1}'),
                    'status': 'training',
                    'train_samples': num_examples,
                    'metrics': client_metrics,
                }

            server_manager.update_client_status(client_status_info)

        return aggregated

    return fit_metrics_aggregation_fn


def evaluate_metrics_aggregation_fn(metrics: List[Tuple[int, Dict]]) -> Dict:
    """Aggregate evaluation metrics from multiple clients."""
    if not metrics:
        return {}

    total_examples = 0
    weighted_metrics = {
        "accuracy": 0.0,
        "loss": 0.0,
    }

    for num_examples, client_metrics in metrics:
        total_examples += num_examples
        for metric in weighted_metrics:
            weighted_metrics[metric] += num_examples * client_metrics.get(metric, 0.0)

    if total_examples > 0:
        for metric in weighted_metrics:
            weighted_metrics[metric] /= total_examples

    return weighted_metrics


def get_strategy(
    server_manager: CoreServerManager,
    config: Dict[str, Any],
) -> fl.server.strategy.Strategy:
    """
    Create Flower strategy based on algorithm type.

    Strategy Selection:
    - FedSVM: Uses FedSVMStrategy (custom support vector exchange)
    - FedDPRF: Uses FedAvgModelStrategy (exchanges serialized trees via FedAvg)
    - DL/Other: Uses FedAvgModelStrategy (standard weight averaging)

    Args:
        server_manager: CoreServerManager instance
        config: Training configuration

    Returns:
        Flower Strategy instance
    """
    model_config = server_manager.config.model_config
    algorithm = server_manager.config.algorithm.lower()

    # Check for ML algorithm type in config
    ml_algorithm = (
        model_config.get('algorithm', {})
        .get('ml_algorithm', {})
        .get('type', '')
    )

    # Also check training config for ml_method
    ml_method = (
        model_config.get('model', {})
        .get('training', {})
        .get('ml_method', '')
    )
    if not ml_method:
        ml_method = model_config.get('training', {}).get('ml_method', '')

    print(f"[STRATEGY] Detecting strategy: algorithm='{algorithm}', ml_algorithm='{ml_algorithm}', ml_method='{ml_method}'")

    # FedSVM Strategy - requires custom support vector exchange
    if algorithm == 'fedsvm' or ml_algorithm == 'svm':
        print(f"[STRATEGY] Using FedSVMStrategy for SVM-based federated learning")
        strategy = FedSVMStrategy(
            server_manager=server_manager,
            fraction_fit=config.get("fraction_fit", 1.0),
            fraction_evaluate=config.get("fraction_evaluate", 0.3),
            min_fit_clients=config.get("min_fit_clients", 1),
            min_evaluate_clients=config.get("min_evaluate_clients", 1),
            min_available_clients=config.get("min_available_clients", 1),
            evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        )
        return strategy

    # FedDPRF (Differentially Private Random Forest) - uses dedicated strategy
    if algorithm == 'feddprf' or ml_algorithm == 'dp_random_forest' or ml_method == 'feddprf':
        print(f"[STRATEGY] Using FedDPRandomForestStrategy for DP Random Forest")
        strategy = FedDPRandomForestStrategy(
            server_manager=server_manager,
            fraction_fit=config.get("fraction_fit", 1.0),
            fraction_evaluate=config.get("fraction_evaluate", 0.3),
            min_fit_clients=config.get("min_fit_clients", 1),
            min_evaluate_clients=config.get("min_evaluate_clients", 1),
            min_available_clients=config.get("min_available_clients", 1),
        )
        return strategy

    # Default: FedAvg Strategy (for DL models)
    print(f"[STRATEGY] Using FedAvgModelStrategy")
    strategy = FedAvgModelStrategy(
        server_manager=server_manager,
        fraction_fit=config.get("fraction_fit", 1.0),
        fraction_evaluate=config.get("fraction_evaluate", 0.3),
        min_fit_clients=config.get("min_fit_clients", 1),
        min_evaluate_clients=config.get("min_evaluate_clients", 1),
        min_available_clients=config.get("min_available_clients", 1),
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
    )

    # Add fit metrics aggregation
    strategy.fit_metrics_aggregation_fn = create_fit_metrics_aggregation_fn(
        server_manager, strategy
    )

    return strategy


def start_flower_server(
    config: TrainingConfig,
    server_address: str = "0.0.0.0:8080",
    ssl_certificates: Optional[Tuple[bytes, bytes, bytes]] = None,
    metrics_collector: Optional[MetricsCollector] = None,
    model_persistence: Optional[ModelPersistence] = None,
    time_provider: Optional[TimeProvider] = None,
    fed_config: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Start a Flower federated learning server.

    Args:
        config: TrainingConfig with training parameters
        server_address: Address to bind server (default: "0.0.0.0:8080")
        ssl_certificates: Optional tuple of (ca_cert, server_cert, server_key) as bytes
        metrics_collector: Optional MetricsCollector (default: ConsoleMetricsCollector)
        model_persistence: Optional ModelPersistence (default: FileModelPersistence)
        time_provider: Optional TimeProvider (default: SystemTimeProvider)
        fed_config: Optional federated configuration parameters

    Example:
        config = TrainingConfig(
            total_rounds=5,
            min_clients=2,
            model_config=model_config_dict,
            algorithm="fedavg",
        )

        start_flower_server(config, server_address="0.0.0.0:8080")
    """
    print(f"\n{'='*70}")
    print(f"  MEDINET CORE - Flower Server")
    print(f"{'='*70}")

    # Use defaults if not provided
    if metrics_collector is None:
        metrics_collector = ConsoleMetricsCollector()

    if model_persistence is None:
        model_persistence = FileModelPersistence(save_dir="./models")

    if time_provider is None:
        time_provider = SystemTimeProvider()

    if fed_config is None:
        fed_config = {}

    # Create server manager
    print(f"[SERVER] Creating CoreServerManager...")
    server_manager = CoreServerManager(
        config=config,
        metrics_collector=metrics_collector,
        model_persistence=model_persistence,
        time_provider=time_provider,
    )
    print(f"[SERVER] CoreServerManager created successfully")

    # Create strategy
    print(f"[SERVER] Creating strategy...")
    strategy = get_strategy(server_manager, fed_config)
    print(f"[SERVER] Strategy created: {type(strategy).__name__}")

    # SSL configuration
    ssl_mode = "SSL/TLS" if ssl_certificates else "insecure"
    print(f"[SERVER] Starting server on {server_address} ({ssl_mode})")
    print(f"[SERVER] Total rounds: {config.total_rounds}")
    print(f"[SERVER] Min clients: {config.min_clients}")
    print(f"[SERVER] Algorithm: {config.algorithm}")
    print(f"{'='*70}\n")

    try:
        # Start server
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(
                num_rounds=config.total_rounds,
                round_timeout=60.0,
            ),
            strategy=strategy,
            certificates=ssl_certificates,
        )

        print(f"\n[SERVER] Training completed successfully")
        print(f"[SERVER] Summary: {server_manager.get_summary()}")

    except Exception as e:
        print(f"\n[SERVER] Error: {e}")
        server_manager.mark_failed(str(e))
        raise


def load_ssl_certificates(
    ca_cert_path: str,
    server_cert_path: str,
    server_key_path: str,
) -> Optional[Tuple[bytes, bytes, bytes]]:
    """
    Load SSL certificates from files.

    Args:
        ca_cert_path: Path to CA certificate
        server_cert_path: Path to server certificate
        server_key_path: Path to server private key

    Returns:
        Tuple of (ca_cert, server_cert, server_key) as bytes, or None if files not found
    """
    try:
        ca_cert = Path(ca_cert_path).read_bytes()
        server_cert = Path(server_cert_path).read_bytes()
        server_key = Path(server_key_path).read_bytes()
        print(f"[SSL] Certificates loaded successfully")
        return (ca_cert, server_cert, server_key)
    except FileNotFoundError as e:
        print(f"[SSL] Certificate file not found: {e}")
        return None
    except Exception as e:
        print(f"[SSL] Error loading certificates: {e}")
        return None
