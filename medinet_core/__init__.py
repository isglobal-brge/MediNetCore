"""
MediNet Core - Federated Learning Library

Paquete independiente con la lógica FL pura para MediNet Hub y MediNet Node.
Sin dependencias de Django - testeable en segundos.

Estructura:
- server/: Componentes del servidor Flower (para Hub)
- client/: Componentes del cliente Flower (para Node)
- shared/: Código compartido (modelos, algoritmos, interfaces)

Usage:
    # Start server
    from medinet_core import start_flower_server, TrainingConfig

    config = TrainingConfig(total_rounds=5, min_clients=2, model_config={...})
    start_flower_server(config, server_address="0.0.0.0:8080")

    # Start client
    from medinet_core import start_flower_client

    start_flower_client(
        model_config=config,
        train_data=(X_train, y_train),
        val_data=(X_val, y_val),
        server_address="localhost:8080",
        client_id="hospital_1",
    )
"""

__version__ = "0.1.0"

# Interfaces (for custom implementations)
from medinet_core.shared.interfaces import (
    MetricsCollector,
    DataSource,
    ModelPersistence,
    TimeProvider,
    RoundMetrics,
    ClientInfo,
)

# Server components
from medinet_core.server.server_manager import CoreServerManager, TrainingConfig
from medinet_core.server.strategies import (
    FedAvgModelStrategy,
    FedSVMStrategy,
    FedDPRandomForestStrategy,
)

# Client components
from medinet_core.client.dl_client import DLFlowerClient
from medinet_core.client.ml_client import MLFlowerClient

# Algorithms
from medinet_core.shared.algorithms import (
    FedSVMAlgorithm,
    FedDPRandomForest,
    get_algorithm,
    register_algorithm,
    list_algorithms,
)

# Models
from medinet_core.shared.models import (
    DynamicModel,
    SequentialModel,
    build_model_from_json,
)

# Entry points
from medinet_core.flower_server import start_flower_server, load_ssl_certificates
from medinet_core.flower_client import (
    start_flower_client,
    start_flower_client_simple,
)

# Default implementations
from medinet_core.shared.implementations.console_metrics import ConsoleMetricsCollector
from medinet_core.shared.implementations.file_persistence import FileModelPersistence
from medinet_core.shared.implementations.system_time import SystemTimeProvider

__all__ = [
    # Version
    "__version__",
    # Interfaces
    "MetricsCollector",
    "DataSource",
    "ModelPersistence",
    "TimeProvider",
    "RoundMetrics",
    "ClientInfo",
    # Server
    "CoreServerManager",
    "TrainingConfig",
    "FedAvgModelStrategy",
    "FedSVMStrategy",
    "FedDPRandomForestStrategy",
    # Client
    "DLFlowerClient",
    "MLFlowerClient",
    # Algorithms
    "FedSVMAlgorithm",
    "FedDPRandomForest",
    "get_algorithm",
    "register_algorithm",
    "list_algorithms",
    # Models
    "DynamicModel",
    "SequentialModel",
    "build_model_from_json",
    # Entry points
    "start_flower_server",
    "start_flower_client",
    "start_flower_client_simple",
    "load_ssl_certificates",
    # Default implementations
    "ConsoleMetricsCollector",
    "FileModelPersistence",
    "SystemTimeProvider",
]
