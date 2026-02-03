"""
MediNet Core - Server Components

Componentes del servidor Flower para MediNet Hub.
Incluye estrategias de agregación y gestión del servidor.

Copy-paste este módulo a: MediNet-Hub/ServerFL/server_fn/
"""

from medinet_core.server.server_manager import CoreServerManager, TrainingConfig
from medinet_core.server.strategies import (
    FedAvgModelStrategy,
    FedSVMStrategy,
    update_client_tracking,
)

__all__ = [
    "CoreServerManager",
    "TrainingConfig",
    "FedAvgModelStrategy",
    "FedSVMStrategy",
    "update_client_tracking",
]
