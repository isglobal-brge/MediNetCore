"""
MediNet Core - Shared Components

Código compartido entre servidor y cliente:
- models/: Construcción de modelos PyTorch desde JSON
- training/: Funciones de entrenamiento y evaluación
- algorithms/: Algoritmos FL (FedSVM, FedDPRF)
- interfaces/: Contratos abstractos para inyección de dependencias
- implementations/: Implementaciones standalone de las interfaces
"""

from medinet_core.shared.interfaces import (
    MetricsCollector,
    DataSource,
    ModelPersistence,
    TimeProvider,
    RoundMetrics,
    ClientInfo,
)

__all__ = [
    "MetricsCollector",
    "DataSource",
    "ModelPersistence",
    "TimeProvider",
    "RoundMetrics",
    "ClientInfo",
]
