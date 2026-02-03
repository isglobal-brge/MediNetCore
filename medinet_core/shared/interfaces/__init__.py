"""
MediNet Core - Interfaces

Contratos abstractos para inyección de dependencias.
Permiten desacoplar la lógica FL de Django y otras implementaciones específicas.
"""

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)
from medinet_core.shared.interfaces.persistence import ModelPersistence
from medinet_core.shared.interfaces.data import DataSource
from medinet_core.shared.interfaces.time import TimeProvider

__all__ = [
    "MetricsCollector",
    "RoundMetrics",
    "ClientInfo",
    "ModelPersistence",
    "DataSource",
    "TimeProvider",
]
