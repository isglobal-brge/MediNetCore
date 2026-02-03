"""
MediNet Core - Standalone Implementations

Implementaciones de las interfaces que NO requieren Django.
Útiles para tests, CLI, y uso standalone.
"""

from medinet_core.shared.implementations.null_metrics import NullMetricsCollector
from medinet_core.shared.implementations.memory_metrics import InMemoryMetricsCollector
from medinet_core.shared.implementations.file_metrics import FileMetricsCollector
from medinet_core.shared.implementations.console_metrics import ConsoleMetricsCollector
from medinet_core.shared.implementations.file_persistence import FileModelPersistence
from medinet_core.shared.implementations.system_time import (
    SystemTimeProvider,
    UTCTimeProvider,
    FixedTimeProvider,
)

__all__ = [
    # Metrics collectors
    "NullMetricsCollector",
    "InMemoryMetricsCollector",
    "FileMetricsCollector",
    "ConsoleMetricsCollector",
    # Model persistence
    "FileModelPersistence",
    # Time providers
    "SystemTimeProvider",
    "UTCTimeProvider",
    "FixedTimeProvider",
]
