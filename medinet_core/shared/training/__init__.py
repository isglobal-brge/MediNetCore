"""
MediNet Core - Training Functions

Funciones de entrenamiento y evaluación con soporte para privacidad diferencial.
"""

from medinet_core.shared.training.train import train
from medinet_core.shared.training.evaluate import test
from medinet_core.shared.training.metrics import compute_metrics
from medinet_core.shared.training.privacy import configure_privacy, PrivacyConfig

__all__ = [
    "train",
    "test",
    "compute_metrics",
    "configure_privacy",
    "PrivacyConfig",
]
