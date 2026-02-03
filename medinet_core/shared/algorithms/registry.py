"""
MediNet Core - Algorithm Registry

Registry for federated ML algorithms.
"""

from typing import Dict, Type, Any, Optional
import numpy as np

from medinet_core.shared.algorithms.base import FederatedMLAlgorithm


# Algorithm registry
_ALGORITHM_REGISTRY: Dict[str, Type[FederatedMLAlgorithm]] = {}


def register_algorithm(name: str, algorithm_class: Type[FederatedMLAlgorithm]) -> None:
    """
    Register an algorithm in the registry.

    Args:
        name: Name to register the algorithm under (lowercase)
        algorithm_class: The algorithm class to register
    """
    _ALGORITHM_REGISTRY[name.lower()] = algorithm_class


def get_algorithm(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: Dict[str, Any],
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> FederatedMLAlgorithm:
    """
    Get an algorithm instance by name.

    Args:
        name: Name of the algorithm (case-insensitive)
        X_train: Training features
        y_train: Training labels
        config: Algorithm configuration
        X_val: Validation features (optional)
        y_val: Validation labels (optional)

    Returns:
        Instantiated algorithm

    Raises:
        ValueError: If algorithm is not registered
    """
    name_lower = name.lower()

    if name_lower not in _ALGORITHM_REGISTRY:
        available = list(_ALGORITHM_REGISTRY.keys())
        raise ValueError(
            f"Algorithm '{name}' not found. Available algorithms: {available}"
        )

    algorithm_class = _ALGORITHM_REGISTRY[name_lower]
    return algorithm_class(X_train, y_train, config, X_val, y_val)


def list_algorithms() -> list:
    """Get list of registered algorithm names."""
    return list(_ALGORITHM_REGISTRY.keys())


def is_algorithm_registered(name: str) -> bool:
    """Check if an algorithm is registered."""
    return name.lower() in _ALGORITHM_REGISTRY


# Register built-in algorithms
def _register_builtin_algorithms():
    """Register built-in algorithms on import."""
    try:
        from medinet_core.shared.algorithms.fedsvm import FedSVMAlgorithm

        register_algorithm("fedsvm", FedSVMAlgorithm)
    except ImportError:
        pass

    try:
        from medinet_core.shared.algorithms.feddprf import FedDPRandomForest

        register_algorithm("feddprf", FedDPRandomForest)
        register_algorithm("dp_random_forest", FedDPRandomForest)
    except ImportError:
        pass


# Auto-register on import
_register_builtin_algorithms()
