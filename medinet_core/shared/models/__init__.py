"""
MediNet Core - Model Building

Construcción dinámica de modelos PyTorch desde configuración JSON.
"""

from medinet_core.shared.models.dynamic_model import DynamicModel
from medinet_core.shared.models.sequential_model import SequentialModel
from medinet_core.shared.models.layer_operations import Add, Concat
from medinet_core.shared.models.builder import build_model_from_json
from medinet_core.shared.models.json_cleaner import ModelConfigCleaner, clean_model_json

__all__ = [
    "DynamicModel",
    "SequentialModel",
    "Add",
    "Concat",
    "build_model_from_json",
    "ModelConfigCleaner",
    "clean_model_json",
]
