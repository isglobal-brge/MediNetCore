"""
MediNet Core - Client Components

Componentes del cliente Flower para MediNet Node.
Incluye clientes para Deep Learning y Machine Learning.

Copy-paste este módulo a: MediNet-Node/api/federated/
"""

from medinet_core.client.dl_client import DLFlowerClient
from medinet_core.client.ml_client import MLFlowerClient

__all__ = [
    "DLFlowerClient",
    "MLFlowerClient",
]
