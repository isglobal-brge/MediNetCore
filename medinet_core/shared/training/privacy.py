"""
MediNet Core - Privacy Configuration

Differential Privacy configuration and utilities using Opacus.
"""

from dataclasses import dataclass
from typing import Optional
import time

import torch
from torch.utils.data import DataLoader

try:
    from opacus import PrivacyEngine
    OPACUS_AVAILABLE = True
except ImportError:
    OPACUS_AVAILABLE = False
    PrivacyEngine = None


@dataclass
class PrivacyConfig:
    """Configuration for differential privacy training"""
    noise_multiplier: float = 1.0
    max_grad_norm: float = 1.0
    random_seed: Optional[int] = None
    secure_mode: bool = False

    def __post_init__(self):
        if self.random_seed is None:
            self.random_seed = int(time.time())

    @classmethod
    def from_dict(cls, config: dict) -> "PrivacyConfig":
        """Create PrivacyConfig from dictionary"""
        return cls(
            noise_multiplier=config.get("noise_multiplier", 1.0),
            max_grad_norm=config.get("max_grad_norm", 1.0),
            random_seed=config.get("random_seed"),
            secure_mode=config.get("secure_mode", False),
        )


def configure_privacy(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    privacy_config: Optional[PrivacyConfig] = None,
) -> tuple:
    """
    Configure differential privacy for training using Opacus.

    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        dataloader: Training data loader
        privacy_config: Privacy configuration (uses defaults if None)

    Returns:
        Tuple of (private_model, private_optimizer, private_dataloader)

    Raises:
        ImportError: If Opacus is not installed
    """
    if not OPACUS_AVAILABLE:
        raise ImportError(
            "Opacus is required for differential privacy. "
            "Install it with: pip install opacus"
        )

    if privacy_config is None:
        privacy_config = PrivacyConfig()

    privacy_engine = PrivacyEngine(secure_mode=privacy_config.secure_mode)

    private_model, private_optimizer, private_dataloader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=dataloader,
        noise_multiplier=max(privacy_config.noise_multiplier, 1.0),
        max_grad_norm=max(privacy_config.max_grad_norm, 1.0),
        noise_generator=torch.Generator().manual_seed(privacy_config.random_seed),
    )

    return private_model, private_optimizer, private_dataloader


def is_privacy_available() -> bool:
    """Check if Opacus is available for differential privacy"""
    return OPACUS_AVAILABLE
