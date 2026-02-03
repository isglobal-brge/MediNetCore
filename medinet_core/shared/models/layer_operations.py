"""
MediNet Core - Layer Operations

Custom operations for combining tensors between layers.
"""

from typing import List
import torch


class OperationType:
    """Custom operations that are not direct PyTorch layers"""
    ADD = "Add"
    CONCAT = "Concat"
    INPUT = "Input"


class Add:
    """Add multiple tensors element-wise"""

    @staticmethod
    def __call__(inputs: List[torch.Tensor]) -> torch.Tensor:
        return torch.add(*inputs) if len(inputs) == 2 else sum(inputs)


class Concat:
    """Concatenate multiple tensors along specified dimension"""

    def __init__(self, dim: int = 1):
        self.dim = dim

    def __call__(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat(inputs, dim=self.dim)


class LayerOperations:
    """Handler for custom operations between layers"""

    @staticmethod
    def add(inputs: List[torch.Tensor]) -> torch.Tensor:
        """Add multiple tensors element-wise"""
        return torch.add(*inputs) if len(inputs) == 2 else sum(inputs)

    @staticmethod
    def concat(inputs: List[torch.Tensor], dim: int = 1) -> torch.Tensor:
        """Concatenate multiple tensors along specified dimension"""
        return torch.cat(inputs, dim=dim)
