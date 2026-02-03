"""
MediNet Core - Model Persistence Interface

Abstract interface for model persistence.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List


class ModelPersistence(ABC):
    """
    Abstract base class for model persistence.

    Implementations can save models to Django FileFields, local files, S3, etc.
    This interface allows the FL code to save/load models without knowing
    the underlying storage mechanism.
    """

    @abstractmethod
    def save_model(
        self,
        state_dict: Dict[str, Any],
        round_number: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save model state.

        Args:
            state_dict: Model state dictionary (PyTorch state_dict)
            round_number: Current training round
            metadata: Additional metadata to save with the model

        Returns:
            Path or identifier for the saved model
        """
        pass

    @abstractmethod
    def load_model(self, path: str) -> Dict[str, Any]:
        """
        Load model state.

        Args:
            path: Path or identifier of the saved model

        Returns:
            Model state dictionary
        """
        pass

    @abstractmethod
    def get_latest_model(self) -> Optional[str]:
        """
        Get path to the latest saved model.

        Returns:
            Path to latest model, or None if no models saved
        """
        pass

    @abstractmethod
    def list_checkpoints(self) -> List[str]:
        """
        List all saved model checkpoints.

        Returns:
            List of checkpoint paths/identifiers
        """
        pass

    def save_checkpoint(
        self,
        state_dict: Dict[str, Any],
        round_number: int,
        is_best: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save a checkpoint with optional "best" flag.

        Args:
            state_dict: Model state dictionary
            round_number: Current training round
            is_best: Whether this is the best model so far
            metadata: Additional metadata

        Returns:
            Path to saved checkpoint
        """
        # Default implementation just saves the model
        return self.save_model(state_dict, round_number, metadata)

    def delete_checkpoint(self, path: str) -> bool:
        """
        Delete a checkpoint.

        Args:
            path: Path to checkpoint

        Returns:
            True if deleted successfully
        """
        return False  # Optional method, default no-op
