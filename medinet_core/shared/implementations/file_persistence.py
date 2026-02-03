"""
MediNet Core - File-Based Model Persistence

Saves and loads PyTorch models to/from files.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from io import BytesIO

import torch
import torch.nn as nn

from medinet_core.shared.interfaces.persistence import ModelPersistence


class FileModelPersistence(ModelPersistence):
    """
    File-based model persistence.

    Saves models to disk using PyTorch's native format.
    Useful for:
    - Checkpoint saving during training
    - Model export for deployment
    - Standalone testing without database
    """

    def __init__(
        self,
        save_dir: str = "./models",
        use_safe_tensors: bool = False,
    ):
        """
        Initialize file model persistence.

        Args:
            save_dir: Directory for storing models
            use_safe_tensors: Whether to use safetensors format (if available)
        """
        self.base_dir = Path(save_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.use_safe_tensors = use_safe_tensors
        self._latest_model: Optional[str] = None

    def _get_model_path(self, model_id: str) -> Path:
        """Get path for a model file."""
        ext = ".safetensors" if self.use_safe_tensors else ".pt"
        return self.base_dir / f"{model_id}{ext}"

    def _get_metadata_path(self, model_id: str) -> Path:
        """Get path for model metadata."""
        return self.base_dir / f"{model_id}_metadata.json"

    def _round_to_model_id(self, round_number: int) -> str:
        """Convert round number to model ID."""
        return f"round_{round_number:04d}"

    def save_model(
        self,
        state_dict: Dict[str, Any],
        round_number: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save model state to file.

        Args:
            state_dict: Model state dictionary (PyTorch state_dict)
            round_number: Current training round
            metadata: Additional metadata to save with the model

        Returns:
            Path to saved model file
        """
        model_id = self._round_to_model_id(round_number)
        model_path = self._get_model_path(model_id)

        # Save model state dict
        torch.save(state_dict, model_path)

        # Save metadata if provided
        if metadata:
            full_metadata = {
                "round_number": round_number,
                **metadata,
            }
            metadata_path = self._get_metadata_path(model_id)
            with open(metadata_path, "w") as f:
                json.dump(full_metadata, f, indent=2, default=str)

        # Track latest model
        self._latest_model = str(model_path)

        return str(model_path)

    def load_model(self, path: str) -> Dict[str, Any]:
        """
        Load model state from file.

        Args:
            path: Path to the saved model

        Returns:
            Model state dictionary
        """
        model_path = Path(path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        return state_dict

    def get_latest_model(self) -> Optional[str]:
        """
        Get path to the latest saved model.

        Returns:
            Path to latest model, or None if no models saved
        """
        if self._latest_model and Path(self._latest_model).exists():
            return self._latest_model

        # Find latest by modification time
        ext = ".safetensors" if self.use_safe_tensors else ".pt"
        model_files = list(self.base_dir.glob(f"*{ext}"))

        if not model_files:
            return None

        # Sort by modification time, get latest
        latest = max(model_files, key=lambda p: p.stat().st_mtime)
        self._latest_model = str(latest)
        return self._latest_model

    def list_checkpoints(self) -> List[str]:
        """
        List all saved model checkpoints.

        Returns:
            List of checkpoint paths
        """
        ext = ".safetensors" if self.use_safe_tensors else ".pt"
        return [
            str(p)
            for p in sorted(self.base_dir.glob(f"*{ext}"))
            if not p.stem.endswith("_metadata")
        ]

    def load_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Load model metadata."""
        metadata_path = self._get_metadata_path(model_id)

        if not metadata_path.exists():
            return None

        with open(metadata_path) as f:
            return json.load(f)

    def get_model_bytes(self, model: nn.Module) -> bytes:
        """
        Get model as bytes for transmission.

        Args:
            model: PyTorch model

        Returns:
            Model state dict as bytes
        """
        buffer = BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.getvalue()

    def load_model_from_bytes(
        self,
        model: nn.Module,
        data: bytes,
    ) -> nn.Module:
        """
        Load model from bytes.

        Args:
            model: PyTorch model architecture
            data: Model state dict as bytes

        Returns:
            Model with loaded weights
        """
        buffer = BytesIO(data)
        state_dict = torch.load(buffer, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model

    def exists(self, model_id: str) -> bool:
        """Check if a model exists."""
        return self._get_model_path(model_id).exists()

    def delete(self, model_id: str) -> bool:
        """
        Delete a saved model.

        Returns:
            True if deleted, False if not found
        """
        model_path = self._get_model_path(model_id)
        metadata_path = self._get_metadata_path(model_id)

        deleted = False

        if model_path.exists():
            model_path.unlink()
            deleted = True

        if metadata_path.exists():
            metadata_path.unlink()

        return deleted

    def delete_checkpoint(self, path: str) -> bool:
        """
        Delete a checkpoint by path.

        Args:
            path: Path to checkpoint

        Returns:
            True if deleted successfully
        """
        checkpoint_path = Path(path)
        if checkpoint_path.exists():
            checkpoint_path.unlink()
            # Also try to delete metadata
            metadata_path = checkpoint_path.with_suffix("").with_name(
                f"{checkpoint_path.stem}_metadata.json"
            )
            if metadata_path.exists():
                metadata_path.unlink()
            return True
        return False

    def list_models(self) -> list:
        """List all saved model IDs."""
        ext = ".safetensors" if self.use_safe_tensors else ".pt"
        return [
            p.stem
            for p in self.base_dir.glob(f"*{ext}")
            if not p.stem.endswith("_metadata")
        ]
