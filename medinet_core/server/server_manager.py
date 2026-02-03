"""
MediNet Core - Core Server Manager

Gestiona el estado del servidor de entrenamiento federado.
Esta versión es independiente de Django - usa inyección de dependencias.
"""

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Any, Optional, List

import torch
from torch import tensor

from medinet_core.shared.models import DynamicModel, SequentialModel
from medinet_core.shared.interfaces.metrics import MetricsCollector, RoundMetrics, ClientInfo
from medinet_core.shared.interfaces.persistence import ModelPersistence
from medinet_core.shared.interfaces.time import TimeProvider


class TrainingConfig:
    """Configuration for a training session."""

    def __init__(
        self,
        total_rounds: int,
        min_clients: int = 1,
        model_config: Optional[Dict[str, Any]] = None,
        algorithm: str = "fedavg",
        extra_config: Optional[Dict[str, Any]] = None,
    ):
        self.total_rounds = total_rounds
        self.min_clients = min_clients
        self.model_config = model_config or {}
        self.algorithm = algorithm
        self.extra_config = extra_config or {}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """Create from dictionary."""
        return cls(
            total_rounds=data.get("total_rounds", 5),
            min_clients=data.get("min_clients", 1),
            model_config=data.get("model_config", {}),
            algorithm=data.get("algorithm", "fedavg"),
            extra_config=data.get("extra_config", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_rounds": self.total_rounds,
            "min_clients": self.min_clients,
            "model_config": self.model_config,
            "algorithm": self.algorithm,
            "extra_config": self.extra_config,
        }


class CoreServerManager:
    """
    Core server manager for federated learning.

    This is a Django-independent version of ServerManager that uses
    dependency injection for metrics, persistence, and time.
    """

    def __init__(
        self,
        config: TrainingConfig,
        metrics_collector: MetricsCollector,
        model_persistence: ModelPersistence,
        time_provider: TimeProvider,
        job_id: Optional[str] = None,
    ):
        """
        Initialize the server manager.

        Args:
            config: Training configuration
            metrics_collector: MetricsCollector for recording progress
            model_persistence: ModelPersistence for saving models
            time_provider: TimeProvider for timestamps
            job_id: Optional job identifier
        """
        self.config = config
        self.metrics_collector = metrics_collector
        self.model_persistence = model_persistence
        self.time_provider = time_provider
        self.job_id = job_id or f"job_{self.time_provider.timestamp()}"

        # Model config
        self.model_config = config.model_config
        self.framework = self.model_config.get("framework", "pytorch")

        # State
        self.should_stop = False
        self.current_round = 0
        self.status = "initialized"
        self.clients_status: Dict[str, Dict[str, Any]] = {}

        # Metrics history
        self.metrics_history: List[Dict[str, Any]] = []

        # Initialize model
        self.net: Optional[torch.nn.Module] = None
        self.initialize_model()

        # Notify metrics collector
        self.metrics_collector.on_training_start(config.to_dict())

    def initialize_model(self) -> None:
        """Initialize the PyTorch model based on configuration."""
        if self.framework not in ["pt", "pytorch"]:
            raise ValueError(
                f"Framework {self.framework} not supported. Supported: 'pt', 'pytorch'"
            )

        # Get layers config from various possible locations
        layers_config = self.model_config.get("architecture", {}).get("layers", [])
        if not layers_config:
            layers_config = (
                self.model_config.get("model", {})
                .get("architecture", {})
                .get("layers", [])
            )

        # Check model type
        model_type = self.model_config.get("metadata", {}).get("model_type", "")
        if not model_type:
            model_type = (
                self.model_config.get("model", {})
                .get("metadata", {})
                .get("model_type", "")
            )

        # Create appropriate model
        if model_type == "dl_linear":
            self.net = SequentialModel({"layers": layers_config})
        else:
            self.net = DynamicModel({"layers": layers_config})

        print(f"Model created. Parameters: {sum(p.numel() for p in self.net.parameters())}")

    def save_metrics(
        self,
        metrics: Dict[str, Any],
        round_number: int,
        clients_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save metrics for a round.

        Args:
            metrics: Metrics dictionary
            round_number: Current round number
            clients_info: Optional client information
        """
        timestamp = self.time_provider.iso_format()

        # Create round metrics
        round_metrics = RoundMetrics(
            round_num=round_number,
            accuracy=metrics.get("accuracy", 0.0),
            loss=metrics.get("loss", 0.0),
            num_samples=clients_info.get("total_samples") if clients_info else None,
            extra_metrics={
                "precision": metrics.get("precision", 0.0),
                "recall": metrics.get("recall", 0.0),
                "f1": metrics.get("f1", 0.0),
                "active_clients": clients_info.get("active_clients", 0) if clients_info else 0,
                "timestamp": timestamp,
            },
        )

        # Build client info list
        clients_list = None
        if clients_info and "clients" in clients_info:
            clients_list = [
                ClientInfo(
                    client_id=c.get("client_id", "unknown"),
                    status=c.get("status", "unknown"),
                    num_samples=c.get("num_samples"),
                    metrics=c.get("metrics"),
                )
                for c in clients_info.get("clients", [])
            ]

        # Notify collector
        self.metrics_collector.on_round_complete(round_number, round_metrics, clients_list)

        # Update internal state
        self.current_round = round_number
        self.metrics_history.append({
            "round": round_number,
            "timestamp": timestamp,
            **metrics,
        })

        # Calculate progress
        progress = round_number / self.config.total_rounds
        self.metrics_collector.on_progress_update(
            progress,
            f"Round {round_number}/{self.config.total_rounds}",
        )

    def update_client_status(self, client_info: Dict[str, Dict[str, Any]]) -> None:
        """
        Update client status information.

        Args:
            client_info: Dictionary mapping client_id to info dict
        """
        timestamp = self.time_provider.iso_format()

        for client_id, info in client_info.items():
            if client_id not in self.clients_status:
                self.clients_status[client_id] = {
                    "name": info.get("name", f"Client {client_id}"),
                    "status": "active",
                    "last_seen": timestamp,
                    "rounds_participated": 0,
                    "metrics_history": [],
                }

            # Update status
            self.clients_status[client_id].update({
                "status": info.get("status", "active"),
                "last_seen": timestamp,
            })

            # Update metrics if present
            if "metrics" in info:
                self.clients_status[client_id]["current_metrics"] = info["metrics"]
                self.clients_status[client_id]["metrics_history"].append({
                    "round": self.current_round,
                    "timestamp": timestamp,
                    **info["metrics"],
                })

    def save_model(self, parameters: List, round_number: int) -> str:
        """
        Save model parameters.

        Args:
            parameters: List of numpy arrays with model parameters
            round_number: Current round number

        Returns:
            Path to saved model
        """
        if self.net is None:
            raise ValueError("Model is not initialized")

        # Update model weights
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

        # Save model
        model_id = f"model_round_{round_number}_job_{self.job_id}"
        metadata = {
            "round": round_number,
            "job_id": self.job_id,
            "timestamp": self.time_provider.iso_format(),
            "config": self.config.to_dict(),
        }

        path = self.model_persistence.save_model(self.net, model_id, metadata)
        print(f"Model saved for round {round_number}: {path}")

        return path

    def mark_completed(self) -> None:
        """Mark training as completed."""
        self.status = "completed"
        self.should_stop = True

        # Create final metrics
        if self.metrics_history:
            last_metrics = self.metrics_history[-1]
            final_metrics = RoundMetrics(
                round_num=self.current_round,
                accuracy=last_metrics.get("accuracy", 0.0),
                loss=last_metrics.get("loss", 0.0),
                extra_metrics=last_metrics,
            )
            self.metrics_collector.on_training_complete(final_metrics)

    def mark_failed(self, error: str, traceback: Optional[str] = None) -> None:
        """
        Mark training as failed.

        Args:
            error: Error message
            traceback: Optional traceback string
        """
        self.status = "failed"
        self.should_stop = True
        self.metrics_collector.on_training_failed(error, traceback)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the training session."""
        return {
            "job_id": self.job_id,
            "status": self.status,
            "current_round": self.current_round,
            "total_rounds": self.config.total_rounds,
            "progress": self.current_round / self.config.total_rounds,
            "num_clients": len(self.clients_status),
            "algorithm": self.config.algorithm,
            "metrics_history": self.metrics_history,
        }
