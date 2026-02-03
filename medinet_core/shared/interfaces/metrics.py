"""
MediNet Core - Metrics Interfaces

Abstract interfaces for metrics collection and reporting.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any


@dataclass
class RoundMetrics:
    """Metrics for a single training round."""

    round_number: int
    loss: float
    accuracy: float
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    extra: Optional[Dict[str, Any]] = field(default_factory=dict)
    timestamp: Optional[datetime] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "round_number": self.round_number,
            "loss": self.loss,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "extra": self.extra or {},
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoundMetrics":
        """Create from dictionary."""
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)

        return cls(
            round_number=data.get("round_number", 0),
            loss=data.get("loss", 0.0),
            accuracy=data.get("accuracy", 0.0),
            precision=data.get("precision"),
            recall=data.get("recall"),
            f1_score=data.get("f1_score"),
            extra=data.get("extra", {}),
            timestamp=timestamp,
        )


@dataclass
class ClientInfo:
    """Information about a federated learning client."""

    client_id: str
    name: str
    ip: str = ""
    status: str = "connected"  # 'connected', 'training', 'completed', 'failed'
    train_samples: int = 0
    test_samples: Optional[int] = None
    current_round: int = 0
    metrics: Optional[RoundMetrics] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "client_id": self.client_id,
            "name": self.name,
            "ip": self.ip,
            "status": self.status,
            "train_samples": self.train_samples,
            "test_samples": self.test_samples,
            "current_round": self.current_round,
            "metrics": self.metrics.to_dict() if self.metrics else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClientInfo":
        """Create from dictionary."""
        metrics_data = data.get("metrics")
        metrics = RoundMetrics.from_dict(metrics_data) if metrics_data else None

        return cls(
            client_id=data.get("client_id", ""),
            name=data.get("name", ""),
            ip=data.get("ip", ""),
            status=data.get("status", "connected"),
            train_samples=data.get("train_samples", 0),
            test_samples=data.get("test_samples"),
            current_round=data.get("current_round", 0),
            metrics=metrics,
        )


class MetricsCollector(ABC):
    """
    Abstract base class for collecting training metrics.

    Implementations can persist metrics to Django models, files, memory, etc.
    This interface allows the FL code to report metrics without knowing
    the underlying storage mechanism.
    """

    @abstractmethod
    def on_training_start(self, config: Dict[str, Any]) -> None:
        """
        Called when training starts.

        Args:
            config: Training configuration
        """
        pass

    @abstractmethod
    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """
        Called at the start of each training round.

        Args:
            round_num: Current round number (1-indexed)
            total_rounds: Total number of rounds
        """
        pass

    @abstractmethod
    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """
        Called when a training round completes.

        Args:
            round_num: Current round number
            metrics: Aggregated metrics for this round
            clients: List of client information (optional)
        """
        pass

    @abstractmethod
    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """
        Called when a client sends an update.

        Args:
            client: Client information
            round_num: Current round number
        """
        pass

    @abstractmethod
    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """
        Called when training completes successfully.

        Args:
            final_metrics: Final training metrics
        """
        pass

    @abstractmethod
    def on_training_failed(
        self, error: str, traceback: Optional[str] = None
    ) -> None:
        """
        Called when training fails.

        Args:
            error: Error message
            traceback: Full traceback (optional)
        """
        pass

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """
        Called for progress updates.

        Args:
            progress: Progress percentage (0-100)
            message: Optional message
        """
        pass  # Optional method, default no-op
