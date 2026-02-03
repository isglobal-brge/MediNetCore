"""
MediNet Core - In-Memory Metrics Collector

Stores metrics in memory for tests and short-running processes.
"""

from typing import Dict, Any, Optional, List

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)


class InMemoryMetricsCollector(MetricsCollector):
    """
    In-memory metrics collector.

    Stores all metrics in memory. Useful for:
    - Unit tests to verify metrics are recorded
    - Short-running processes
    - Debugging and inspection

    All data is lost when the object is garbage collected.
    """

    def __init__(self):
        self.config: Optional[Dict[str, Any]] = None
        self.rounds: List[Dict[str, Any]] = []
        self.clients: Dict[str, ClientInfo] = {}
        self.final_metrics: Optional[RoundMetrics] = None
        self.error: Optional[str] = None
        self.traceback: Optional[str] = None
        self.status: str = "initialized"
        self.progress: float = 0.0
        self.progress_message: str = ""

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Store configuration and set status."""
        self.config = config
        self.status = "training"
        self.rounds = []
        self.clients = {}
        self.error = None
        self.traceback = None

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """Record round start."""
        self.rounds.append(
            {
                "round_num": round_num,
                "total_rounds": total_rounds,
                "started": True,
                "completed": False,
                "metrics": None,
                "clients": [],
            }
        )

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """Record round completion with metrics."""
        # Find the round record
        for round_data in self.rounds:
            if round_data["round_num"] == round_num:
                round_data["completed"] = True
                round_data["metrics"] = metrics.to_dict()
                if clients:
                    round_data["clients"] = [c.to_dict() for c in clients]
                break

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """Record client update."""
        self.clients[client.client_id] = client

        # Also add to current round if exists
        for round_data in self.rounds:
            if round_data["round_num"] == round_num:
                client_ids = [c.get("client_id") for c in round_data.get("clients", [])]
                if client.client_id not in client_ids:
                    round_data.setdefault("clients", []).append(client.to_dict())
                break

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """Record training completion."""
        self.final_metrics = final_metrics
        self.status = "completed"

    def on_training_failed(
        self, error: str, traceback: Optional[str] = None
    ) -> None:
        """Record training failure."""
        self.error = error
        self.traceback = traceback
        self.status = "failed"

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """Record progress update."""
        self.progress = progress
        self.progress_message = message

    # Convenience methods for tests

    def get_round_metrics(self, round_num: int) -> Optional[Dict[str, Any]]:
        """Get metrics for a specific round."""
        for round_data in self.rounds:
            if round_data["round_num"] == round_num:
                return round_data.get("metrics")
        return None

    def get_all_metrics(self) -> List[Dict[str, Any]]:
        """Get all round metrics."""
        return [r.get("metrics") for r in self.rounds if r.get("metrics")]

    def get_final_accuracy(self) -> Optional[float]:
        """Get final accuracy."""
        if self.final_metrics:
            return self.final_metrics.accuracy
        return None

    def is_successful(self) -> bool:
        """Check if training completed successfully."""
        return self.status == "completed" and self.error is None

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the collected metrics."""
        return {
            "status": self.status,
            "total_rounds": len(self.rounds),
            "completed_rounds": sum(1 for r in self.rounds if r.get("completed")),
            "total_clients": len(self.clients),
            "final_accuracy": self.get_final_accuracy(),
            "error": self.error,
        }
