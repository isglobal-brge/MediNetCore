"""
MediNet Core - Console Metrics Collector

Prints metrics to stdout for debugging and monitoring.
"""

import sys
from typing import Dict, Any, Optional, List, TextIO

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)


class ConsoleMetricsCollector(MetricsCollector):
    """
    Console-based metrics collector.

    Prints all metrics to stdout (or custom stream).
    Useful for:
    - Debugging and development
    - Real-time monitoring during training
    - CI/CD pipeline logging
    """

    def __init__(
        self,
        stream: Optional[TextIO] = None,
        prefix: str = "[MediNet]",
        verbose: bool = True,
    ):
        """
        Initialize console metrics collector.

        Args:
            stream: Output stream (defaults to sys.stdout)
            prefix: Prefix for all log messages
            verbose: Whether to print detailed information
        """
        self.stream = stream or sys.stdout
        self.prefix = prefix
        self.verbose = verbose
        self.current_round = 0
        self.total_rounds = 0

    def _log(self, message: str, level: str = "INFO") -> None:
        """Write a log message."""
        print(f"{self.prefix} [{level}] {message}", file=self.stream)
        self.stream.flush()

    def _log_verbose(self, message: str) -> None:
        """Write a verbose log message (only if verbose mode is enabled)."""
        if self.verbose:
            self._log(message, "DEBUG")

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Log training start."""
        self._log("=" * 60)
        self._log("Training Started")
        self._log("=" * 60)

        if self.verbose and config:
            rounds = config.get("num_rounds", "?")
            clients = config.get("min_clients", "?")
            self._log_verbose(f"  Rounds: {rounds}")
            self._log_verbose(f"  Min clients: {clients}")

            if "model" in config:
                model_name = config["model"].get("name", "unknown")
                self._log_verbose(f"  Model: {model_name}")

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """Log round start."""
        self.current_round = round_num
        self.total_rounds = total_rounds
        progress = (round_num / total_rounds) * 100
        self._log(f"Round {round_num}/{total_rounds} started ({progress:.1f}%)")

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """Log round completion with metrics."""
        self._log(
            f"Round {round_num} completed: "
            f"accuracy={metrics.accuracy:.4f}, loss={metrics.loss:.4f}"
        )

        if self.verbose:
            if metrics.precision is not None:
                self._log_verbose(f"  Precision: {metrics.precision:.4f}")
            if metrics.recall is not None:
                self._log_verbose(f"  Recall: {metrics.recall:.4f}")
            if metrics.f1_score is not None:
                self._log_verbose(f"  F1-Score: {metrics.f1_score:.4f}")
            if metrics.extra:
                for key, value in metrics.extra.items():
                    if isinstance(value, float):
                        self._log_verbose(f"  {key}: {value:.4f}")
                    else:
                        self._log_verbose(f"  {key}: {value}")

            if clients:
                self._log_verbose(f"  Participating clients: {len(clients)}")

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """Log client update."""
        status_symbol = "✓" if client.status in ["connected", "completed"] else "✗"
        self._log_verbose(
            f"  Client {client.client_id} [{status_symbol}]: "
            f"samples={client.train_samples or '?'}"
        )

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """Log training completion."""
        self._log("=" * 60)
        self._log("Training Completed Successfully!")
        self._log("=" * 60)
        self._log(f"Final accuracy: {final_metrics.accuracy:.4f}")
        self._log(f"Final loss: {final_metrics.loss:.4f}")

        if self.verbose and final_metrics.extra_metrics:
            self._log_verbose("Additional metrics:")
            for key, value in final_metrics.extra_metrics.items():
                if isinstance(value, float):
                    self._log_verbose(f"  {key}: {value:.4f}")
                else:
                    self._log_verbose(f"  {key}: {value}")

    def on_training_failed(
        self, error: str, traceback: Optional[str] = None
    ) -> None:
        """Log training failure."""
        self._log("=" * 60, "ERROR")
        self._log(f"Training Failed: {error}", "ERROR")
        self._log("=" * 60, "ERROR")

        if self.verbose and traceback:
            self._log_verbose("Traceback:")
            for line in traceback.split("\n"):
                self._log_verbose(f"  {line}")

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """Log progress update."""
        bar_width = 30
        filled = int(bar_width * progress)
        bar = "█" * filled + "░" * (bar_width - filled)
        percent = progress * 100

        status = f"[{bar}] {percent:.1f}%"
        if message:
            status += f" - {message}"

        self._log(status)
