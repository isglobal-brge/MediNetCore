"""
MediNet Core - Null Metrics Collector

No-op implementation for tests or when metrics are not needed.
"""

from typing import Dict, Any, Optional, List

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)


class NullMetricsCollector(MetricsCollector):
    """
    No-op metrics collector.

    Does nothing with metrics. Useful for:
    - Unit tests where metrics don't matter
    - Performance testing without metric overhead
    - When metrics should be silently discarded
    """

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """No-op."""
        pass

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """No-op."""
        pass

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """No-op."""
        pass

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """No-op."""
        pass

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """No-op."""
        pass

    def on_training_failed(
        self, error: str, traceback: Optional[str] = None
    ) -> None:
        """No-op."""
        pass

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """No-op."""
        pass
