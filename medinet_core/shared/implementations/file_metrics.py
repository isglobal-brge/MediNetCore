"""
MediNet Core - File-Based Metrics Collector

Stores metrics in JSON/CSV files for persistence across runs.
"""

import json
import csv
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)


class FileMetricsCollector(MetricsCollector):
    """
    File-based metrics collector.

    Stores all metrics to JSON and optionally CSV files.
    Useful for:
    - Long-running training sessions
    - Post-hoc analysis
    - Integration with visualization tools
    """

    def __init__(
        self,
        output_dir: str,
        session_id: Optional[str] = None,
        write_csv: bool = True,
    ):
        """
        Initialize file metrics collector.

        Args:
            output_dir: Directory to store metrics files
            session_id: Optional session identifier (auto-generated if not provided)
            write_csv: Whether to also write CSV files for easy analysis
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.write_csv = write_csv

        # File paths
        self.json_path = self.output_dir / f"metrics_{self.session_id}.json"
        self.csv_path = self.output_dir / f"rounds_{self.session_id}.csv"

        # In-memory state for building the JSON
        self.data: Dict[str, Any] = {
            "session_id": self.session_id,
            "started_at": None,
            "completed_at": None,
            "status": "initialized",
            "config": None,
            "rounds": [],
            "clients": {},
            "final_metrics": None,
            "error": None,
        }

    def _save_json(self) -> None:
        """Save current state to JSON file."""
        with open(self.json_path, "w") as f:
            json.dump(self.data, f, indent=2, default=str)

    def _append_csv_row(self, round_data: Dict[str, Any]) -> None:
        """Append a round to CSV file."""
        if not self.write_csv:
            return

        file_exists = self.csv_path.exists()

        # Flatten metrics for CSV
        row = {
            "round_num": round_data.get("round_num"),
            "accuracy": round_data.get("metrics", {}).get("accuracy"),
            "loss": round_data.get("metrics", {}).get("loss"),
            "num_clients": round_data.get("num_clients", 0),
            "timestamp": round_data.get("completed_at"),
        }

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Record training start."""
        self.data["config"] = config
        self.data["started_at"] = datetime.now().isoformat()
        self.data["status"] = "training"
        self._save_json()

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """Record round start."""
        round_data = {
            "round_num": round_num,
            "total_rounds": total_rounds,
            "started_at": datetime.now().isoformat(),
            "completed_at": None,
            "metrics": None,
            "clients": [],
        }
        self.data["rounds"].append(round_data)
        self._save_json()

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """Record round completion."""
        for round_data in self.data["rounds"]:
            if round_data["round_num"] == round_num:
                round_data["completed_at"] = datetime.now().isoformat()
                round_data["metrics"] = metrics.to_dict()
                round_data["num_clients"] = len(clients) if clients else 0
                if clients:
                    round_data["clients"] = [c.to_dict() for c in clients]
                self._append_csv_row(round_data)
                break

        self._save_json()

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """Record client update."""
        self.data["clients"][client.client_id] = {
            **client.to_dict(),
            "last_round": round_num,
            "updated_at": datetime.now().isoformat(),
        }
        self._save_json()

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """Record training completion."""
        self.data["final_metrics"] = final_metrics.to_dict()
        self.data["completed_at"] = datetime.now().isoformat()
        self.data["status"] = "completed"
        self._save_json()

    def on_training_failed(
        self, error: str, traceback: Optional[str] = None
    ) -> None:
        """Record training failure."""
        self.data["error"] = {
            "message": error,
            "traceback": traceback,
            "occurred_at": datetime.now().isoformat(),
        }
        self.data["status"] = "failed"
        self._save_json()

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """Record progress update."""
        self.data["progress"] = {
            "value": progress,
            "message": message,
            "updated_at": datetime.now().isoformat(),
        }
        self._save_json()

    # Convenience methods

    def get_metrics_path(self) -> Path:
        """Get path to the JSON metrics file."""
        return self.json_path

    def get_csv_path(self) -> Optional[Path]:
        """Get path to the CSV file (if enabled)."""
        return self.csv_path if self.write_csv else None

    @classmethod
    def load_from_file(cls, json_path: str) -> Dict[str, Any]:
        """Load metrics from a previously saved JSON file."""
        with open(json_path) as f:
            return json.load(f)
