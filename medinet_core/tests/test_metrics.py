"""
MediNet Core - Metrics Collector Tests

Unit tests for MetricsCollector implementations.
"""

import pytest
import tempfile
from pathlib import Path

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)
from medinet_core.shared.implementations import (
    NullMetricsCollector,
    InMemoryMetricsCollector,
    FileMetricsCollector,
    ConsoleMetricsCollector,
)


class TestRoundMetrics:
    """Tests for RoundMetrics dataclass."""

    def test_creation(self):
        """Test creating RoundMetrics."""
        metrics = RoundMetrics(
            round_number=1,
            accuracy=0.95,
            loss=0.1,
            precision=0.93,
            recall=0.91,
        )

        assert metrics.round_number == 1
        assert metrics.accuracy == 0.95
        assert metrics.loss == 0.1
        assert metrics.precision == 0.93

    def test_to_dict(self):
        """Test converting to dictionary."""
        metrics = RoundMetrics(
            round_number=1,
            accuracy=0.95,
            loss=0.1,
            extra={"f1": 0.92},
        )

        d = metrics.to_dict()

        assert d["round_number"] == 1
        assert d["accuracy"] == 0.95
        assert d["extra"]["f1"] == 0.92

    def test_from_dict(self):
        """Test creating from dictionary."""
        d = {
            "round_number": 2,
            "accuracy": 0.88,
            "loss": 0.2,
            "precision": 0.85,
        }

        metrics = RoundMetrics.from_dict(d)

        assert metrics.round_number == 2
        assert metrics.accuracy == 0.88


class TestClientInfo:
    """Tests for ClientInfo dataclass."""

    def test_creation(self):
        """Test creating ClientInfo."""
        client = ClientInfo(
            client_id="client_1",
            name="Client 1",
            status="connected",
            train_samples=100,
        )

        assert client.client_id == "client_1"
        assert client.status == "connected"
        assert client.train_samples == 100

    def test_to_dict(self):
        """Test converting to dictionary."""
        client = ClientInfo(
            client_id="client_2",
            name="Client 2",
            status="training",
        )

        d = client.to_dict()

        assert d["client_id"] == "client_2"
        assert d["status"] == "training"


class TestNullMetricsCollector:
    """Tests for NullMetricsCollector."""

    def test_no_errors(self):
        """Test that all methods work without errors."""
        collector = NullMetricsCollector()

        # All methods should be no-ops
        collector.on_training_start({"rounds": 5})
        collector.on_round_start(1, 5)

        metrics = RoundMetrics(round_number=1, accuracy=0.9, loss=0.1)
        collector.on_round_complete(1, metrics)

        client = ClientInfo(client_id="c1", name="Client 1", status="connected")
        collector.on_client_update(client, 1)

        collector.on_training_complete(metrics)
        collector.on_training_failed("error")
        collector.on_progress_update(0.5, "halfway")

        # No assertions needed - just checking no exceptions


class TestInMemoryMetricsCollector:
    """Tests for InMemoryMetricsCollector."""

    def test_training_lifecycle(self):
        """Test complete training lifecycle."""
        collector = InMemoryMetricsCollector()

        # Start training
        config = {"rounds": 3, "min_clients": 2}
        collector.on_training_start(config)

        assert collector.config == config
        assert collector.status == "training"

        # Round 1
        collector.on_round_start(1, 3)
        metrics1 = RoundMetrics(round_number=1, accuracy=0.7, loss=0.5)
        collector.on_round_complete(1, metrics1)

        # Round 2
        collector.on_round_start(2, 3)
        metrics2 = RoundMetrics(round_number=2, accuracy=0.8, loss=0.3)
        collector.on_round_complete(2, metrics2)

        # Complete
        final = RoundMetrics(round_number=2, accuracy=0.85, loss=0.25)
        collector.on_training_complete(final)

        assert collector.status == "completed"
        assert collector.is_successful()
        assert len(collector.rounds) == 2
        assert collector.get_final_accuracy() == 0.85

    def test_client_tracking(self):
        """Test client tracking."""
        collector = InMemoryMetricsCollector()
        collector.on_training_start({})
        collector.on_round_start(1, 5)

        client1 = ClientInfo(client_id="c1", name="Client 1", status="connected", train_samples=100)
        client2 = ClientInfo(client_id="c2", name="Client 2", status="connected", train_samples=150)

        collector.on_client_update(client1, 1)
        collector.on_client_update(client2, 1)

        assert len(collector.clients) == 2
        assert "c1" in collector.clients
        assert "c2" in collector.clients

    def test_failure_tracking(self):
        """Test failure tracking."""
        collector = InMemoryMetricsCollector()
        collector.on_training_start({})

        collector.on_training_failed("Connection error", "Traceback...")

        assert collector.status == "failed"
        assert collector.error == "Connection error"
        assert collector.traceback == "Traceback..."
        assert not collector.is_successful()

    def test_get_round_metrics(self):
        """Test getting metrics for specific round."""
        collector = InMemoryMetricsCollector()
        collector.on_training_start({})

        collector.on_round_start(1, 3)
        metrics1 = RoundMetrics(round_number=1, accuracy=0.7, loss=0.5)
        collector.on_round_complete(1, metrics1)

        collector.on_round_start(2, 3)
        metrics2 = RoundMetrics(round_number=2, accuracy=0.8, loss=0.3)
        collector.on_round_complete(2, metrics2)

        round1_metrics = collector.get_round_metrics(1)
        round2_metrics = collector.get_round_metrics(2)

        assert round1_metrics["accuracy"] == 0.7
        assert round2_metrics["accuracy"] == 0.8
        assert collector.get_round_metrics(99) is None

    def test_summary(self):
        """Test getting summary."""
        collector = InMemoryMetricsCollector()
        collector.on_training_start({})

        collector.on_round_start(1, 3)
        metrics = RoundMetrics(round_number=1, accuracy=0.9, loss=0.1)
        collector.on_round_complete(1, metrics)

        client = ClientInfo(client_id="c1", name="Client 1", status="connected")
        collector.on_client_update(client, 1)

        collector.on_training_complete(metrics)

        summary = collector.get_summary()

        assert summary["status"] == "completed"
        assert summary["total_rounds"] == 1
        assert summary["completed_rounds"] == 1
        assert summary["total_clients"] == 1


class TestFileMetricsCollector:
    """Tests for FileMetricsCollector."""

    def test_saves_json(self):
        """Test that metrics are saved to JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FileMetricsCollector(tmpdir, session_id="test_session")

            collector.on_training_start({"rounds": 2})
            collector.on_round_start(1, 2)

            metrics = RoundMetrics(round_number=1, accuracy=0.9, loss=0.1)
            collector.on_round_complete(1, metrics)
            collector.on_training_complete(metrics)

            # Check JSON file exists
            json_path = collector.get_metrics_path()
            assert json_path.exists()

            # Load and verify
            import json
            with open(json_path) as f:
                data = json.load(f)

            assert data["session_id"] == "test_session"
            assert data["status"] == "completed"
            assert len(data["rounds"]) == 1

    def test_csv_output(self):
        """Test CSV output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FileMetricsCollector(tmpdir, write_csv=True)

            collector.on_training_start({})
            collector.on_round_start(1, 3)
            metrics1 = RoundMetrics(round_number=1, accuracy=0.7, loss=0.5)
            collector.on_round_complete(1, metrics1)

            collector.on_round_start(2, 3)
            metrics2 = RoundMetrics(round_number=2, accuracy=0.8, loss=0.3)
            collector.on_round_complete(2, metrics2)

            csv_path = collector.get_csv_path()
            assert csv_path.exists()

            # Read CSV
            import csv
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            assert len(rows) == 2
            assert float(rows[0]["accuracy"]) == 0.7
            assert float(rows[1]["accuracy"]) == 0.8


class TestConsoleMetricsCollector:
    """Tests for ConsoleMetricsCollector."""

    def test_prints_to_stream(self):
        """Test that metrics are printed."""
        import io

        stream = io.StringIO()
        collector = ConsoleMetricsCollector(stream=stream, verbose=True)

        collector.on_training_start({"rounds": 2})
        collector.on_round_start(1, 2)

        metrics = RoundMetrics(round_number=1, accuracy=0.9, loss=0.1)
        collector.on_round_complete(1, metrics)

        output = stream.getvalue()

        assert "Training Started" in output
        assert "Round 1" in output
        assert "0.9" in output  # accuracy

    def test_progress_bar(self):
        """Test progress bar output."""
        import io

        stream = io.StringIO()
        collector = ConsoleMetricsCollector(stream=stream)

        collector.on_progress_update(0.5, "halfway")

        output = stream.getvalue()
        assert "50.0%" in output
        assert "halfway" in output
