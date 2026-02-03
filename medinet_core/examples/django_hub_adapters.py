"""
MediNet Core - Django Hub Adapters

Adaptadores para integrar medinet-core con MediNet-Hub (ServerFL).
Copiar este archivo a: MediNet-Hub/ServerFL/server_fn/adapters.py

Requiere:
- Django instalado
- Modelos TrainingJob definidos
"""

import json
from typing import Dict, Any, Optional, List
from datetime import datetime

# Django imports (solo disponibles en MediNet-Hub)
# from django.utils import timezone
# from training.models import TrainingJob

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)
from medinet_core.shared.interfaces.persistence import ModelPersistence
from medinet_core.shared.interfaces.time import TimeProvider


class DjangoHubMetricsCollector(MetricsCollector):
    """
    Django adapter for Hub metrics collection.

    Stores metrics in TrainingJob model.

    Usage:
        from training.models import TrainingJob

        job = TrainingJob.objects.get(id=job_id)
        metrics = DjangoHubMetricsCollector(job)

        # Pass to CoreServerManager
        server_manager = CoreServerManager(
            config=config,
            metrics_collector=metrics,
            ...
        )
    """

    def __init__(self, training_job):
        """
        Initialize with Django TrainingJob instance.

        Args:
            training_job: TrainingJob model instance
        """
        self.job = training_job
        self._metrics_history: List[Dict] = []

        # Load existing metrics if any
        if self.job.metrics_json:
            try:
                self._metrics_history = json.loads(self.job.metrics_json)
            except json.JSONDecodeError:
                self._metrics_history = []

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Record training start."""
        from django.utils import timezone

        self.job.status = 'running'
        self.job.started_at = timezone.now()
        self.job.logs = f"Training started with config: {json.dumps(config)[:500]}"
        self.job.save(update_fields=['status', 'started_at', 'logs'])

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """Record round start."""
        self.job.current_round = round_num
        progress = int((round_num / total_rounds) * 100)
        self.job.progress = progress
        self.job.save(update_fields=['current_round', 'progress'])

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """Record round completion with metrics."""
        from django.utils import timezone

        # Build round metrics entry
        round_entry = {
            'round': round_num,
            'timestamp': timezone.now().isoformat(),
            'accuracy': metrics.accuracy,
            'loss': metrics.loss,
            'clients': len(clients) if clients else 0,
        }

        # Add extra metrics if present
        if metrics.extra_metrics:
            round_entry.update(metrics.extra_metrics)

        self._metrics_history.append(round_entry)

        # Update job
        self.job.metrics_json = json.dumps(self._metrics_history)
        self.job.current_round = round_num
        self.job.accuracy = metrics.accuracy
        self.job.loss = metrics.loss
        self.job.save(update_fields=[
            'metrics_json', 'current_round', 'accuracy', 'loss'
        ])

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """Record client update."""
        from django.utils import timezone

        clients_status = self.job.clients_status or {}

        if client.client_id not in clients_status:
            clients_status[client.client_id] = {
                'name': client.client_id,
                'status': 'active',
                'rounds_history': {},
            }

        # Update current status
        clients_status[client.client_id].update({
            'current_round': round_num,
            'status': client.status,
            'last_seen': timezone.now().isoformat(),
        })

        # Add metrics if present
        if client.metrics:
            clients_status[client.client_id].update(client.metrics)
            clients_status[client.client_id]['rounds_history'][str(round_num)] = {
                **client.metrics,
                'timestamp': timezone.now().isoformat(),
            }

        self.job.clients_status = clients_status
        self.job.save(update_fields=['clients_status'])

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """Record training completion."""
        from django.utils import timezone

        self.job.status = 'completed'
        self.job.completed_at = timezone.now()
        self.job.progress = 100
        self.job.accuracy = final_metrics.accuracy
        self.job.loss = final_metrics.loss

        # Calculate duration
        if self.job.started_at:
            duration = (self.job.completed_at - self.job.started_at).total_seconds()
            self.job.training_duration = duration

        self.job.save()

    def on_training_failed(
        self,
        error: str,
        traceback: Optional[str] = None,
    ) -> None:
        """Record training failure."""
        from django.utils import timezone

        self.job.status = 'failed'
        self.job.completed_at = timezone.now()
        self.job.logs = f"Error: {error}"
        if traceback:
            self.job.logs += f"\n\nTraceback:\n{traceback}"

        self.job.save(update_fields=['status', 'completed_at', 'logs'])

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """Record progress update."""
        self.job.progress = int(progress * 100)
        if message:
            self.job.logs = message
            self.job.save(update_fields=['progress', 'logs'])
        else:
            self.job.save(update_fields=['progress'])


class DjangoHubModelPersistence(ModelPersistence):
    """
    Django adapter for Hub model persistence.

    Saves models to disk and updates TrainingJob.model_file_path.

    Usage:
        from training.models import TrainingJob

        job = TrainingJob.objects.get(id=job_id)
        persistence = DjangoHubModelPersistence(job, base_dir='models/')
    """

    def __init__(self, training_job, base_dir: str = "models"):
        """
        Initialize with Django TrainingJob instance.

        Args:
            training_job: TrainingJob model instance
            base_dir: Base directory for model files
        """
        import os

        self.job = training_job
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)

    def save_model(
        self,
        model,
        model_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save model and update job."""
        import os
        import torch

        # Create path
        filename = f"model_{model_id}_job_{self.job.id}.pth"
        path = os.path.join(self.base_dir, filename)

        # Save model
        torch.save(model.state_dict(), path)

        # Update job
        self.job.model_file_path = path
        self.job.save(update_fields=['model_file_path'])

        return path

    def load_model(self, model, model_id: str):
        """Load model from saved path."""
        import torch

        if not self.job.model_file_path:
            raise FileNotFoundError("No model saved for this job")

        state_dict = torch.load(
            self.job.model_file_path,
            map_location='cpu',
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model

    def get_model_bytes(self, model) -> bytes:
        """Get model as bytes."""
        import torch
        from io import BytesIO

        buffer = BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.getvalue()

    def load_model_from_bytes(self, model, data: bytes):
        """Load model from bytes."""
        import torch
        from io import BytesIO

        buffer = BytesIO(data)
        state_dict = torch.load(buffer, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)
        return model


class DjangoTimeProvider(TimeProvider):
    """
    Django timezone-aware time provider.

    Uses django.utils.timezone for proper timezone handling.
    """

    def now(self) -> datetime:
        """Get current timezone-aware timestamp."""
        from django.utils import timezone
        return timezone.now()


# =============================================================================
# Integration Example
# =============================================================================

def create_hub_server_manager(training_job, model_config: Dict[str, Any]):
    """
    Factory function to create CoreServerManager with Django adapters.

    Usage in MediNet-Hub:
        from training.models import TrainingJob
        from server_fn.adapters import create_hub_server_manager

        job = TrainingJob.objects.get(id=job_id)
        config = json.loads(job.model_json)

        server_manager = create_hub_server_manager(job, config)

        # Use with Flower strategy
        strategy = FedAvgModelStrategy(server_manager=server_manager)
    """
    from medinet_core.server import CoreServerManager, TrainingConfig

    # Create adapters
    metrics = DjangoHubMetricsCollector(training_job)
    persistence = DjangoHubModelPersistence(training_job)
    time_provider = DjangoTimeProvider()

    # Create config
    config = TrainingConfig(
        total_rounds=training_job.total_rounds,
        min_clients=training_job.min_clients or 1,
        model_config=model_config,
        algorithm=model_config.get('algorithm', {}).get('type', 'fedavg'),
    )

    # Create server manager
    return CoreServerManager(
        config=config,
        metrics_collector=metrics,
        model_persistence=persistence,
        time_provider=time_provider,
        job_id=str(training_job.id),
    )
