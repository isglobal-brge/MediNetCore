"""
MediNet Core - Django Node Adapters

Adaptadores para integrar medinet-core con MediNet-Node (api_client).
Copiar este archivo a: MediNet-Node/api/federated/adapters.py

Requiere:
- Django instalado
- Modelos TrainingSession, Dataset definidos
"""

import json
from typing import Dict, Any, Optional, List
from datetime import datetime

# Django imports (solo disponibles en MediNet-Node)
# from django.utils import timezone
# from api.models import TrainingSession, Dataset

from medinet_core.shared.interfaces.metrics import (
    MetricsCollector,
    RoundMetrics,
    ClientInfo,
)
from medinet_core.shared.interfaces.data import DataSource
from medinet_core.shared.interfaces.time import TimeProvider


class DjangoNodeMetricsCollector(MetricsCollector):
    """
    Django adapter for Node metrics collection.

    Stores metrics in TrainingSession model.

    Usage:
        from api.models import TrainingSession

        session = TrainingSession.objects.get(id=session_id)
        metrics = DjangoNodeMetricsCollector(session)

        # Pass to DLFlowerClient or MLFlowerClient
        client = DLFlowerClient(
            net=model,
            trainloader=trainloader,
            valloader=valloader,
            testloader=testloader,
            model_config=config,
            metrics_collector=metrics,
            client_id=client_id,
            dataset_name=dataset_name,
        )
    """

    def __init__(self, training_session):
        """
        Initialize with Django TrainingSession instance.

        Args:
            training_session: TrainingSession model instance
        """
        self.session = training_session
        self._round_counter = 0

    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Record training start."""
        from django.utils import timezone

        self.session.status = 'TRAINING'
        self.session.started_at = timezone.now()
        self.session.config_json = json.dumps(config)
        self.session.save(update_fields=['status', 'started_at', 'config_json'])

    def on_round_start(self, round_num: int, total_rounds: int) -> None:
        """Record round start."""
        self._round_counter = round_num
        self.session.current_round = round_num
        self.session.total_rounds = total_rounds
        self.session.save(update_fields=['current_round', 'total_rounds'])

    def on_round_complete(
        self,
        round_num: int,
        metrics: RoundMetrics,
        clients: Optional[List[ClientInfo]] = None,
    ) -> None:
        """Record round completion with metrics."""
        from django.utils import timezone

        # Update session metrics
        self.session.current_round = round_num
        self.session.accuracy = metrics.accuracy
        self.session.loss = metrics.loss

        # Store round in metrics history
        metrics_history = self.session.metrics_json or []
        if isinstance(metrics_history, str):
            try:
                metrics_history = json.loads(metrics_history)
            except json.JSONDecodeError:
                metrics_history = []

        round_entry = {
            'round': round_num,
            'timestamp': timezone.now().isoformat(),
            'accuracy': metrics.accuracy,
            'loss': metrics.loss,
        }

        if metrics.extra_metrics:
            round_entry.update(metrics.extra_metrics)

        metrics_history.append(round_entry)
        self.session.metrics_json = json.dumps(metrics_history)

        self.session.save(update_fields=[
            'current_round', 'accuracy', 'loss', 'metrics_json'
        ])

    def on_client_update(self, client: ClientInfo, round_num: int) -> None:
        """Record client update (this node's contribution)."""
        # For Node, this typically updates local metrics
        # The server will aggregate from all nodes
        pass

    def on_training_complete(self, final_metrics: RoundMetrics) -> None:
        """Record training completion."""
        from django.utils import timezone

        self.session.status = 'COMPLETED'
        self.session.completed_at = timezone.now()
        self.session.final_accuracy = final_metrics.accuracy
        self.session.final_loss = final_metrics.loss

        # Calculate duration
        if self.session.started_at:
            duration = (self.session.completed_at - self.session.started_at).total_seconds()
            self.session.duration_seconds = duration

        self.session.save()

    def on_training_failed(
        self,
        error: str,
        traceback: Optional[str] = None,
    ) -> None:
        """Record training failure."""
        from django.utils import timezone

        self.session.status = 'FAILED'
        self.session.completed_at = timezone.now()
        self.session.error_message = error
        if traceback:
            self.session.error_traceback = traceback

        self.session.save(update_fields=[
            'status', 'completed_at', 'error_message', 'error_traceback'
        ])

    def on_progress_update(self, progress: float, message: str = "") -> None:
        """Record progress update."""
        self.session.progress = int(progress * 100)
        self.session.status_message = message
        self.session.save(update_fields=['progress', 'status_message'])


class DjangoDataSource(DataSource):
    """
    Django adapter for loading datasets.

    Loads data from Dataset model and associated files.

    Usage:
        from api.federated.adapters import DjangoDataSource

        data_source = DjangoDataSource(database='datasets_db')
        df = data_source.load_dataframe(dataset_id=123)
    """

    def __init__(self, database: str = 'datasets_db'):
        """
        Initialize with database alias.

        Args:
            database: Django database alias for datasets
        """
        self.database = database

    def load_dataframe(self, dataset_id: int):
        """Load dataset as pandas DataFrame."""
        import pandas as pd
        # from api.models import Dataset

        # Get dataset from Django
        # dataset = Dataset.objects.using(self.database).get(id=dataset_id)
        # file_path = dataset.file_path

        # Load based on file type
        # if file_path.endswith('.csv'):
        #     return pd.read_csv(file_path)
        # elif file_path.endswith('.parquet'):
        #     return pd.read_parquet(file_path)
        # else:
        #     raise ValueError(f"Unsupported file type: {file_path}")

        raise NotImplementedError(
            "Implement this method with your Dataset model. "
            "See comments for example implementation."
        )

    def get_file_path(self, dataset_id: int) -> str:
        """Get file path for dataset."""
        # from api.models import Dataset
        # dataset = Dataset.objects.using(self.database).get(id=dataset_id)
        # return dataset.file_path

        raise NotImplementedError("Implement with your Dataset model")

    def get_metadata(self, dataset_id: int) -> Dict[str, Any]:
        """Get dataset metadata."""
        # from api.models import Dataset
        # dataset = Dataset.objects.using(self.database).get(id=dataset_id)
        # return json.loads(dataset.metadata_json) if dataset.metadata_json else {}

        raise NotImplementedError("Implement with your Dataset model")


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

def create_node_dl_client(
    training_session,
    model,
    trainloader,
    valloader,
    testloader,
    model_config: Dict[str, Any],
    client_id: str,
    dataset_name: str,
    device: str = "cpu",
):
    """
    Factory function to create DLFlowerClient with Django adapters.

    Usage in MediNet-Node:
        from api.models import TrainingSession
        from api.federated.adapters import create_node_dl_client

        session = TrainingSession.objects.create(...)
        model = build_model_from_json(config)
        trainloader, valloader, testloader = create_dataloaders(...)

        client = create_node_dl_client(
            training_session=session,
            model=model,
            trainloader=trainloader,
            valloader=valloader,
            testloader=testloader,
            model_config=config,
            client_id=client_id,
            dataset_name=dataset_name,
        )

        # Start Flower client
        fl.client.start_numpy_client(server_address=server, client=client)
    """
    from medinet_core.client import DLFlowerClient

    # Create adapter
    metrics = DjangoNodeMetricsCollector(training_session)

    # Create client
    return DLFlowerClient(
        net=model,
        trainloader=trainloader,
        valloader=valloader,
        testloader=testloader,
        model_config=model_config,
        metrics_collector=metrics,
        client_id=client_id,
        dataset_name=dataset_name,
        device=device,
    )


def create_node_ml_client(
    training_session,
    algorithm_instance,
    validation_data,
    model_config: Dict[str, Any],
    client_id: str,
    dataset_name: str,
):
    """
    Factory function to create MLFlowerClient with Django adapters.

    Usage in MediNet-Node:
        from api.models import TrainingSession
        from api.federated.adapters import create_node_ml_client
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        session = TrainingSession.objects.create(...)
        algorithm = FedSVMAlgorithm(X_train, y_train, config)

        client = create_node_ml_client(
            training_session=session,
            algorithm_instance=algorithm,
            validation_data=(X_val, y_val),
            model_config=config,
            client_id=client_id,
            dataset_name=dataset_name,
        )

        # Start Flower client
        fl.client.start_numpy_client(server_address=server, client=client)
    """
    from medinet_core.client import MLFlowerClient

    # Create adapter
    metrics = DjangoNodeMetricsCollector(training_session)

    # Create client
    return MLFlowerClient(
        algorithm_instance=algorithm_instance,
        validation_data=validation_data,
        model_config=model_config,
        metrics_collector=metrics,
        client_id=client_id,
        dataset_name=dataset_name,
    )
