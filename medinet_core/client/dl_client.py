"""
MediNet Core - Deep Learning Flower Client

Cliente Flower para entrenamiento federado de modelos de deep learning.
Esta versión es independiente de Django - usa inyección de dependencias.
"""

import traceback
from collections import OrderedDict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from flwr.client import NumPyClient

from medinet_core.shared.training import train, test
from medinet_core.shared.interfaces.metrics import MetricsCollector, RoundMetrics, ClientInfo


def set_parameters(net: nn.Module, parameters: List[np.ndarray]) -> None:
    """
    Set the model parameters.

    Args:
        net: The PyTorch model
        parameters: List of numpy arrays with parameter values
    """
    keys = list(net.state_dict().keys())

    # Handle parameter count mismatch
    if len(keys) != len(parameters):
        min_len = min(len(keys), len(parameters))
        keys = keys[:min_len]
        parameters = parameters[:min_len]

    # Create new state dict
    state_dict = OrderedDict()
    for key, param in zip(keys, parameters):
        state_dict[key] = torch.Tensor(param)

    # Load with strict=False to be permissive
    net.load_state_dict(state_dict, strict=False)


def get_parameters(net: nn.Module) -> List[np.ndarray]:
    """
    Get the model parameters.

    Args:
        net: The PyTorch model

    Returns:
        List of numpy arrays with parameter values
    """
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


class DLFlowerClient(NumPyClient):
    """
    Deep Learning Flower Client for federated training.

    This client handles PyTorch model training in a federated setting.
    Django dependencies are replaced with injected MetricsCollector.
    """

    def __init__(
        self,
        net: nn.Module,
        trainloader,
        valloader,
        testloader,
        model_config: Dict[str, Any],
        metrics_collector: MetricsCollector,
        client_id: str,
        dataset_name: str,
        device: str = "cpu",
        partition_id: int = 0,
    ):
        """
        Initialize the Flower client.

        Args:
            net: PyTorch model
            trainloader: Training data loader
            valloader: Validation data loader
            testloader: Test data loader
            model_config: Model configuration dictionary
            metrics_collector: MetricsCollector for recording progress
            client_id: Unique client identifier
            dataset_name: Name of the dataset being used
            device: Device to train on ('cpu' or 'cuda')
            partition_id: Data partition ID for this client
        """
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.testloader = testloader
        self.model_config = model_config
        self.metrics_collector = metrics_collector
        self.client_id = client_id
        self.dataset_name = dataset_name
        self.device = device
        self.partition_id = partition_id

        # Metrics from last training round
        self.accuracy: Optional[float] = None
        self.loss: Optional[float] = None
        self.precision: Optional[float] = None
        self.recall: Optional[float] = None
        self.f1: Optional[float] = None

        # Round counter
        self._round_counter = 0

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """
        Get the model parameters.

        Args:
            config: Configuration from server

        Returns:
            List of model parameters as numpy arrays
        """
        return get_parameters(self.net)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Train the model.

        Args:
            parameters: Model parameters from server
            config: Training configuration from server

        Returns:
            Tuple of (updated parameters, num samples, metrics dict)
        """
        try:
            # Update round counter
            self._round_counter += 1
            current_round = self._round_counter

            # Set parameters from server
            set_parameters(self.net, parameters)

            # Merge Flower config with model config
            complete_config = self.model_config.copy()
            if config:
                complete_config.update(config)

            # Train the model
            train_results = train(
                self.net,
                self.trainloader,
                complete_config,
                self.partition_id,
                self.device,
            )
            self.loss, self.accuracy, self.precision, self.recall, self.f1 = train_results

            # Create metrics objects
            round_metrics = RoundMetrics(
                round_num=current_round,
                accuracy=float(self.accuracy),
                loss=float(self.loss),
                extra_metrics={
                    "precision": float(self.precision),
                    "recall": float(self.recall),
                    "f1": float(self.f1),
                },
            )

            client_info = ClientInfo(
                client_id=self.client_id,
                status="success",
                num_samples=len(self.trainloader.dataset) if self.trainloader else 0,
                metrics={
                    "accuracy": float(self.accuracy),
                    "loss": float(self.loss),
                    "precision": float(self.precision),
                    "recall": float(self.recall),
                    "f1": float(self.f1),
                },
            )

            # Report to metrics collector
            self.metrics_collector.on_client_update(client_info, current_round)

            # Prepare metrics for Flower
            metrics = {
                "accuracy": float(self.accuracy),
                "loss": float(self.loss),
                "precision": float(self.precision),
                "recall": float(self.recall),
                "f1": float(self.f1),
                "client_name": f"Client_{self.partition_id}",
                "client_id": self.client_id,
                "dataset_name": self.dataset_name,
                "train_samples": len(self.trainloader.dataset) if self.trainloader else 0,
            }

            # Get number of examples (avoid division by zero)
            num_examples = max(len(self.trainloader), 1)

            return get_parameters(self.net), num_examples, metrics

        except Exception as e:
            # Report failure
            self.metrics_collector.on_training_failed(
                str(e),
                traceback.format_exc(),
            )
            return parameters, 0, {}

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[float, int, Dict[str, float]]:
        """
        Evaluate the model.

        Args:
            parameters: Model parameters to evaluate
            config: Evaluation configuration

        Returns:
            Tuple of (loss, num samples, metrics dict)
        """
        set_parameters(self.net, parameters)

        loss, accuracy = test(self.net, self.valloader, self.device)

        return float(loss), len(self.valloader), {
            "accuracy": float(accuracy),
            "loss": float(loss),
        }
