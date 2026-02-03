"""
MediNet Core - Generic ML Flower Client

Cliente Flower genérico para algoritmos de machine learning federado.
Usa el patrón Strategy para delegar la lógica específica del algoritmo.
Esta versión es independiente de Django - usa inyección de dependencias.
"""

import traceback
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
from flwr.client import NumPyClient

from medinet_core.shared.algorithms.base import FederatedMLAlgorithm
from medinet_core.shared.interfaces.metrics import MetricsCollector, RoundMetrics, ClientInfo


class MLFlowerClient(NumPyClient):
    """
    Generic ML client for Flower federated learning.

    This client delegates all algorithm-specific operations to a
    FederatedMLAlgorithm instance, making it completely algorithm-agnostic.

    Architecture:
        MLFlowerClient (orchestration) → FederatedMLAlgorithm (algorithm logic)

    Supported algorithms:
        - FedSVM (Support Vector Machine)
        - FedDPRF (Differentially Private Random Forest)
        - Future: FedKNN, FedNaiveBayes, etc.
    """

    def __init__(
        self,
        algorithm_instance: FederatedMLAlgorithm,
        validation_data: Tuple[np.ndarray, np.ndarray],
        model_config: Dict[str, Any],
        metrics_collector: MetricsCollector,
        client_id: str,
        dataset_name: str,
        partition_id: int = 0,
    ):
        """
        Initialize generic ML Flower client.

        Args:
            algorithm_instance: Instance of FederatedMLAlgorithm subclass
            validation_data: Tuple of (X_val, y_val) as numpy arrays
            model_config: Full model configuration dictionary
            metrics_collector: MetricsCollector for recording progress
            client_id: Unique client identifier
            dataset_name: Dataset name/ID
            partition_id: Client partition ID (default: 0)
        """
        # Store algorithm instance (Strategy pattern)
        self.algorithm = algorithm_instance

        # Validation data
        self.X_val, self.y_val = validation_data

        # Client metadata
        self.partition_id = partition_id
        self.client_id = client_id
        self.dataset_name = dataset_name

        # Configuration and tracking
        self.model_config = model_config
        self.metrics_collector = metrics_collector

        # Round counter
        self._round_counter = 0

        # Log initialization
        algo_info = self.algorithm.get_model_info()
        print(f"\n{'='*60}")
        print(f"[INFO] MLFlowerClient Initialized")
        print(f"{'='*60}")
        print(f"   Algorithm: {algo_info['algorithm']}")
        print(f"   Partition ID: {partition_id}")
        print(f"   Training samples: {algo_info['n_train_samples']}")
        print(f"   Validation samples: {len(self.X_val)}")
        print(f"   Features: {algo_info['n_features']}")
        print(f"{'='*60}\n")

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """
        Get model parameters (delegates to algorithm).

        Args:
            config: Configuration dictionary from server

        Returns:
            List of numpy arrays representing model state
        """
        return self.algorithm.get_parameters()

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Train model for one federated round (delegates to algorithm).

        Args:
            parameters: Model parameters from server
            config: Training configuration from server

        Returns:
            Tuple of (updated_parameters, num_examples, metrics_dict)
        """
        try:
            # Update round counter
            self._round_counter += 1
            current_round = self._round_counter

            print(f"\n{'='*70}")
            print(f"[ML CLIENT] fit() - Round {current_round}")
            print(f"{'='*70}")

            # Check convergence flag from server
            converged = config.get("converged", 0)

            if converged:
                print(f"🏁 CONVERGENCE DETECTED - skipping training")

                # Return current parameters without training
                current_params = self.algorithm.get_parameters()
                num_examples = max(len(self.algorithm.X_train), 1)

                convergence_metrics = {
                    "converged": True,
                    "client_name": f"ML_Client_{self.partition_id}",
                    "client_id": self.client_id,
                    "dataset_name": self.dataset_name,
                    "train_samples": len(self.algorithm.X_train),
                    "algorithm": type(self.algorithm).__name__,
                    "message": "Training converged - no-op round",
                }

                return current_params, num_examples, convergence_metrics

            # Normal training: delegate to algorithm
            updated_params, metrics = self.algorithm.fit(parameters)

            # Create metrics objects for collector
            round_metrics = RoundMetrics(
                round_num=current_round,
                accuracy=float(metrics.get("accuracy", 0.0)),
                loss=float(metrics.get("loss", 0.0)),
                extra_metrics={
                    "precision": float(metrics.get("precision", 0.0)),
                    "recall": float(metrics.get("recall", 0.0)),
                    "f1": float(metrics.get("f1", 0.0)),
                },
            )

            client_info = ClientInfo(
                client_id=self.client_id,
                status="success",
                num_samples=len(self.algorithm.X_train),
                metrics=metrics,
            )

            # Report to metrics collector
            self.metrics_collector.on_client_update(client_info, current_round)

            # Prepare full metrics for Flower server
            full_metrics = {
                **metrics,
                "client_name": f"ML_Client_{self.partition_id}",
                "client_id": self.client_id,
                "dataset_name": self.dataset_name,
                "train_samples": len(self.algorithm.X_train),
                "algorithm": type(self.algorithm).__name__,
            }

            # Log summary
            print(f"   Accuracy:  {metrics.get('accuracy', 0):.4f}")
            print(f"   Loss:      {metrics.get('loss', 0):.4f}")
            print(f"{'='*70}\n")

            num_examples = max(len(self.algorithm.X_train), 1)

            return updated_params, num_examples, full_metrics

        except Exception as e:
            print(f"[ERROR] Error in ML fit: {e}")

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
        Evaluate model on validation data (delegates to algorithm).

        Args:
            parameters: Model parameters from server
            config: Evaluation configuration from server

        Returns:
            Tuple of (loss, num_examples, metrics_dict)
        """
        try:
            # Delegate to algorithm
            loss, accuracy = self.algorithm.evaluate(
                parameters,
                self.X_val,
                self.y_val,
            )

            metrics = {
                "accuracy": float(accuracy),
                "loss": float(loss),
            }

            return float(loss), len(self.X_val), metrics

        except Exception as e:
            print(f"[ERROR] Error in ML evaluate: {e}")
            return 0.0, len(self.X_val), {"accuracy": 0.0, "loss": 0.0}
