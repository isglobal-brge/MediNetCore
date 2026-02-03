"""
MediNet Core - FedSVM Algorithm

Federated Support Vector Machine with optimized multiple deltas
for privacy-preserving federated learning.

Reference: Support Vector Federation paper
"""

from typing import List, Tuple, Dict, Any

import numpy as np
import torch

from medinet_core.shared.algorithms.base import FederatedMLAlgorithm
from medinet_core.shared.algorithms.fedsvm_core import FedSVMClientOptMD, evaluate_fedsvm


class FedSVMAlgorithm(FederatedMLAlgorithm):
    """
    Federated Support Vector Machine with Optimized Multiple Deltas.

    This implementation uses the FedSVMClientOptMD class which provides:
    - Privacy preservation through delta perturbations
    - Support for RBF and polynomial kernels
    - Optimized delta computation for better accuracy

    Configuration:
        training:
            ml_method: 'fedsvm'
            C: float (regularization parameter, default: 2.0)
            kernel_config:
                kernel: 'linear' | 'rbf' | 'poly'
                gamma: float (for RBF/poly, default: 0.1)
                degree: int (for poly, default: 3)
            client_eps: float (convergence threshold, default: 1e-4)
            device: 'cpu' | 'cuda' (default: 'cpu')
    """

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: Dict[str, Any],
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ):
        """
        Initialize FedSVM algorithm.

        Args:
            X_train: Training features
            y_train: Training labels (binary: -1 or 1, or 0 or 1)
            config: Model configuration dictionary
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        """
        super().__init__(X_train, y_train, config, X_val, y_val)

        # Extract FedSVM-specific configuration
        training_config = config.get("training", {})

        # Get dataset characteristics from metadata
        model_config = config.get("model", config)
        metadata = model_config.get("metadata", {})
        target_info = metadata.get("target_info", {})
        dataset_chars = target_info.get("dataset_characteristics", {})

        # Intelligent defaults based on dataset characteristics
        n_samples = dataset_chars.get("n_samples", 1000)
        n_features = dataset_chars.get("n_features", 10)

        # SVM-specific heuristics based on dataset
        if n_features > 1000:
            default_kernel = "linear"
            default_C = 1.0
            default_gamma = "scale"
        elif n_samples < 1000:
            default_kernel = "rbf"
            default_C = 1.0
            default_gamma = "scale"
        elif n_samples > 100000:
            default_kernel = "linear"
            default_C = 1.0
            default_gamma = "scale"
        else:
            default_kernel = "rbf"
            default_C = 2.0
            default_gamma = 0.1

        # Use explicit config if provided, otherwise use intelligent defaults
        self.kernel_config = training_config.get(
            "kernel_config",
            {
                "kernel": default_kernel,
                "gamma": default_gamma if default_gamma == "scale" else default_gamma,
            },
        )

        self.C = training_config.get("C", default_C)
        self.client_eps = training_config.get("client_eps", 1e-4)
        self.device = training_config.get("device", "cpu")

        # Validate kernel configuration
        valid_kernels = ["linear", "rbf", "poly"]
        kernel_type = self.kernel_config.get("kernel", "rbf")

        if kernel_type not in valid_kernels:
            raise ValueError(
                f"Invalid kernel '{kernel_type}'. Must be one of: {valid_kernels}"
            )

        print(f"[INIT] Initializing FedSVM algorithm:")
        print(f"   Kernel: {kernel_type}")
        print(f"   C (regularization): {self.C}")
        print(f"   Client epsilon: {self.client_eps}")
        print(f"   Device: {self.device}")
        print(f"   Training samples: {len(X_train)}")

        # Initialize FedSVM client
        self.client = FedSVMClientOptMD(
            client_no=0,
            X=X_train,
            y=y_train,
            rff=None,
            client_eps=self.client_eps,
            C=self.C,
            kernel=self.kernel_config,
            device=self.device,
        )

        print(f"[OK] FedSVM client initialized successfully")

    def fit(
        self, parameters: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """
        Execute one FedSVM training round.

        Args:
            parameters: [svs_array, labels_array] from server

        Returns:
            Tuple of (serialized_svs, metrics_dict)
        """
        print(f"\n{'-'*60}")
        print(f"[FEDSVM] fit() started")
        print(f"{'-'*60}")

        # 1. Deserialize and receive support vectors from server
        if parameters and len(parameters) >= 2 and parameters[0].size > 0:
            svs_clients, labels_clients = self._deserialize_svs(parameters)
            num_received_svs = sum(len(svs) for svs in svs_clients)
            print(f"[RECV] Received {num_received_svs} support vectors from server")
            self.client.receive_svs(svs_clients, labels_clients)
        else:
            print(f"[FEDSVM] No support vectors received (first round)")

        # 2. Generate perturbed support vectors
        svs_delta, labels = self.client.send_svs()
        num_svs_to_send = len(svs_delta)

        # 3. Serialize support vectors
        parameters_out = self._serialize_svs(svs_delta, labels)

        # 4. Compute metrics on validation data
        if self.X_val is not None and self.y_val is not None:
            y_pred = self.client.predict(self.X_val, rff=None)
            metrics = self._compute_metrics(self.y_val, y_pred)
        else:
            metrics = {
                "loss": 0.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }

        metrics.update(
            {
                "n_support_vectors": len(self.client.svs)
                if self.client.svs is not None
                else 0,
                "n_svs_sent": num_svs_to_send,
                "round_type": "training",
            }
        )

        print(f"{'-'*60}")
        print(f"[FEDSVM] fit() completed successfully")
        print(f"{'-'*60}\n")

        return parameters_out, metrics

    def evaluate(
        self, parameters: List[np.ndarray], X_val: np.ndarray, y_val: np.ndarray
    ) -> Tuple[float, float]:
        """Evaluate FedSVM model on validation data."""
        if parameters and len(parameters) >= 2 and parameters[0].size > 0:
            svs_clients, labels_clients = self._deserialize_svs(parameters)
            self.client.receive_svs(svs_clients, labels_clients)

        y_pred = self.client.predict(X_val, rff=None)
        metrics = self._compute_metrics(y_val, y_pred)

        return metrics["loss"], metrics["accuracy"]

    def get_parameters(self) -> List[np.ndarray]:
        """Get current SVM parameters (support vectors)."""
        if self.client.svs is None or len(self.client.svs) == 0:
            return [np.array([]), np.array([])]

        svs_array = self.client.svs.cpu().numpy()
        labels_array = self.client.svs_labels

        return [svs_array, labels_array]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Set SVM parameters (support vectors)."""
        if not parameters or len(parameters) < 2:
            return

        svs_clients, labels_clients = self._deserialize_svs(parameters)
        if svs_clients:
            self.client.receive_svs(svs_clients, labels_clients)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels using trained FedSVM model."""
        return self.client.predict(X, rff=None)

    # ==================== Helper Methods ====================

    def _serialize_svs(
        self, svs_deltas: List[Tuple[str, torch.Tensor]], labels: np.ndarray
    ) -> List[np.ndarray]:
        """Convert support vectors with deltas to numpy arrays."""
        if not svs_deltas:
            return [np.array([]), np.array([]), np.array([])]

        svs_list = []
        shas_list = []

        for sha_key, sv_tensor in svs_deltas:
            if torch.is_tensor(sv_tensor):
                sv_numpy = sv_tensor.cpu().numpy()
            else:
                sv_numpy = sv_tensor
            svs_list.append(sv_numpy)
            shas_list.append(hash(sha_key) % (2**31))

        svs_array = (
            np.stack(svs_list, axis=0).astype(np.float32) if svs_list else np.array([])
        )
        labels_array = (
            np.array(labels, dtype=np.float32) if len(labels) > 0 else np.array([])
        )
        shas_array = (
            np.array(shas_list, dtype=np.float32) if shas_list else np.array([])
        )

        return [svs_array, labels_array, shas_array]

    def _deserialize_svs(
        self, parameters: List[np.ndarray]
    ) -> Tuple[List[List[Tuple[str, torch.Tensor]]], List[torch.Tensor]]:
        """Convert numpy arrays back to support vector format."""
        if len(parameters) < 2:
            return [], []

        svs_array = parameters[0]
        labels_array = parameters[1]

        if svs_array.size == 0 or labels_array.size == 0:
            return [], []

        client_svs = []
        for i, sv in enumerate(svs_array):
            sha_key = f"received_sv_{i}"
            sv_tensor = torch.tensor(sv, dtype=torch.float32, device=self.device)
            client_svs.append((sha_key, sv_tensor))

        svs_clients = [client_svs]
        labels_clients = [
            torch.tensor(labels_array, dtype=torch.float32, device=self.device)
        ]

        return svs_clients, labels_clients

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        metrics = evaluate_fedsvm(y_true, y_pred)
        metrics["loss"] = 1.0 - metrics["accuracy"]
        return metrics

    def get_model_info(self) -> Dict[str, Any]:
        """Get FedSVM model information."""
        info = super().get_model_info()
        info.update(
            {
                "kernel": self.kernel_config.get("kernel", "unknown"),
                "C": self.C,
                "n_support_vectors": len(self.client.svs)
                if self.client.svs is not None
                else 0,
                "client_epsilon": self.client_eps,
            }
        )
        return info
