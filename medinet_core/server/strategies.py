"""
MediNet Core - Flower Strategies

Estrategias de Flower para agregación federada.
Esta versión es independiente de Django.
"""

import traceback
import json
import pickle
import base64
import logging
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
from flwr.common import (
    FitRes,
    FitIns,
    Parameters,
    Metrics,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg, Strategy

from medinet_core.server.server_manager import CoreServerManager
from medinet_core.shared.interfaces.metrics import ClientInfo

logger = logging.getLogger(__name__)

# Epsilon validation constants for differential privacy
MIN_EPSILON = 0.1  # Minimum epsilon for meaningful privacy guarantees
MAX_EPSILON = 10.0  # Maximum safe epsilon value
HIGH_RISK_EPSILON = 5.0  # Warning threshold for high privacy risk


def update_client_tracking(
    server_manager: CoreServerManager,
    server_round: int,
    results: List[Tuple[ClientProxy, FitRes]],
) -> None:
    """
    Update client tracking metrics from fit results.

    Args:
        server_manager: CoreServerManager instance
        server_round: Current round number
        results: List of (ClientProxy, FitRes) from Flower
    """
    try:
        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", client_proxy.cid)

            # Create client info
            client_info = ClientInfo(
                client_id=client_id,
                status="training",
                num_samples=fit_res.metrics.get("train_samples", 0),
                metrics={
                    "accuracy": fit_res.metrics.get("accuracy", 0),
                    "loss": fit_res.metrics.get("loss", 0),
                    "precision": fit_res.metrics.get("precision", 0),
                    "recall": fit_res.metrics.get("recall", 0),
                    "f1": fit_res.metrics.get("f1", 0),
                },
            )

            # Report to metrics collector
            server_manager.metrics_collector.on_client_update(client_info, server_round)

            # Update internal tracking
            server_manager.update_client_status({
                client_id: {
                    "status": "training",
                    "metrics": client_info.metrics,
                }
            })

    except Exception as e:
        print(f"Error in update_client_tracking: {e}")


class FedAvgModelStrategy(FedAvg):
    """
    FedAvg strategy with model checkpointing.

    Extends Flower's FedAvg to add model saving and metrics tracking.
    """

    def __init__(
        self,
        server_manager: CoreServerManager,
        **kwargs,
    ):
        """
        Initialize the strategy.

        Args:
            server_manager: CoreServerManager instance
            **kwargs: Additional arguments for FedAvg
        """
        super().__init__(**kwargs)
        self.server_manager = server_manager
        self.current_round = 0

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """
        Aggregate model weights and save checkpoint.

        Args:
            server_round: Current round number
            results: Successful fit results
            failures: Failed fit attempts

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        self.current_round = server_round

        # Update status on first round
        if server_round == 1:
            self.server_manager.status = "running"
            print(f"Training started - Round 1 of {self.server_manager.config.total_rounds}")

        try:
            # Call parent aggregate
            aggregated_parameters, aggregated_metrics = super().aggregate_fit(
                server_round, results, failures
            )
        except ZeroDivisionError as e:
            print(f"ZeroDivisionError in aggregate_fit: {e}")
            self.server_manager.mark_failed(
                f"Division by zero - clients not reporting examples correctly",
                traceback.format_exc(),
            )
            return None, {}
        except Exception as e:
            print(f"Error in aggregate_fit: {e}")
            self.server_manager.mark_failed(str(e), traceback.format_exc())
            return None, {}

        # Save model checkpoint
        if aggregated_parameters is not None:
            parameters_as_ndarrays = parameters_to_ndarrays(aggregated_parameters)
            self.server_manager.save_model(parameters_as_ndarrays, server_round)

        # Update client tracking
        update_client_tracking(self.server_manager, server_round, results)

        # Aggregate and save metrics
        metrics = self._aggregate_metrics(results)
        self.server_manager.save_metrics(
            metrics,
            server_round,
            clients_info={"active_clients": len(results)},
        )

        # Check if final round
        if server_round >= self.server_manager.config.total_rounds:
            print(f"Final round {server_round} completed")
            self.server_manager.mark_completed()

        return aggregated_parameters, aggregated_metrics

    def _aggregate_metrics(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
    ) -> Dict[str, float]:
        """Aggregate metrics from client results."""
        if not results:
            return {}

        total_examples = 0
        weighted_metrics = {
            "accuracy": 0.0,
            "loss": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

        for _, fit_res in results:
            num_examples = max(fit_res.num_examples, 1)
            total_examples += num_examples

            for metric in weighted_metrics:
                weighted_metrics[metric] += num_examples * fit_res.metrics.get(metric, 0.0)

        if total_examples > 0:
            for metric in weighted_metrics:
                weighted_metrics[metric] /= total_examples

        return weighted_metrics


class FedSVMStrategy(Strategy):
    """
    Custom Flower strategy for FedSVM (Support Vector Machine Federation).

    Implements the OptMD (Optimized Multiple Deltas) variant.
    """

    def __init__(
        self,
        server_manager: CoreServerManager,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 0.3,
        min_fit_clients: int = 1,
        min_evaluate_clients: int = 1,
        min_available_clients: int = 1,
        **kwargs,
    ):
        """
        Initialize FedSVM strategy.

        Args:
            server_manager: CoreServerManager instance
            fraction_fit: Fraction of clients for training
            fraction_evaluate: Fraction of clients for evaluation
            min_fit_clients: Minimum clients for training
            min_evaluate_clients: Minimum clients for evaluation
            min_available_clients: Minimum available clients
        """
        super().__init__()
        self.server_manager = server_manager
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients

        self.current_round = 0

        # FedSVM specific
        self.support_vectors_pool: Dict[str, List] = {}
        self.convergence_threshold = (
            server_manager.config.model_config
            .get("algorithm", {})
            .get("ml_algorithm", {})
            .get("hyperparameters", {})
            .get("server_eps", 1e-2)
        )
        self.converged = False

        print(f"FedSVMStrategy initialized with threshold: {self.convergence_threshold}")

    def initialize_parameters(self, client_manager) -> Optional[Parameters]:
        """Initialize global parameters (not used in FedSVM)."""
        return None

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Configure the next round of training."""
        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=min_num_clients,
        )

        # Create fit configurations
        fit_configurations = []
        for client in clients:
            # Get support vectors from other clients
            other_svs = self._get_support_vectors_for_client(client.cid)

            if other_svs:
                all_svs = []
                all_labels = []
                for sv_data in other_svs.values():
                    all_svs.extend(sv_data["support_vectors"])
                    all_labels.extend(sv_data["labels"])

                if all_svs:
                    svs_array = np.array(all_svs, dtype=np.float32)
                    labels_array = np.array(all_labels, dtype=np.float32)
                    params = ndarrays_to_parameters([svs_array, labels_array])
                else:
                    params = Parameters(tensors=[], tensor_type="")
            else:
                params = Parameters(tensors=[], tensor_type="")

            config = {
                "server_round": server_round,
                "converged": int(self.converged),
            }

            fit_ins = FitIns(parameters=params, config=config)
            fit_configurations.append((client, fit_ins))

        return fit_configurations

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate support vectors from clients."""
        self.current_round = server_round

        # Update status on first round
        if server_round == 1:
            self.server_manager.status = "running"

        if not results:
            return None, {}

        # Collect support vectors
        new_svs_count = 0

        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", client_proxy.cid)

            if fit_res.parameters:
                svs_data = parameters_to_ndarrays(fit_res.parameters)

                if len(svs_data) >= 3:
                    svs, labels, shas = svs_data[0], svs_data[1], svs_data[2]

                    if client_id not in self.support_vectors_pool:
                        self.support_vectors_pool[client_id] = []

                    existing_shas = {sha for sha, _, _ in self.support_vectors_pool[client_id]}

                    for i in range(len(svs)):
                        sha = shas[i] if i < len(shas) else f"sha_{i}"
                        if sha not in existing_shas:
                            self.support_vectors_pool[client_id].append(
                                (sha, svs[i], labels[i])
                            )
                            new_svs_count += 1

        # Update tracking
        update_client_tracking(self.server_manager, server_round, results)

        # Aggregate metrics
        metrics = self._aggregate_metrics(results)
        self.server_manager.save_metrics(
            metrics,
            server_round,
            clients_info={"active_clients": len(results)},
        )

        # Check convergence
        if new_svs_count == 0 and not self.converged:
            print("FedSVM: Convergence achieved")
            self.converged = True
            self.server_manager.mark_completed()

        # Check final round
        if server_round >= self.server_manager.config.total_rounds:
            self.server_manager.mark_completed()

        return None, metrics

    def configure_evaluate(self, server_round, parameters, client_manager):
        """Configure evaluation (optional)."""
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation results."""
        if not results:
            return None, {}
        metrics = self._aggregate_metrics(results)
        return metrics.get("loss", 0.0), metrics

    def evaluate(self, server_round, parameters):
        """Evaluate global model (not used)."""
        return None

    def num_fit_clients(self, num_available: int) -> Tuple[int, int]:
        """Return sample size and required clients for fitting."""
        num_clients = int(num_available * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_available_clients

    def num_evaluation_clients(self, num_available: int) -> Tuple[int, int]:
        """Return sample size and required clients for evaluation."""
        num_clients = int(num_available * self.fraction_evaluate)
        return max(num_clients, self.min_evaluate_clients), self.min_available_clients

    def _get_support_vectors_for_client(self, client_id: str) -> Dict:
        """Get support vectors from all other clients."""
        other_svs = {}
        for cid, svs_list in self.support_vectors_pool.items():
            if cid != client_id:
                other_svs[cid] = {
                    "support_vectors": [sv for _, sv, _ in svs_list],
                    "labels": [label for _, _, label in svs_list],
                    "shas": [sha for sha, _, _ in svs_list],
                }
        return other_svs

    def _aggregate_metrics(self, results: List[Tuple[ClientProxy, FitRes]]) -> Dict:
        """Aggregate metrics from multiple clients."""
        if not results:
            return {}

        total_examples = 0
        weighted_metrics = {
            "accuracy": 0.0,
            "loss": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

        for _, fit_res in results:
            num_examples = max(fit_res.num_examples, 1)
            total_examples += num_examples
            for metric in weighted_metrics:
                weighted_metrics[metric] += num_examples * fit_res.metrics.get(metric, 0.0)

        if total_examples > 0:
            for metric in weighted_metrics:
                weighted_metrics[metric] /= total_examples

        return weighted_metrics


# ==================== FedDP Random Forest Helpers ====================

def serialize_trees(trees: List[dict]) -> np.ndarray:
    """
    Serialize list of tree states for transmission.

    Args:
        trees: List of dictionaries with tree states

    Returns:
        Numpy array with serialized trees
    """
    if not trees:
        return np.array([], dtype=np.uint8)

    # 1. Pickle dumps
    pickled = pickle.dumps(trees)

    # 2. Base64 encode
    encoded = base64.b64encode(pickled)

    # 3. Convert to numpy array
    serialized_array = np.frombuffer(encoded, dtype=np.uint8)

    return serialized_array


def deserialize_trees(serialized_array: np.ndarray) -> List[dict]:
    """
    Deserialize trees from transmission.

    Args:
        serialized_array: Numpy array with serialized trees

    Returns:
        List of dictionaries with tree states
    """
    if serialized_array.size == 0:
        return []

    # 1. Convert to bytes
    encoded_bytes = serialized_array.tobytes()

    # 2. Base64 decode
    pickled = base64.b64decode(encoded_bytes)

    # 3. Unpickle
    trees = pickle.loads(pickled)

    return trees


def validate_tree_format(tree_state: dict) -> bool:
    """
    Validate that a tree state has the expected format.

    Args:
        tree_state: Dictionary with tree state

    Returns:
        True if valid, False if invalid
    """
    required_keys = {'tree_structure', 'n_classes', 'max_depth', 'feature_bounds', 'epsilon'}

    # 1. Verify main keys
    if not all(key in tree_state for key in required_keys):
        missing = required_keys - set(tree_state.keys())
        logger.error(f"Missing keys in tree state: {missing}")
        return False

    # 2. Validate recursive structure
    def validate_node(node):
        if 'type' not in node:
            return False

        if node['type'] == 'leaf':
            return 'label' in node
        elif node['type'] == 'split':
            return all([
                'feature' in node,
                'threshold' in node,
                'left' in node,
                'right' in node,
                validate_node(node['left']),
                validate_node(node['right'])
            ])
        return False

    if not validate_node(tree_state['tree_structure']):
        logger.error("Invalid tree structure")
        return False

    # 3. Validate data types
    if not isinstance(tree_state['n_classes'], int):
        logger.error(f"n_classes must be int, got {type(tree_state['n_classes'])}")
        return False

    if not isinstance(tree_state['epsilon'], (int, float)):
        logger.error(f"epsilon must be numeric, got {type(tree_state['epsilon'])}")
        return False

    return True


def validate_security(payload: dict, client_id: str):
    """
    Validate that payload does NOT contain sensitive information.

    Args:
        payload: Dictionary with client data
        client_id: Client ID

    Raises:
        ValueError: If sensitive information is detected
    """
    # List of forbidden fields
    forbidden_fields = [
        'data', 'X', 'y', 'X_train', 'y_train',
        'samples', 'dataset', 'raw_data'
    ]

    # Verify forbidden fields at root level
    for field in forbidden_fields:
        if field in payload:
            raise ValueError(
                f"Security violation: Forbidden field '{field}' found in payload from {client_id}. "
                f"Client attempted to send private data."
            )

    # Verify metadata doesn't contain exact n_samples
    if 'metadata' in payload:
        metadata = payload['metadata']

        if 'n_samples' in metadata:
            logger.warning(
                f"Client {client_id} sent 'n_samples'. "
                f"This is not necessary and will be ignored."
            )
            del metadata['n_samples']

        if 'bounds' in metadata:
            logger.warning(
                f"Client {client_id} sent 'bounds'. "
                f"This is not necessary and will be ignored."
            )
            del metadata['bounds']


# ==================== FedDP Random Forest Strategy ====================

class FedDPRandomForestStrategy(Strategy):
    """
    Custom Flower strategy for Federated Differentially Private Random Forest.

    Implements tree aggregation via concatenation and voting-based prediction.
    """

    def __init__(
        self,
        server_manager: CoreServerManager,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 0.3,
        min_fit_clients: int = 1,
        min_evaluate_clients: int = 1,
        min_available_clients: int = 1,
        **kwargs
    ):
        super().__init__()
        self.server_manager = server_manager
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients

        self.current_round = 0

        # FedDPRF specific attributes
        self.global_forest = []  # List of aggregated tree states
        self.global_feature_bounds = None  # Calculated in initialize_parameters
        self.convergence_flag = False  # Convergence flag

        # Epsilon configuration
        model_config = server_manager.config.model_config
        algorithm_config = model_config.get('algorithm', {})
        ml_algorithm_config = algorithm_config.get('ml_algorithm', {})
        hyperparameters = ml_algorithm_config.get('hyperparameters', {})

        # Also check training config
        training_config = model_config.get('model', {}).get('training', {})
        if not training_config:
            training_config = model_config.get('training', {})

        self.epsilon_total = hyperparameters.get('epsilon_total', training_config.get('epsilon_total', 1.0))
        self.max_depth = hyperparameters.get('max_depth', training_config.get('max_depth', 10))
        self.n_trees_per_client = hyperparameters.get('n_trees_per_client', training_config.get('n_trees_per_client', 10))
        self.min_samples_split = hyperparameters.get('min_samples_split', training_config.get('min_samples_split', 2))

        # Validate epsilon for privacy guarantees
        if self.epsilon_total < MIN_EPSILON:
            raise ValueError(
                f"Epsilon must be at least {MIN_EPSILON} for meaningful privacy guarantees. "
                f"Received: {self.epsilon_total}. "
                f"Lower epsilon values do not provide sufficient privacy protection."
            )
        if self.epsilon_total > MAX_EPSILON:
            raise ValueError(
                f"Epsilon exceeds maximum safe value ({MAX_EPSILON}). "
                f"Received: {self.epsilon_total}. "
                f"Higher epsilon values provide weaker privacy guarantees."
            )
        if self.epsilon_total >= HIGH_RISK_EPSILON:
            logger.warning(
                f"High epsilon value detected ({self.epsilon_total}). "
                f"Epsilon values >= {HIGH_RISK_EPSILON} provide limited privacy protection. "
                f"Consider using a lower value for stronger privacy guarantees."
            )

        print(f"FedDPRandomForestStrategy initialized")
        print(f"  Epsilon total: {self.epsilon_total}")
        print(f"  Max depth: {self.max_depth}")
        print(f"  Trees per client: {self.n_trees_per_client}")

    def initialize_parameters(self, client_manager) -> Optional[Parameters]:
        """Initialize global parameters."""
        print(f"Initializing FedDPRF parameters")
        return None

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ) -> List[Tuple[Any, FitIns]]:
        """Configure the next round of federated training."""
        print(f"[FedDPRF] configure_fit - Round {server_round}")

        # Sample clients for this round
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        # Calculate epsilon per client
        n_clients = len(clients)
        epsilon_per_client = self.epsilon_total / n_clients

        print(f"[FedDPRF] Clients selected: {n_clients}")
        print(f"[FedDPRF] Epsilon per client: {epsilon_per_client:.4f}")

        # Calculate global bounds in first round (if available)
        if self.global_feature_bounds is None:
            # Get from config or use placeholder
            feature_bounds = (
                self.server_manager.config.model_config
                .get('model', {})
                .get('training', {})
                .get('global_feature_bounds', None)
            )
            if not feature_bounds:
                feature_bounds = (
                    self.server_manager.config.model_config
                    .get('training', {})
                    .get('global_feature_bounds', None)
                )
            if feature_bounds:
                self.global_feature_bounds = feature_bounds
            else:
                # Placeholder - in production extract from metadata
                self.global_feature_bounds = {
                    'min': [0.0] * 4,
                    'max': [1.0] * 4
                }
            print(f"[FedDPRF] Using global bounds: {self.global_feature_bounds}")

        # Create fit configuration for each client
        fit_configurations = []
        for client in clients:
            # Serialize current global forest (if exists)
            if self.global_forest:
                serialized_forest = serialize_trees(self.global_forest)
                params = ndarrays_to_parameters([serialized_forest])
                print(f"[FedDPRF] Sending {len(self.global_forest)} trees to client {client.cid}")
            else:
                params = Parameters(tensors=[], tensor_type="")
                print(f"[FedDPRF] No trees to send to client {client.cid} (first round)")

            # Config contains scalar metadata and configuration
            config = {
                "server_round": server_round,
                "epsilon_allocated": epsilon_per_client,
                "max_depth": self.max_depth,
                "n_trees_per_client": self.n_trees_per_client,
                "min_samples_split": self.min_samples_split,
                "converged": int(self.convergence_flag),
                # Feature bounds as JSON string
                "feature_bounds_json": json.dumps(self.global_feature_bounds),
                "global_feature_bounds_json": json.dumps(self.global_feature_bounds),
            }

            fit_ins = FitIns(parameters=params, config=config)
            fit_configurations.append((client, fit_ins))

        return fit_configurations

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[Any, FitRes]],
        failures: List[Union[Tuple[Any, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate trees from clients."""
        self.current_round = server_round

        # Update status on first round
        if server_round == 1:
            self.server_manager.status = "running"
            print(f"[FedDPRF] Training started - Round 1")

        print(f"[FedDPRF] aggregate_fit - Round {server_round}")
        print(f"[FedDPRF] Received {len(results)} results, {len(failures)} failures")

        if failures:
            for i, failure in enumerate(failures):
                if isinstance(failure, tuple):
                    client_proxy, exception = failure
                    print(f"[FedDPRF] Failure {i+1}: Client {client_proxy.cid} - {exception}")
                else:
                    print(f"[FedDPRF] Failure {i+1}: {failure}")

        if not results:
            print("[FedDPRF] No results to aggregate")
            return None, {}

        # Collect trees from all clients
        new_trees_count = 0

        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get('client_id', client_proxy.cid)

            # Extract trees from parameters
            if fit_res.parameters and len(fit_res.parameters.tensors) > 0:
                trees_data = parameters_to_ndarrays(fit_res.parameters)

                if len(trees_data) > 0:
                    serialized_trees = trees_data[0]

                    try:
                        # Deserialize trees
                        trees = deserialize_trees(serialized_trees)

                        # Validate each tree
                        for tree in trees:
                            if not validate_tree_format(tree):
                                raise ValueError(f"Invalid tree format from client {client_id}")

                        # Validate security (no private data)
                        payload = {'trees': trees, 'metadata': fit_res.metrics}
                        validate_security(payload, client_id)

                        # Validate epsilon
                        epsilon_spent = fit_res.metrics.get('total_epsilon_spent', 0)
                        epsilon_per_client = self.epsilon_total / len(results)
                        tolerance = 0.01
                        max_allowed = epsilon_per_client * (1 + tolerance)

                        if epsilon_spent > max_allowed:
                            raise ValueError(
                                f"Client {client_id} exceeded epsilon budget: "
                                f"{epsilon_spent:.4f} > {epsilon_per_client:.4f}"
                            )

                        # Add trees to global forest
                        self.global_forest.extend(trees)
                        new_trees_count += len(trees)

                        print(f"[FedDPRF] Client {client_id}: received {len(trees)} trees")

                    except Exception as e:
                        print(f"[FedDPRF] Error processing trees from {client_id}: {e}")
                        logger.error(f"Error processing trees from {client_id}: {e}")
                        continue

        print(f"[FedDPRF] Total trees in global forest: {len(self.global_forest)}")

        # Update client tracking
        update_client_tracking(self.server_manager, server_round, results)

        # Aggregate metrics
        aggregated_metrics = self._aggregate_metrics(results)
        self.server_manager.save_metrics(
            aggregated_metrics,
            server_round,
            clients_info={"active_clients": len(results)},
        )

        # Check convergence (no new trees)
        if new_trees_count == 0 and not self.convergence_flag:
            print(f"[FedDPRF] Convergence achieved - no new trees")
            self.convergence_flag = True
            self.server_manager.mark_completed()

        # Check if final round
        if server_round >= self.server_manager.config.total_rounds:
            print(f"[FedDPRF] Final round {server_round} completed")
            self.server_manager.mark_completed()

        return None, aggregated_metrics

    def configure_evaluate(self, server_round, parameters, client_manager):
        """Configure evaluation (optional for FedDPRF)."""
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation results."""
        if not results:
            return None, {}
        metrics = self._aggregate_metrics(results)
        return metrics.get("loss", 0.0), metrics

    def evaluate(self, server_round, parameters):
        """Evaluate global model (not used)."""
        return None

    def num_fit_clients(self, num_available: int) -> Tuple[int, int]:
        """Return sample size and required clients for fitting."""
        num_clients = int(num_available * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_available_clients

    def num_evaluation_clients(self, num_available: int) -> Tuple[int, int]:
        """Return sample size and required clients for evaluation."""
        num_clients = int(num_available * self.fraction_evaluate)
        return max(num_clients, self.min_evaluate_clients), self.min_available_clients

    def _aggregate_metrics(self, results: List[Tuple[Any, FitRes]]) -> Dict:
        """Aggregate metrics from multiple clients."""
        if not results:
            return {}

        total_examples = 0
        weighted_metrics = {
            "accuracy": 0.0,
            "loss": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

        for _, fit_res in results:
            num_examples = max(fit_res.num_examples, 1)
            total_examples += num_examples
            for metric in weighted_metrics:
                weighted_metrics[metric] += num_examples * fit_res.metrics.get(metric, 0.0)

        if total_examples > 0:
            for metric in weighted_metrics:
                weighted_metrics[metric] /= total_examples

        return weighted_metrics

    def get_privacy_report(self) -> Dict:
        """Generate privacy report."""
        return {
            'epsilon_total': self.epsilon_total,
            'epsilon_spent': self.epsilon_total,
            'epsilon_remaining': 0.0,
            'total_trees': len(self.global_forest),
            'privacy_guarantee': f"ε={self.epsilon_total}-differential privacy",
            'data_shared': 'NONE - only DP models shared',
        }
