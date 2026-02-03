"""
MediNet Core - FedDP Random Forest Algorithm

Federated Differentially Private Random Forest for
privacy-preserving federated learning.

Reference: DP Random Forest paper
"""

import base64
import pickle
import warnings
from typing import List, Tuple, Dict, Any, Optional

import numpy as np

from medinet_core.shared.algorithms.base import FederatedMLAlgorithm
from medinet_core.shared.algorithms.dp_tree_core import SecureDPTree, check_random_state_secure
from medinet_core.shared.algorithms.privacy_guards import (
    FeatureBoundsValidator,
    EpsilonValidator,
    compute_data_hash,
)

try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class FedDPRandomForest(FederatedMLAlgorithm):
    """
    Federated Differentially Private Random Forest.

    Each client trains N DP trees locally using random structure and
    PermuteAndFlip mechanism. Trees are serialized and sent to server
    for aggregation into global forest.

    Configuration:
        training:
            ml_method: 'dp_random_forest'
            n_trees_per_client: int (default: 10)
            max_depth: int (default: 10)
            min_samples_split: int (default: 2)
            epsilon_total: float (default: 1.0)
            feature_bounds:
                min: List[float] (per-feature minimums)
                max: List[float] (per-feature maximums)
    """

    # Client-side security constraints
    MIN_EPSILON_ALLOWED = 0.1
    MAX_EPSILON_ALLOWED = 5.0
    DEFAULT_EPSILON = 1.0

    MIN_TREES = 1
    MAX_TREES = 50
    DEFAULT_TREES = 10

    MIN_DEPTH = 1
    MAX_DEPTH = 20
    DEFAULT_DEPTH = 10

    REQUIRE_GLOBAL_BOUNDS = True

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: Dict[str, Any],
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ):
        """
        Initialize FedDP Random Forest algorithm with privacy safeguards.

        Args:
            X_train: Training features
            y_train: Training labels (integer class labels)
            config: Model configuration dictionary
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Raises:
            ValueError: If configuration is invalid or feature_bounds not provided
        """
        super().__init__(X_train, y_train, config, X_val, y_val)

        # Validate and sanitize config
        config = self._validate_and_sanitize_config(config)

        training_config = config.get("training", {})
        privacy_config = config.get("privacy", {})

        # Algorithm configuration
        self.n_trees_per_client = training_config.get(
            "n_trees_per_client", self.DEFAULT_TREES
        )
        self.max_depth = training_config.get("max_depth", self.DEFAULT_DEPTH)
        self.min_samples_split = training_config.get("min_samples_split", 2)
        self.epsilon_total = training_config.get("epsilon_total", self.DEFAULT_EPSILON)

        # Epsilon validation
        EpsilonValidator.validate(
            self.epsilon_total,
            allow_high_risk=privacy_config.get("allow_high_risk_epsilon", False),
        )

        # Feature bounds validation
        self.feature_bounds = training_config.get("feature_bounds")
        if self.feature_bounds is None:
            raise ValueError(
                "feature_bounds must be provided in config.training. "
                "Use server-provided global bounds or DP-protected bounds."
            )

        if "min" not in self.feature_bounds or "max" not in self.feature_bounds:
            raise ValueError("feature_bounds must have 'min' and 'max' keys")

        # Validate global bounds
        global_bounds = training_config.get("global_feature_bounds")
        require_global = privacy_config.get("require_global_bounds", True)

        if global_bounds and require_global:
            print("Validating feature bounds against server global bounds...")
            FeatureBoundsValidator.validate_global_bounds(
                local_bounds=self.feature_bounds, global_bounds=global_bounds
            )
            print("Feature bounds validated successfully")

        if len(self.feature_bounds["min"]) != X_train.shape[1]:
            raise ValueError(
                f"feature_bounds['min'] length ({len(self.feature_bounds['min'])}) "
                f"must match n_features ({X_train.shape[1]})"
            )

        # Privacy budget per tree
        self.epsilon_per_tree = self.epsilon_total / self.n_trees_per_client

        # Initialize secure random state
        self.random_state = check_random_state_secure()

        # Store trained trees
        self.trees: List[SecureDPTree] = []

        # Class information
        self.n_classes = len(np.unique(y_train))

        # Store data hash for integrity verification
        self.data_hash = compute_data_hash(X_train)

        print(f"[INIT] Initializing FedDP Random Forest:")
        print(f"   Trees per client: {self.n_trees_per_client}")
        print(f"   Max depth: {self.max_depth}")
        print(f"   Epsilon total: {self.epsilon_total}")
        print(f"   Epsilon per tree: {self.epsilon_per_tree:.4f}")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Features: {X_train.shape[1]}")
        print(f"   Classes: {self.n_classes}")
        print(f"   Data hash: {self.data_hash[:16]}...")

    def fit(
        self, parameters: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """
        Train N DP trees locally.

        Args:
            parameters: [serialized_trees] from server (base64 encoded pickle)

        Returns:
            Tuple of (serialized_trees, metrics_dict)
        """
        print(f"\n{'-'*60}")
        print(f"[FEDDPRF] fit() started")
        print(f"{'-'*60}")

        # 1. Receive trees from server (if provided)
        if parameters and len(parameters) > 0 and parameters[0].size > 0:
            print(f"[FEDDPRF] Deserializing trees from server...")
            received_trees = self._deserialize_trees(parameters[0])
            self.trees = received_trees
            print(f"[RECV] Received {len(received_trees)} trees from server")

        # 2. Train N new DP trees
        print(f"[FEDDPRF] Training {self.n_trees_per_client} new DP trees...")
        new_trees = []

        for i in range(self.n_trees_per_client):
            tree = SecureDPTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                feature_bounds=self.feature_bounds,
                epsilon=self.epsilon_per_tree,
                random_state=self.random_state,
            )

            tree.fit(self.X_train, self.y_train)
            new_trees.append(tree)

            if (i + 1) % 5 == 0 or (i + 1) == self.n_trees_per_client:
                print(f"   Trained {i + 1}/{self.n_trees_per_client} trees")

        # Add new trees to forest
        self.trees.extend(new_trees)
        print(f"[OK] Training complete: {len(new_trees)} new trees trained")
        print(f"   Total trees in forest: {len(self.trees)}")

        # 3. Serialize trees for transmission
        parameters_out = self._serialize_trees(new_trees)

        # 4. Compute metrics on validation data
        if self.X_val is not None and self.y_val is not None:
            y_pred = self.predict(self.X_val)
            metrics = self._compute_metrics(self.y_val, y_pred)
            print(
                f"[FEDDPRF] Validation metrics - Acc: {metrics['accuracy']:.4f} | "
                f"Loss: {metrics['loss']:.4f} | F1: {metrics['f1']:.4f}"
            )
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
                "n_trees_local": len(self.trees),
                "n_trees_sent": len(new_trees),
                "epsilon_per_tree": self.epsilon_per_tree,
                "round_type": "training",
            }
        )

        print(f"{'-'*60}")
        print(f"[FEDDPRF] fit() completed")
        print(f"{'-'*60}\n")

        return parameters_out, metrics

    def evaluate(
        self, parameters: List[np.ndarray], X_val: np.ndarray, y_val: np.ndarray
    ) -> Tuple[float, float]:
        """Evaluate forest on validation data."""
        if parameters and len(parameters) > 0 and parameters[0].size > 0:
            received_trees = self._deserialize_trees(parameters[0])
            self.trees = received_trees

        y_pred = self.predict(X_val)
        metrics = self._compute_metrics(y_val, y_pred)

        return metrics["loss"], metrics["accuracy"]

    def get_parameters(self) -> List[np.ndarray]:
        """Get current forest parameters (all trees)."""
        if not self.trees:
            return [np.array([])]

        return self._serialize_trees(self.trees)

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Set forest parameters (deserialize trees)."""
        if not parameters or len(parameters) == 0 or parameters[0].size == 0:
            return

        self.trees = self._deserialize_trees(parameters[0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels using majority voting across all trees."""
        if not self.trees:
            raise ValueError("No trees in forest. Train or receive trees first.")

        all_predictions = np.array([tree.predict(X) for tree in self.trees])

        predictions = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int)).argmax(), axis=0, arr=all_predictions
        )

        return predictions

    # ==================== Security & Validation Methods ====================

    def _validate_and_sanitize_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and sanitize configuration from server."""
        sanitized_config = config.copy()
        training_config = sanitized_config.get("training", {})

        # Epsilon validation
        epsilon = training_config.get("epsilon_total")

        if epsilon is None:
            warnings.warn(
                f"Server did not provide epsilon_total. "
                f"Using secure default: {self.DEFAULT_EPSILON}",
                category=UserWarning,
            )
            training_config["epsilon_total"] = self.DEFAULT_EPSILON
        elif epsilon < self.MIN_EPSILON_ALLOWED:
            raise ValueError(
                f"SECURITY: epsilon_total={epsilon} is below minimum allowed "
                f"({self.MIN_EPSILON_ALLOWED}). Rejecting configuration."
            )
        elif epsilon > self.MAX_EPSILON_ALLOWED:
            raise ValueError(
                f"SECURITY: epsilon_total={epsilon} exceeds maximum allowed "
                f"({self.MAX_EPSILON_ALLOWED}). Rejecting configuration."
            )

        # N_trees validation
        n_trees = training_config.get("n_trees_per_client")

        if n_trees is None:
            warnings.warn(
                f"Server did not provide n_trees_per_client. "
                f"Using default: {self.DEFAULT_TREES}",
                category=UserWarning,
            )
            training_config["n_trees_per_client"] = self.DEFAULT_TREES
        elif n_trees < self.MIN_TREES or n_trees > self.MAX_TREES:
            raise ValueError(
                f"SECURITY: n_trees_per_client={n_trees} outside allowed range "
                f"[{self.MIN_TREES}, {self.MAX_TREES}]. Rejecting configuration."
            )

        # Max_depth validation
        max_depth = training_config.get("max_depth")

        if max_depth is None:
            warnings.warn(
                f"Server did not provide max_depth. "
                f"Using default: {self.DEFAULT_DEPTH}",
                category=UserWarning,
            )
            training_config["max_depth"] = self.DEFAULT_DEPTH
        elif max_depth < self.MIN_DEPTH or max_depth > self.MAX_DEPTH:
            raise ValueError(
                f"SECURITY: max_depth={max_depth} outside allowed range "
                f"[{self.MIN_DEPTH}, {self.MAX_DEPTH}]. Rejecting configuration."
            )

        # Feature bounds validation
        feature_bounds = training_config.get("feature_bounds")

        if feature_bounds is None:
            raise ValueError(
                "SECURITY: Server did not provide feature_bounds. "
                "Feature bounds are REQUIRED for DP Random Forest."
            )

        # Global bounds requirement
        global_bounds = training_config.get("global_feature_bounds")

        if self.REQUIRE_GLOBAL_BOUNDS and global_bounds is None:
            raise ValueError(
                "SECURITY: Server did not provide global_feature_bounds. "
                "Client REQUIRES global bounds validation."
            )

        # Force require_global_bounds to True
        if "privacy" not in sanitized_config:
            sanitized_config["privacy"] = {}
        sanitized_config["privacy"]["require_global_bounds"] = True

        print("[OK] Configuration validated by client security checks")

        return sanitized_config

    # ==================== Helper Methods ====================

    def _serialize_trees(self, trees: List[SecureDPTree]) -> List[np.ndarray]:
        """Serialize trees for transmission."""
        if not trees:
            return [np.array([])]

        tree_states = [tree.get_state() for tree in trees]
        pickled = pickle.dumps(tree_states)
        encoded = base64.b64encode(pickled)
        serialized_array = np.frombuffer(encoded, dtype=np.uint8)

        return [serialized_array]

    def _deserialize_trees(self, serialized_array: np.ndarray) -> List[SecureDPTree]:
        """Deserialize trees from transmission format."""
        if serialized_array.size == 0:
            return []

        encoded_bytes = serialized_array.tobytes()
        pickled = base64.b64decode(encoded_bytes)
        tree_states = pickle.loads(pickled)

        trees = []
        for state in tree_states:
            tree = SecureDPTree()
            tree.set_state(state)
            trees.append(tree)

        return trees

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        if not SKLEARN_AVAILABLE:
            accuracy = np.mean(y_true == y_pred)
            return {
                "accuracy": float(accuracy),
                "loss": float(1.0 - accuracy),
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }

        accuracy = accuracy_score(y_true, y_pred)
        average_method = "binary" if self.n_classes == 2 else "weighted"
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average_method, zero_division=0
        )

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "loss": float(1.0 - accuracy),
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get FedDP Random Forest model information."""
        info = super().get_model_info()
        info.update(
            {
                "n_trees_per_client": self.n_trees_per_client,
                "n_trees_total": len(self.trees),
                "max_depth": self.max_depth,
                "epsilon_total": self.epsilon_total,
                "epsilon_per_tree": self.epsilon_per_tree,
                "n_classes": self.n_classes,
                "data_hash": self.data_hash[:16] if hasattr(self, "data_hash") else None,
            }
        )
        return info

    def get_privacy_audit_info(self) -> Dict[str, Any]:
        """Get privacy-related information for audit logging."""
        return {
            "algorithm": "FedDP Random Forest",
            "epsilon_total": self.epsilon_total,
            "epsilon_per_tree": self.epsilon_per_tree,
            "n_trees_trained": len(self.trees),
            "privacy_budget_consumed": self.epsilon_total,
            "data_hash": self.data_hash[:16] if hasattr(self, "data_hash") else None,
            "feature_bounds_validated": True,
            "max_depth": self.max_depth,
            "n_classes": self.n_classes,
            "training_samples": len(self.X_train) if hasattr(self, "X_train") else 0,
        }


# Alias for backwards compatibility
FedDPRandomForestAlgorithm = FedDPRandomForest
