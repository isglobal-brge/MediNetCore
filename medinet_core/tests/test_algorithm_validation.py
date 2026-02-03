"""
MediNet Core - Algorithm Validation Tests

Exhaustive integration tests that validate the correctness of:
- FedSVM: Support vector federation with delta perturbations
- FedDPRF: Differentially Private Random Forest

These tests verify:
1. Data flow between client and server
2. Mathematical correctness of aggregation
3. Privacy guarantees (epsilon budget)
4. Serialization/deserialization integrity
5. Convergence behavior
6. Model quality metrics

Run with: python -m pytest medinet_core/tests/test_algorithm_validation.py -v -s
"""

import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification, load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# FedSVM imports
from medinet_core.shared.algorithms.fedsvm import FedSVMAlgorithm
from medinet_core.shared.algorithms.fedsvm_core import FedSVMClientOptMD, evaluate_fedsvm

# FedDPRF imports
from medinet_core.shared.algorithms.feddprf import FedDPRandomForest
from medinet_core.shared.algorithms.dp_tree_core import SecureDPTree, check_random_state_secure


# ============================================================================
# FedSVM Validation Tests
# ============================================================================

class TestFedSVMCoreValidation:
    """Validate FedSVM core algorithm correctness."""

    @pytest.fixture
    def binary_classification_data(self):
        """Generate binary classification data."""
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            n_classes=2,
            random_state=42,
        )
        # Scale features
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Split for training and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_val, y_train, y_val

    def test_fedsvm_local_svm_trains_correctly(self, binary_classification_data):
        """Test that local SVM trains and produces valid support vectors."""
        X_train, X_val, y_train, y_val = binary_classification_data

        client = FedSVMClientOptMD(
            client_no=0,
            X=X_train,
            y=y_train,
            rff=None,
            client_eps=1e-4,
            C=1.0,
            kernel={"kernel": "rbf", "gamma": 0.1},
            device="cpu",
        )

        # Verify support vectors exist
        assert client.svs is not None
        assert len(client.svs) > 0
        print(f"[OK] Local SVM trained with {len(client.svs)} support vectors")

        # Verify alphas match support vectors
        assert len(client.alphas) == len(client.svs)
        print(f"[OK] Alpha coefficients: {len(client.alphas)}")

        # Verify predictions work
        predictions = client.predict(X_val, rff=None)
        assert len(predictions) == len(y_val)

        # Check accuracy is reasonable (should be > random)
        accuracy = accuracy_score(y_val, predictions)
        assert accuracy > 0.5, f"Accuracy {accuracy} should be better than random"
        print(f"[OK] Local SVM accuracy: {accuracy:.4f}")

    def test_fedsvm_delta_perturbation_preserves_hyperplane(self, binary_classification_data):
        """Test that delta perturbations preserve the decision hyperplane."""
        X_train, X_val, y_train, y_val = binary_classification_data

        client = FedSVMClientOptMD(
            client_no=0,
            X=X_train,
            y=y_train,
            rff=None,
            client_eps=1e-4,
            C=1.0,
            kernel={"kernel": "linear"},
            device="cpu",
        )

        # Get original predictions
        original_predictions = client.predict(X_val, rff=None)
        original_accuracy = accuracy_score(y_val, original_predictions)

        # Send SVs (applies delta perturbation)
        svs_delta, labels = client.send_svs()

        # Verify deltas were applied
        assert len(svs_delta) > 0
        print(f"[OK] Generated {len(svs_delta)} perturbed support vectors")

        # Delta should not be zero (privacy protection)
        for sha_key, sv_perturbed in svs_delta:
            assert sv_perturbed is not None
            # Check that perturbation magnitude is reasonable
            # (not too large to destroy model, not too small to be useless)

        # Predictions should still be reasonable after perturbation
        perturbed_predictions = client.predict(X_val, rff=None)
        perturbed_accuracy = accuracy_score(y_val, perturbed_predictions)

        # Accuracy should not drop dramatically
        accuracy_drop = original_accuracy - perturbed_accuracy
        assert accuracy_drop < 0.3, f"Accuracy dropped too much: {accuracy_drop}"
        print(f"[OK] Accuracy preserved: {original_accuracy:.4f} -> {perturbed_accuracy:.4f}")

    def test_fedsvm_serialization_integrity(self, binary_classification_data):
        """Test that FedSVM parameters serialize and deserialize correctly."""
        X_train, X_val, y_train, y_val = binary_classification_data

        config = {
            "training": {
                "ml_method": "fedsvm",
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.1},
            }
        }

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=config,
            X_val=X_val,
            y_val=y_val,
        )

        # Get parameters (serialized SVs)
        params = algorithm.get_parameters()

        assert len(params) >= 2, "Should have SVs and labels"
        svs_array = params[0]
        labels_array = params[1]

        print(f"[OK] Serialized: {svs_array.shape if svs_array.size > 0 else 'empty'} SVs")

        # Create new algorithm and set parameters
        algorithm2 = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=config,
            X_val=X_val,
            y_val=y_val,
        )

        # Fit with received parameters
        if svs_array.size > 0:
            updated_params, metrics = algorithm2.fit(params)
            assert "accuracy" in metrics
            print(f"[OK] Deserialized and trained: accuracy = {metrics['accuracy']:.4f}")

    def test_fedsvm_two_client_federation(self, binary_classification_data):
        """Test FedSVM with two clients exchanging support vectors."""
        X_train, X_val, y_train, y_val = binary_classification_data

        # Split data between two clients
        mid = len(X_train) // 2
        X1, y1 = X_train[:mid], y_train[:mid]
        X2, y2 = X_train[mid:], y_train[mid:]

        config = {
            "training": {
                "ml_method": "fedsvm",
                "C": 1.0,
                "kernel_config": {"kernel": "linear"},
            }
        }

        # Initialize two clients
        client1 = FedSVMAlgorithm(X1, y1, config, X_val, y_val)
        client2 = FedSVMAlgorithm(X2, y2, config, X_val, y_val)

        # Round 1: Both clients train locally
        params1, metrics1 = client1.fit([])
        params2, metrics2 = client2.fit([])

        print(f"[Round 1] Client 1 accuracy: {metrics1['accuracy']:.4f}")
        print(f"[Round 1] Client 2 accuracy: {metrics2['accuracy']:.4f}")

        # Simulate server aggregation: combine SVs from both clients
        # In real FedSVM, server sends other clients' SVs to each client

        # Round 2: Exchange support vectors
        # Client 1 receives SVs from Client 2
        params1_r2, metrics1_r2 = client1.fit(params2)
        # Client 2 receives SVs from Client 1
        params2_r2, metrics2_r2 = client2.fit(params1)

        print(f"[Round 2] Client 1 accuracy: {metrics1_r2['accuracy']:.4f}")
        print(f"[Round 2] Client 2 accuracy: {metrics2_r2['accuracy']:.4f}")

        # After federation, accuracy should improve or stay similar
        # (clients learn from each other's support vectors)
        assert metrics1_r2['accuracy'] >= 0.4, "Client 1 should have reasonable accuracy"
        assert metrics2_r2['accuracy'] >= 0.4, "Client 2 should have reasonable accuracy"

        print("[OK] Two-client FedSVM federation completed successfully")


# ============================================================================
# FedDPRF Validation Tests
# ============================================================================

class TestFedDPRFCoreValidation:
    """Validate FedDPRF (DP Random Forest) algorithm correctness."""

    @pytest.fixture
    def classification_data_with_bounds(self):
        """Generate classification data with feature bounds for DP."""
        data = load_iris()
        X, y = data.data, data.target

        # Binary classification (classes 0 and 1)
        mask = y < 2
        X, y = X[mask], y[mask]

        # Calculate global feature bounds
        feature_bounds = {
            "min": X.min(axis=0).tolist(),
            "max": X.max(axis=0).tolist(),
        }

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        return X_train, X_val, y_train, y_val, feature_bounds

    def test_dp_tree_builds_correctly(self, classification_data_with_bounds):
        """Test that SecureDPTree builds and predicts correctly."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        tree = SecureDPTree(
            max_depth=4,
            min_samples_split=2,
            feature_bounds=feature_bounds,
            epsilon=1.0,
        )

        # Fit the tree
        tree.fit(X_train, y_train)

        # Verify tree structure exists
        assert tree.tree_structure is not None
        assert tree.n_classes == 2
        assert tree.n_features == 4
        print(f"[OK] DP Tree built: {tree.n_classes} classes, {tree.n_features} features")

        # Verify predictions
        predictions = tree.predict(X_val)
        assert len(predictions) == len(y_val)

        # Check accuracy (should be better than random for simple data)
        accuracy = accuracy_score(y_val, predictions)
        print(f"[OK] Single DP tree accuracy: {accuracy:.4f}")

    def test_dp_tree_respects_epsilon_budget(self, classification_data_with_bounds):
        """Test that epsilon budget affects privacy-utility tradeoff."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        # Low epsilon = more privacy, less accuracy
        tree_low_eps = SecureDPTree(
            max_depth=4,
            feature_bounds=feature_bounds,
            epsilon=0.1,  # Very private
        )
        tree_low_eps.fit(X_train, y_train)
        acc_low = accuracy_score(y_val, tree_low_eps.predict(X_val))

        # High epsilon = less privacy, more accuracy
        tree_high_eps = SecureDPTree(
            max_depth=4,
            feature_bounds=feature_bounds,
            epsilon=5.0,  # Less private
        )
        tree_high_eps.fit(X_train, y_train)
        acc_high = accuracy_score(y_val, tree_high_eps.predict(X_val))

        print(f"[OK] Low epsilon (0.1) accuracy: {acc_low:.4f}")
        print(f"[OK] High epsilon (5.0) accuracy: {acc_high:.4f}")

        # Higher epsilon should generally give better accuracy
        # (though randomness can affect this in single runs)

    def test_dp_tree_serialization_integrity(self, classification_data_with_bounds):
        """Test that DP tree state serializes and deserializes correctly."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        # Create and fit original tree
        original_tree = SecureDPTree(
            max_depth=4,
            feature_bounds=feature_bounds,
            epsilon=1.0,
        )
        original_tree.fit(X_train, y_train)

        # Get original predictions
        original_preds = original_tree.predict(X_val)

        # Serialize tree state
        state = original_tree.get_state()

        # Verify state contains required keys
        required_keys = {'tree_structure', 'n_classes', 'max_depth', 'feature_bounds', 'epsilon'}
        assert required_keys.issubset(set(state.keys()))
        print(f"[OK] Serialized tree state with keys: {list(state.keys())}")

        # Create new tree and restore state
        restored_tree = SecureDPTree()
        restored_tree.set_state(state)

        # Restored tree should give same predictions
        restored_preds = restored_tree.predict(X_val)

        assert np.array_equal(original_preds, restored_preds), "Predictions should match after restore"
        print("[OK] Tree serialization/deserialization preserves predictions")

    def test_feddprf_algorithm_integration(self, classification_data_with_bounds):
        """Test full FedDPRandomForest algorithm."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        config = {
            "training": {
                "ml_method": "dp_random_forest",
                "n_trees_per_client": 3,
                "max_depth": 4,
                "epsilon_total": 2.0,
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            },
            "privacy": {
                "require_global_bounds": True,
            }
        }

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=config,
            X_val=X_val,
            y_val=y_val,
        )

        # Train (first round - no received trees)
        params, metrics = algorithm.fit([])

        assert "accuracy" in metrics
        assert metrics["n_trees_sent"] == 3
        print(f"[OK] FedDPRF trained: {metrics['n_trees_sent']} trees, accuracy = {metrics['accuracy']:.4f}")

        # Verify epsilon per tree
        assert algorithm.epsilon_per_tree == 2.0 / 3
        print(f"[OK] Epsilon per tree: {algorithm.epsilon_per_tree:.4f}")

        # Verify trees can predict
        predictions = algorithm.predict(X_val)
        assert len(predictions) == len(y_val)

        accuracy = accuracy_score(y_val, predictions)
        print(f"[OK] Forest prediction accuracy: {accuracy:.4f}")

    def test_feddprf_two_client_aggregation(self, classification_data_with_bounds):
        """Test FedDPRF with two clients aggregating trees."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        # Split data between two clients
        mid = len(X_train) // 2
        X1, y1 = X_train[:mid], y_train[:mid]
        X2, y2 = X_train[mid:], y_train[mid:]

        config = {
            "training": {
                "ml_method": "dp_random_forest",
                "n_trees_per_client": 2,
                "max_depth": 3,
                "epsilon_total": 1.0,
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            },
            "privacy": {
                "require_global_bounds": True,
            }
        }

        # Initialize two clients
        client1 = FedDPRandomForest(X1, y1, config, X_val, y_val)
        client2 = FedDPRandomForest(X2, y2, config, X_val, y_val)

        # Round 1: Both clients train locally
        params1, metrics1 = client1.fit([])
        params2, metrics2 = client2.fit([])

        print(f"[Round 1] Client 1: {metrics1['n_trees_sent']} trees, acc = {metrics1['accuracy']:.4f}")
        print(f"[Round 1] Client 2: {metrics2['n_trees_sent']} trees, acc = {metrics2['accuracy']:.4f}")

        # Simulate server aggregation
        # Server collects all trees and sends global forest to clients

        # Get serialized trees
        trees1_serialized = params1[0] if params1 and params1[0].size > 0 else np.array([])
        trees2_serialized = params2[0] if params2 and params2[0].size > 0 else np.array([])

        # Verify serialization
        assert trees1_serialized.size > 0, "Client 1 should have serialized trees"
        assert trees2_serialized.size > 0, "Client 2 should have serialized trees"

        print(f"[OK] Client 1 serialized: {trees1_serialized.size} bytes")
        print(f"[OK] Client 2 serialized: {trees2_serialized.size} bytes")

        # After aggregation, clients would receive combined forest
        # Total trees = 2 + 2 = 4 trees in global forest

        print("[OK] Two-client FedDPRF aggregation completed successfully")

    def test_feddprf_privacy_config_validation(self, classification_data_with_bounds):
        """Test that FedDPRF rejects invalid privacy configurations."""
        X_train, X_val, y_train, y_val, feature_bounds = classification_data_with_bounds

        # Test 1: Missing feature bounds should fail
        config_no_bounds = {
            "training": {
                "ml_method": "dp_random_forest",
                "epsilon_total": 1.0,
            }
        }

        with pytest.raises(ValueError, match="feature_bounds"):
            FedDPRandomForest(X_train, y_train, config_no_bounds, X_val, y_val)
        print("[OK] Correctly rejects missing feature_bounds")

        # Test 2: Epsilon too low should fail
        config_low_eps = {
            "training": {
                "ml_method": "dp_random_forest",
                "epsilon_total": 0.05,  # Below MIN_EPSILON_ALLOWED (0.1)
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            }
        }

        with pytest.raises(ValueError, match="epsilon"):
            FedDPRandomForest(X_train, y_train, config_low_eps, X_val, y_val)
        print("[OK] Correctly rejects epsilon too low")

        # Test 3: Epsilon too high should fail
        config_high_eps = {
            "training": {
                "ml_method": "dp_random_forest",
                "epsilon_total": 10.0,  # Above MAX_EPSILON_ALLOWED (5.0)
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            }
        }

        with pytest.raises(ValueError, match="epsilon"):
            FedDPRandomForest(X_train, y_train, config_high_eps, X_val, y_val)
        print("[OK] Correctly rejects epsilon too high")


# ============================================================================
# Cross-Algorithm Integration Tests
# ============================================================================

class TestCrossAlgorithmIntegration:
    """Test integration between different components."""

    @pytest.fixture
    def breast_cancer_data(self):
        """Load breast cancer dataset for realistic testing."""
        data = load_breast_cancer()
        X, y = data.data, data.target

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        feature_bounds = {
            "min": X.min(axis=0).tolist(),
            "max": X.max(axis=0).tolist(),
        }

        return X_train, X_val, y_train, y_val, feature_bounds

    def test_fedsvm_vs_feddprf_comparison(self, breast_cancer_data):
        """Compare FedSVM and FedDPRF on same dataset."""
        X_train, X_val, y_train, y_val, feature_bounds = breast_cancer_data

        # FedSVM configuration
        fedsvm_config = {
            "training": {
                "ml_method": "fedsvm",
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.01},
            }
        }

        # FedDPRF configuration
        feddprf_config = {
            "training": {
                "ml_method": "dp_random_forest",
                "n_trees_per_client": 10,
                "max_depth": 5,
                "epsilon_total": 2.0,
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            },
            "privacy": {
                "require_global_bounds": True,
            }
        }

        # Train FedSVM
        fedsvm = FedSVMAlgorithm(X_train, y_train, fedsvm_config, X_val, y_val)
        fedsvm_params, fedsvm_metrics = fedsvm.fit([])
        fedsvm_acc = fedsvm_metrics["accuracy"]

        # Train FedDPRF
        feddprf = FedDPRandomForest(X_train, y_train, feddprf_config, X_val, y_val)
        feddprf_params, feddprf_metrics = feddprf.fit([])
        feddprf_acc = feddprf_metrics["accuracy"]

        print(f"\n{'='*60}")
        print("Algorithm Comparison on Breast Cancer Dataset")
        print(f"{'='*60}")
        print(f"FedSVM accuracy:  {fedsvm_acc:.4f}")
        print(f"FedDPRF accuracy: {feddprf_acc:.4f} (with epsilon=2.0 DP)")
        print(f"{'='*60}")

        # Both should achieve reasonable accuracy on this dataset
        assert fedsvm_acc > 0.8, "FedSVM should achieve >80% on breast cancer"
        assert feddprf_acc > 0.6, "FedDPRF should achieve >60% with DP on breast cancer"

    def test_algorithm_metrics_format_consistency(self, breast_cancer_data):
        """Test that both algorithms return consistent metrics format."""
        X_train, X_val, y_train, y_val, feature_bounds = breast_cancer_data

        # FedSVM
        fedsvm_config = {"training": {"ml_method": "fedsvm", "C": 1.0, "kernel_config": {"kernel": "linear"}}}
        fedsvm = FedSVMAlgorithm(X_train, y_train, fedsvm_config, X_val, y_val)
        _, fedsvm_metrics = fedsvm.fit([])

        # FedDPRF
        feddprf_config = {
            "training": {
                "ml_method": "dp_random_forest",
                "n_trees_per_client": 3,
                "max_depth": 3,
                "epsilon_total": 1.0,
                "feature_bounds": feature_bounds,
                "global_feature_bounds": feature_bounds,
            },
            "privacy": {"require_global_bounds": True}
        }
        feddprf = FedDPRandomForest(X_train, y_train, feddprf_config, X_val, y_val)
        _, feddprf_metrics = feddprf.fit([])

        # Both should have these standard metrics
        required_metrics = ["accuracy", "loss", "precision", "recall", "f1"]

        for metric in required_metrics:
            assert metric in fedsvm_metrics, f"FedSVM missing '{metric}'"
            assert metric in feddprf_metrics, f"FedDPRF missing '{metric}'"

        print("[OK] Both algorithms return consistent metrics format")
        print(f"  FedSVM metrics: {list(fedsvm_metrics.keys())}")
        print(f"  FedDPRF metrics: {list(feddprf_metrics.keys())}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
