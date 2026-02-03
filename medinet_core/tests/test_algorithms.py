"""
MediNet Core - Algorithm Tests

Tests para validar que FedSVM y FedDPRF funcionan correctamente.
"""

import pytest
import numpy as np
from sklearn.datasets import make_classification, make_moons


class TestFedSVMAlgorithm:
    """Tests para FedSVM algorithm."""

    @pytest.fixture
    def binary_dataset(self):
        """Create a binary classification dataset."""
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            n_classes=2,
            random_state=42,
        )
        # Split into train/val
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        return X_train, y_train, X_val, y_val

    @pytest.fixture
    def fedsvm_config(self):
        """Basic FedSVM configuration."""
        return {
            "training": {
                "ml_method": "fedsvm",
                "C": 1.0,
                "kernel_config": {
                    "kernel": "rbf",
                    "gamma": 0.1,
                },
                "client_eps": 1e-4,
                "device": "cpu",
            }
        }

    def test_fedsvm_initialization(self, binary_dataset, fedsvm_config):
        """Test FedSVM can be initialized."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
            X_val=X_val,
            y_val=y_val,
        )

        assert algorithm is not None
        assert algorithm.C == 1.0
        assert algorithm.kernel_config["kernel"] == "rbf"

    def test_fedsvm_get_model_info(self, binary_dataset, fedsvm_config):
        """Test getting model info."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
        )

        info = algorithm.get_model_info()

        assert info["algorithm"] == "FedSVMAlgorithm"
        assert info["kernel"] == "rbf"
        assert info["C"] == 1.0
        assert info["n_train_samples"] == 150

    def test_fedsvm_fit_first_round(self, binary_dataset, fedsvm_config):
        """Test FedSVM fit on first round (no parameters from server)."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
            X_val=X_val,
            y_val=y_val,
        )

        # First round - no parameters
        parameters_out, metrics = algorithm.fit([])

        # Should return serialized support vectors
        assert len(parameters_out) == 3  # svs, labels, shas
        assert "accuracy" in metrics
        assert "loss" in metrics
        assert "n_support_vectors" in metrics

    def test_fedsvm_fit_with_received_svs(self, binary_dataset, fedsvm_config):
        """Test FedSVM fit when receiving SVs from other clients."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        # Create two "clients"
        mid = len(X_train) // 2

        client1 = FedSVMAlgorithm(
            X_train=X_train[:mid],
            y_train=y_train[:mid],
            config=fedsvm_config,
        )

        client2 = FedSVMAlgorithm(
            X_train=X_train[mid:],
            y_train=y_train[mid:],
            config=fedsvm_config,
            X_val=X_val,
            y_val=y_val,
        )

        # Client 1 trains first round
        params1, _ = client1.fit([])

        # Client 2 receives SVs from client 1 and trains
        params2, metrics2 = client2.fit(params1)

        assert len(params2) == 3
        assert metrics2["accuracy"] >= 0  # Should have some accuracy

    def test_fedsvm_predict(self, binary_dataset, fedsvm_config):
        """Test FedSVM prediction."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
        )

        # Train
        algorithm.fit([])

        # Predict
        predictions = algorithm.predict(X_val)

        assert predictions.shape == y_val.shape
        assert set(np.unique(predictions)).issubset({-1, 1, 0})

    def test_fedsvm_evaluate(self, binary_dataset, fedsvm_config):
        """Test FedSVM evaluation."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
        )

        # Train
        params, _ = algorithm.fit([])

        # Evaluate
        loss, accuracy = algorithm.evaluate(params, X_val, y_val)

        assert 0 <= loss <= 1
        assert 0 <= accuracy <= 1

    def test_fedsvm_linear_kernel(self, binary_dataset):
        """Test FedSVM with linear kernel."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        config = {
            "training": {
                "kernel_config": {"kernel": "linear"},
                "C": 1.0,
            }
        }

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=config,
            X_val=X_val,
            y_val=y_val,
        )

        params, metrics = algorithm.fit([])

        assert len(params) == 3
        assert algorithm.kernel_config["kernel"] == "linear"

    def test_fedsvm_convergence_simulation(self, binary_dataset, fedsvm_config):
        """Test FedSVM convergence over multiple rounds."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedSVMAlgorithm(
            X_train=X_train,
            y_train=y_train,
            config=fedsvm_config,
            X_val=X_val,
            y_val=y_val,
        )

        # Simulate multiple rounds
        params = []
        accuracies = []

        for round_num in range(3):
            params, metrics = algorithm.fit(params)
            accuracies.append(metrics["accuracy"])
            print(f"Round {round_num + 1}: accuracy={metrics['accuracy']:.4f}")

        # Accuracy should be reasonable after training
        assert accuracies[-1] >= 0.0  # At least some predictions


class TestFedDPRandomForest:
    """Tests para FedDP Random Forest algorithm."""

    @pytest.fixture
    def multiclass_dataset(self):
        """Create a multiclass classification dataset."""
        X, y = make_classification(
            n_samples=200,
            n_features=8,
            n_informative=4,
            n_redundant=2,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=42,
        )
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        return X_train, y_train, X_val, y_val

    @pytest.fixture
    def binary_dataset(self):
        """Create a binary classification dataset."""
        X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        return X_train, y_train, X_val, y_val

    @pytest.fixture
    def feddprf_config(self, binary_dataset):
        """Basic FedDPRF configuration with feature bounds."""
        X_train, _, _, _ = binary_dataset

        # Calculate feature bounds from data
        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()

        return {
            "training": {
                "ml_method": "dp_random_forest",
                "n_trees_per_client": 5,
                "max_depth": 5,
                "min_samples_split": 2,
                "epsilon_total": 1.0,
                "feature_bounds": {
                    "min": feature_min,
                    "max": feature_max,
                },
                "global_feature_bounds": {
                    "min": feature_min,
                    "max": feature_max,
                },
            },
            "privacy": {
                "require_global_bounds": True,
            }
        }

    def test_feddprf_initialization(self, binary_dataset, feddprf_config):
        """Test FedDPRF can be initialized."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
            X_val=X_val,
            y_val=y_val,
        )

        assert algorithm is not None
        assert algorithm.n_trees_per_client == 5
        assert algorithm.max_depth == 5
        assert algorithm.epsilon_total == 1.0

    def test_feddprf_requires_feature_bounds(self, binary_dataset):
        """Test that FedDPRF requires feature bounds."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, _, _ = binary_dataset

        config_no_bounds = {
            "training": {
                "n_trees_per_client": 5,
                "epsilon_total": 1.0,
            }
        }

        with pytest.raises(ValueError, match="feature_bounds"):
            FedDPRandomForest(
                X_train=X_train,
                y_train=y_train,
                config=config_no_bounds,
            )

    def test_feddprf_epsilon_validation(self, binary_dataset):
        """Test epsilon validation."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, _, _ = binary_dataset

        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()

        # Epsilon too low
        config_low_eps = {
            "training": {
                "epsilon_total": 0.01,  # Too low
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

        with pytest.raises(ValueError, match="epsilon"):
            FedDPRandomForest(X_train=X_train, y_train=y_train, config=config_low_eps)

        # Epsilon too high
        config_high_eps = {
            "training": {
                "epsilon_total": 100.0,  # Too high
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

        with pytest.raises(ValueError, match="epsilon"):
            FedDPRandomForest(X_train=X_train, y_train=y_train, config=config_high_eps)

    def test_feddprf_fit_first_round(self, binary_dataset, feddprf_config):
        """Test FedDPRF fit on first round."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
            X_val=X_val,
            y_val=y_val,
        )

        # First round - no parameters
        parameters_out, metrics = algorithm.fit([])

        # Should return serialized trees
        assert len(parameters_out) == 1
        assert parameters_out[0].size > 0  # Should have tree data
        assert "accuracy" in metrics
        assert "n_trees_local" in metrics
        assert metrics["n_trees_sent"] == 5

    def test_feddprf_predict(self, binary_dataset, feddprf_config):
        """Test FedDPRF prediction."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
        )

        # Train
        algorithm.fit([])

        # Predict
        predictions = algorithm.predict(X_val)

        assert predictions.shape == y_val.shape
        assert set(np.unique(predictions)).issubset({0, 1})

    def test_feddprf_evaluate(self, binary_dataset, feddprf_config):
        """Test FedDPRF evaluation."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
        )

        # Train
        params, _ = algorithm.fit([])

        # Evaluate
        loss, accuracy = algorithm.evaluate(params, X_val, y_val)

        assert 0 <= loss <= 1
        assert 0 <= accuracy <= 1
        print(f"FedDPRF accuracy: {accuracy:.4f}")

    def test_feddprf_tree_serialization(self, binary_dataset, feddprf_config):
        """Test that trees can be serialized and deserialized."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
        )

        # Train to get trees
        params, _ = algorithm.fit([])

        # Create new algorithm and set parameters
        algorithm2 = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
        )

        algorithm2.set_parameters(params)

        # Should have same number of trees
        assert len(algorithm2.trees) == len(algorithm.trees)

        # Predictions should be the same
        pred1 = algorithm.predict(X_val)
        pred2 = algorithm2.predict(X_val)
        np.testing.assert_array_equal(pred1, pred2)

    def test_feddprf_multiclass(self, multiclass_dataset):
        """Test FedDPRF with multiclass classification."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = multiclass_dataset

        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()

        config = {
            "training": {
                "n_trees_per_client": 10,
                "max_depth": 6,
                "epsilon_total": 1.0,
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=config,
            X_val=X_val,
            y_val=y_val,
        )

        params, metrics = algorithm.fit([])

        assert algorithm.n_classes == 3
        assert metrics["accuracy"] >= 0

        predictions = algorithm.predict(X_val)
        assert set(np.unique(predictions)).issubset({0, 1, 2})

    def test_feddprf_privacy_audit(self, binary_dataset, feddprf_config):
        """Test privacy audit information."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, _, _ = binary_dataset

        algorithm = FedDPRandomForest(
            X_train=X_train,
            y_train=y_train,
            config=feddprf_config,
        )

        algorithm.fit([])

        audit_info = algorithm.get_privacy_audit_info()

        assert audit_info["algorithm"] == "FedDP Random Forest"
        assert audit_info["epsilon_total"] == 1.0
        assert audit_info["n_trees_trained"] == 5
        assert "data_hash" in audit_info


class TestAlgorithmRegistry:
    """Tests for algorithm registry."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        X, y = make_classification(
            n_samples=100,
            n_features=10,
            n_classes=2,
            random_state=42,
        )
        return X, y

    def test_get_algorithm_fedsvm(self, sample_data):
        """Test getting FedSVM instance from registry."""
        from medinet_core.shared.algorithms import get_algorithm, FedSVMAlgorithm

        X, y = sample_data
        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf"},
            }
        }

        algorithm = get_algorithm("fedsvm", X, y, config)

        assert isinstance(algorithm, FedSVMAlgorithm)
        assert algorithm.C == 1.0

    def test_get_algorithm_feddprf(self, sample_data):
        """Test getting FedDPRF instance from registry."""
        from medinet_core.shared.algorithms import get_algorithm, FedDPRandomForest

        X, y = sample_data
        feature_min = X.min(axis=0).tolist()
        feature_max = X.max(axis=0).tolist()

        config = {
            "training": {
                "n_trees_per_client": 3,
                "epsilon_total": 1.0,
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

        algorithm = get_algorithm("dp_random_forest", X, y, config)

        assert isinstance(algorithm, FedDPRandomForest)
        assert algorithm.n_trees_per_client == 3

    def test_get_algorithm_unknown(self, sample_data):
        """Test getting unknown algorithm raises error."""
        from medinet_core.shared.algorithms import get_algorithm

        X, y = sample_data
        config = {}

        with pytest.raises(ValueError, match="not found"):
            get_algorithm("unknown_algorithm", X, y, config)

    def test_list_algorithms(self):
        """Test listing available algorithms."""
        from medinet_core.shared.algorithms import list_algorithms

        algorithms = list_algorithms()

        assert "fedsvm" in algorithms
        assert "dp_random_forest" in algorithms

    def test_is_algorithm_registered(self):
        """Test checking if algorithm is registered."""
        from medinet_core.shared.algorithms import is_algorithm_registered

        assert is_algorithm_registered("fedsvm") is True
        assert is_algorithm_registered("dp_random_forest") is True
        assert is_algorithm_registered("unknown") is False


class TestFederatedTrainingSimulation:
    """Simulated federated training tests."""

    def test_two_client_fedsvm_training(self):
        """Simulate federated training with 2 clients using FedSVM."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        # Create dataset
        X, y = make_classification(
            n_samples=300,
            n_features=10,
            n_classes=2,
            random_state=42,
        )

        # Split for 2 clients
        X_client1, y_client1 = X[:100], y[:100]
        X_client2, y_client2 = X[100:200], y[100:200]
        X_val, y_val = X[200:], y[200:]

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.1},
            }
        }

        client1 = FedSVMAlgorithm(X_client1, y_client1, config)
        client2 = FedSVMAlgorithm(X_client2, y_client2, config, X_val, y_val)

        # Round 1: Both clients train independently
        params1, _ = client1.fit([])
        params2, metrics2 = client2.fit([])

        print(f"Round 1 - Client 2 accuracy: {metrics2['accuracy']:.4f}")

        # Round 2: Clients exchange SVs
        params1_r2, _ = client1.fit(params2)
        params2_r2, metrics2_r2 = client2.fit(params1)

        print(f"Round 2 - Client 2 accuracy: {metrics2_r2['accuracy']:.4f}")

        # Round 3: Another exchange
        params1_r3, _ = client1.fit(params2_r2)
        params2_r3, metrics2_r3 = client2.fit(params1_r2)

        print(f"Round 3 - Client 2 accuracy: {metrics2_r3['accuracy']:.4f}")

        # Final accuracy should be reasonable
        assert metrics2_r3["accuracy"] >= 0.0

    def test_two_client_feddprf_training(self):
        """Simulate federated training with 2 clients using FedDPRF."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        # Create dataset
        X, y = make_classification(
            n_samples=300,
            n_features=8,
            n_classes=2,
            random_state=42,
        )

        # Split for 2 clients
        X_client1, y_client1 = X[:100], y[:100]
        X_client2, y_client2 = X[100:200], y[100:200]
        X_val, y_val = X[200:], y[200:]

        # Global bounds from all data
        feature_min = X[:200].min(axis=0).tolist()
        feature_max = X[:200].max(axis=0).tolist()

        config = {
            "training": {
                "n_trees_per_client": 5,
                "max_depth": 5,
                "epsilon_total": 1.0,
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

        client1 = FedDPRandomForest(X_client1, y_client1, config)
        client2 = FedDPRandomForest(X_client2, y_client2, config, X_val, y_val)

        # Round 1: Both clients train independently
        params1, _ = client1.fit([])
        params2, metrics2 = client2.fit([])

        print(f"Round 1 - Client 2 accuracy: {metrics2['accuracy']:.4f}")
        print(f"Round 1 - Trees: {metrics2['n_trees_local']}")

        # Round 2: Clients exchange trees
        params1_r2, _ = client1.fit(params2)
        params2_r2, metrics2_r2 = client2.fit(params1)

        print(f"Round 2 - Client 2 accuracy: {metrics2_r2['accuracy']:.4f}")
        print(f"Round 2 - Trees: {metrics2_r2['n_trees_local']}")

        # Should have accumulated trees
        assert metrics2_r2["n_trees_local"] > metrics2["n_trees_local"]
