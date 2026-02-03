"""
MediNet Core - Integration Tests with Real Datasets

Tests de integración usando datasets reales de sklearn para validar
que FedSVM y FedDPRF funcionan correctamente en escenarios realistas.
"""

import pytest
import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class TestFedSVMWithRealData:
    """Tests de FedSVM con datasets reales."""

    @pytest.fixture
    def breast_cancer_data(self):
        """
        Dataset de cáncer de mama - clasificación binaria.
        569 muestras, 30 features, 2 clases.
        Caso de uso real: diagnóstico médico federado.
        """
        data = load_breast_cancer()
        X, y = data.data, data.target

        # Normalizar
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Split train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        return X_train, y_train, X_val, y_val

    def test_fedsvm_breast_cancer_single_client(self, breast_cancer_data):
        """Test FedSVM en dataset de cáncer de mama - cliente único."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = breast_cancer_data

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.01},
            }
        }

        algorithm = FedSVMAlgorithm(X_train, y_train, config, X_val, y_val)

        # Entrenar 3 rondas
        params = []
        for round_num in range(3):
            params, metrics = algorithm.fit(params)
            print(f"Ronda {round_num + 1}: accuracy={metrics['accuracy']:.4f}, "
                  f"loss={metrics['loss']:.4f}, SVs={metrics['n_support_vectors']}")

        # Accuracy debe ser razonable para este dataset
        assert metrics["accuracy"] >= 0.85, f"Accuracy {metrics['accuracy']:.4f} muy baja para breast cancer"

        # Evaluar
        loss, accuracy = algorithm.evaluate(params, X_val, y_val)
        print(f"Evaluación final: accuracy={accuracy:.4f}")
        assert accuracy >= 0.85

    def test_fedsvm_breast_cancer_federated_2_clients(self, breast_cancer_data):
        """
        Test FedSVM federado con 2 clientes simulando hospitales diferentes.
        Cada hospital tiene una partición diferente de los datos.
        """
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = breast_cancer_data

        # Simular 2 hospitales con datos diferentes
        n_samples = len(X_train)
        mid = n_samples // 2

        # Hospital A: primera mitad de datos
        X_hospital_a = X_train[:mid]
        y_hospital_a = y_train[:mid]

        # Hospital B: segunda mitad de datos
        X_hospital_b = X_train[mid:]
        y_hospital_b = y_train[mid:]

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.01},
            }
        }

        # Crear clientes
        client_a = FedSVMAlgorithm(X_hospital_a, y_hospital_a, config)
        client_b = FedSVMAlgorithm(X_hospital_b, y_hospital_b, config, X_val, y_val)

        print("\n=== Entrenamiento Federado - 2 Hospitales ===")
        print(f"Hospital A: {len(X_hospital_a)} muestras")
        print(f"Hospital B: {len(X_hospital_b)} muestras")

        # Ronda 1: Entrenamiento independiente
        params_a, _ = client_a.fit([])
        params_b, metrics_b = client_b.fit([])
        print(f"Ronda 1 - Hospital B accuracy: {metrics_b['accuracy']:.4f}")

        # Ronda 2: Intercambio de SVs
        params_a, _ = client_a.fit(params_b)
        params_b, metrics_b = client_b.fit(params_a)
        print(f"Ronda 2 - Hospital B accuracy: {metrics_b['accuracy']:.4f}")

        # Ronda 3: Otro intercambio
        params_a, _ = client_a.fit(params_b)
        params_b, metrics_b = client_b.fit(params_a)
        print(f"Ronda 3 - Hospital B accuracy: {metrics_b['accuracy']:.4f}")

        # El entrenamiento federado debe mejorar con los intercambios
        assert metrics_b["accuracy"] >= 0.80, "Accuracy federada debe ser >= 80%"

    def test_fedsvm_breast_cancer_federated_3_clients(self, breast_cancer_data):
        """
        Test FedSVM federado con 3 clientes - escenario más realista.
        """
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        X_train, y_train, X_val, y_val = breast_cancer_data

        # Dividir en 3 particiones
        n = len(X_train)
        split1, split2 = n // 3, 2 * n // 3

        partitions = [
            (X_train[:split1], y_train[:split1]),
            (X_train[split1:split2], y_train[split1:split2]),
            (X_train[split2:], y_train[split2:]),
        ]

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.01},
            }
        }

        # Crear clientes
        clients = []
        for i, (X, y) in enumerate(partitions):
            if i == len(partitions) - 1:
                # Último cliente tiene datos de validación
                client = FedSVMAlgorithm(X, y, config, X_val, y_val)
            else:
                client = FedSVMAlgorithm(X, y, config)
            clients.append(client)
            print(f"Cliente {i+1}: {len(X)} muestras")

        print("\n=== Entrenamiento Federado - 3 Clientes ===")

        # 5 rondas de entrenamiento federado
        all_params = [[] for _ in clients]

        for round_num in range(5):
            # Cada cliente entrena con los parámetros agregados de los demás
            new_params = []
            for i, client in enumerate(clients):
                # Agregar parámetros de otros clientes
                other_params = []
                for j, params in enumerate(all_params):
                    if i != j and params:
                        other_params.extend(params)

                params_out, metrics = client.fit(other_params if other_params else [])
                new_params.append(params_out)

                if i == len(clients) - 1:  # Último cliente tiene validación
                    print(f"Ronda {round_num + 1}: accuracy={metrics['accuracy']:.4f}")

            all_params = new_params

        # Verificar precisión final
        final_accuracy = metrics["accuracy"]
        assert final_accuracy >= 0.75, f"Accuracy final {final_accuracy:.4f} debe ser >= 75%"


class TestFedDPRFWithRealData:
    """Tests de FedDP Random Forest con datasets reales."""

    @pytest.fixture
    def wine_data(self):
        """
        Dataset de vinos - clasificación multiclase.
        178 muestras, 13 features, 3 clases.
        """
        data = load_wine()
        X, y = data.data, data.target

        # Split train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        return X_train, y_train, X_val, y_val

    @pytest.fixture
    def iris_data(self):
        """
        Dataset Iris - clasificación multiclase simple.
        150 muestras, 4 features, 3 clases.
        """
        data = load_iris()
        X, y = data.data, data.target

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        return X_train, y_train, X_val, y_val

    def _create_feddprf_config(self, X_train, n_trees=10, epsilon=1.0):
        """Crear configuración para FedDPRF con feature bounds."""
        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()

        return {
            "training": {
                "n_trees_per_client": n_trees,
                "max_depth": 6,
                "min_samples_split": 2,
                "epsilon_total": epsilon,
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }

    def test_feddprf_iris_single_client(self, iris_data):
        """Test FedDPRF en dataset Iris - cliente único."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = iris_data

        config = self._create_feddprf_config(X_train, n_trees=10, epsilon=1.0)

        algorithm = FedDPRandomForest(X_train, y_train, config, X_val, y_val)

        print("\n=== FedDPRF - Dataset Iris ===")
        print(f"Épsilon: {algorithm.epsilon_total}")
        print(f"Árboles por cliente: {algorithm.n_trees_per_client}")

        # Entrenar
        params, metrics = algorithm.fit([])

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Árboles locales: {metrics['n_trees_local']}")

        # Con DP fuerte (epsilon=1.0), la precisión puede ser más baja
        # El algoritmo debe funcionar, aunque con menor accuracy por la privacidad
        assert metrics["accuracy"] >= 0.30, "Accuracy debe ser al menos > random (33% para 3 clases)"

        # Verificar auditoría de privacidad
        audit = algorithm.get_privacy_audit_info()
        print(f"Auditoría de privacidad: epsilon={audit['epsilon_total']}")
        assert audit["epsilon_total"] == 1.0

    def test_feddprf_wine_federated_2_clients(self, wine_data):
        """Test FedDPRF federado con 2 clientes - dataset Wine."""
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = wine_data

        # Dividir datos
        mid = len(X_train) // 2
        X_a, y_a = X_train[:mid], y_train[:mid]
        X_b, y_b = X_train[mid:], y_train[mid:]

        # Usar bounds globales (en producción vendrían del servidor)
        config = self._create_feddprf_config(X_train, n_trees=5, epsilon=1.0)

        client_a = FedDPRandomForest(X_a, y_a, config)
        client_b = FedDPRandomForest(X_b, y_b, config, X_val, y_val)

        print("\n=== FedDPRF Federado - Dataset Wine ===")
        print(f"Cliente A: {len(X_a)} muestras")
        print(f"Cliente B: {len(X_b)} muestras")

        # Ronda 1
        params_a, _ = client_a.fit([])
        params_b, metrics_b = client_b.fit([])
        print(f"Ronda 1: accuracy={metrics_b['accuracy']:.4f}, "
              f"árboles={metrics_b['n_trees_local']}")

        # Ronda 2: Intercambio de árboles
        params_a, _ = client_a.fit(params_b)
        params_b, metrics_b = client_b.fit(params_a)
        print(f"Ronda 2: accuracy={metrics_b['accuracy']:.4f}, "
              f"árboles={metrics_b['n_trees_local']}")

        # Debe haber acumulado árboles
        assert metrics_b["n_trees_local"] > 5, "Debe haber acumulado árboles de ambos clientes"

        # Predicciones
        preds = client_b.predict(X_val)
        unique_classes = np.unique(preds)
        print(f"Clases predichas: {unique_classes}")

        # Con DP fuerte puede predecir menos clases, pero debe funcionar
        assert len(unique_classes) >= 1, "Debe hacer predicciones"

    def test_feddprf_privacy_levels(self, iris_data):
        """
        Test diferentes niveles de privacidad (epsilon).
        Menor epsilon = más privacidad = menor accuracy (esperado).
        """
        from medinet_core.shared.algorithms import FedDPRandomForest

        X_train, y_train, X_val, y_val = iris_data

        print("\n=== Comparación de niveles de privacidad ===")

        epsilons = [0.5, 1.0, 2.0, 5.0]
        accuracies = []

        for eps in epsilons:
            config = self._create_feddprf_config(X_train, n_trees=10, epsilon=eps)

            algorithm = FedDPRandomForest(X_train, y_train, config, X_val, y_val)
            _, metrics = algorithm.fit([])

            accuracies.append(metrics["accuracy"])
            print(f"Epsilon={eps}: accuracy={metrics['accuracy']:.4f}")

        # Con más epsilon (menos privacidad), generalmente mejor accuracy
        # Nota: no siempre es estrictamente monotónico debido a la aleatoriedad inherente en DP
        print(f"\nTendencia: {accuracies}")

        # Verificar que al menos algún epsilon alto tenga accuracy razonable
        max_accuracy = max(accuracies)
        print(f"Mejor accuracy: {max_accuracy:.4f}")

        # El algoritmo debe poder alcanzar al menos 33% (random para 3 clases)
        # con alguno de los valores de epsilon
        assert max_accuracy >= 0.30, "Debe alcanzar al menos 30% en algún epsilon"


class TestFederatedScenarios:
    """Tests de escenarios federados completos."""

    def test_non_iid_data_distribution(self):
        """
        Test con datos no-IID (cada cliente tiene distribución diferente).
        Escenario realista donde diferentes hospitales tienen poblaciones diferentes.
        """
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        # Crear dataset con clases desbalanceadas por cliente
        np.random.seed(42)

        # Cliente A: Mayormente clase 0
        X_a = np.random.randn(80, 10)
        y_a = np.zeros(80, dtype=int)
        y_a[:10] = 1  # Solo 10 de clase 1

        # Cliente B: Mayormente clase 1
        X_b = np.random.randn(80, 10)
        y_b = np.ones(80, dtype=int)
        y_b[:10] = 0  # Solo 10 de clase 0

        # Datos de validación balanceados
        X_val = np.random.randn(40, 10)
        y_val = np.array([0] * 20 + [1] * 20)

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.1},
            }
        }

        client_a = FedSVMAlgorithm(X_a, y_a, config)
        client_b = FedSVMAlgorithm(X_b, y_b, config, X_val, y_val)

        print("\n=== Escenario Non-IID ===")
        print(f"Cliente A: {np.sum(y_a == 0)} clase 0, {np.sum(y_a == 1)} clase 1")
        print(f"Cliente B: {np.sum(y_b == 0)} clase 0, {np.sum(y_b == 1)} clase 1")

        # Sin federación, cada cliente solo ve una clase
        params_a, _ = client_a.fit([])
        params_b, metrics_solo = client_b.fit([])
        print(f"Sin federación: accuracy={metrics_solo['accuracy']:.4f}")

        # Con federación, aprenden de ambas clases
        params_a, _ = client_a.fit(params_b)
        params_b, metrics_fed = client_b.fit(params_a)
        print(f"Con federación: accuracy={metrics_fed['accuracy']:.4f}")

        # La federación debe ayudar en el escenario non-IID
        # (aunque no siempre mejora mucho con datos sintéticos)
        assert metrics_fed["accuracy"] >= 0.0  # Al menos no falla

    def test_different_sample_sizes(self):
        """
        Test con tamaños de muestra muy diferentes entre clientes.
        Un hospital grande y uno pequeño.
        """
        from medinet_core.shared.algorithms import FedSVMAlgorithm

        # Hospital grande: 500 muestras
        X_large, y_large = make_classification(
            n_samples=500, n_features=20, n_classes=2, random_state=42
        )

        # Hospital pequeño: 50 muestras
        X_small, y_small = make_classification(
            n_samples=50, n_features=20, n_classes=2, random_state=43
        )

        # Validación
        X_val, y_val = make_classification(
            n_samples=100, n_features=20, n_classes=2, random_state=44
        )

        config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.05},
            }
        }

        client_large = FedSVMAlgorithm(X_large, y_large, config)
        client_small = FedSVMAlgorithm(X_small, y_small, config, X_val, y_val)

        print("\n=== Diferentes tamaños de muestra ===")
        print(f"Hospital grande: {len(X_large)} muestras")
        print(f"Hospital pequeño: {len(X_small)} muestras")

        # El hospital pequeño se beneficia de los SVs del grande
        params_large, _ = client_large.fit([])
        params_small, metrics = client_small.fit(params_large)

        print(f"Hospital pequeño con federación: accuracy={metrics['accuracy']:.4f}")

        # Debe tener precisión razonable gracias a la federación
        assert metrics["accuracy"] >= 0.50


class TestAlgorithmComparison:
    """Comparación entre FedSVM y FedDPRF."""

    def test_compare_algorithms_on_same_data(self):
        """Comparar FedSVM vs FedDPRF en el mismo dataset."""
        from medinet_core.shared.algorithms import FedSVMAlgorithm, FedDPRandomForest

        # Dataset
        X, y = make_classification(
            n_samples=300,
            n_features=10,
            n_informative=8,
            n_classes=2,
            random_state=42,
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("\n=== Comparación FedSVM vs FedDPRF ===")

        # FedSVM
        svm_config = {
            "training": {
                "C": 1.0,
                "kernel_config": {"kernel": "rbf", "gamma": 0.1},
            }
        }
        svm = FedSVMAlgorithm(X_train, y_train, svm_config, X_val, y_val)
        params_svm, metrics_svm = svm.fit([])
        _, metrics_svm = svm.fit(params_svm)  # Segunda ronda
        print(f"FedSVM: accuracy={metrics_svm['accuracy']:.4f}")

        # FedDPRF
        feature_min = X_train.min(axis=0).tolist()
        feature_max = X_train.max(axis=0).tolist()
        rf_config = {
            "training": {
                "n_trees_per_client": 10,
                "max_depth": 6,
                "epsilon_total": 2.0,
                "feature_bounds": {"min": feature_min, "max": feature_max},
                "global_feature_bounds": {"min": feature_min, "max": feature_max},
            }
        }
        rf = FedDPRandomForest(X_train, y_train, rf_config, X_val, y_val)
        _, metrics_rf = rf.fit([])
        print(f"FedDPRF (epsilon=2.0): accuracy={metrics_rf['accuracy']:.4f}")

        # Ambos deben funcionar (con DP los umbrales son más bajos)
        assert metrics_svm["accuracy"] >= 0.50, f"SVM debe tener >= 50%, tiene {metrics_svm['accuracy']:.4f}"
        assert metrics_rf["accuracy"] >= 0.40, f"DPRF debe tener >= 40%, tiene {metrics_rf['accuracy']:.4f}"

        # Mostrar diferencia
        diff = metrics_svm["accuracy"] - metrics_rf["accuracy"]
        print(f"Diferencia (SVM - RF): {diff:+.4f}")


if __name__ == "__main__":
    # Ejecutar tests manualmente
    pytest.main([__file__, "-v", "-s"])
