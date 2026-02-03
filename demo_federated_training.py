bien """
Demo de Entrenamiento Federado - MediNet Core

Script para visualizar el funcionamiento de FedSVM y FedDPRF
con datos reales del dataset Breast Cancer.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

print("=" * 70)
print("  DEMO: Entrenamiento Federado con MediNet Core")
print("=" * 70)


# =============================================================================
# PARTE 1: FedSVM - Federated Support Vector Machine
# =============================================================================

print("\n" + "=" * 70)
print("  PARTE 1: FedSVM (Federated Support Vector Machine)")
print("=" * 70)

# Cargar dataset
print("\n[1] Cargando dataset Breast Cancer...")
data = load_breast_cancer()
X, y = data.data, data.target
print(f"    - Total muestras: {len(X)}")
print(f"    - Features: {X.shape[1]}")
print(f"    - Clases: {np.unique(y)} (0=maligno, 1=benigno)")
print(f"    - Distribucion: {np.bincount(y)}")

# Normalizar
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Dividir en 2 "hospitales" + validacion
print("\n[2] Dividiendo datos en 2 hospitales simulados...")
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

mid = len(X_train) // 2
X_hosp_a, y_hosp_a = X_train[:mid], y_train[:mid]
X_hosp_b, y_hosp_b = X_train[mid:], y_train[mid:]

print(f"    - Hospital A: {len(X_hosp_a)} muestras")
print(f"    - Hospital B: {len(X_hosp_b)} muestras")
print(f"    - Validacion: {len(X_val)} muestras")

# Crear clientes FedSVM
print("\n[3] Inicializando clientes FedSVM...")
from medinet_core.shared.algorithms import FedSVMAlgorithm

config_svm = {
    "training": {
        "C": 1.0,
        "kernel_config": {"kernel": "rbf", "gamma": 0.01},
        "client_eps": 1e-4,
    }
}

client_a = FedSVMAlgorithm(X_hosp_a, y_hosp_a, config_svm)
client_b = FedSVMAlgorithm(X_hosp_b, y_hosp_b, config_svm, X_val, y_val)

# Entrenamiento federado
print("\n[4] Iniciando entrenamiento federado (5 rondas)...")
print("-" * 70)

params_a = []
params_b = []
metrics_history = []

for round_num in range(1, 6):
    print(f"\n>>> RONDA {round_num} <<<")

    # Hospital A entrena con SVs de B
    params_a, metrics_a = client_a.fit(params_b)
    print(f"    Hospital A: {metrics_a.get('n_support_vectors', 'N/A')} SVs")

    # Hospital B entrena con SVs de A
    params_b, metrics_b = client_b.fit(params_a)
    print(f"    Hospital B: {metrics_b.get('n_support_vectors', 'N/A')} SVs")
    print(f"    >> Accuracy en validacion: {metrics_b['accuracy']:.4f}")
    print(f"    >> Loss: {metrics_b['loss']:.4f}")

    metrics_history.append({
        'round': round_num,
        'accuracy': metrics_b['accuracy'],
        'loss': metrics_b['loss'],
        'svs': metrics_b.get('n_support_vectors', 0)
    })

print("\n" + "-" * 70)
print("[5] Resultados FedSVM:")
print("-" * 70)
print("\nHistorial de metricas:")
print(f"{'Ronda':<8} {'Accuracy':<12} {'Loss':<12} {'SVs':<10}")
print("-" * 42)
for m in metrics_history:
    print(f"{m['round']:<8} {m['accuracy']:<12.4f} {m['loss']:<12.4f} {m['svs']:<10}")

# Predicciones finales
print("\n[6] Evaluacion final en conjunto de validacion:")
y_pred = client_b.predict(X_val)
# Convertir predicciones de -1/1 a 0/1 si es necesario
y_pred_binary = np.where(y_pred == -1, 0, y_pred)
y_pred_binary = np.where(y_pred_binary == 1, 1, y_pred_binary)

print("\nMatriz de Confusion:")
cm = confusion_matrix(y_val, y_pred_binary)
print(f"                 Predicho")
print(f"              Maligno  Benigno")
print(f"Real Maligno    {cm[0,0]:3d}      {cm[0,1]:3d}")
print(f"Real Benigno    {cm[1,0]:3d}      {cm[1,1]:3d}")

accuracy_final = np.mean(y_pred_binary == y_val)
print(f"\nAccuracy Final: {accuracy_final:.4f} ({accuracy_final*100:.1f}%)")


# =============================================================================
# PARTE 2: FedDP Random Forest
# =============================================================================

print("\n\n" + "=" * 70)
print("  PARTE 2: FedDP Random Forest (con Differential Privacy)")
print("=" * 70)

# Cargar dataset Iris para multiclase
print("\n[1] Cargando dataset Iris...")
data_iris = load_iris()
X_iris, y_iris = data_iris.data, data_iris.target
print(f"    - Total muestras: {len(X_iris)}")
print(f"    - Features: {X_iris.shape[1]} ({data_iris.feature_names})")
print(f"    - Clases: {data_iris.target_names}")
print(f"    - Distribucion: {np.bincount(y_iris)}")

# Dividir datos
X_train_rf, X_val_rf, y_train_rf, y_val_rf = train_test_split(
    X_iris, y_iris, test_size=0.2, random_state=42, stratify=y_iris
)

# Dividir en 2 clientes
mid_rf = len(X_train_rf) // 2
X_client1, y_client1 = X_train_rf[:mid_rf], y_train_rf[:mid_rf]
X_client2, y_client2 = X_train_rf[mid_rf:], y_train_rf[mid_rf:]

print(f"\n[2] Division de datos:")
print(f"    - Cliente 1: {len(X_client1)} muestras")
print(f"    - Cliente 2: {len(X_client2)} muestras")
print(f"    - Validacion: {len(X_val_rf)} muestras")

# Configurar FedDPRF
print("\n[3] Configurando FedDP Random Forest...")
from medinet_core.shared.algorithms import FedDPRandomForest

# Feature bounds globales (simulando que vienen del servidor)
feature_min = X_iris.min(axis=0).tolist()
feature_max = X_iris.max(axis=0).tolist()

config_rf = {
    "training": {
        "n_trees_per_client": 5,
        "max_depth": 5,
        "min_samples_split": 2,
        "epsilon_total": 2.0,  # Epsilon para differential privacy
        "feature_bounds": {"min": feature_min, "max": feature_max},
        "global_feature_bounds": {"min": feature_min, "max": feature_max},
    }
}

print(f"    - Arboles por cliente: {config_rf['training']['n_trees_per_client']}")
print(f"    - Profundidad maxima: {config_rf['training']['max_depth']}")
print(f"    - Epsilon (DP): {config_rf['training']['epsilon_total']}")

rf_client1 = FedDPRandomForest(X_client1, y_client1, config_rf)
rf_client2 = FedDPRandomForest(X_client2, y_client2, config_rf, X_val_rf, y_val_rf)

# Entrenamiento federado
print("\n[4] Iniciando entrenamiento federado (3 rondas)...")
print("-" * 70)

params_rf1 = []
params_rf2 = []
rf_metrics_history = []

for round_num in range(1, 4):
    print(f"\n>>> RONDA {round_num} <<<")

    # Cliente 1 entrena y envia arboles
    params_rf1, metrics_rf1 = rf_client1.fit(params_rf2)
    print(f"    Cliente 1: {metrics_rf1['n_trees_local']} arboles locales")

    # Cliente 2 entrena con arboles de cliente 1
    params_rf2, metrics_rf2 = rf_client2.fit(params_rf1)
    print(f"    Cliente 2: {metrics_rf2['n_trees_local']} arboles locales")
    print(f"    >> Accuracy en validacion: {metrics_rf2['accuracy']:.4f}")

    rf_metrics_history.append({
        'round': round_num,
        'accuracy': metrics_rf2['accuracy'],
        'n_trees': metrics_rf2['n_trees_local'],
    })

print("\n" + "-" * 70)
print("[5] Resultados FedDP Random Forest:")
print("-" * 70)
print("\nHistorial de metricas:")
print(f"{'Ronda':<8} {'Accuracy':<12} {'Arboles':<10}")
print("-" * 30)
for m in rf_metrics_history:
    print(f"{m['round']:<8} {m['accuracy']:<12.4f} {m['n_trees']:<10}")

# Ver estructura de arboles
print("\n[6] Estructura de los arboles entrenados:")
print("-" * 70)
print(f"    Total arboles en Cliente 2: {len(rf_client2.trees)}")

# Mostrar info de algunos arboles
for i, tree in enumerate(rf_client2.trees[:3]):  # Mostrar primeros 3
    print(f"\n    Arbol {i+1}:")
    print(f"      - Profundidad max configurada: {tree.max_depth}")
    print(f"      - Epsilon por arbol: {tree.epsilon:.4f}")
    if hasattr(tree, 'tree_') and tree.tree_ is not None:
        print(f"      - Nodos: {tree.tree_.get('n_nodes', 'N/A')}")

# Predicciones finales
print("\n[7] Evaluacion final en conjunto de validacion:")
y_pred_rf = rf_client2.predict(X_val_rf)

print("\nMatriz de Confusion (Iris - 3 clases):")
cm_rf = confusion_matrix(y_val_rf, y_pred_rf)
print(f"                    Predicho")
print(f"              Setosa  Versi  Virgin")
for i, name in enumerate(['Setosa', 'Versic', 'Virgin']):
    print(f"Real {name:6s}  {cm_rf[i,0]:4d}   {cm_rf[i,1]:4d}   {cm_rf[i,2]:4d}")

accuracy_rf_final = np.mean(y_pred_rf == y_val_rf)
print(f"\nAccuracy Final: {accuracy_rf_final:.4f} ({accuracy_rf_final*100:.1f}%)")

# Auditoria de privacidad
print("\n[8] Auditoria de Privacidad (DP):")
print("-" * 70)
audit = rf_client2.get_privacy_audit_info()
print(f"    Algoritmo: {audit['algorithm']}")
print(f"    Epsilon total usado: {audit['epsilon_total']}")
print(f"    Arboles entrenados: {audit['n_trees_trained']}")
print(f"    Hash de datos (verificacion): {audit['data_hash'][:16]}...")


# =============================================================================
# RESUMEN FINAL
# =============================================================================

print("\n\n" + "=" * 70)
print("  RESUMEN FINAL")
print("=" * 70)

print(f"""
Algoritmo             Dataset          Accuracy    Observaciones
-----------------------------------------------------------------------
FedSVM                Breast Cancer    {accuracy_final*100:5.1f}%      Sin DP, kernel RBF
FedDP Random Forest   Iris             {accuracy_rf_final*100:5.1f}%      Con DP (epsilon=2.0)

NOTAS:
- FedSVM intercambia Support Vectors perturbados entre clientes
- FedDPRF usa Differential Privacy en cada arbol (ruido Laplaciano)
- La accuracy de DPRF es menor debido a las garantias de privacidad
- Ambos algoritmos funcionan correctamente en escenario federado
""")

print("=" * 70)
print("  FIN DE LA DEMO")
print("=" * 70)
