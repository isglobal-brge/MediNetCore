# MediNet Core

Biblioteca de Federated Learning para MediNet, independiente de Django.

## Instalación

```bash
pip install -e .
```

O con dependencias de desarrollo:

```bash
pip install -e ".[dev]"
```

## Estructura

```
medinet_core/
├── client/              # Clientes Flower (→ MediNet-Node)
│   ├── dl_client.py     # DLFlowerClient para Deep Learning
│   └── ml_client.py     # MLFlowerClient para ML algorithms
│
├── server/              # Servidor Flower (→ MediNet-Hub)
│   ├── server_manager.py    # CoreServerManager
│   └── strategies.py        # FedAvg, FedSVM strategies
│
├── shared/              # Código compartido
│   ├── models/          # DynamicModel, SequentialModel
│   ├── training/        # train(), test(), compute_metrics()
│   ├── algorithms/      # FedSVM, FedDPRF
│   ├── interfaces/      # Interfaces abstractas
│   └── implementations/ # Implementaciones standalone
│
├── examples/            # Adaptadores Django de ejemplo
│   ├── django_hub_adapters.py
│   └── django_node_adapters.py
│
└── tests/               # Tests unitarios
```

## Uso Standalone (sin Django)

```python
from medinet_core.shared.models import build_model_from_json
from medinet_core.shared.training import train, test
from medinet_core.shared.implementations import InMemoryMetricsCollector

# Crear modelo desde JSON
config = {
    "layers": [
        {"type": "Linear", "in_features": 10, "out_features": 5},
        {"type": "ReLU"},
        {"type": "Linear", "in_features": 5, "out_features": 1},
    ]
}
model = build_model_from_json(config)

# Entrenar
metrics = InMemoryMetricsCollector()
loss, accuracy, precision, recall, f1 = train(
    model, trainloader, {"epochs": 5, "learning_rate": 0.01}
)

print(f"Accuracy: {accuracy:.4f}")
```

## Integración con Django

### MediNet-Hub (Server)

1. Copiar `examples/django_hub_adapters.py` a `ServerFL/server_fn/adapters.py`

2. Usar en tu código:

```python
from training.models import TrainingJob
from server_fn.adapters import create_hub_server_manager
from medinet_core.server import FedAvgModelStrategy

job = TrainingJob.objects.get(id=job_id)
config = json.loads(job.model_json)

# Crear server manager con adaptadores Django
server_manager = create_hub_server_manager(job, config)

# Usar con Flower
strategy = FedAvgModelStrategy(server_manager=server_manager)
```

### MediNet-Node (Client)

1. Copiar `examples/django_node_adapters.py` a `api/federated/adapters.py`

2. Usar en tu código:

```python
from api.models import TrainingSession
from api.federated.adapters import create_node_dl_client
from medinet_core.shared.models import build_model_from_json

session = TrainingSession.objects.create(...)
model = build_model_from_json(config)

# Crear cliente con adaptadores Django
client = create_node_dl_client(
    training_session=session,
    model=model,
    trainloader=trainloader,
    valloader=valloader,
    testloader=testloader,
    model_config=config,
    client_id="node_1",
    dataset_name="dataset_1",
)

# Conectar a Flower server
fl.client.start_numpy_client(server_address="server:8080", client=client)
```

## Interfaces

### MetricsCollector

Abstrae el almacenamiento de métricas:

```python
from medinet_core.shared.interfaces import MetricsCollector, RoundMetrics

class MyMetricsCollector(MetricsCollector):
    def on_training_start(self, config): ...
    def on_round_complete(self, round_num, metrics, clients): ...
    def on_training_complete(self, final_metrics): ...
    def on_training_failed(self, error, traceback): ...
```

Implementaciones incluidas:
- `NullMetricsCollector` - No-op (tests)
- `InMemoryMetricsCollector` - Memoria (tests/debug)
- `FileMetricsCollector` - JSON/CSV files
- `ConsoleMetricsCollector` - stdout

### ModelPersistence

Abstrae el guardado de modelos:

```python
from medinet_core.shared.interfaces import ModelPersistence

class MyModelPersistence(ModelPersistence):
    def save_model(self, model, model_id, metadata): ...
    def load_model(self, model, model_id): ...
```

Implementación incluida:
- `FileModelPersistence` - Archivos .pt

### TimeProvider

Abstrae timestamps:

```python
from medinet_core.shared.interfaces import TimeProvider

class MyTimeProvider(TimeProvider):
    def now(self) -> datetime: ...
```

Implementaciones incluidas:
- `SystemTimeProvider` - datetime.now()
- `UTCTimeProvider` - datetime.utcnow()
- `FixedTimeProvider` - Tiempo fijo (tests)

## Algoritmos Soportados

### Deep Learning (DLFlowerClient)
- FedAvg con PyTorch
- Soporte para privacidad diferencial (Opacus)

### Machine Learning (MLFlowerClient)
- **FedSVM** - Support Vector Machine federado
- **FedDPRF** - Random Forest con privacidad diferencial

```python
from medinet_core.shared.algorithms import get_algorithm, FedSVMAlgorithm

# Por nombre
AlgorithmClass = get_algorithm('fedsvm')
algorithm = AlgorithmClass(X_train, y_train, config)

# O directamente
algorithm = FedSVMAlgorithm(X_train, y_train, config)
```

## Tests

```bash
# Ejecutar tests
pytest medinet_core/tests/

# Con cobertura
pytest medinet_core/tests/ --cov=medinet_core
```

## Dependencias

- torch >= 2.0.0
- flwr >= 1.5.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- opacus >= 1.4.0 (opcional, para DP)

**NO requiere Django** - las dependencias Django son opcionales y solo se usan en los adaptadores.
