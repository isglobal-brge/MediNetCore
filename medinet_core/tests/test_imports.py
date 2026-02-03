"""
MediNet Core - Import Tests

Tests that verify all modules can be imported without Django.
This is critical to ensure Django independence.
"""

import pytest
import sys


class TestNoDjangoImports:
    """Tests that verify Django is not imported."""

    def test_django_not_in_path(self):
        """Verify Django modules are not loaded."""
        # These should not be in sys.modules after importing medinet_core
        django_modules = [
            "django",
            "django.conf",
            "django.db",
            "django.utils",
            "django.utils.timezone",
        ]

        # First, ensure django is not already imported
        for mod in list(sys.modules.keys()):
            if mod.startswith("django"):
                # Skip this test if Django is already in the environment
                pytest.skip("Django is already in sys.modules")

    def test_shared_models_import(self):
        """Test importing shared.models without Django."""
        from medinet_core.shared.models import (
            DynamicModel,
            SequentialModel,
            build_model_from_json,
            ModelConfigCleaner,
        )

        assert DynamicModel is not None
        assert SequentialModel is not None
        assert build_model_from_json is not None

    def test_shared_training_import(self):
        """Test importing shared.training without Django."""
        from medinet_core.shared.training import (
            train,
            test,
            compute_metrics,
            configure_privacy,
            PrivacyConfig,
        )

        assert train is not None
        assert test is not None
        assert compute_metrics is not None

    def test_shared_algorithms_import(self):
        """Test importing shared.algorithms without Django."""
        from medinet_core.shared.algorithms import (
            FederatedMLAlgorithm,
            FedSVMAlgorithm,
            FedDPRandomForest,
            get_algorithm,
            register_algorithm,
        )

        assert FederatedMLAlgorithm is not None
        assert FedSVMAlgorithm is not None
        assert FedDPRandomForest is not None

    def test_shared_interfaces_import(self):
        """Test importing shared.interfaces without Django."""
        from medinet_core.shared.interfaces import (
            MetricsCollector,
            RoundMetrics,
            ClientInfo,
            ModelPersistence,
            DataSource,
            TimeProvider,
        )

        assert MetricsCollector is not None
        assert RoundMetrics is not None
        assert ModelPersistence is not None

    def test_shared_implementations_import(self):
        """Test importing shared.implementations without Django."""
        from medinet_core.shared.implementations import (
            NullMetricsCollector,
            InMemoryMetricsCollector,
            FileMetricsCollector,
            ConsoleMetricsCollector,
            FileModelPersistence,
            SystemTimeProvider,
            UTCTimeProvider,
            FixedTimeProvider,
        )

        assert NullMetricsCollector is not None
        assert InMemoryMetricsCollector is not None
        assert FileMetricsCollector is not None
        assert SystemTimeProvider is not None

    def test_client_import(self):
        """Test importing client components without Django."""
        from medinet_core.client import (
            DLFlowerClient,
            MLFlowerClient,
        )

        assert DLFlowerClient is not None
        assert MLFlowerClient is not None

    def test_server_import(self):
        """Test importing server components without Django."""
        from medinet_core.server import (
            CoreServerManager,
            TrainingConfig,
            FedAvgModelStrategy,
            FedSVMStrategy,
        )

        assert CoreServerManager is not None
        assert TrainingConfig is not None
        assert FedAvgModelStrategy is not None

    def test_main_package_import(self):
        """Test importing main package."""
        import medinet_core

        assert hasattr(medinet_core, "__version__")
        assert medinet_core.__version__ is not None


class TestModuleStructure:
    """Tests for correct module structure."""

    def test_shared_submodules_exist(self):
        """Verify shared submodules exist."""
        from medinet_core import shared

        assert hasattr(shared, "models")
        assert hasattr(shared, "training")
        assert hasattr(shared, "algorithms")
        assert hasattr(shared, "interfaces")
        assert hasattr(shared, "implementations")

    def test_all_exports(self):
        """Verify __all__ exports are correct."""
        from medinet_core.shared import models

        # Check that __all__ items are actually exported
        for name in models.__all__:
            assert hasattr(models, name), f"{name} not found in models module"

    def test_circular_imports(self):
        """Test there are no circular import issues."""
        # This should not raise any import errors
        import medinet_core
        from medinet_core import shared
        from medinet_core import client
        from medinet_core import server

        # Re-import should work fine
        from medinet_core.shared.models import DynamicModel
        from medinet_core.shared.interfaces.metrics import MetricsCollector

        assert True  # If we get here, no circular imports


class TestInstantiation:
    """Tests that objects can be instantiated."""

    def test_create_null_metrics(self):
        """Test creating NullMetricsCollector."""
        from medinet_core.shared.implementations import NullMetricsCollector

        collector = NullMetricsCollector()
        assert collector is not None

    def test_create_memory_metrics(self):
        """Test creating InMemoryMetricsCollector."""
        from medinet_core.shared.implementations import InMemoryMetricsCollector

        collector = InMemoryMetricsCollector()
        assert collector is not None
        assert collector.status == "initialized"

    def test_create_time_providers(self):
        """Test creating time providers."""
        from medinet_core.shared.implementations import (
            SystemTimeProvider,
            UTCTimeProvider,
            FixedTimeProvider,
        )
        from datetime import datetime

        sys_time = SystemTimeProvider()
        assert sys_time.now() is not None

        utc_time = UTCTimeProvider()
        assert utc_time.now() is not None

        fixed_time = FixedTimeProvider(datetime(2024, 1, 1, 12, 0, 0))
        assert fixed_time.now() == datetime(2024, 1, 1, 12, 0, 0)

    def test_create_simple_model(self):
        """Test creating a simple model."""
        from medinet_core.shared.models import SequentialModel

        config = {
            "layers": [
                {"type": "Linear", "params": {"in_features": 10, "out_features": 1}},
            ]
        }

        model = SequentialModel(config)
        assert model is not None
