"""
MediNet Core - Data Source Interface

Abstract interface for data loading.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

import pandas as pd


class DataSource(ABC):
    """
    Abstract base class for data sources.

    Implementations can load data from Django models, SQLite, CSV files, etc.
    This interface allows the FL code to load data without knowing
    the underlying storage mechanism.
    """

    @abstractmethod
    def load_dataframe(self, dataset_id: int) -> pd.DataFrame:
        """
        Load dataset as a pandas DataFrame.

        Args:
            dataset_id: Identifier for the dataset

        Returns:
            DataFrame with the dataset
        """
        pass

    @abstractmethod
    def get_file_path(self, dataset_id: int) -> str:
        """
        Get the file path for a dataset.

        Args:
            dataset_id: Identifier for the dataset

        Returns:
            Path to the dataset file
        """
        pass

    @abstractmethod
    def get_metadata(self, dataset_id: int) -> Dict[str, Any]:
        """
        Get metadata for a dataset.

        Args:
            dataset_id: Identifier for the dataset

        Returns:
            Dictionary with dataset metadata
        """
        pass

    def get_feature_names(self, dataset_id: int) -> Optional[list]:
        """
        Get feature names for a dataset.

        Args:
            dataset_id: Identifier for the dataset

        Returns:
            List of feature names, or None if not available
        """
        metadata = self.get_metadata(dataset_id)
        return metadata.get("feature_names")

    def get_target_column(self, dataset_id: int) -> Optional[str]:
        """
        Get the target column name for a dataset.

        Args:
            dataset_id: Identifier for the dataset

        Returns:
            Target column name, or None if not available
        """
        metadata = self.get_metadata(dataset_id)
        return metadata.get("target_column")
