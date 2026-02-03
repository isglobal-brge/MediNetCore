"""
MediNet Core - Time Provider Interface

Abstract interface for time/timestamp providers.
"""

from abc import ABC, abstractmethod
from datetime import datetime


class TimeProvider(ABC):
    """
    Abstract base class for time providers.

    Allows using django.utils.timezone in production and
    standard datetime or fixed time in tests.
    """

    @abstractmethod
    def now(self) -> datetime:
        """
        Get current timestamp.

        Returns:
            Current datetime
        """
        pass

    def today(self) -> datetime:
        """
        Get today's date.

        Returns:
            Today's date as datetime
        """
        return self.now().replace(hour=0, minute=0, second=0, microsecond=0)

    def timestamp(self) -> float:
        """
        Get current timestamp as Unix time.

        Returns:
            Current time as Unix timestamp
        """
        return self.now().timestamp()

    def iso_format(self) -> str:
        """
        Get current time in ISO format.

        Returns:
            Current time as ISO 8601 string
        """
        return self.now().isoformat()
