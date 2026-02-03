"""
MediNet Core - System Time Provider

Standard datetime-based time provider.
"""

from datetime import datetime

from medinet_core.shared.interfaces.time import TimeProvider


class SystemTimeProvider(TimeProvider):
    """
    System time provider using datetime.

    Uses standard Python datetime for time operations.
    This is the default implementation for standalone usage.
    """

    def now(self) -> datetime:
        """
        Get current timestamp.

        Returns:
            Current datetime (timezone-naive)
        """
        return datetime.now()


class UTCTimeProvider(TimeProvider):
    """
    UTC time provider.

    Uses UTC timezone for all time operations.
    Useful for distributed systems where timezone consistency matters.
    """

    def now(self) -> datetime:
        """
        Get current UTC timestamp.

        Returns:
            Current datetime in UTC (timezone-naive)
        """
        return datetime.utcnow()


class FixedTimeProvider(TimeProvider):
    """
    Fixed time provider for testing.

    Always returns a fixed timestamp, useful for deterministic tests.
    """

    def __init__(self, fixed_time: datetime):
        """
        Initialize with a fixed time.

        Args:
            fixed_time: The datetime to always return
        """
        self._fixed_time = fixed_time

    def now(self) -> datetime:
        """
        Get the fixed timestamp.

        Returns:
            The fixed datetime
        """
        return self._fixed_time

    def set_time(self, new_time: datetime) -> None:
        """
        Update the fixed time.

        Args:
            new_time: New datetime to use
        """
        self._fixed_time = new_time

    def advance(self, **kwargs) -> datetime:
        """
        Advance time by a timedelta.

        Args:
            **kwargs: Arguments to pass to timedelta (days, hours, minutes, etc.)

        Returns:
            The new fixed datetime
        """
        from datetime import timedelta
        self._fixed_time += timedelta(**kwargs)
        return self._fixed_time
