
"""Common exceptions raised by AI runtime adapters."""


class RuntimeUnavailableError(RuntimeError):
    """Raised when an AI runtime cannot be reached."""


class RuntimeExecutionError(RuntimeError):
    """Raised when an AI runtime fails to execute an operation."""
