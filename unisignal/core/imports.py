"""Utilities for managing optional dependencies across the application."""

import functools
import importlib.util
from typing import Any, Callable


def is_module_available(module_name: str) -> bool:
    """Check if a module is installed without importing it."""
    return importlib.util.find_spec(module_name) is not None


def require_module(module_name: str, install_instruction: str = "") -> Callable:
    """
    Decorator to enforce optional dependencies at runtime.

    Raises an ImportError only when the decorated function is called,
    preventing application crashes during initial imports.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not is_module_available(module_name):
                msg = (
                    f"Module '{module_name}' is required to execute `{func.__name__}`. "
                    f"Please install it to use this feature."
                )
                if install_instruction:
                    msg += f" ({install_instruction})"
                raise ImportError(msg)
            return func(*args, **kwargs)

        return wrapper

    return decorator
