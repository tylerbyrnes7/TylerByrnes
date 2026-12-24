"""Utilities for detecting locally installed AI runtime executables."""

import shutil
from pathlib import Path


def detect_executable(configured_path: Path) -> Path | None:
    """Resolve an executable path, returning None when it is not installed.

    Explicit paths are checked directly. Bare executable names are resolved
    through the system PATH.
    """

    candidate = configured_path.expanduser()

    if candidate.is_absolute() or candidate.parent != Path("."):
        if candidate.is_file():
            return candidate.resolve()

        return None

    resolved_path = shutil.which(str(candidate))

    if resolved_path is None:
        return None

    return Path(resolved_path).resolve()