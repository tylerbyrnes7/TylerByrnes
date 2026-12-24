"""Tests for local runtime executable detection."""

from pathlib import Path

from backend.app.runtimes.installation import detect_executable


def test_detect_executable_finds_existing_absolute_path(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    result = detect_executable(executable)

    assert result == executable.resolve()


def test_detect_executable_returns_none_for_missing_absolute_path(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "missing.exe"

    assert detect_executable(executable) is None


def test_detect_executable_resolves_command_from_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    monkeypatch.setattr(
        "backend.app.runtimes.installation.shutil.which",
        lambda command: str(executable) if command == "ollama" else None,
    )

    result = detect_executable(Path("ollama"))

    assert result == executable.resolve()


def test_detect_executable_returns_none_when_command_is_not_on_path(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "backend.app.runtimes.installation.shutil.which",
        lambda command: None,
    )

    assert detect_executable(Path("ollama")) is None
