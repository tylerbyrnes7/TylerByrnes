"""Tests for safe runtime process management."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.app.runtimes.process_manager as manager_module
from backend.app.runtimes.process_manager import (
    RuntimeProcessError,
    RuntimeProcessManager,
)


@pytest.fixture
def manager(tmp_path: Path) -> RuntimeProcessManager:
    """Create a process manager with isolated test paths."""

    return RuntimeProcessManager(
        executable_path=tmp_path / "ollama.exe",
        models_path=tmp_path / "models",
        base_url="http://127.0.0.1:11434",
        startup_timeout_seconds=1,
    )


@pytest.mark.asyncio
async def test_start_does_not_claim_external_process(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already available runtime must not be claimed or modified."""

    monkeypatch.setattr(
        manager,
        "_is_api_available",
        AsyncMock(return_value=True),
    )

    result = await manager.start()

    assert result["available"] is True
    assert result["started"] is False
    assert result["managed_by_application"] is False
    assert manager.managed_by_application is False


@pytest.mark.asyncio
async def test_start_launches_process_and_waits_for_api(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Starting an unavailable runtime should launch and track it."""

    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    process = MagicMock()
    process.pid = 1234
    process.returncode = None
    process.wait = AsyncMock()

    monkeypatch.setattr(
        manager_module,
        "detect_executable",
        lambda _: executable,
    )
    subprocess_mock = AsyncMock(return_value=process)
    monkeypatch.setattr(
        manager_module.asyncio,
        "create_subprocess_exec",
        subprocess_mock,
    )

    availability = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(manager, "_is_api_available", availability)

    result = await manager.start()

    assert result["started"] is True
    assert result["available"] is True
    assert result["managed_by_application"] is True
    assert result["process_id"] == 1234

    process_call = subprocess_mock.call_args
    assert process_call.args == (str(executable), "serve")
    assert process_call.kwargs["env"]["OLLAMA_MODELS"] == str(
        manager.models_path.resolve()
    )
    assert process_call.kwargs["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"

    assert manager.managed_by_application is True


@pytest.mark.asyncio
async def test_stop_terminates_only_owned_process(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping should terminate the process owned by this manager."""

    process = MagicMock()
    process.pid = 1234
    process.returncode = None
    process.wait = AsyncMock()

    manager._process = process

    result = await manager.stop()

    process.terminate.assert_called_once()
    process.wait.assert_awaited_once()
    process.kill.assert_not_called()

    assert result["stopped"] is True
    assert manager.managed_by_application is False


@pytest.mark.asyncio
async def test_stop_does_not_terminate_external_process(
    manager: RuntimeProcessManager,
) -> None:
    """Stopping without an owned process must do nothing."""

    result = await manager.stop()

    assert result["stopped"] is False
    assert result["managed_by_application"] is False


@pytest.mark.asyncio
async def test_start_fails_when_executable_is_missing(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing executable must prevent process creation."""

    monkeypatch.setattr(
        manager,
        "_is_api_available",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        manager_module,
        "detect_executable",
        lambda _: None,
    )

    with pytest.raises(RuntimeProcessError, match="could not be found"):
        await manager.start()


@pytest.mark.asyncio
async def test_start_timeout_cleans_up_owned_process(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A startup timeout must terminate the process it launched."""

    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    process = MagicMock()
    process.pid = 1234
    process.returncode = None
    process.wait = AsyncMock()

    monkeypatch.setattr(
        manager_module,
        "detect_executable",
        lambda _: executable,
    )
    monkeypatch.setattr(
        manager_module.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=process),
    )
    monkeypatch.setattr(
        manager,
        "_is_api_available",
        AsyncMock(return_value=False),
    )

    with pytest.raises(RuntimeProcessError, match="startup timeout"):
        await manager.start()

    process.terminate.assert_called_once()
    process.wait.assert_awaited_once()
    assert manager.managed_by_application is False


@pytest.mark.asyncio
async def test_start_handles_process_exiting_early(
    manager: RuntimeProcessManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An early process exit must be reported as a startup failure."""

    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    process = MagicMock()
    process.pid = 1234
    process.returncode = 1
    process.wait = AsyncMock()

    monkeypatch.setattr(
        manager_module,
        "detect_executable",
        lambda _: executable,
    )
    monkeypatch.setattr(
        manager_module.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=process),
    )
    monkeypatch.setattr(
        manager,
        "_is_api_available",
        AsyncMock(return_value=False),
    )

    with pytest.raises(RuntimeProcessError, match="exited before becoming available"):
        await manager.start()

    assert manager.managed_by_application is False


@pytest.mark.asyncio
async def test_stop_kills_process_when_terminate_times_out(
    manager: RuntimeProcessManager,
) -> None:
    """A process that ignores termination should be killed as a fallback."""

    process = MagicMock()
    process.pid = 1234
    process.returncode = None
    process.wait = AsyncMock(
        side_effect=[
            asyncio.TimeoutError,
            None,
        ]
    )

    manager._process = process

    result = await manager.stop()

    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.await_count == 2
    assert result["stopped"] is True
    assert manager.managed_by_application is False