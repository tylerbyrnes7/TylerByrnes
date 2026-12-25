"""Safe lifecycle management for locally managed AI runtime processes."""

import asyncio
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from backend.app.runtimes.installation import detect_executable


class RuntimeProcessError(RuntimeError):
    """Raised when a runtime process cannot be managed safely."""


class RuntimeProcessManager:
    """Manage only runtime processes started by this application."""

    def __init__(
        self,
        *,
        executable_path: Path,
        models_path: Path,
        base_url: str,
        startup_timeout_seconds: int = 30,
    ) -> None:
        self.executable_path = executable_path
        self.models_path = models_path
        self.base_url = base_url.rstrip("/")
        self.startup_timeout_seconds = startup_timeout_seconds
        self._process: asyncio.subprocess.Process | None = None
        self._resolved_executable: Path | None = None
        self._lock = asyncio.Lock()

    @property
    def managed_by_application(self) -> bool:
        """Return whether this manager owns a running process."""

        return self._process is not None and self._process.returncode is None

    async def _is_api_available(self) -> bool:
        """Check whether the runtime API is responding."""

        import httpx

        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(f"{self.base_url}/api/version")

            return response.is_success

        except httpx.RequestError:
            return False

    async def status(self) -> dict[str, Any]:
        """Report process ownership and runtime API availability."""

        available = await self._is_api_available()

        process = self._process

        if process is not None and process.returncode is not None:
            self._process = None
            process = None

        return {
            "available": available,
            "managed_by_application": self.managed_by_application,
            "process_id": (
                process.pid
                if process is not None and process.returncode is None
                else None
            ),
        }

    async def start(self) -> dict[str, Any]:
        """Start the runtime without racing another lifecycle operation."""

        async with self._lock:
            return await self._start_locked()

    async def _start_locked(self) -> dict[str, Any]:
        """Start the runtime while holding the lifecycle lock."""

        current_status = await self.status()

        if current_status["available"]:
            return {
                **current_status,
                "started": False,
                "message": (
                    "Runtime is already available; "
                    "its existing process was not modified."
                ),
            }

        executable = detect_executable(self.executable_path)

        if executable is None:
            raise RuntimeProcessError(
                "The configured runtime executable could not be found."
            )

        self._resolved_executable = executable

        environment = os.environ.copy()
        environment["OLLAMA_MODELS"] = str(self.models_path.resolve())
        environment["OLLAMA_HOST"] = urlsplit(self.base_url).netloc

        try:
            process = await asyncio.create_subprocess_exec(
                str(executable),
                "serve",
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise RuntimeProcessError(
                "The runtime process could not be started."
            ) from exc

        self._process = process

        try:
            await asyncio.wait_for(
                self._wait_until_available(),
                timeout=self.startup_timeout_seconds,
            )
        except TimeoutError as exc:
            await self._stop_owned_process()
            raise RuntimeProcessError(
                "The runtime did not become available before the startup timeout."
            ) from exc
        except BaseException:
            await self._stop_owned_process()
            raise

        return {
            "available": True,
            "managed_by_application": True,
            "process_id": process.pid,
            "started": True,
            "executable_path": str(executable),
        }

    async def _wait_until_available(self) -> None:
        """Wait until the runtime API responds or the process exits."""

        while True:
            if self._process is None:
                raise RuntimeProcessError(
                    "The runtime process exited during startup."
                )

            if self._process.returncode is not None:
                self._process = None
                raise RuntimeProcessError(
                    "The runtime process exited before becoming available."
                )

            if await self._is_api_available():
                return

            await asyncio.sleep(0.25)

    async def _stop_owned_process(self) -> None:
        """Terminate only the process owned by this manager."""

        process = self._process

        if process is None:
            return

        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

                await process.wait()

        self._process = None

    async def stop(self) -> dict[str, Any]:
        """Stop the process only when this manager owns it."""

        async with self._lock:
            if not self.managed_by_application:
                self._process = None

                return {
                    "stopped": False,
                    "managed_by_application": False,
                    "message": "No application-managed runtime process to stop.",
                }

            await self._stop_owned_process()

            return {
                "stopped": True,
                "managed_by_application": False,
                "process_id": None,
            }