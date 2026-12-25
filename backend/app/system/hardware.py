"""Cross-platform, best-effort hardware inventory for local AI planning."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import psutil
from pydantic import BaseModel, Field


class GPUInfo(BaseModel):
    """A detected graphics adapter; unknown memory is represented as None."""

    name: str
    vendor: str = "unknown"
    total_memory_mb: int | None = None
    free_memory_mb: int | None = None
    driver_version: str | None = None
    detection_method: str


class PhysicalDiskInfo(BaseModel):
    """A physical storage device."""

    name: str
    size_bytes: int | None = None
    interface_type: str | None = None
    device_id: str | None = None


class VolumeInfo(BaseModel):
    """A mounted filesystem volume or partition."""

    device: str
    mountpoint: str
    filesystem: str
    total_bytes: int | None = None
    used_bytes: int | None = None
    free_bytes: int | None = None


class HardwareReport(BaseModel):
    """Hardware and operating-system information available to this process."""

    operating_system: str
    operating_system_version: str
    architecture: str
    python_version: str
    cpu_name: str
    logical_cpu_count: int
    physical_cpu_count: int | None
    total_ram_mb: int
    available_ram_mb: int
    storage_total_gb: float
    storage_free_gb: float
    storage_unit: str = "GiB"
    physical_disks: list[PhysicalDiskInfo] = Field(default_factory=list)
    volumes: list[VolumeInfo] = Field(default_factory=list)
    gpus: list[GPUInfo] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _run(command: list[str], timeout: float = 3.0) -> str | None:
    """Run a short, read-only system inspection command safely."""

    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def _cpu_name() -> str:
    """Return a best-effort CPU brand string without requiring admin access."""

    if platform.system() == "Windows":
        return os.environ.get("PROCESSOR_IDENTIFIER", "Unknown CPU")

    if platform.system() == "Darwin":
        value = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        return value or platform.processor() or "Apple / Intel CPU (name unavailable)"

    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", maxsplit=1)[-1].strip()
    except OSError:
        pass

    return platform.processor() or "Unknown CPU"


def _nvidia_gpus() -> list[GPUInfo]:
    output = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []

    devices: list[GPUInfo] = []
    for line in output.splitlines():
        columns = [part.strip() for part in line.split(",")]
        if len(columns) < 4:
            continue
        total_memory: int | None
        free_memory: int | None
        try:
            total_memory = int(columns[1])
            free_memory = int(columns[2])
        except ValueError:
            total_memory = free_memory = None
        devices.append(
            GPUInfo(
                name=columns[0],
                vendor="NVIDIA",
                total_memory_mb=total_memory,
                free_memory_mb=free_memory,
                driver_version=columns[3] or None,
                detection_method="nvidia-smi",
            )
        )
    return devices


def _generic_gpus() -> list[GPUInfo]:
    """Detect adapter names on systems without nvidia-smi; VRAM may be unknown."""

    system = platform.system()
    if system == "Windows":
        output = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ],
            timeout=5.0,
        )
        names = output.splitlines() if output else []
        method = "Windows CIM"
    elif system == "Darwin":
        output = _run(["system_profiler", "SPDisplaysDataType"], timeout=5.0)
        names = []
        if output:
            for line in output.splitlines():
                stripped = line.strip()
                if stripped.startswith("Chipset Model:"):
                    names.append(stripped.split(":", maxsplit=1)[1].strip())
        method = "system_profiler"
    else:
        output = _run(["lspci"])
        names = []
        if output:
            for line in output.splitlines():
                lowered = line.lower()
                if any(
                    token in lowered
                    for token in (
                        "vga compatible controller",
                        "3d controller",
                        "display controller",
                    )
                ):
                    names.append(line.split(":", maxsplit=2)[-1].strip())
        method = "lspci"

    return [
        GPUInfo(name=name, vendor="unknown", detection_method=method)
        for name in dict.fromkeys(names)
        if name
    ]


def detect_gpus() -> list[GPUInfo]:
    """Detect NVIDIA GPU memory when possible, otherwise list available adapters."""

    return _nvidia_gpus() or _generic_gpus()


def _physical_disks() -> list[PhysicalDiskInfo]:
    """Detect physical disks where a supported system command is available."""

    system = platform.system()

    if system == "Windows":
        command = (
            "Get-CimInstance Win32_DiskDrive | "
            "Select-Object Model,DeviceID,Size,InterfaceType | "
            "ConvertTo-Json -Compress"
        )
        output = _run(["powershell", "-NoProfile", "-Command", command], timeout=8.0)
        if not output:
            return []

        try:
            records = json.loads(output)
            if isinstance(records, dict):
                records = [records]
            return [
                PhysicalDiskInfo(
                    name=str(item.get("Model") or "Unknown disk").strip(),
                    device_id=item.get("DeviceID"),
                    size_bytes=int(item["Size"]) if item.get("Size") else None,
                    interface_type=item.get("InterfaceType"),
                )
                for item in records
            ]
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    if system == "Linux":
        output = _run(
            ["lsblk", "-b", "-J", "-d", "-o", "NAME,SIZE,MODEL,TRAN"],
            timeout=5.0,
        )
        if not output:
            return []
        try:
            devices = json.loads(output).get("blockdevices", [])
            return [
                PhysicalDiskInfo(
                    name=str(item.get("model") or item.get("name") or "Unknown disk").strip(),
                    device_id=item.get("name"),
                    size_bytes=int(item["size"]) if item.get("size") else None,
                    interface_type=item.get("tran"),
                )
                for item in devices
                if item.get("size") is not None
            ]
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    return []


def _volumes() -> list[VolumeInfo]:
    """Inspect mounted filesystems without counting the same volume twice."""

    volumes: list[VolumeInfo] = []
    seen: set[str] = set()

    for partition in psutil.disk_partitions(all=False):
        mountpoint = partition.mountpoint
        if mountpoint in seen:
            continue
        seen.add(mountpoint)

        try:
            usage = shutil.disk_usage(mountpoint)
        except (OSError, PermissionError):
            usage = None

        volumes.append(
            VolumeInfo(
                device=partition.device,
                mountpoint=mountpoint,
                filesystem=partition.fstype or "unknown",
                total_bytes=usage.total if usage else None,
                used_bytes=usage.used if usage else None,
                free_bytes=usage.free if usage else None,
            )
        )

    return volumes


def detect_hardware() -> HardwareReport:
    """Collect a best-effort hardware report on Windows, Linux and macOS."""

    memory = psutil.virtual_memory()
    home_disk = shutil.disk_usage(Path.home())
    limitations: list[str] = []
    gpus = detect_gpus()
    physical_disks = _physical_disks()
    volumes = _volumes()

    if not physical_disks:
        limitations.append(
            "Physical disk inventory is unavailable on this system or could not "
            "be read with the available system tools."
        )

    if not volumes:
        limitations.append("No mounted filesystem volumes could be inspected.")

    if not gpus:
        limitations.append(
            "No graphics adapter was detected by the available system tools. "
            "This does not prove that the computer has no GPU."
        )
    elif any(gpu.total_memory_mb is None for gpu in gpus):
        limitations.append(
            "GPU adapter name was detected, but dedicated/shared graphics memory "
            "could not be measured reliably."
        )

    return HardwareReport(
        operating_system=platform.system(),
        operating_system_version=platform.version(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        cpu_name=_cpu_name(),
        logical_cpu_count=os.cpu_count() or 1,
        physical_cpu_count=psutil.cpu_count(logical=False),
        total_ram_mb=round(memory.total / (1024**2)),
        available_ram_mb=round(memory.available / (1024**2)),
        storage_total_gb=round(home_disk.total / (1024**3), 2),
        storage_free_gb=round(home_disk.free / (1024**3), 2),
        storage_unit="GiB",
        physical_disks=physical_disks,
        volumes=volumes,
        gpus=gpus,
        limitations=limitations,
    )
