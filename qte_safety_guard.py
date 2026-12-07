"""
qte_safety_guard.py — Hardware Thermal, Power, VRAM & Windows TDR Safety Watchdog
for RHC-QTE / Awen Grid GPU Compute Suites (Paper VI+).

Zero external pip dependencies:
- Direct sub-millisecond NVML polling via ctypes (`nvml.dll`) matched by GPU Name / PCI Bus / UUID
  (immune to PCIe-index vs. PyTorch CUDA_DEVICE_ORDER mismatches).
- Native Windows kernel32 CPU utilization & physical RAM headroom monitoring.
- Auto-detects live AMD Ryzen 5800X3D CPU temperature if HWiNFO64 (Shared Memory),
  LibreHardwareMonitor (WMI), or OpenHardwareMonitor (WMI) is running; reports N/A honestly
  when unprivileged Windows blocks Ring-0 SMU temperature reads (never fabricates readings).
- Hard cutoffs:
    * RTX 4070        : 75.0 C
    * RTX 2080 SUPER  : 78.0 C
    * Ryzen 7 5800X3D : 82.0 C (when sensor bridge active)
    * RM750 Total Est : 600.0 W (live GPU0 + GPU1 + CPU power + platform base)
    * Windows TDR     : 1200.0 ms single-step limit (Windows WDDM cliff = 2000 ms)
    * System RAM      : >= 4.0 GiB free physical RAM (prevents SSD pagefile thrashing)
    * Display VRAM    : pre-flight & live free VRAM floors on display-attached GPUs
- On any trip: syncs CUDA, flushes full JSON & CSV telemetry logs + caller state to disk,
  releases VRAM, and raises SafetyTripError for immediate graceful halt.

Copyright (C) 2026 Awen Grid — PolyForm Noncommercial License 1.0.0
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import mmap
import os
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SafetyTripError(RuntimeError):
    """Raised when any hardware thermal, power, VRAM, RAM, or TDR safety limit is breached."""

    def __init__(self, reason: str, snapshot: Optional[Dict[str, Any]] = None, log_path: Optional[str] = None):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot or {}
        self.log_path = log_path


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class SafetyConfig:
    # GPU thermal hard limits matched by case-insensitive substring on NVML device name
    gpu_temp_limits_c: Dict[str, float] = field(default_factory=lambda: {
        "4070": 75.0,
        "2080": 78.0,
    })
    default_gpu_temp_limit_c: float = 75.0
    gpu_temp_warn_margin_c: float = 4.0

    # CPU thermal hard limit (Ryzen 7 5800X3D TjMax = 90 C)
    cpu_temp_limit_c: float = 82.0
    cpu_temp_warn_margin_c: float = 5.0

    # RM750 PSU total estimated system draw clamp (W)
    total_power_limit_w: float = 600.0
    total_power_warn_w: float = 550.0
    platform_base_power_w: float = 75.0      # Motherboard + DDR4 + NVMe + fans + pump
    cpu_idle_power_w: float = 25.0           # 5800X3D package idle baseline
    cpu_dynamic_tdp_w: float = 80.0          # Scales 25 W -> 105 W across 0..100% load

    # VRAM headroom floors (GiB) — both cards drive displays on this workstation
    preflight_vram_reserve_gib: Dict[str, float] = field(default_factory=lambda: {
        "4070": 1.8,
        "2080": 1.2,
    })
    live_vram_emergency_floor_gib: float = 0.65

    # System physical RAM floor (GiB) — protects against Windows SSD pagefile thrashing
    min_free_ram_gib: float = 4.0

    # Windows WDDM TDR guard (2000 ms causes driver reset)
    max_step_ms: float = 1200.0
    warn_step_ms: float = 500.0

    # Poll interval throttling inside hot loops
    min_poll_interval_s: float = 0.25

    # Whether to trip immediately on NVIDIA HW thermal slowdown or HW power brake bit
    trip_on_hw_throttle: bool = True

    # Log output directory
    log_dir: str = str(Path(__file__).resolve().parent / "logs")


@dataclass
class GPUSnapshot:
    nvml_index: int
    cuda_index: Optional[int]
    name: str
    uuid: str
    pci_bus: int
    temp_c: float
    temp_limit_c: float
    power_w: float
    power_limit_w: float
    vram_used_gib: float
    vram_free_gib: float
    vram_total_gib: float
    util_gpu_pct: int
    util_mem_pct: int
    fan_pct: Optional[int]
    display_active: bool
    throttle_mask: int
    throttle_flags: List[str]


# ---------------------------------------------------------------------------
# Native Windows ctypes NVML Wrapper (Zero Pip Dependencies)
# ---------------------------------------------------------------------------

NVML_SUCCESS = 0
NVML_TEMPERATURE_GPU = 0

# NVML clock throttle reason bitmasks
NVML_THROTTLE_BITS = {
    0x0000000000000004: "SW_POWER_CAP",
    0x0000000000000008: "HW_SLOWDOWN",
    0x0000000000000020: "SW_THERMAL_SLOWDOWN",
    0x0000000000000040: "HW_THERMAL_SLOWDOWN",
    0x0000000000000080: "HW_POWER_BRAKE_SLOWDOWN",
}
NVML_CRITICAL_THROTTLE_MASK = 0x40 | 0x80  # HW_THERMAL_SLOWDOWN | HW_POWER_BRAKE_SLOWDOWN


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class NVMLBackend:
    """Direct ctypes interface to nvml.dll for sub-millisecond GPU telemetry."""

    def __init__(self) -> None:
        self._lib = None
        self._initialized = False
        self._handles: List[ctypes.c_void_p] = []
        self._cuda_bus_map: Dict[int, int] = {}  # pci_bus -> torch cuda index

        dll_candidates = [
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ]
        for path in dll_candidates:
            try:
                self._lib = ctypes.WinDLL(path)
                break
            except OSError:
                continue

        if self._lib is None:
            raise RuntimeError("Could not load nvml.dll. NVIDIA driver telemetry unavailable.")

        self._bind_functions()
        rc = self._lib.nvmlInit_v2()
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed with code {rc}")
        self._initialized = True

        count = ctypes.c_uint(0)
        rc = self._lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetCount_v2 failed with code {rc}")

        for idx in range(count.value):
            h = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(h)) == NVML_SUCCESS:
                self._handles.append(h)

        self._discover_torch_cuda_mapping()

    def _bind_functions(self) -> None:
        lib = self._lib
        lib.nvmlInit_v2.restype = ctypes.c_int
        lib.nvmlShutdown.restype = ctypes.c_int
        lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        lib.nvmlDeviceGetName.restype = ctypes.c_int
        lib.nvmlDeviceGetUUID.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        lib.nvmlDeviceGetUUID.restype = ctypes.c_int
        lib.nvmlDeviceGetPciInfo_v3.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)]
        lib.nvmlDeviceGetPciInfo_v3.restype = ctypes.c_int
        lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
        lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        lib.nvmlDeviceGetEnforcedPowerLimit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetEnforcedPowerLimit.restype = ctypes.c_int
        lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
        lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
        lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        lib.nvmlDeviceGetFanSpeed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        lib.nvmlDeviceGetFanSpeed.restype = ctypes.c_int
        lib.nvmlDeviceGetDisplayActive.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.nvmlDeviceGetDisplayActive.restype = ctypes.c_int
        lib.nvmlDeviceGetCurrentClocksThrottleReasons.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulonglong),
        ]
        lib.nvmlDeviceGetCurrentClocksThrottleReasons.restype = ctypes.c_int

    def _discover_torch_cuda_mapping(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    self._cuda_bus_map[int(props.pci_bus_id)] = i
        except Exception:
            pass

    def poll(self, config: SafetyConfig) -> List[GPUSnapshot]:
        lib = self._lib
        out: List[GPUSnapshot] = []
        gib = float(1024 ** 3)

        for nvml_idx, h in enumerate(self._handles):
            name_buf = ctypes.create_string_buffer(96)
            lib.nvmlDeviceGetName(h, name_buf, 96)
            name = name_buf.value.decode("utf-8", errors="replace")

            uuid_buf = ctypes.create_string_buffer(96)
            lib.nvmlDeviceGetUUID(h, uuid_buf, 96)
            uuid = uuid_buf.value.decode("utf-8", errors="replace")

            pci = _NvmlPciInfo()
            lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(pci))
            pci_bus = int(pci.bus)

            temp = ctypes.c_uint(0)
            lib.nvmlDeviceGetTemperature(h, NVML_TEMPERATURE_GPU, ctypes.byref(temp))

            pwr_mw = ctypes.c_uint(0)
            lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(pwr_mw))

            pwr_lim_mw = ctypes.c_uint(0)
            lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(pwr_lim_mw))

            mem = _NvmlMemory()
            lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))

            util = _NvmlUtilization()
            lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util))

            fan_val = ctypes.c_uint(0)
            fan_rc = lib.nvmlDeviceGetFanSpeed(h, ctypes.byref(fan_val))
            fan_pct = int(fan_val.value) if fan_rc == NVML_SUCCESS else None

            disp = ctypes.c_int(0)
            disp_rc = lib.nvmlDeviceGetDisplayActive(h, ctypes.byref(disp))
            display_active = bool(disp.value) if disp_rc == NVML_SUCCESS else False

            thr_mask = ctypes.c_ulonglong(0)
            lib.nvmlDeviceGetCurrentClocksThrottleReasons(h, ctypes.byref(thr_mask))
            mask_int = int(thr_mask.value)
            thr_flags = [label for bit, label in NVML_THROTTLE_BITS.items() if mask_int & bit]

            temp_limit = config.default_gpu_temp_limit_c
            name_low = name.lower()
            for key, lim in config.gpu_temp_limits_c.items():
                if key.lower() in name_low:
                    temp_limit = lim
                    break

            out.append(GPUSnapshot(
                nvml_index=nvml_idx,
                cuda_index=self._cuda_bus_map.get(pci_bus),
                name=name,
                uuid=uuid,
                pci_bus=pci_bus,
                temp_c=float(temp.value),
                temp_limit_c=float(temp_limit),
                power_w=round(pwr_mw.value / 1000.0, 2),
                power_limit_w=round(pwr_lim_mw.value / 1000.0, 2),
                vram_used_gib=round(mem.used / gib, 3),
                vram_free_gib=round(mem.free / gib, 3),
                vram_total_gib=round(mem.total / gib, 3),
                util_gpu_pct=int(util.gpu),
                util_mem_pct=int(util.memory),
                fan_pct=fan_pct,
                display_active=display_active,
                throttle_mask=mask_int,
                throttle_flags=thr_flags,
            ))

        return out

    def shutdown(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False


# ---------------------------------------------------------------------------
# Native Windows Host Telemetry (CPU %, RAM, Optional Live CPU Temp Bridge)
# ---------------------------------------------------------------------------

class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _ft_to_int(ft: _FileTime) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


class HostTelemetry:
    """Zero-dependency Windows CPU%, physical RAM, and optional CPU temperature sensor probe."""

    def __init__(self) -> None:
        self._k32 = ctypes.windll.kernel32
        self._prev_times: Optional[Tuple[int, int, int]] = self._read_sys_times()
        self._cpu_temp_source: str = "NONE"
        self._detect_cpu_temp_bridge()

    def _read_sys_times(self) -> Optional[Tuple[int, int, int]]:
        idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
        if self._k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return (_ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user))
        return None

    def read_cpu_pct(self) -> float:
        curr = self._read_sys_times()
        if curr is None or self._prev_times is None:
            self._prev_times = curr
            return 0.0
        d_idle = curr[0] - self._prev_times[0]
        d_kern = curr[1] - self._prev_times[1]
        d_user = curr[2] - self._prev_times[2]
        self._prev_times = curr
        total = d_kern + d_user
        if total <= 0:
            return 0.0
        busy = max(0, total - d_idle)
        return round(100.0 * busy / total, 1)

    def read_ram_gib(self) -> Tuple[float, float, float]:
        ms = _MemoryStatusEx()
        ms.dwLength = ctypes.sizeof(_MemoryStatusEx)
        self._k32.GlobalMemoryStatusEx(ctypes.byref(ms))
        gib = float(1024 ** 3)
        total = round(ms.ullTotalPhys / gib, 2)
        free = round(ms.ullAvailPhys / gib, 2)
        used = round((ms.ullTotalPhys - ms.ullAvailPhys) / gib, 2)
        return used, free, total

    def _try_hwinfo_shared_mem(self) -> Tuple[Optional[float], Optional[float]]:
        """Reads CPU Tctl/Tdie temp (C) and CPU Package Power (W) from HWiNFO64 Shared Memory if active."""
        try:
            # Header of HWiNFO_SENSORS_SHARED_MEM2 is 44 bytes:
            # signature(4s), version(I), revision(I), poll_time(q),
            # offset_sensor(I), size_sensor(I), num_sensor(I),
            # offset_reading(I), size_reading(I), num_reading(I)
            mm = mmap.mmap(-1, 44, tagname=r"Global\HWiNFO_SENS_SM2", access=mmap.ACCESS_READ)
            hdr = mm.read(44)
            mm.close()
            sig, ver, rev, _, off_s, sz_s, num_s, off_r, sz_r, num_r = struct.unpack("<4sIIqIIIIII", hdr)
            if sig != b"HWiS" or num_r == 0 or sz_r < 312:
                return None, None
            total_sz = off_r + sz_r * num_r
            mm2 = mmap.mmap(-1, total_sz, tagname=r"Global\HWiNFO_SENS_SM2", access=mmap.ACCESS_READ)
            buf = mm2.read(total_sz)
            mm2.close()

            cpu_temp = None
            cpu_pwr = None
            # Each reading entry: type(I), sensor_idx(I), reading_id(I), label_orig(128s),
            # label_user(128s), unit(16s), value(d), ...
            # Reading types: 1=TEMP, 5=POWER
            for i in range(num_r):
                base = off_r + i * sz_r
                rtype = struct.unpack_from("<I", buf, base)[0]
                label = buf[base + 12:base + 140].split(b"\x00", 1)[0].decode("latin-1", errors="ignore")
                val = struct.unpack_from("<d", buf, base + 284)[0]
                low = label.lower()
                if rtype == 1 and ("tctl" in low or "tdie" in low or "cpu package" in low):
                    if cpu_temp is None or "tctl" in low:
                        cpu_temp = round(float(val), 1)
                elif rtype == 5 and ("cpu package power" in low or "cpu ppt" in low):
                    if cpu_pwr is None:
                        cpu_pwr = round(float(val), 2)
            return cpu_temp, cpu_pwr
        except Exception:
            return None, None

    def _try_lhm_wmi(self, namespace: str) -> Tuple[Optional[float], Optional[float]]:
        """Checks LibreHardwareMonitor / OpenHardwareMonitor WMI namespace if active."""
        cmd = (
            f"Get-CimInstance -Namespace {namespace} -ClassName Sensor -ErrorAction SilentlyContinue "
            "| Where-Object { ($_.SensorType -eq 'Temperature' -and $_.Name -match 'Tctl|Tdie|Package|Core') "
            "-or ($_.SensorType -eq 'Power' -and $_.Name -match 'Package|PPT') } "
            "| ForEach-Object { \"$($_.SensorType)|$($_.Name)|$($_.Value)\" }"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True, text=True, timeout=1.5
            )
            if res.returncode != 0 or not res.stdout.strip():
                return None, None
            cpu_temp = None
            cpu_pwr = None
            for line in res.stdout.strip().splitlines():
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                stype, sname, sval = parts[0].strip(), parts[1].strip().lower(), float(parts[2].strip())
                if stype == "Temperature" and ("tctl" in sname or "tdie" in sname or "package" in sname):
                    cpu_temp = round(sval, 1)
                elif stype == "Power" and ("package" in sname or "ppt" in sname):
                    cpu_pwr = round(sval, 2)
            return cpu_temp, cpu_pwr
        except Exception:
            return None, None

    def _detect_cpu_temp_bridge(self) -> None:
        t, _ = self._try_hwinfo_shared_mem()
        if t is not None:
            self._cpu_temp_source = "HWiNFO64_SHM"
            return
        for ns, tag in [("root/LibreHardwareMonitor", "LibreHardwareMonitor_WMI"),
                        ("root/OpenHardwareMonitor", "OpenHardwareMonitor_WMI")]:
            t, _ = self._try_lhm_wmi(ns)
            if t is not None:
                self._cpu_temp_source = tag
                return
        self._cpu_temp_source = "NONE"

    @property
    def cpu_temp_source(self) -> str:
        return self._cpu_temp_source

    def read_cpu_temp_and_power(self) -> Tuple[Optional[float], Optional[float]]:
        if self._cpu_temp_source == "HWiNFO64_SHM":
            return self._try_hwinfo_shared_mem()
        if self._cpu_temp_source == "LibreHardwareMonitor_WMI":
            return self._try_lhm_wmi("root/LibreHardwareMonitor")
        if self._cpu_temp_source == "OpenHardwareMonitor_WMI":
            return self._try_lhm_wmi("root/OpenHardwareMonitor")
        return None, None


# ---------------------------------------------------------------------------
# Main Safety Guard
# ---------------------------------------------------------------------------

class QTESafetyGuard:
    """
    Active hardware watchdog for multi-GPU RHC-QTE experiments.

    Usage:
        with QTESafetyGuard("paper6_512_continuum") as guard:
            guard.preflight_check(required_vram_gib={0: 4.5})
            for step in range(steps):
                t0 = time.perf_counter()
                ... # launch single CUDA kernel step
                torch.cuda.synchronize()
                guard.check(step=step, step_ms=(time.perf_counter() - t0) * 1000.0)
    """

    def __init__(self, run_name: str = "qte_run", config: Optional[SafetyConfig] = None, verbose: bool = True):
        self.run_name = run_name
        self.config = config or SafetyConfig()
        self.verbose = verbose
        self.nvml = NVMLBackend()
        self.host = HostTelemetry()
        self.history: List[Dict[str, Any]] = []
        self.warnings: List[str] = []
        self.tripped_reason: Optional[str] = None
        self._last_poll_t: float = 0.0
        self._start_t: float = time.perf_counter()
        self._run_ts: str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
        self._flushed: bool = False

        Path(self.config.log_dir).mkdir(parents=True, exist_ok=True)
        self.json_path = Path(self.config.log_dir) / f"{self.run_name}_{self._run_ts}.json"
        self.csv_path = Path(self.config.log_dir) / f"{self.run_name}_{self._run_ts}.csv"

    def __enter__(self) -> "QTESafetyGuard":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is KeyboardInterrupt:
            self.warnings.append("User KeyboardInterrupt — flushing telemetry and releasing VRAM.")
        if not self._flushed:
            self.flush_logs(status="TRIPPED" if self.tripped_reason else ("INTERRUPTED" if exc_type else "COMPLETED"))
        if exc_type is not None:
            self._release_cuda_memory()
        self.nvml.shutdown()
        return False

    def sample(self, step: int = -1, step_ms: Optional[float] = None, extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        gpus = self.nvml.poll(self.config)
        cpu_pct = self.host.read_cpu_pct()
        ram_used, ram_free, ram_total = self.host.read_ram_gib()
        cpu_temp_c, cpu_pwr_sensor_w = self.host.read_cpu_temp_and_power()

        gpu_total_w = round(sum(g.power_w for g in gpus), 2)
        if cpu_pwr_sensor_w is not None:
            cpu_power_w = cpu_pwr_sensor_w
            cpu_power_mode = self.host.cpu_temp_source
        else:
            cpu_power_w = round(self.config.cpu_idle_power_w + self.config.cpu_dynamic_tdp_w * (cpu_pct / 100.0), 2)
            cpu_power_mode = "MODEL_5800X3D"

        est_total_w = round(gpu_total_w + cpu_power_w + self.config.platform_base_power_w, 2)

        snap: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - self._start_t, 3),
            "step": step,
            "step_ms": round(step_ms, 3) if step_ms is not None else None,
            "gpus": [asdict(g) for g in gpus],
            "gpu_total_w": gpu_total_w,
            "cpu_pct": cpu_pct,
            "cpu_temp_c": cpu_temp_c,
            "cpu_temp_source": self.host.cpu_temp_source,
            "cpu_power_w": cpu_power_w,
            "cpu_power_mode": cpu_power_mode,
            "platform_base_w": self.config.platform_base_power_w,
            "est_total_system_w": est_total_w,
            "ram_used_gib": ram_used,
            "ram_free_gib": ram_free,
            "ram_total_gib": ram_total,
            "extra_metrics": extra_metrics or {},
        }
        self.history.append(snap)
        self._last_poll_t = time.perf_counter()
        return snap

    def preflight_check(self, required_vram_gib_by_cuda: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
        """Verifies safe temperatures, power, RAM, and VRAM reserves BEFORE allocating large grids."""
        snap = self.sample(step=-1)
        self._evaluate_limits(snap, is_preflight=True)

        if required_vram_gib_by_cuda:
            for cuda_idx, req_gib in required_vram_gib_by_cuda.items():
                matched = [g for g in snap["gpus"] if g["cuda_index"] == cuda_idx]
                if not matched:
                    self._trip(f"PREFLIGHT: Requested CUDA device cuda:{cuda_idx} not found in NVML.", snap)
                g = matched[0]
                reserve = 1.2
                for key, val in self.config.preflight_vram_reserve_gib.items():
                    if key.lower() in g["name"].lower():
                        reserve = val
                        break
                avail_for_run = g["vram_free_gib"] - reserve
                if req_gib > avail_for_run:
                    self._trip(
                        f"PREFLIGHT VRAM GUARD on cuda:{cuda_idx} ({g['name']}): "
                        f"requested {req_gib:.2f} GiB > safe budget {avail_for_run:.2f} GiB "
                        f"(free={g['vram_free_gib']:.2f} GiB, display reserve={reserve:.2f} GiB).",
                        snap,
                    )
        return snap

    def check(
        self,
        step: int,
        step_ms: Optional[float] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Hot-loop safety check. Enforces TDR immediately on every call; polls NVML at min_poll_interval_s."""
        if step_ms is not None and step_ms >= self.config.max_step_ms:
            snap = self.sample(step=step, step_ms=step_ms, extra_metrics=extra_metrics)
            self._trip(
                f"WINDOWS TDR GUARD at step {step}: step took {step_ms:.1f} ms >= limit {self.config.max_step_ms:.1f} ms "
                f"(Windows WDDM driver reset cliff is 2000 ms).",
                snap,
            )
        elif step_ms is not None and step_ms >= self.config.warn_step_ms:
            self.warnings.append(f"Step {step}: kernel step_ms={step_ms:.1f} ms approaching TDR caution zone.")

        now = time.perf_counter()
        if not force and (now - self._last_poll_t) < self.config.min_poll_interval_s:
            return None

        snap = self.sample(step=step, step_ms=step_ms, extra_metrics=extra_metrics)
        self._evaluate_limits(snap, is_preflight=False)
        return snap

    def _evaluate_limits(self, snap: Dict[str, Any], is_preflight: bool) -> None:
        cfg = self.config

        # 1. GPU thermal & hardware throttle checks
        for g in snap["gpus"]:
            if g["temp_c"] >= g["temp_limit_c"]:
                self._trip(
                    f"GPU THERMAL CUTOFF on {g['name']} (cuda:{g['cuda_index']}, nvml:{g['nvml_index']}): "
                    f"{g['temp_c']:.1f} C >= hard limit {g['temp_limit_c']:.1f} C.",
                    snap,
                )
            elif g["temp_c"] >= (g["temp_limit_c"] - cfg.gpu_temp_warn_margin_c):
                self.warnings.append(
                    f"Step {snap['step']}: {g['name']} at {g['temp_c']:.1f} C (within {cfg.gpu_temp_warn_margin_c:.0f} C of limit)."
                )

            if cfg.trip_on_hw_throttle and (g["throttle_mask"] & NVML_CRITICAL_THROTTLE_MASK):
                self._trip(
                    f"NVML HARDWARE THROTTLE TRIP on {g['name']}: active flags={g['throttle_flags']}.",
                    snap,
                )

            if not is_preflight and g["display_active"] and g["vram_free_gib"] < cfg.live_vram_emergency_floor_gib:
                self._trip(
                    f"DISPLAY VRAM FLOOR on {g['name']}: only {g['vram_free_gib']:.2f} GiB free "
                    f"< emergency floor {cfg.live_vram_emergency_floor_gib:.2f} GiB.",
                    snap,
                )

        # 2. CPU thermal check (when live Ring-0 bridge is present)
        if snap["cpu_temp_c"] is not None:
            if snap["cpu_temp_c"] >= cfg.cpu_temp_limit_c:
                self._trip(
                    f"CPU THERMAL CUTOFF (Ryzen 7 5800X3D via {snap['cpu_temp_source']}): "
                    f"{snap['cpu_temp_c']:.1f} C >= hard limit {cfg.cpu_temp_limit_c:.1f} C.",
                    snap,
                )
            elif snap["cpu_temp_c"] >= (cfg.cpu_temp_limit_c - cfg.cpu_temp_warn_margin_c):
                self.warnings.append(f"Step {snap['step']}: CPU at {snap['cpu_temp_c']:.1f} C.")

        # 3. RM750 total system draw clamp
        if snap["est_total_system_w"] >= cfg.total_power_limit_w:
            self._trip(
                f"RM750 POWER CLAMP TRIP: estimated system draw {snap['est_total_system_w']:.1f} W "
                f"(GPUs={snap['gpu_total_w']:.1f} W + CPU={snap['cpu_power_w']:.1f} W + base={snap['platform_base_w']:.1f} W) "
                f">= hard limit {cfg.total_power_limit_w:.1f} W.",
                snap,
            )
        elif snap["est_total_system_w"] >= cfg.total_power_warn_w:
            self.warnings.append(f"Step {snap['step']}: est total draw {snap['est_total_system_w']:.1f} W.")

        # 4. System physical RAM floor
        if snap["ram_free_gib"] < cfg.min_free_ram_gib:
            self._trip(
                f"SYSTEM RAM FLOOR TRIP: free physical RAM {snap['ram_free_gib']:.2f} GiB "
                f"< floor {cfg.min_free_ram_gib:.2f} GiB (blocking SSD pagefile thrash).",
                snap,
            )

    def cooldown_until(
        self,
        target_gpu_temps_c: Optional[Dict[str, float]] = None,
        min_pause_s: float = 3.0,
        max_wait_s: float = 60.0,
    ) -> Dict[str, Any]:
        """Pauses between heavy runs until GPUs cool below target temperatures."""
        targets = target_gpu_temps_c or {"4070": 62.0, "2080": 64.0}
        t0 = time.perf_counter()
        if min_pause_s > 0:
            time.sleep(min_pause_s)
        while True:
            snap = self.sample(step=-2)
            all_cool = True
            for g in snap["gpus"]:
                for key, tgt in targets.items():
                    if key.lower() in g["name"].lower() and g["temp_c"] > tgt:
                        all_cool = False
            if all_cool or (time.perf_counter() - t0) >= max_wait_s:
                return snap
            time.sleep(1.0)

    def _release_cuda_memory(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    try:
                        torch.cuda.synchronize(i)
                    except Exception:
                        pass
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _trip(self, reason: str, snap: Dict[str, Any]) -> None:
        self.tripped_reason = reason
        self._release_cuda_memory()
        self.flush_logs(status="TRIPPED")
        if self.verbose:
            print("\n" + "=" * 78)
            print("!!! QTE SAFETY GUARD — AUTOMATIC HARDWARE KILL SWITCH TRIGGERED !!!")
            print(f"REASON : {reason}")
            print(f"LOG    : {self.json_path}")
            print("=" * 78 + "\n", flush=True)
        raise SafetyTripError(reason=reason, snapshot=snap, log_path=str(self.json_path))

    def flush_logs(self, status: str = "COMPLETED") -> Tuple[Path, Path]:
        payload = {
            "run_name": self.run_name,
            "status": status,
            "tripped_reason": self.tripped_reason,
            "config": asdict(self.config),
            "warnings": self.warnings,
            "samples": self.history,
        }
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = [
                "elapsed_s", "step", "step_ms",
                "gpu_total_w", "cpu_pct", "cpu_temp_c", "cpu_power_w", "est_total_system_w",
                "ram_free_gib",
            ]
            gpu_count = len(self.history[0]["gpus"]) if self.history else 0
            for i in range(gpu_count):
                header.extend([f"gpu{i}_name", f"gpu{i}_temp_c", f"gpu{i}_power_w", f"gpu{i}_vram_free_gib", f"gpu{i}_util_pct"])
            writer.writerow(header)

            for s in self.history:
                row = [
                    s["elapsed_s"], s["step"], s["step_ms"] if s["step_ms"] is not None else "",
                    s["gpu_total_w"], s["cpu_pct"],
                    s["cpu_temp_c"] if s["cpu_temp_c"] is not None else "",
                    s["cpu_power_w"], s["est_total_system_w"], s["ram_free_gib"],
                ]
                for g in s["gpus"]:
                    row.extend([g["name"], g["temp_c"], g["power_w"], g["vram_free_gib"], g["util_gpu_pct"]])
                writer.writerow(row)

        self._flushed = True
        return self.json_path, self.csv_path


# ---------------------------------------------------------------------------
# CLI Dry-Run & Trip Self-Test
# ---------------------------------------------------------------------------

def print_snapshot_report(snap: Dict[str, Any], cfg: SafetyConfig) -> None:
    print("-" * 78)
    print(f"UTC: {snap['timestamp_utc']}  |  Elapsed: {snap['elapsed_s']:.2f}s")
    for g in snap["gpus"]:
        cuda_tag = f"cuda:{g['cuda_index']}" if g["cuda_index"] is not None else "cuda:?"
        fan_str = f"{g['fan_pct']}%" if g["fan_pct"] is not None else "N/A"
        disp_str = "DISPLAY" if g["display_active"] else "HEADLESS"
        thr_str = ",".join(g["throttle_flags"]) if g["throttle_flags"] else "NONE"
        print(
            f"  [nvml:{g['nvml_index']} <-> {cuda_tag}] {g['name']:<29s} | "
            f"{g['temp_c']:4.1f}/{g['temp_limit_c']:.0f} C | "
            f"{g['power_w']:6.2f}/{g['power_limit_w']:.0f} W | "
            f"VRAM {g['vram_used_gib']:.2f}/{g['vram_total_gib']:.2f} GiB (free {g['vram_free_gib']:.2f}) | "
            f"GPU {g['util_gpu_pct']:3d}% | Fan {fan_str:<4s} | {disp_str} | Thr:{thr_str}"
        )
    cpu_t_str = f"{snap['cpu_temp_c']:.1f}/{cfg.cpu_temp_limit_c:.0f} C ({snap['cpu_temp_source']})" if snap["cpu_temp_c"] is not None else f"N/A (no Ring-0 bridge; start HWiNFO64 SHM or LibreHardwareMonitor for live 5800X3D C)"
    print(f"  [CPU Ryzen 7 5800X3D ] Load: {snap['cpu_pct']:5.1f}% | Temp: {cpu_t_str}")
    print(
        f"  [PSU RM750 Estimate  ] GPUs: {snap['gpu_total_w']:.2f} W + CPU({snap['cpu_power_mode']}): {snap['cpu_power_w']:.2f} W "
        f"+ Base: {snap['platform_base_w']:.1f} W = {snap['est_total_system_w']:.2f} / {cfg.total_power_limit_w:.0f} W"
    )
    print(
        f"  [Host DDR4 RAM       ] Used: {snap['ram_used_gib']:.2f} GiB | "
        f"Free: {snap['ram_free_gib']:.2f} / {snap['ram_total_gib']:.2f} GiB (floor >= {cfg.min_free_ram_gib:.1f} GiB)"
    )
    print("-" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description="QTE Hardware Thermal, Power, VRAM & TDR Safety Guard")
    parser.add_argument("--dry-run", action="store_true", help="Sample idle baselines and verify all gates.")
    parser.add_argument("--samples", type=int, default=6, help="Number of baseline samples in dry-run mode.")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between dry-run samples.")
    parser.add_argument("--test-trip", action="store_true", help="Verify auto-kill & log flush via synthetic 20 C limit.")
    args = parser.parse_args()

    if not args.dry_run and not args.test_trip:
        args.dry_run = True

    if args.dry_run:
        cfg = SafetyConfig()
        print("=== QTE SAFETY GUARD — COLD-IDLE BASELINE DRY-RUN ===")
        with QTESafetyGuard("step0_idle_baseline", config=cfg) as guard:
            # Verify Step 1 (512^3 = 4.29 GB = 4.00 GiB ping-pong + 0.5 GiB scratch = 4.5 GiB on cuda:0)
            snap = guard.preflight_check(required_vram_gib_by_cuda={0: 4.5})
            for i in range(args.samples):
                time.sleep(args.interval)
                snap = guard.check(step=i, step_ms=0.0, force=True)
            print_snapshot_report(snap, cfg)

            # Aggregate cold-idle stats across samples
            print("\n=== COLD-IDLE SUMMARY (ACROSS SAMPLES) ===")
            for gi in range(len(snap["gpus"])):
                gname = snap["gpus"][gi]["name"]
                cidx = snap["gpus"][gi]["cuda_index"]
                temps = [s["gpus"][gi]["temp_c"] for s in guard.history]
                pwrs = [s["gpus"][gi]["power_w"] for s in guard.history]
                frees = [s["gpus"][gi]["vram_free_gib"] for s in guard.history]
                print(
                    f"  cuda:{cidx} ({gname}): "
                    f"Temp min/max={min(temps):.1f}/{max(temps):.1f} C (limit {snap['gpus'][gi]['temp_limit_c']:.0f} C) | "
                    f"Power avg={sum(pwrs)/len(pwrs):.2f} W | "
                    f"Free VRAM min={min(frees):.2f} GiB"
                )
            tot_pwrs = [s["est_total_system_w"] for s in guard.history]
            print(f"  RM750 Est Total Draw avg/max = {sum(tot_pwrs)/len(tot_pwrs):.2f} / {max(tot_pwrs):.2f} W (clamp {cfg.total_power_limit_w:.0f} W)")
            print(f"  Step 1 512^3 Preflight (4.50 GiB on cuda:0 RTX 4070) : PASS")
            print(f"  Telemetry written to : {guard.json_path}")

    if args.test_trip:
        print("\n=== QTE SAFETY GUARD — SYNTHETIC KILL-SWITCH VERIFICATION ===")
        trip_cfg = SafetyConfig(gpu_temp_limits_c={"4070": 20.0, "2080": 20.0})
        try:
            with QTESafetyGuard("step0_synthetic_trip_test", config=trip_cfg) as guard:
                guard.preflight_check()
            print("ERROR: Synthetic trip did not trigger!")
            return 2
        except SafetyTripError as e:
            exists = e.log_path and Path(e.log_path).exists()
            print(f"KILL-SWITCH SELF-TEST PASS: Tripped cleanly & flushed log={exists} ({e.log_path})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
