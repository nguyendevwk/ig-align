"""Hardware, compute latency, VRAM/RAM, GPU power, energy, and Green AI CO2eq profiler.

Polls NVIDIA GPU power (Watts), utilization (%), temperature (C), and VRAM (MB) at 1 Hz
via ``pynvml`` (with ``nvidia-smi`` subprocess fallback) alongside host RAM and CPU usage.
Computes reproducible Green AI metrics: ``energy_wh``, ``energy_wh_per_1k_slices``,
``energy_kwh``, and ``estimated_co2eq_grams`` using the IEA global average grid emission
factor (475 gCO2eq / kWh, IEA 2023).
"""
from __future__ import annotations

import os
import resource
import subprocess
import threading
import time
from typing import Any

import numpy as np

IEA_GLOBAL_GRID_GCO2_PER_KWH = 475.0


def _try_init_nvml(device_index: int) -> Any | None:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        # Respect CUDA_VISIBLE_DEVICES mapping if set
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        phys_idx = device_index
        if vis:
            parts = [p.strip() for p in vis.split(",") if p.strip()]
            if 0 <= device_index < len(parts) and parts[device_index].isdigit():
                phys_idx = int(parts[device_index])
        handle = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
        return (pynvml, handle, phys_idx)
    except Exception:
        return None


def _poll_nvidia_smi(phys_idx: int) -> dict[str, float] | None:
    try:
        cmd = [
            "nvidia-smi",
            f"--id={phys_idx}",
            "--query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=2.0).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "power_w": float(parts[0]) if parts[0] not in ("", "N/A", "[N/A]") else 0.0,
            "gpu_util_pct": float(parts[1]) if parts[1] not in ("", "N/A", "[N/A]") else 0.0,
            "vram_used_mb": float(parts[2]) if parts[2] not in ("", "N/A", "[N/A]") else 0.0,
            "temp_c": float(parts[3]) if parts[3] not in ("", "N/A", "[N/A]") else 0.0,
        }
    except Exception:
        return None


def _host_rss_mb() -> float:
    # ru_maxrss is in kilobytes on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


class ComputeEnergyProfiler:
    """Context manager sampling GPU power/utilization/VRAM/temp & CPU/RAM at 1 Hz."""

    def __init__(
        self,
        device_index: int = 0,
        poll_interval_sec: float = 1.0,
        carbon_intensity_gco2_per_kwh: float = IEA_GLOBAL_GRID_GCO2_PER_KWH,
    ) -> None:
        self.device_index = int(device_index)
        self.poll_interval_sec = max(0.2, float(poll_interval_sec))
        self.carbon_intensity = float(carbon_intensity_gco2_per_kwh)

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = _try_init_nvml(self.device_index)
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        self._phys_idx = self.device_index
        if vis:
            parts = [p.strip() for p in vis.split(",") if p.strip()]
            if 0 <= self.device_index < len(parts) and parts[self.device_index].isdigit():
                self._phys_idx = int(parts[self.device_index])

        self._samples: list[dict[str, float]] = []
        self._t0 = 0.0
        self._t1 = 0.0
        self._cpu0 = 0.0
        self._cpu1 = 0.0
        self._torch_peak_vram_mb = 0.0

    def _sample_once(self) -> None:
        now = time.perf_counter()
        sample: dict[str, float] = {"t": now, "host_ram_mb": _host_rss_mb()}
        if self._nvml is not None:
            pynvml, handle, _ = self._nvml
            try:
                sample["power_w"] = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                sample["gpu_util_pct"] = float(util.gpu)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                sample["vram_used_mb"] = float(mem.used) / (1024.0 ** 2)
                sample["temp_c"] = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
        else:
            smi = _poll_nvidia_smi(self._phys_idx)
            if smi is not None:
                sample.update(smi)
        self._samples.append(sample)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.poll_interval_sec)

    def __enter__(self) -> "ComputeEnergyProfiler":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._samples.clear()
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._cpu0 = time.process_time()
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                self._torch_peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
        except Exception:
            pass
        self._sample_once()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t1 = time.perf_counter()
        self._cpu1 = time.process_time()

    def summary(self, n_slices: int | None = None, slices_per_3d_scan: int = 15) -> dict[str, Any]:
        wall = max(self._t1 - self._t0, 1e-6)
        cpu_time = max(self._cpu1 - self._cpu0, 0.0)
        cpu_util_pct = float(100.0 * cpu_time / wall)

        powers = [s["power_w"] for s in self._samples if "power_w" in s and s["power_w"] > 0.0]
        utils = [s["gpu_util_pct"] for s in self._samples if "gpu_util_pct" in s]
        vrams = [s["vram_used_mb"] for s in self._samples if "vram_used_mb" in s]
        temps = [s["temp_c"] for s in self._samples if "temp_c" in s]
        rams = [s["host_ram_mb"] for s in self._samples if "host_ram_mb" in s]

        mean_power_w = float(np.mean(powers)) if powers else 0.0
        peak_power_w = float(np.max(powers)) if powers else 0.0
        energy_wh = float(mean_power_w * wall / 3600.0)
        energy_kwh = float(energy_wh / 1000.0)
        co2_g = float(energy_kwh * self.carbon_intensity)

        peak_vram_mb = float(max(self._torch_peak_vram_mb, max(vrams) if vrams else 0.0))
        mean_vram_mb = float(np.mean(vrams)) if vrams else float(self._torch_peak_vram_mb)

        out: dict[str, Any] = {
            "wall_clock_sec": float(wall),
            "torch_peak_vram_mb": float(self._torch_peak_vram_mb),
            "peak_vram_mb": peak_vram_mb,
            "mean_vram_mb": mean_vram_mb,
            "peak_host_ram_mb": float(max(rams)) if rams else _host_rss_mb(),
            "mean_gpu_util_pct": float(np.mean(utils)) if utils else 0.0,
            "peak_gpu_util_pct": float(np.max(utils)) if utils else 0.0,
            "mean_cpu_util_pct": cpu_util_pct,
            "gpu_temp_max_c": float(np.max(temps)) if temps else 0.0,
            "mean_gpu_power_w": mean_power_w,
            "peak_gpu_power_w": peak_power_w,
            "energy_wh": energy_wh,
            "energy_kwh": energy_kwh,
            "estimated_co2eq_grams": co2_g,
            "carbon_intensity_gco2_per_kwh": self.carbon_intensity,
            "n_power_samples": len(powers),
        }
        if n_slices is not None and n_slices > 0:
            ms_per_slice = 1000.0 * wall / float(n_slices)
            out["n_slices"] = int(n_slices)
            out["ms_per_slice"] = float(ms_per_slice)
            out["ms_per_3d_scan"] = float(ms_per_slice * float(slices_per_3d_scan))
            out["throughput_slices_per_sec"] = float(n_slices / wall)
            out["energy_wh_per_1k_slices"] = float(energy_wh * 1000.0 / float(n_slices))
        return out
