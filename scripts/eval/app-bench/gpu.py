"""NVIDIA GPU information and a background power / memory monitor based on nvidia-smi (stdlib only).

The monitor runs one `nvidia-smi --query-gpu=... -lms 100` process and keeps every sample with the timestamp that
nvidia-smi prints, so samples are placed correctly in time even when its output arrives late. window() summarizes the
samples between two wall-clock times: peak memory (sum and per GPU), mean and peak power (sum of the GPUs) and energy
(trapezoid integral of the summed power).
"""
import datetime
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

FIELDS = "timestamp,index,name,memory.used,memory.total,power.draw,utilization.gpu"
SAMPLE_MS = 100


def available() -> bool:
    return shutil.which("nvidia-smi") is not None


def number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:   # "[N/A]" on GPUs without a power sensor
        return None


def hardware(gpus: str | None = None) -> dict:
    """GPU names, memory, driver and CUDA version, CPU model and RAM (no host names)."""
    info: dict = {"gpus": [], "driver": None, "cuda": None}
    if available():
        select = ["-i", gpus] if gpus else []
        out = subprocess.run(["nvidia-smi", *select, "--query-gpu=index,name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for line in out.strip().splitlines():
            index, name, total, driver = [x.strip() for x in line.split(",")]
            info["gpus"].append({"index": int(index), "name": name, "memory_total_mib": number(total)})
            info["driver"] = driver
        m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"], capture_output=True,
                                                                     text=True).stdout)
        info["cuda"] = m.group(1) if m else None
    cpuinfo, meminfo = Path("/proc/cpuinfo"), Path("/proc/meminfo")
    if cpuinfo.exists():
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo.read_text())
        info["cpu"] = m.group(1).strip() if m else None
    if meminfo.exists():
        m = re.search(r"MemTotal:\s*(\d+) kB", meminfo.read_text())
        info["ram_gib"] = round(int(m.group(1)) / 1024 ** 2, 1) if m else None
    return info


class Monitor:
    """Samples all (or the selected) GPUs every SAMPLE_MS milliseconds until stop()."""

    def __init__(self, gpus: str | None = None) -> None:
        select = ["-i", gpus] if gpus else []
        cmd = ["nvidia-smi", *select, f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits", f"-lms={SAMPLE_MS}"]
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", *cmd]
        self.samples: dict[float, list[dict]] = {}   # time -> one record per GPU
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != len(FIELDS.split(",")):
                continue
            try:
                t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            self.samples.setdefault(t, []).append({
                "index": int(parts[1]), "memory_used_mib": number(parts[3]), "power_w": number(parts[5]),
                "utilization_pct": number(parts[6])})

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.thread.join(timeout=10)

    def window(self, start: float, end: float) -> dict | None:
        """Memory, power and energy between two time.time() values (None without samples)."""
        points = sorted((t, gpus) for t, gpus in list(self.samples.items()) if start <= t <= end)
        if not points:
            return None
        power = [(t, sum(g["power_w"] or 0 for g in gpus)) for t, gpus in points]
        memory = [sum(g["memory_used_mib"] or 0 for g in gpus) for _, gpus in points]
        per_gpu: dict[int, float] = {}
        for _, gpus in points:
            for g in gpus:
                per_gpu[g["index"]] = max(per_gpu.get(g["index"], 0), g["memory_used_mib"] or 0)
        energy = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(power, power[1:]))
        if len(power) == 1:
            energy = power[0][1] * (end - start)
        return {"samples": len(points), "vram_peak_mib": max(memory), "vram_peak_mib_per_gpu": per_gpu,
                "power_mean_w": round(sum(p for _, p in power) / len(power), 1),
                "power_peak_w": max(p for _, p in power), "energy_j": round(energy, 1)}

    def idle(self, seconds: float = 2.0) -> dict | None:
        """Sample the idle state for a few seconds (memory after load, idle power)."""
        start = time.time()
        time.sleep(seconds)
        return self.window(start, time.time())


def efficiency(stats: dict | None, generated_tokens: int | None) -> dict | None:
    """Add tokens per joule and joules per 1000 generated tokens to window() stats."""
    if not stats:
        return stats
    energy = stats["energy_j"]
    tokens = generated_tokens or 0
    return {**stats, "tokens_per_j": round(tokens / energy, 4) if energy else None,
            "j_per_1k_tokens": round(energy / tokens * 1000, 1) if tokens else None}
