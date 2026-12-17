"""
Resource telemetry for the progress view: models loaded in Ollama, CPU, memory and GPU.

macOS only for CPU/memory/GPU (ps, sysctl, vm_stat, ioreg — no admin rights needed);
elsewhere only the loaded models are reported. Results are cached briefly so several
open pages don't multiply the cost.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

_lock = threading.Lock()
_cache = {"t": 0.0, "data": None}
GB = 1e9


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return ""


def _loaded(ollama):
    """Models currently held in memory by Ollama (GET /api/ps)."""
    try:
        with urllib.request.urlopen(ollama + "/api/ps", timeout=3) as r:
            data = json.loads(r.read())
    except Exception:
        return None
    out = []
    for m in data.get("models", []):
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        d = m.get("details") or {}
        out.append({"name": m.get("name"), "size_gb": round(size / GB, 1), "vram_gb": round(vram / GB, 1),
                    "gpu_pct": round(100 * vram / size) if size else 0, "context": m.get("context_length"),
                    "params": d.get("parameter_size", ""), "quant": d.get("quantization_level", ""),
                    "expires_at": m.get("expires_at")})
    return out


def _cpu_and_procs(ncpu):
    """Whole-machine CPU % and Ollama's share (CPU % and resident memory), from ps."""
    total = oll_cpu = oll_rss = 0.0
    for line in _run(["ps", "-A", "-o", "pcpu=,rss=,comm="]).splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            cpu, rss = float(parts[0]), float(parts[1]) * 1024
        except ValueError:
            continue
        total += cpu
        name = parts[2].lower()
        if "ollama" in name or "llama-server" in name or "llama-runner" in name:
            oll_cpu += cpu
            oll_rss += rss
    return {"system_pct": round(min(100.0, total / ncpu), 1), "ollama_pct": round(min(100.0, oll_cpu / ncpu), 1),
            "ollama_cores": round(oll_cpu / 100, 1), "cores": ncpu}, round(oll_rss / GB, 2)


def _memory():
    total = int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    vm = _run(["vm_stat"])
    page = int((re.search(r"page size of (\d+)", vm) or [0, 16384])[1])
    pages = lambda label: int((re.search(r"%s:\s+(\d+)" % re.escape(label), vm) or [0, 0])[1])
    # what Activity Monitor calls "Memory Used": app memory + wired + compressed
    app = pages("Anonymous pages") - pages("Pages purgeable")
    used = (app + pages("Pages wired down") + pages("Pages occupied by compressor")) * page
    level = _run(["sysctl", "-n", "kern.memorystatus_level"]).strip()     # % of memory still available
    return {"total_gb": round(total / GB, 1), "used_gb": round(min(used, total) / GB, 1),
            "used_pct": round(100 * used / total, 1) if total else None,
            "pressure_pct": (100 - int(level)) if level.isdigit() else None}


def _gpu():
    out = _run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"])
    m = re.search(r'"PerformanceStatistics" = \{([^}]*)\}', out)
    if not m:
        return None
    stats = dict(re.findall(r'"([^"]+)"=(\d+)', m.group(1)))
    util = stats.get("Device Utilization %")
    inuse = stats.get("In use system memory")
    return {"util_pct": int(util) if util is not None else None,
            "mem_gb": round(int(inuse) / GB, 1) if inuse is not None else None}


def snapshot(ollama):
    with _lock:
        if _cache["data"] and time.time() - _cache["t"] < 1.5:
            return _cache["data"]
        data = {"ts": time.time(), "platform": sys.platform, "loaded": _loaded(ollama),
                "cpu": None, "mem": None, "gpu": None}
        if sys.platform == "darwin":
            ncpu = os.cpu_count() or 1
            data["cpu"], oll_rss = _cpu_and_procs(ncpu)
            data["mem"] = _memory()
            data["mem"]["ollama_gb"] = oll_rss
            data["gpu"] = _gpu()
        _cache.update(t=time.time(), data=data)
        return data
