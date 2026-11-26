"""Shared helpers: paths, JSONL I/O, hashing and environment capture."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import IO, Any, Iterable

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- I/O
def read_jsonl(path: str | os.PathLike) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e
    return out


def write_jsonl(path: str | os.PathLike, records: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(fh: IO[str], record: dict) -> None:
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    fh.flush()


def load_yaml(path: str | os.PathLike) -> Any:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ----------------------------------------------------------------------- hashing
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------- environment
def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def run_cmd(cmd: list[str], timeout: float = 30.0, cwd: str | os.PathLike | None = None) -> tuple[int, str] | None:
    """Run a command and return (returncode, stdout+stderr), or None if it could not run."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def git_commit() -> str | None:
    res = run_cmd(["git", "rev-parse", "HEAD"], cwd=ROOT)
    if res is None or res[0] != 0:
        return None
    return res[1].strip() or None


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _probe(cmd: list[str], timeout: float = 5) -> str | None:
    res = run_cmd(cmd, timeout=timeout)
    return res[1].strip() if res and res[0] == 0 and res[1].strip() else None


def gpu_info() -> str | None:
    """NVIDIA GPU name/memory if nvidia-smi is present. Never raises."""
    return _probe(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])


def host_info() -> dict:
    """Machine description stored with every batch. Works on macOS, Linux and Windows; never raises."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": sys.version.split()[0],
        "cpu_brand": None,
        "mem_bytes": None,
        "gpu": None,
    }
    try:
        if sys.platform == "darwin":
            info["hw_model"] = _probe(["sysctl", "-n", "hw.model"])
            info["cpu_brand"] = _probe(["sysctl", "-n", "machdep.cpu.brand_string"])
            mem = _probe(["sysctl", "-n", "hw.memsize"])
            info["mem_bytes"] = int(mem) if mem and mem.isdigit() else None
            info["os_version"] = _probe(["sw_vers", "-productVersion"])
            info["gpu"] = "integrated (unified memory)"
        elif sys.platform.startswith("linux"):
            cpuinfo = _read_text("/proc/cpuinfo") or ""
            m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
            info["cpu_brand"] = m.group(1).strip() if m else _probe(["lscpu"])
            meminfo = _read_text("/proc/meminfo") or ""
            m = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo, re.M)
            info["mem_bytes"] = int(m.group(1)) * 1024 if m else None
            info["os_version"] = platform.release()
            info["gpu"] = gpu_info()
        elif sys.platform.startswith("win"):
            info["cpu_brand"] = platform.processor() or None
            info["os_version"] = platform.version()
            info["gpu"] = gpu_info()
    except Exception as e:  # environment capture must never break a run
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def machine_label(info: dict | None = None) -> str:
    """Short label identifying the machine in result files (override with SPEC_MACHINE)."""
    env = os.environ.get("SPEC_MACHINE")
    if env:
        return env.strip()
    info = info if info is not None else host_info()
    name = info.get("cpu_brand") or info.get("processor") or info.get("machine") or "unknown"
    gpu = info.get("gpu")
    if gpu and not gpu.startswith("integrated"):
        name = gpu.split(",")[0].strip()
    mem = info.get("mem_bytes")
    if mem:
        name += f" {round(mem / 2**30)}GB"
    return re.sub(r"\s+", " ", name).strip()


def thermal_snapshot() -> dict:
    """OS thermal state, for spotting throttling. macOS: ``pmset -g therm``; Linux:
    /sys/class/thermal zones; NVIDIA: nvidia-smi temperature/clocks. Never raises."""
    snap: dict[str, Any] = {"captured_at": now_iso(), "pmset_therm": None, "zones_c": None, "gpu": None}
    try:
        if sys.platform == "darwin":
            snap["pmset_therm"] = _probe(["pmset", "-g", "therm"])
        elif sys.platform.startswith("linux"):
            zones = {}
            base = Path("/sys/class/thermal")
            if base.is_dir():
                for z in sorted(base.glob("thermal_zone*")):
                    t = _read_text(str(z / "temp"))
                    kind = (_read_text(str(z / "type")) or z.name).strip()
                    if t and t.strip().lstrip("-").isdigit():
                        zones[kind] = int(t.strip()) / 1000.0
            snap["zones_c"] = zones or None
        snap["gpu"] = _probe(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active",
                              "--format=csv,noheader"])
    except Exception as e:
        snap["error"] = f"{type(e).__name__}: {e}"
    return snap


def display_path(p: str | os.PathLike) -> str:
    """Path relative to the repo root when possible (for logs and SUMMARY.md)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
