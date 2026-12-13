#!/usr/bin/env python3
"""Portable CPU/GPU benchmark used for worker smoke checks.

The benchmark is intentionally small. It reports the observed environment and
a coarse throughput measurement; it is not a substitute for a workload-specific
performance test.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from typing import Any


def _nvidia_smi() -> dict[str, Any]:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return {"available": False}
    result = subprocess.run([binary, "-L"], capture_output=True, text=True, check=False)
    return {"available": result.returncode == 0, "output": result.stdout.strip()}


def _cpu_benchmark(iterations: int) -> dict[str, float]:
    started = time.perf_counter()
    total = 0.0
    for index in range(iterations):
        total += math.sqrt(index + 1.0)
    elapsed = time.perf_counter() - started
    return {
        "iterations": float(iterations),
        "elapsed_seconds": round(elapsed, 6),
        "iterations_per_second": round(iterations / elapsed, 2) if elapsed else 0.0,
        "checksum": round(total, 6),
    }


def _gpu_benchmark(size: int) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch is not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA is not available"}
    device = torch.device("cuda:0")
    torch.cuda.synchronize()
    left = torch.randn((size, size), device=device)
    right = torch.randn((size, size), device=device)
    started = time.perf_counter()
    product = left @ right
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    operations = 2.0 * size**3
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "size": size,
        "elapsed_seconds": round(elapsed, 6),
        "gflops": round(operations / elapsed / 1e9, 2) if elapsed else 0.0,
        "checksum": round(float(product[0, 0].item()), 6),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--gpu-size", type=int, default=1024)
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "nvidia_smi": _nvidia_smi(),
        "cpu": _cpu_benchmark(args.iterations),
    }
    if not args.skip_gpu:
        report["gpu"] = _gpu_benchmark(args.gpu_size)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
