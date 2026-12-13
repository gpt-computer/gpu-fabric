"""Small independent GPU smoke/evaluation workload for jobset fan-out."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    left = torch.randn(1024, 1024, device=device)
    right = torch.randn(1024, 1024, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = left @ right
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    output_dir = Path(os.environ.get("GPU_FABRIC_OUTPUT_DIR", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "matrix_shape": list(result.shape),
        "elapsed_seconds": elapsed,
        "finite": bool(torch.isfinite(result).all().item()),
    }
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
