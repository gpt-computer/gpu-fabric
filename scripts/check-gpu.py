#!/usr/bin/env python3
"""Small dependency-free GPU diagnostic used on provider notebook runtimes."""

import json
import platform
import shutil
import subprocess
import sys

report = {
    "platform": platform.platform(),
    "python": sys.version.split()[0],
    "nvidia_smi": shutil.which("nvidia-smi"),
}
if report["nvidia_smi"]:
    proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    report["nvidia_smi_output"] = proc.stdout.strip()
try:
    import torch

    report["torch_version"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        report["devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
except ImportError:
    report["torch_available"] = False
print(json.dumps(report, indent=2))
