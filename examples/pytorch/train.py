"""Minimal checkpoint-safe PyTorch training skeleton for gpu-fabric."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

OUTPUT = Path(os.environ.get("GPU_FABRIC_OUTPUT_DIR", "./outputs"))
CHECKPOINTS = OUTPUT / "checkpoints"
CHECKPOINTS.mkdir(parents=True, exist_ok=True)


def atomic_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step = 0
    checkpoint = CHECKPOINTS / "latest.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])

    model.train()
    for _ in range(step, 1000):
        inputs = torch.randn(32, 16, device=device)
        labels = torch.randint(0, 2, (32,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(inputs), labels)
        loss.backward()
        optimizer.step()
        step += 1
        if step % 50 == 0:
            atomic_save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                checkpoint,
            )
            print({"step": step, "loss": float(loss.detach().cpu())})

    atomic_save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, checkpoint
    )


if __name__ == "__main__":
    main()
