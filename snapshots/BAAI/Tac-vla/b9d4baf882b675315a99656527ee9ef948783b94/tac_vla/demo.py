"""Demonstrate the three fusion modes on synthetic data."""

import argparse
import json

import torch
from torch import nn

from tac_vla import TacVLAConfig, TactileFusion, Touch
from tac_vla.config import DEFAULT_CONFIG


def demo(config_path=DEFAULT_CONFIG):
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    settings = TacVLAConfig.load(config_path)
    torch.set_num_threads(1)
    torch.manual_seed(settings.seed)
    h = torch.randn(2, 8, 32)
    xyz = torch.rand(2, 128, 3) * 2 - 1
    xyz[..., 2] = 0.25 * torch.exp(-3 * xyz[..., :2].square().sum(-1))
    limit = settings.max_age_ms
    ages = [min(8.0, limit / 2), max(150.0, limit * 1.5)]
    frame = Touch(
        xyz,
        torch.ones(2, 128, dtype=torch.bool),
        torch.tensor([True, True]),
        torch.tensor(ages, dtype=torch.float64),
    )
    adapter = TactileFusion(width=32, max_age_ms=limit)
    readout = nn.Linear(32, 6).requires_grad_(False)
    encoded = adapter.encode(frame)
    rows, outputs = {}, {}
    for mode in ("off", "add", "gated"):
        fused, gate = adapter(h, encoded, mode=mode, return_gate=True)
        outputs[mode] = readout(fused)
        delta = (fused - h).detach()
        rows[mode] = {
            "mean_gate": round(gate[0].detach().mean().item(), 6),
            "mean_abs_change": round(delta[0].abs().mean().item(), 6),
            "stale_max_change": delta[1].abs().max().item(),
        }
        assert torch.equal(h[1], fused[1])

    prediction = outputs[settings.fusion_mode]
    before = adapter.gate.weight.detach().clone()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
    target = torch.randn(2, 8, 6)
    loss = (outputs["gated"][0] - target[0]).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = adapter.gate.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, adapter.gate.weight)
    return {
        "seed": settings.seed,
        "fusion_mode": settings.fusion_mode,
        "max_age_ms": limit,
        "torch": torch.__version__,
        "device": str(h.device),
        "xyz_shape": list(xyz.shape),
        "hidden_shape": list(h.shape),
        "readout_shape": list(prediction.shape),
        "readout_delta": (prediction[0] - outputs["off"][0]).abs().mean().item(),
        "age_ms": frame.age_ms.tolist(),
        "modes": rows,
        "gate_updated": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Tac-VLA JSON settings")
    try:
        print(json.dumps(demo(parser.parse_args().config), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
