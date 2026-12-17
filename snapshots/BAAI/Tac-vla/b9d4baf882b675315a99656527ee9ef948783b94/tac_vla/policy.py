"""Integration with the PyTorch PI0Pytorch(pi05=True) entry points."""

import inspect
import os
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_model, save_model
from torch import Tensor, nn

from .config import TacVLAConfig
from .fusion import Mode, TactileFusion, Touch


@contextmanager
def new_output(path: str | Path):
    """Publish a fully written file without replacing a concurrent result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "weights.safetensors"
        yield str(temp)
        os.link(temp, path)


class TacVLA(nn.Module):
    """Frozen π0.5 with a trainable, separately serializable tactile adapter."""

    def __init__(
        self,
        base: nn.Module,
        *,
        max_age_ms: float | None = None,
        settings: TacVLAConfig | None = None,
    ):
        super().__init__()
        if not getattr(base, "pi05", False):
            raise ValueError("Expected openpi PI0Pytorch with pi05=True")
        if getattr(base.config, "pytorch_compile_mode", None) is not None:
            raise ValueError("Set pytorch_compile_mode=None when building the base")
        for method in (base.forward, base.sample_actions, base.denoise_step):
            if "tac_fusion" not in inspect.signature(method).parameters:
                raise RuntimeError("Apply integration/tactile.patch before building TacVLA")
        settings = settings or TacVLAConfig.load()
        self.default_mode: Mode = settings.fusion_mode
        self.num_steps = settings.num_steps
        self.base = base.requires_grad_(False).eval()
        proj = base.action_out_proj
        age = settings.max_age_ms if max_age_ms is None else max_age_ms
        self.adapter = TactileFusion(proj.in_features, age).to(proj.weight.device)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def _condition(self, touch: Touch | None, mode: Mode | None):
        if mode is None:
            mode = self.default_mode
        if self.default_mode == "add" and mode == "gated":
            raise ValueError("A fixed-add adapter has no trained gate")
        if mode not in ("off", "add", "gated"):
            raise ValueError(f"Unknown fusion mode {mode}")
        if touch is None or mode == "off":
            return None
        # Per-call state only. Each denoise step receives the same z and new h.
        encoded = self.adapter.encode(touch)
        return partial(self.adapter, encoded=encoded, mode=mode)

    def forward(
        self,
        observation,
        actions: Tensor,
        touch: Touch | None = None,
        *,
        noise=None,
        time=None,
        mode: Mode | None = None,
    ) -> Tensor:
        """Return unreduced openpi flow-matching loss [B,H,A]."""
        return self.base(
            observation, actions, noise=noise, time=time, tac_fusion=self._condition(touch, mode)
        )

    @torch.no_grad()
    def sample_actions(
        self,
        observation,
        touch: Touch | None = None,
        *,
        noise=None,
        num_steps: int | None = None,
        mode: Mode | None = None,
    ) -> Tensor:
        """Return normalized action chunks. No robot command is sent."""
        if num_steps is None:
            num_steps = self.num_steps
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        return self.base.sample_actions(
            observation.state.device,
            observation,
            noise=noise,
            num_steps=num_steps,
            tac_fusion=self._condition(touch, mode),
        )

    def save_adapter(self, path: str | Path):
        with new_output(path) as temp:
            save_model(
                self.adapter,
                temp,
                metadata={
                    "architecture": "tac-vla-gated-xyz-v1",
                    "mode": self.default_mode,
                    "width": str(self.adapter.width),
                    "max_age_ms": str(self.adapter.max_age_ms),
                },
            )

    def load_adapter(self, path: str | Path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if meta.get("architecture") != "tac-vla-gated-xyz-v1" or meta.get("width") != str(
            self.adapter.width
        ):
            raise ValueError("Incompatible tactile checkpoint or expert width")
        if float(meta["max_age_ms"]) != self.adapter.max_age_ms:
            raise ValueError("Set max_age_ms to the same value used for training")
        if meta.get("mode") not in ("gated", "add"):
            raise ValueError("Missing or unknown training mode in adapter")
        load_model(self.adapter, str(path), strict=True, device="cpu")
        self.default_mode = meta["mode"]


def load_pi05(
    base_file: str | Path,
    *,
    device="cpu",
    adapter_file=None,
    max_age_ms: float | None = None,
    config=None,
    settings: TacVLAConfig | None = None,
) -> TacVLA:
    """Load a local, converted openpi PyTorch checkpoint before adding the adapter."""
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    if config is None:
        from openpi.models.pi0_config import Pi0Config

        config = Pi0Config(pi05=True, pytorch_compile_mode=None)
    base = PI0Pytorch(config)
    load_model(base, str(base_file), strict=True, device="cpu")
    model = TacVLA(base, max_age_ms=max_age_ms, settings=settings)
    if adapter_file is not None:
        model.load_adapter(adapter_file)
    return model.to(device).eval()
