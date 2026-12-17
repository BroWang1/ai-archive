"""CPU integration check for a patched openpi source tree. No downloaded weights."""

import argparse
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file, save_model
from tac_vla import TacVLA, TacVLAConfig, Touch, load_pi05
from tac_vla.cli import train_adapter


def build_tiny():
    """Keep the official torch forward paths, shrink only model sizes for the test."""
    from openpi.models_pytorch import gemma_pytorch as gemma
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, _gemma

    cfg = SimpleNamespace(
        pi05=True,
        action_horizon=4,
        action_dim=6,
        dtype="float32",
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        pytorch_compile_mode=None,
    )
    tiny = SimpleNamespace(
        width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=8
    )
    vision_language = gemma.PaliGemmaForConditionalGeneration
    action_expert = gemma.GemmaForCausalLM

    def small_vlm(config):
        vis = config.vision_config
        vis.hidden_size = vis.projection_dim = 64
        vis.num_attention_heads = 4
        vis.num_hidden_layers = 1
        vis.intermediate_size = 128
        vis.patch_size = 56
        vis.image_size = 224
        config.projection_dim = config.hidden_size = 64
        config.image_token_index = 511
        config._vocab_size = config.text_config.vocab_size = 512
        return vision_language(config=config)

    def small_expert(config):
        config.vocab_size = 512
        return action_expert(config=config)

    def construct(base_file=None, **kwargs):
        with (
            patch.object(_gemma, "get_config", return_value=tiny),
            patch.object(gemma, "PaliGemmaForConditionalGeneration", small_vlm),
            patch.object(gemma, "GemmaForCausalLM", small_expert),
        ):
            if base_file is not None:
                return load_pi05(base_file, config=cfg, **kwargs)
            return PI0Pytorch(cfg)

    return construct


def fixture():
    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    obs = SimpleNamespace(
        state=torch.randn(2, 6),
        images={k: torch.rand(2, 3, 224, 224) * 2 - 1 for k in cameras},
        image_masks={k: torch.ones(2, dtype=torch.bool) for k in cameras},
        tokenized_prompt=torch.randint(1, 256, (2, 6)),
        tokenized_prompt_mask=torch.ones(2, 6, dtype=torch.bool),
        token_ar_mask=None,
        token_loss_mask=None,
    )
    touch = Touch(
        torch.randn(2, 24, 3),
        torch.ones(2, 24, dtype=torch.bool),
        torch.tensor([True, False]),
        torch.tensor([5.0, 5.0]),
    )
    return obs, touch, torch.randn(2, 4, 6), torch.randn(2, 4, 6)


def main():
    if not __debug__:
        raise RuntimeError("Run this check without Python optimization flags")
    torch.manual_seed(47)
    torch.set_num_threads(1)
    construct = build_tiny()
    settings = replace(TacVLAConfig.load(), fusion_mode="gated", max_age_ms=100.0, num_steps=3)
    with tempfile.TemporaryDirectory() as folder:
        weights = Path(folder) / "base.safetensors"
        save_model(construct(), str(weights))
        model = construct(weights, settings=settings)
        assert isinstance(model, TacVLA)
        obs, touch, actions, noise = fixture()
        t = torch.tensor([0.2, 0.8])
        model.train()
        # Replay identical augmentation randomness when comparing the loss.
        torch.manual_seed(21)
        original = model.base(obs, actions, noise=noise, time=t)
        torch.manual_seed(21)
        off = model(obs, actions, touch, noise=noise, time=t, mode="off")
        assert torch.equal(original, off)
        torch.manual_seed(21)
        loss = model(obs, actions, touch, noise=noise, time=t)
        assert torch.equal(loss[1], off[1]) and not torch.equal(loss[0], off[0])
        optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=1e-3)
        loss.mean().backward()
        for p in (model.adapter.gate.weight, model.adapter.encoder.point[0].weight):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.base.parameters())
        optimizer.step()
        model.eval()
        args = dict(noise=noise, num_steps=3)
        baseline = model.base.sample_actions(torch.device("cpu"), obs, **args)
        assert torch.equal(baseline, model.sample_actions(obs, touch, mode="off", **args))
        with (
            patch.object(
                model.adapter.encoder, "forward", wraps=model.adapter.encoder.forward
            ) as enc,
            patch.object(model.adapter.gate, "forward", wraps=model.adapter.gate.forward) as gate,
        ):
            result = model.sample_actions(obs, touch, noise=noise)
            assert enc.call_count == 1 and gate.call_count == 3
        assert result.shape == actions.shape and torch.isfinite(result).all()
        assert torch.equal(result[1], baseline[1]) and not torch.equal(result[0], baseline[0])
        adapter = Path(folder) / "adapter.safetensors"
        model.save_adapter(adapter)
        restored = construct(weights, settings=settings)
        restored.load_adapter(adapter)
        assert torch.equal(result, restored.sample_actions(obs, touch, **args))
        # Exercise the fixed-add trainer and prove its saved mode is restored.
        batch = Path(folder) / "batch.safetensors"
        save_file(
            {
                **{"images." + k: v for k, v in obs.images.items()},
                **{"image_masks." + k: v for k, v in obs.image_masks.items()},
                "state": obs.state,
                "tokenized_prompt": obs.tokenized_prompt,
                "tokenized_prompt_mask": obs.tokenized_prompt_mask,
                "actions": actions,
                "touch.xyz": touch.xyz,
                "touch.mask": touch.mask,
                "touch.valid": touch.valid,
                "touch.age_ms": touch.age_ms,
            },
            str(batch),
        )
        fixed = construct(weights, settings=replace(settings, fusion_mode="add"))
        with redirect_stdout(io.StringIO()):
            updates = train_adapter(fixed, [batch])
        assert updates == 1
        fixed_file = Path(folder) / "fixed.safetensors"
        fixed.save_adapter(fixed_file)
        restored.load_adapter(fixed_file)
        assert restored.default_mode == "add"
        assert torch.equal(
            restored.sample_actions(obs, touch, **args),
            fixed.sample_actions(obs, touch, mode="add", **args),
        )
        try:
            restored.save_adapter(fixed_file)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing output was overwritten")
        print(
            json.dumps(
                dict(
                    test="openpi-pi05-reduced-random",
                    passed=True,
                    action_shape=list(result.shape),
                    flow_steps=3,
                    encoder_calls=enc.call_count,
                    gate_calls=gate.call_count,
                    exact_off=True,
                    exact_missing=True,
                    adapter_roundtrip=True,
                    frozen_base=True,
                    gradients=True,
                    fixed_mode_restore=True,
                    no_overwrite=True,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch-only",
        action="store_true",
        help="Avoid JAX config/resize imports in this reduced CPU test",
    )
    if parser.parse_args().torch_only:
        # Only configuration and unused resize helpers depend on JAX here.
        # The torch model, transformer layers and preprocessing are upstream code.
        def unexpected(*args, **kwargs):
            raise AssertionError("Unexpected config or resize request in the reduced test")

        import openpi.models  # noqa: F401
        import openpi.shared  # noqa: F401

        stubs = {
            "openpi.models.gemma": SimpleNamespace(get_config=unexpected),
            "openpi.shared.image_tools": SimpleNamespace(resize_with_pad_torch=unexpected),
        }
        with patch.dict(sys.modules, stubs):
            main()
    else:
        main()
