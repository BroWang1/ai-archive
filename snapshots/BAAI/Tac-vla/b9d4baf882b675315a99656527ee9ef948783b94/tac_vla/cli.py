"""Train the adapter or sample action chunks from prepared openpi batches."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from tac_vla import TacVLAConfig, Touch, load_pi05
from tac_vla.config import DEFAULT_CONFIG
from tac_vla.policy import new_output

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def read_batch(path, config, device="cpu", *, training=False):
    """Input must already have the checkpoint's tokenization and normalization."""
    data = load_file(str(path), device="cpu")
    state = data["state"]
    if state.ndim != 2 or state.shape[1] != config.action_dim or not len(state):
        raise ValueError("Expected nonempty state [B,action_dim]")
    batch = len(state)

    def take(key, shape, dtype=torch.float32, *, finite=True):
        x = data[key]
        if x.shape != shape or x.dtype != dtype:
            raise ValueError(f"{key} must be {dtype} with shape {shape}")
        if finite and not torch.isfinite(x).all():
            raise ValueError(f"Non-finite values in {key}")
        return x.to(device)

    prompt = data["tokenized_prompt"]
    if prompt.ndim != 2 or prompt.shape[1] < 1:
        raise ValueError("Expected tokenized_prompt [B,L]")
    tokens = (batch, prompt.shape[1])
    obs = SimpleNamespace(
        state=take("state", (batch, config.action_dim)),
        images={c: take("images." + c, (batch, 3, 224, 224)) for c in CAMERAS},
        image_masks={c: take("image_masks." + c, (batch,), torch.bool) for c in CAMERAS},
        tokenized_prompt=take("tokenized_prompt", tokens, torch.int64),
        tokenized_prompt_mask=take("tokenized_prompt_mask", tokens, torch.bool),
        token_ar_mask=None,
        token_loss_mask=None,
    )
    if any(x.abs().max() > 1.0001 for x in obs.images.values()):
        raise ValueError("Images must use the openpi [-1,1] range")
    if not obs.tokenized_prompt_mask.any(dim=1).all():
        raise ValueError("Each example needs an unmasked prompt token")
    actions = None
    if training:
        actions = take("actions", (batch, config.action_horizon, config.action_dim))
    touch = None
    if "touch.xyz" in data:
        xyz = data["touch.xyz"]
        if xyz.ndim != 3:
            raise ValueError("Expected touch.xyz [B,N,3]")
        n = xyz.shape[1]
        touch = Touch(
            xyz=take("touch.xyz", (batch, n, 3), finite=False),
            mask=take("touch.mask", (batch, n), torch.bool),
            valid=take("touch.valid", (batch,), torch.bool),
            age_ms=take("touch.age_ms", (batch,), finite=False),
            no_contact=take("touch.no_contact", (batch,), torch.bool)
            if "touch.no_contact" in data
            else None,
        )
    elif any(k.startswith("touch.") for k in data):
        raise ValueError("Incomplete touch fields: missing touch.xyz")
    return obs, touch, actions


def train_adapter(model, files, *, epochs=1, lr=1e-4, mode=None):
    if mode is None:
        mode = model.default_mode
    if mode not in ("add", "gated") or epochs < 1 or not 0 < lr < float("inf"):
        raise ValueError("Invalid training settings")
    model.default_mode = mode
    model.train()
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=lr)
    device = model.base.action_out_proj.weight.device
    updates = 0
    for epoch in range(epochs):
        for i in torch.randperm(len(files)).tolist():
            obs, touch, actions = read_batch(files[i], model.base.config, device, training=True)
            if touch is None:
                raise ValueError("Adapter training needs aligned tactile inputs")
            valid = touch.usable(model.adapter.max_age_ms)
            if not valid.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            per_element = model(obs, actions, touch, mode=mode)
            loss = per_element[valid].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite flow loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.adapter.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            updates += 1
            print(f"epoch={epoch + 1} update={updates} flow_mse={loss.item():.6f}")
    if not updates:
        raise ValueError("No valid tactile samples. No adapter was saved")
    model.eval()
    return updates


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("train", "sample"))
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Tac-VLA JSON settings")
    p.add_argument("--base", type=Path, required=True, help="Converted model.safetensors")
    p.add_argument("--adapter", type=Path, help="Adapter weights for sampling or warm start")
    p.add_argument("--data", type=Path, required=True, help="Batch file, or training directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("gated", "add", "off"), help="Default: adapter mode or fusion_mode"
    )
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--steps", type=int, dest="num_steps")
    p.add_argument("--max-age-ms", type=float)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int)
    args = p.parse_args(argv)
    try:
        settings = TacVLAConfig.load(args.config)
        overrides = {
            key: getattr(args, key)
            for key in ("max_age_ms", "num_steps", "seed")
            if getattr(args, key) is not None
        }
        args.settings = replace(settings, **overrides)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.output.exists() or args.output.is_symlink() or args.output.suffix != ".safetensors":
        p.error("--output must be a new .safetensors file")
    if args.task == "sample" and args.mode != "off" and not args.adapter:
        p.error("Tactile sampling requires --adapter")
    if args.task == "train" and args.mode == "off":
        p.error("Use sample --mode off to run the frozen baseline")
    if args.task == "sample" and not args.data.is_file():
        p.error("Sampling expects exactly one input batch")
    return p, args


def main(argv=None):
    p, args = parse_args(argv)
    torch.manual_seed(args.settings.seed)
    model = load_pi05(
        args.base, device=args.device, adapter_file=args.adapter, settings=args.settings
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "train":
        files = sorted(args.data.glob("*.safetensors")) if args.data.is_dir() else [args.data]
        if args.adapter and args.mode and args.mode != model.default_mode:
            p.error("Warm starts must preserve the adapter's fusion mode")
        train_adapter(model, files, epochs=args.epochs, lr=args.lr, mode=args.mode)
        model.save_adapter(args.output)
    else:
        obs, touch, _ = read_batch(args.data, model.base.config, args.device)
        if args.mode != "off" and touch is None:
            p.error("Missing touch.xyz. Use --mode off for a baseline")
        # Generate matched noise independently of module initialization.
        rng = torch.Generator(device="cpu").manual_seed(args.settings.seed)
        cfg = model.base.config
        noise = torch.randn(len(obs.state), cfg.action_horizon, cfg.action_dim, generator=rng).to(
            args.device
        )
        result = model.sample_actions(obs, touch, noise=noise, mode=args.mode)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite action prediction")
        with new_output(args.output) as temp:
            save_file({"actions_normalized": result.cpu().contiguous()}, temp)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
