"""Standalone reference loader for Qwen-style block FP8 checkpoint bytes.

Retains the original BF16 grouped_mm/SDPA arithmetic after decoding weights.
Optional activation QDQ estimates dynamic W8A8 error; neither mode is a native
FP8 GEMM implementation or a throughput benchmark.
"""
import copy
import json
from pathlib import Path
from types import MethodType
import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig


def decode_blocks(payload, scales):
    assert payload.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    rows, cols = payload.shape[-2:]
    assert tuple(scales.shape) == (*payload.shape[:-2], rows // 128, cols // 128)
    value = payload.float().reshape(*payload.shape[:-2], rows // 128, 128, cols // 128, 128)
    return (value * scales.unsqueeze(-1).unsqueeze(-3)).reshape(payload.shape).to(torch.bfloat16)


def activation_qdq(value):
    """Per-token groups of 128, E4M3; decoded to BF16 for reference GEMMs."""
    assert value.shape[-1] % 128 == 0 and value.dtype == torch.bfloat16
    groups = value.float().reshape(*value.shape[:-1], -1, 128)
    amax = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scale = amax / 448.0
    quantized = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (quantized.float() * scale).reshape(value.shape).to(value.dtype)


def block_experts_forward(module, hidden_states, *args, **kwargs):
    view = copy.copy(module)
    view._parameters = dict(module._parameters)
    for name in ("gate_up_proj", "down_proj"):
        payload = module._parameters[name]
        scale = module._parameters[name + "_block_scale_inv"]
        result = torch.empty(payload.shape, dtype=torch.bfloat16, device=payload.device)
        for start in range(0, payload.shape[0], 8):
            result[start:start + 8].copy_(decode_blocks(payload[start:start + 8], scale[start:start + 8]))
        view._parameters[name] = result
    if module._block_activation_reference:
        hidden_states = activation_qdq(hidden_states)
        # Original grouped_mm invokes _apply_gate immediately before the down
        # projection. Observe its actual result and QDQ there; preserve sorting,
        # grouped_mm, routing weights, and deterministic reduction unchanged.
        view._apply_gate = lambda value: activation_qdq(module._apply_gate(value))
    return module._block_original_forward(view, hidden_states, *args, **kwargs)


class WeMMEmbeddingOmniMoeBlockFP8Model(PreTrainedModel):
    config_class = Qwen3_5MoeConfig

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.initialization import no_init_weights
        path = resolve_weights(pretrained_model_name_or_path, kwargs)
        config = kwargs.pop("config", None) or AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        marker = config.wemm_embedding_block_fp8_reference
        base_reference = marker.get("bf16_model_class", "modeling_sealed_moe.WeMMEmbeddingOmniMoeModel")
        model_class = get_class_from_dynamic_module(base_reference, str(path), local_files_only=True)
        quant = config.quantization_config
        assert quant["quant_method"] == "fp8" and quant["weight_block_size"] == [128, 128]
        assert quant["activation_scheme"] == "dynamic" and quant["act_per_tensor"] is False
        assert kwargs.pop("ct_expert_storage", "packed") == "packed"
        activation_reference = kwargs.pop("block_fp8_activations", False)
        dtype = kwargs.pop("dtype", kwargs.pop("torch_dtype", torch.bfloat16))
        assert dtype in (torch.bfloat16, "bfloat16", "auto")
        device_map = kwargs.pop("device_map", None)
        if isinstance(device_map, dict):
            if set(device_map) != {""}:
                raise ValueError('The FP8 loader requires one device, e.g. device_map={"": "cuda:0"}.')
            device = torch.device(device_map[""])
        elif device_map in ("auto", "cuda", "cuda:0", 0):
            device = torch.device("cuda:0")
        else:
            assert device_map in (None, "cpu")
            device = torch.device("cpu")
        if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device} is not visible to this process.")
        config._attn_implementation = kwargs.pop("attn_implementation", "sdpa")
        config.text_config._experts_implementation = kwargs.pop("experts_implementation", "grouped_mm")
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("cpu"), no_init_weights():
                model = model_class(config)
        finally:
            torch.set_default_dtype(old_dtype)
        parameter_names = set(dict(model.named_parameters()))
        expected = dict(model.state_dict())
        assigned, consumed, linears = set(), set(), []

        def assign(name, value):
            assert name in expected and name not in assigned and value.shape == expected[name].shape, name
            owner, _, leaf = name.rpartition(".")
            module = model.get_submodule(owner)
            if name in parameter_names:
                module._parameters[leaf] = nn.Parameter(value.to(device), requires_grad=False)
            else:
                assert leaf in module._buffers
                module._buffers[leaf] = value.to(device)
            expected.pop(name)
            assigned.add(name)

        with open_embedding_weights(path) as stream:
            keys = set(stream.keys())
            preserved_head = (getattr(config, "wemm_sealed_moe", False)
                              and "lm_head.weight" in keys and "lm_head.weight" not in expected)
            if preserved_head:
                # The embedding backbone never invokes the vocabulary head.
                # Its source bytes still belong to the quantized checkpoint.
                head = stream.get_tensor("lm_head.weight")
                text_config = config.get_text_config()
                if head.dtype != torch.bfloat16 or head.shape != (text_config.vocab_size, text_config.hidden_size):
                    raise ValueError("Invalid protected vocabulary head")
                consumed.add("lm_head.weight")
            for layer in range(40):
                base = f"model.language_model.layers.{layer}.mlp.experts."
                gate_up, down, gu_scales, d_scales = [], [], [], []
                for expert in range(256):
                    values, scales = [], []
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        prefix = base + f"{expert}." + proj
                        for suffix, parts in ((".weight", values), (".weight_scale_inv", scales)):
                            key = prefix + suffix
                            parts.append(stream.get_tensor(key))
                            consumed.add(key)
                    gate_up.append(torch.cat(values[:2], 0))
                    down.append(values[2])
                    gu_scales.append(torch.cat(scales[:2], 0))
                    d_scales.append(scales[2])
                owner = model.get_submodule(base[:-1])
                for name, parts, factors in (("gate_up_proj", gate_up, gu_scales), ("down_proj", down, d_scales)):
                    assert base + name in expected and base + name not in assigned
                    payload, scale = torch.stack(parts), torch.stack(factors)
                    assert payload.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
                    owner._parameters[name] = nn.Parameter(payload.to(device), requires_grad=False)
                    owner.register_parameter(name + "_block_scale_inv", nn.Parameter(scale.to(device), requires_grad=False))
                    expected.pop(base + name)
                    assigned.add(base + name)
                owner._block_activation_reference = activation_reference
                owner._block_original_forward = type(owner).forward
                owner.forward = MethodType(block_experts_forward, owner)
            for name in list(expected):
                scale_key = name.removesuffix(".weight") + ".weight_scale_inv"
                if name.endswith(".weight") and scale_key in keys:
                    value = decode_blocks(stream.get_tensor(name), stream.get_tensor(scale_key))
                    consumed.add(scale_key)
                    owner = model.get_submodule(name.rpartition(".")[0])
                    assert isinstance(owner, nn.Linear), name
                    linears.append(owner)
                else:
                    value = stream.get_tensor(name)
                consumed.add(name)
                assign(name, value)
            assert not expected and consumed == keys, sorted(keys - consumed)[:10]
        if activation_reference:
            for module in linears:
                module.register_forward_pre_hook(lambda module, inputs: (activation_qdq(inputs[0]), *inputs[1:]))
        model.to(device)
        model.eval().requires_grad_(False)
        counts = {}
        for value in model.parameters():
            key = str(value.dtype)
            counts[key] = counts.get(key, 0) + value.numel() * value.element_size()
        model._ct_reference_audit = {"standalone_reload": True, "compute_dtype": "bfloat16",
            "native_low_precision_gemm": False, "activation_quantization": activation_reference,
            "activation_mode": "dynamic per-token group128 QDQ" if activation_reference else "BF16",
            "weight_block_size": [128, 128], "scale_dtype": "float32", "expert_storage": "packed",
            "parameter_bytes_by_dtype": counts, "parameter_bytes": sum(counts.values()),
            "state_tensor_count": len(assigned), "serialized_tensor_count": len(consumed),
            "unused_preserved_tensors": ["lm_head.weight"] if preserved_head else [],
            "quantized_nonexpert_linears": len(linears), "quantized_expert_layers": list(range(40)),
            "bf16_expert_layers": [], "layerwise_expert_decode": True}
        bind_snapshot_save(model, path)
        if kwargs.pop("output_loading_info", False):
            return model, {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}
        return model


from .configuration_wemm_omni_moe import WeMMOmniMoeConfig


class WeMMEmbeddingOmniSealedMoeBlockFP8Model(WeMMEmbeddingOmniMoeBlockFP8Model):
    config_class = WeMMOmniMoeConfig

from .modeling_wemm_embedding_weight_io import open_embedding_weights

from .quant_snapshot import bind_snapshot_save, resolve_weights
