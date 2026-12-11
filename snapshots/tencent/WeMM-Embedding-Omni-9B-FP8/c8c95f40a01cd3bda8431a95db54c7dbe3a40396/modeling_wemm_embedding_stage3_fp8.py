"""Load and run the dense FP8 embedding checkpoint."""
import torch
from torch import nn

# Direct imports also keep the checkpoint's HF remote-code cache self-contained.
from .configuration_qwen3_5 import Qwen3_5Config
from .embedding_output import EmbeddingForwardMixin
from .h5_modeling_bert import BertLMHeadModel
from .h5_modeling_whisper import WhisperEncoder
from .modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from .modeling_wemm_embedding import WeMMEmbeddingOmniModel

from .modeling_wemm_embedding_weight_io import open_embedding_weights
from .quant_snapshot import bind_snapshot_save, resolve_weights


def checkpoint_aliases(model_keys, source_keys):
    """Reproduce HF's tower prefixes and legacy BERT beta/gamma conversion."""
    normalized = {}
    for source in source_keys:
        if source.endswith(".weight_scale"):
            continue
        name = source
        for tower in ("visual", "audio"):
            prefix = "model.language_model."+tower+"."
            if name.startswith(prefix):
                name = "model."+tower+"."+name[len(prefix):]
                break
        if name.endswith(".gamma"):
            name = name.removesuffix(".gamma")+".weight"
        elif name.endswith(".beta"):
            name = name.removesuffix(".beta")+".bias"
        if name in normalized:
            raise ValueError("Ambiguous dense checkpoint key mapping: "+name)
        normalized[name] = source
    if set(normalized) != set(model_keys):
        raise ValueError("Dense checkpoint namespace mismatch: missing="+
            str(sorted(set(model_keys)-set(normalized))[:8])+" unexpected="+
            str(sorted(set(normalized)-set(model_keys))[:8]))
    return normalized


FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


class FP8Linear(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.register_buffer('weight_scale', scale.reshape(1))

    def forward(self, inputs):
        if inputs.device.type != 'cuda' or inputs.dtype != torch.bfloat16:
            raise ValueError('The FP8 checkpoint requires CUDA BF16 activations')
        flattened = inputs.reshape(-1, inputs.shape[-1])
        values = flattened.float()
        bound = values.abs().amax().clamp_min(torch.finfo(torch.float32).tiny * FP8_MAX)
        scale = (bound / FP8_MAX).reshape(1)
        quantized = (values / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        result = torch._scaled_mm(quantized, self.weight.t(), scale, self.weight_scale,
                                  out_dtype=inputs.dtype, use_fast_accum=False)
        return result.reshape(*inputs.shape[:-1], self.weight.shape[0])


class WeMMEmbeddingOmniStage3FP8Model(WeMMEmbeddingOmniModel):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        from transformers import AutoConfig
        from transformers.initialization import no_init_weights

        path = resolve_weights(pretrained_model_name_or_path, kwargs)
        config = kwargs.pop('config', None) or AutoConfig.from_pretrained(
            path, trust_remote_code=True, local_files_only=True)
        marker = config.wemm_embedding_stage3_fp8
        if (marker['schema'] != 1 or marker['format'] != 'e4m3fn_tensorwise_dynamic'
                or kwargs.get('dtype', torch.bfloat16) not in (torch.bfloat16, 'bfloat16', 'auto')):
            raise ValueError('Unsupported FP8 format or compute dtype')
        if kwargs.get('device_map') is not None:
            raise ValueError('Load on CPU and move this FP8 checkpoint to one CUDA device')
        config._attn_implementation = kwargs.get('attn_implementation', 'sdpa')
        dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device('cpu'), no_init_weights():
                model = cls(config)
        finally:
            torch.set_default_dtype(dtype)

        expected = model.state_dict()
        parameters = set(dict(model.named_parameters()))
        targets = set(marker['targets'])
        consumed = set()
        loaded_fp8 = set()
        with open_embedding_weights(path) as stream:
            keys = set(stream.keys())
            tied_head = config.get_text_config().tie_word_embeddings and 'lm_head.weight' not in keys
            if tied_head:
                expected.pop('lm_head.weight')
            aliases = checkpoint_aliases(expected, keys)
            for name, prototype in expected.items():
                source = aliases[name]
                value = stream.get_tensor(source)
                if value.shape != prototype.shape:
                    raise ValueError(f'FP8 checkpoint shape mismatch: {source}')
                parent, _, parameter = name.rpartition('.')
                owner = model.get_submodule(parent)
                consumed.add(source)
                if source in targets:
                    scale_name = source.removesuffix('.weight') + '.weight_scale'
                    scale = stream.get_tensor(scale_name)
                    if (parameter != 'weight' or not isinstance(owner, nn.Linear) or owner.bias is not None
                            or value.dtype != FP8_DTYPE or scale.dtype != torch.float32 or scale.numel() != 1
                            or not torch.isfinite(scale).all() or not (scale > 0).all()):
                        raise ValueError(f'Invalid FP8 projection or scale: {source}')
                    model.set_submodule(parent, FP8Linear(value, scale))
                    consumed.add(scale_name)
                    loaded_fp8.add(source)
                elif value.dtype not in (torch.bfloat16, torch.int64):
                    raise ValueError(f'Invalid protected tensor dtype: {source}')
                elif name in parameters:
                    owner._parameters[parameter] = nn.Parameter(value, requires_grad=False)
                else:
                    owner._buffers[parameter] = value
            if loaded_fp8 != targets or consumed != keys:
                raise ValueError('Incomplete FP8 tensor coverage')
            if tied_head:
                model.lm_head.weight = model.get_input_embeddings().weight
        model.eval().requires_grad_(False)
        bind_snapshot_save(model, path)
        if kwargs.get('output_loading_info', False):
            return model, dict(missing_keys=[], unexpected_keys=[], mismatched_keys=[], error_msgs=[])
        return model
