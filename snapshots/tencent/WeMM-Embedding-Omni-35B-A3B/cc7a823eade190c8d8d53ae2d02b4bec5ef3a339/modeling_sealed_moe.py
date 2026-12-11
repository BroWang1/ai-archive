"""Standalone BF16 Omni embedding architecture; no training repository imports."""
import torch
from torch import nn
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel
from .configuration_wemm_omni_moe import WeMMOmniMoeConfig
from .modeling_qwen3_5 import (
    Qwen3_5Model, Qwen3_5PreTrainedModel, Qwen3_5VisionModel, WhisperEncoder,
)
from .h5_modeling_bert import BertPreTrainedModel
# Explicit top-level import so transformers' remote-code dependency walker
# (`get_relative_import_files`) sees this file. It is reachable only through
# modeling_qwen3_5, and the walker computes the import graph before that file
# is copied into the dynamic-module cache, which otherwise drops it.
from .h5_modeling_whisper import WhisperEncoder  # noqa: F401


# Legacy QFormer calls init_weights before post_init (Transformers 5.5 contract).
if not getattr(BertPreTrainedModel, "_wemm_legacy_init", False):
    _original_init_weights = BertPreTrainedModel.init_weights

    def _init_weights_compat(self):
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}
        return _original_init_weights(self)

    BertPreTrainedModel.init_weights = _init_weights_compat
    BertPreTrainedModel._wemm_legacy_init = True


class WeMMOmniMoeModel(Qwen3_5Model):
    config_class = WeMMOmniMoeConfig
    _no_split_modules = ["Qwen3_5MoeDecoderLayer", "Qwen3_5VisionBlock", "WhisperEncoder"]

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.visual = Qwen3_5VisionModel._from_config(config.vision_config)
        self.language_model = Qwen3_5MoeTextModel._from_config(config.text_config)
        self.audio = WhisperEncoder._from_config(config.audio_config, attn_implementation="sdpa")
        self.rope_deltas = None
        self.post_init()


class WeMMOmniMoeForEmbedding(Qwen3_5PreTrainedModel):
    config_class = WeMMOmniMoeConfig
    _no_split_modules = WeMMOmniMoeModel._no_split_modules
    _checkpoint_conversion_mapping = {}
    def __init__(self, config):
        super().__init__(config)
        self.model = WeMMOmniMoeModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, **kwargs):
        return self.model(**kwargs)

    @torch.inference_mode()
    def embedding(self, input_ids, attention_mask=None, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                            use_cache=False, return_dict=True, **kwargs)
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        positions = mask.sum(-1) - 1
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        if not torch.all(input_ids[rows, positions] == self.config.embedding_token_id):
            raise ValueError("Pooling position must contain the embedding token")
        hidden = output.last_hidden_state
        return torch.nn.functional.normalize(hidden[rows.to(hidden.device), positions.to(hidden.device)].float(), dim=-1)


import torch
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    FusedRMSNormGated,
    Qwen3_5MoeRMSNormGated,
    causal_conv1d_fn,
    chunk_gated_delta_rule,
    torch_chunk_gated_delta_rule,
)

from .configuration_wemm_omni_moe import Qwen3_5Config
from .configuration_wemm_omni_moe import WeMMOmniMoeConfig
from .embedding_output import EmbeddingForwardMixin
from .h5_modeling_bert import BertPreTrainedModel
from .h5_modeling_whisper import WhisperEncoder
from .modeling_qwen3_5 import Qwen3_5Model
from .embedding_output import EmbeddingProfile


class WeMMEmbeddingOmniMoeModel(EmbeddingForwardMixin, WeMMOmniMoeForEmbedding):
    """The source backbone with release LAST pooling and MRL dimensions."""

    def __init__(self, config):
        super().__init__(config)
        policy = config.embedding_inference.get("gdn_implementation")
        for layer in self.model.language_model.layers:
            if layer.layer_type != "linear_attention":
                continue
            gdn = layer.linear_attn
            if policy == "torch":
                gdn.causal_conv1d_fn = None
                gdn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
                norm = Qwen3_5MoeRMSNormGated(gdn.head_v_dim, eps=gdn.layer_norm_epsilon)
                norm.weight = gdn.norm.weight
                gdn.norm = norm
            elif policy == "fused" and (
                causal_conv1d_fn is None or chunk_gated_delta_rule is None or FusedRMSNormGated is None
                or gdn.causal_conv1d_fn is not causal_conv1d_fn
                or gdn.chunk_gated_delta_rule is not chunk_gated_delta_rule
                or not isinstance(gdn.norm, FusedRMSNormGated)
            ):
                raise RuntimeError(
                    "The MoE model requires the fused GDN kernels (flash-linear-attention and causal-conv1d)"
                )

    def embedding(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        return self(input_ids=input_ids, attention_mask=attention_mask, **kwargs).embeddings


WeMMEmbeddingOmniMoeModel.register_for_auto_class("AutoModel")
