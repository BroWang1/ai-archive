"""Release architecture; checkpoint parameter names and tensor bytes are retained."""
import inspect
import torch
from . import modeling_qwen3_5 as _backbone
from .modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from .configuration_qwen3_5 import Qwen3_5Config
from .h5_modeling_whisper import WhisperEncoder
from .h5_modeling_bert import BertLMHeadModel
from .embedding_output import EmbeddingForwardMixin
from .embedding_output import EmbeddingProfile


_hf_causal_mask = _backbone.create_causal_mask
if 'cache_position' not in inspect.signature(_hf_causal_mask).parameters:
    def _mask_without_cache_position(*args, cache_position=None, **kwargs):
        return _hf_causal_mask(*args, **kwargs)
    _backbone.create_causal_mask = _mask_without_cache_position


class WeMMEmbeddingOmniModel(EmbeddingForwardMixin, Qwen3_5ForConditionalGeneration):
    """Dense checkpoints share the same backbone and embedding forward."""

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, 'embedding_logit_scale', False):
            self.logit_scale = torch.nn.Module()
            self.logit_scale.register_parameter('weight', torch.nn.Parameter(torch.zeros(())))


class WeMMOmniEmbedding(WeMMEmbeddingOmniModel):
    """Architecture alias retained for existing exported checkpoints."""


WeMMEmbeddingOmniModel.register_for_auto_class("AutoModel")
