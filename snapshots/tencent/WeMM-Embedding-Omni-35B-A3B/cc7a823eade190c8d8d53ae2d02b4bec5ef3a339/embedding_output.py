"""Resolve checkpoint-specific dimensions and inference behavior in one place."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class EmbeddingProfile:
    exported_embeddings: bool
    mel_bins: int
    second_per_window: float
    max_frames: int
    max_tokens: int
    max_audio_seconds: int
    max_text_length: object
    hidden_size: int
    output_dimension: int
    mrl_dimensions: tuple
    pooling_normalization: str = 'bf16_full_then_fp32_mrl'
    preprocessing_policy: str = 'guide_20261118'

    @classmethod
    def from_model(cls, model):
        config = json.loads((Path(model) / 'config.json').read_text())
        return cls.from_config(config)

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict):
            config = config.to_dict()
        audio = config['audio_config']
        inference = config.get('embedding_inference', {})
        def setting(name, default):
            return inference.get(name, config.get(name, default))
        processor_format = setting('processor_format',
            'export' if 'WeMMOmniEmbedding' in config.get('architectures', []) else 'legacy')
        if processor_format not in ('export', 'legacy'):
            raise ValueError('processor_format must be export or legacy')
        exported = processor_format == 'export'
        normalization = setting('pooling_normalization', 'bf16_full_then_fp32_mrl')
        if normalization not in ('bf16_prefix', 'bf16_full_then_fp32_mrl', 'fp32_prefix'):
            raise ValueError('Unsupported embedding pooling normalization')
        hidden = int(config['text_config']['hidden_size'])
        dimension = int(setting('embedding_dimension', hidden))
        if not 1 <= dimension <= hidden:
            raise ValueError('embedding_dimension must be within the hidden size')
        dimensions = setting('matryoshka_dimensions', setting('mrl_dimensions', None))
        if dimensions is None:
            dimensions = [size for size in (64, 128, 256, 512, 1024, 2048, 4096) if size <= dimension]
        if not setting('is_matryoshka', True):
            dimensions = []
        if (not isinstance(dimensions, (list, tuple))
                or any(type(size) is not int or not 1 <= size <= dimension for size in dimensions)):
            raise ValueError('Invalid Matryoshka dimensions')
        dimensions = tuple(sorted(set(dimensions) | {dimension}))
        return cls(exported_embeddings=exported,
                   mel_bins=int(audio.get('num_mel_bins', 80 if exported else 128)),
                   second_per_window=float(audio.get('second_per_window', .1)),
                   max_frames=int(setting('max_frames', 16 if exported else 64)),
                   max_tokens=int(setting('max_tokens', 8192 if exported else 20480)),
                   max_audio_seconds=setting('max_audio_seconds', 360 if exported else 300),
                   max_text_length=setting('max_text_length', None if exported else 8192),
                   hidden_size=hidden, output_dimension=dimension, mrl_dimensions=dimensions,
                   pooling_normalization=normalization,
                   preprocessing_policy=setting('preprocessing_policy', 'guide_20261118'))


from dataclasses import dataclass
import torch
import torch.nn.functional as F
from transformers.utils import ModelOutput


def pool_embedding(hidden, dimension=None, *, output_dimension=None, normalize=True,
                   normalization='bf16_full_then_fp32_mrl'):
    """Follow the checkpoint's declared normalization and MRL order."""
    output_dimension = output_dimension or hidden.shape[-1]
    if not 1 <= output_dimension <= hidden.shape[-1]:
        raise ValueError('Invalid embedding output dimension')
    if dimension is not None and not 1 <= dimension <= output_dimension:
        raise ValueError('Invalid MRL dimension')
    if normalization == 'fp32_prefix':
        prefix = hidden[..., :(dimension or output_dimension)].float()
        return F.normalize(prefix, p=2, dim=-1) if normalize else prefix
    value = hidden[..., :output_dimension].to(torch.bfloat16)
    if normalization == 'bf16_prefix':
        value = value[..., :(dimension or output_dimension)]
        return F.normalize(value, p=2, dim=-1).float() if normalize else value.float()
    if normalization != 'bf16_full_then_fp32_mrl':
        raise ValueError('Unsupported embedding pooling normalization')
    value = F.normalize(value, p=2, dim=-1).float() if normalize else value.float()
    if dimension is not None:
        value = value[..., :dimension]
        if normalize:
            value = F.normalize(value, p=2, dim=-1)
    return value


@torch.inference_mode()
def compute_embedding(model, inputs, dimension=None, *, normalize=True):
    """One backbone call and one pooling implementation for Dense and MoE."""
    profile = EmbeddingProfile.from_config(model.config)
    if dimension is not None and dimension not in profile.mrl_dimensions:
        raise ValueError(f'Supported MRL dimensions: {profile.mrl_dimensions}')
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items() if value is not None}
    mask = inputs['attention_mask']
    if mask.ndim != 2 or mask.shape != inputs['input_ids'].shape:
        raise ValueError('input_ids and attention_mask require matching [batch, length] shapes')
    positions = torch.arange(mask.shape[-1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).max(-1).values
    if (last < 0).any():
        raise ValueError('Cannot pool an empty input')
    lengths = mask.long().sum(dim=1)
    if not torch.equal(positions < lengths[:, None], mask.bool()):
        raise ValueError('Expected nonempty, right-padded sequences')
    token = getattr(model.config, 'embedding_token_id', None)
    if token is not None:
        final_ids = inputs['input_ids'][torch.arange(mask.shape[0], device=mask.device), last]
        if not final_ids.eq(token).all():
            raise ValueError('The final valid token must be <embedding>')
    hidden = model.model(**inputs, use_cache=False).last_hidden_state
    hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), last.to(hidden.device)]
    return pool_embedding(hidden, dimension, output_dimension=profile.output_dimension, normalize=normalize,
                          normalization=profile.pooling_normalization)


@dataclass
class EmbeddingOutput(ModelOutput):
    embeddings: torch.Tensor = None


class EmbeddingForwardMixin:
    @torch.inference_mode()
    def forward(self, input_ids, attention_mask, position_ids=None,
                pixel_values=None, image_grid_thw=None, pixel_values_videos=None,
                video_grid_thw=None, audio_feature=None, audio_lengths=None,
                dimension=None, normalize=True, **kwargs):
        if kwargs:
            raise TypeError('Unexpected embedding fields: ' + str(sorted(kwargs)))
        inputs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            audio_feature=audio_feature, audio_lengths=audio_lengths)
        return EmbeddingOutput(embeddings=compute_embedding(self, inputs, dimension, normalize=normalize))
