"""Finite-history CV3 inference with continuous, bounded excitation phase."""
from fractions import Fraction
import math

import torch

from .cv3_generator import CausalHiFTGenerator, SineGen2
from .cv3_convolution import CausalConv1d


def _residual_history(block):
    return sum(layer.causal_padding for layer in (*block.convs1, *block.convs2))


def context_sizes(model):
    """Conservative mel-frame history, including source STFT and output ISTFT."""
    first = model.f0_predictor.condnet[0]
    if not isinstance(first, CausalConv1d) or first.causal_type != 'right':
        raise ValueError('Require the convolutional CV3 F0 predictor')
    f0_left = sum(layer.causal_padding for layer in model.f0_predictor.condnet[1:]
                  if isinstance(layer, CausalConv1d))
    rate = math.prod(model.upsample_rates)
    hop = rate * model.istft_params['hop_len']
    transform_history = Fraction(model.istft_params['n_fft'], hop)
    history, scale = Fraction(0), 1
    for stage, upsample in enumerate(model.ups):
        scale *= model.upsample_rates[stage]
        history += Fraction(upsample.causal_padding, scale)
        downsample = model.source_downs[stage]
        source_history = (transform_history
                          + Fraction((downsample.kernel_size[0] - 1) * downsample.dilation[0], rate)
                          + Fraction(_residual_history(model.source_resblocks[stage]), scale))
        residuals = model.resblocks[stage * model.num_kernels:(stage + 1) * model.num_kernels]
        history = max(history, source_history) + Fraction(max(map(_residual_history, residuals)), scale)
    history += Fraction(model.conv_post.causal_padding + 1, rate) + transform_history
    # Two extra mel frames cover integer grid alignment at resampling boundaries.
    return int(f0_left), int(first.causal_padding), int(math.ceil(history) + 2)


class BoundedVocoder:
    """Single-stream state; model layers and learned parameters are reused intact.

    Each call accepts only fresh mel. A final call returns all pending samples.
    The flat tensor cache can be cloned for snapshots and restored on this model.
    """

    def __init__(self, model, block_frames=16):
        if not isinstance(model, CausalHiFTGenerator) or model.training:
            raise ValueError('Require an eval-mode CausalHiFTGenerator')
        oscillator = model.m_source.l_sin_gen
        if (model.sampling_rate != 24000 or not isinstance(oscillator, SineGen2)
                or not oscillator.causal or oscillator.flag_for_pulse):
            raise ValueError('Require the 24 kHz causal SineGen2 path')
        if not isinstance(block_frames, int) or block_frames < 1:
            raise ValueError('block_frames must be a positive integer')
        self.model = model
        self.hop = int(math.prod(model.upsample_rates) * model.istft_params['hop_len'])
        if self.hop != 480:
            raise ValueError('Require 480 samples per mel frame')
        self.block_frames = block_frames
        self.f0_left, self.f0_right, self.history = context_sizes(model)
        self.decoder_right = model.conv_pre_look_right + 1
        self.delay = self.f0_right + self.decoder_right
        self.model.f0_predictor.double()
        self.reset()

    @property
    def limits(self):
        mel_history = max(self.history, self.f0_left - self.decoder_right)
        return {
            'f0_left_frames': self.f0_left,
            'f0_right_frames': self.f0_right,
            'decoder_history_frames': self.history,
            'delay_frames': self.delay,
            'internal_chunk_frames': self.block_frames,
            'mel_cache_frames': mel_history + self.delay,
            'source_cache_frames': self.history + self.decoder_right,
            'mel_buffer_frames': mel_history + self.delay + self.block_frames,
            'source_buffer_frames': self.history + self.decoder_right + self.block_frames,
            'f0_input_frames': self.f0_left + self.f0_right + self.block_frames,
            'decoder_input_frames': self.history + self.decoder_right + self.block_frames,
            'cumsum_frames': self.block_frames,
            'phase_values': self.model.nb_harmonics + 1,
        }

    def reset(self):
        parameter = self.model.conv_pre.weight
        self.cache = {
            'mel': parameter.new_zeros(1, self.model.conv_pre.in_channels, 0),
            'source': parameter.new_zeros(1, 1, 0),
            'phase': torch.zeros(1, 1, self.model.nb_harmonics + 1,
                                 dtype=torch.float64, device=parameter.device),
            **{name: torch.zeros(1, dtype=torch.long) for name in (
                'mel_offset', 'source_offset', 'source_end', 'speech_offset', 'finalized')},
        }
        self.maxima = {key: 0 for key in ('mel_cache_frames', 'source_cache_frames', 'mel_buffer_frames',
                                        'source_buffer_frames', 'f0_input_frames', 'decoder_input_frames',
                                        'cumsum_frames', 'phase_values')}
        self._observe(phase_values=self.cache['phase'].numel())

    def _observe(self, **values):
        for key, value in values.items():
            if value > self.limits[key]:
                raise RuntimeError(f'Bounded vocoder exceeded {key}: {value} > {self.limits[key]}')
            self.maxima[key] = max(self.maxima[key], value)

    def _source(self, f0, frame_offset):
        oscillator = self.model.m_source.l_sin_gen
        self._observe(cumsum_frames=f0.shape[-1])
        harmonics = torch.arange(1, self.model.nb_harmonics + 2, device=f0.device, dtype=f0.dtype)
        increments = (f0[:, :, None] * harmonics / self.model.sampling_rate).remainder(1)
        cycles = increments.double().cumsum(dim=1) * self.hop + self.cache['phase']
        self.cache['phase'] = cycles[:, -1:].remainder(1).clone()
        # Native nearest upsampling followed by 1/hop linear sampling picks
        # each frame's midpoint, so its sample-zero random phase is not retained.
        sine = (cycles.remainder(1) * (2 * math.pi)).sin().to(f0).repeat_interleave(self.hop, dim=1)
        voiced = (f0[:, :, None] > oscillator.voiced_threshold).to(f0).repeat_interleave(self.hop, dim=1)
        noise_amplitude = voiced * oscillator.noise_std + (1 - voiced) * oscillator.sine_amp / 3
        table = oscillator.sine_waves
        positions = torch.arange(frame_offset * self.hop, frame_offset * self.hop + sine.shape[1],
                                 device=table.device).remainder(table.shape[1])
        noise = table[:, positions].to(f0)
        excitation = sine * oscillator.sine_amp * voiced + noise_amplitude * noise
        return self.model.m_source.l_tanh(self.model.m_source.l_linear(excitation)).transpose(1, 2)

    def _process(self, finalize):
        cache = self.cache
        mel_offset = int(cache['mel_offset'].item())
        source_offset = int(cache['source_offset'].item())
        source_end = int(cache['source_end'].item())
        emitted = int(cache['speech_offset'].item()) // self.hop
        received = mel_offset + cache['mel'].shape[-1]
        available_source = max(0, received - (0 if finalize else self.f0_right))
        if available_source > source_end:
            start = max(0, source_end - self.f0_left)
            features = cache['mel'][:, :, start - mel_offset:]
            self._observe(f0_input_frames=features.shape[-1])
            f0 = self.model.f0_predictor(features.double(), finalize=finalize).to(features)
            f0 = f0[:, source_end - start:]
            sources = [cache['source']]
            for part in f0.split(self.block_frames, dim=1):
                sources.append(self._source(part, source_end))
                source_end += part.shape[1]
            cache['source'] = torch.cat(sources, dim=2)
            cache['source_end'].fill_(source_end)
            self._observe(source_buffer_frames=cache['source'].shape[-1] // self.hop)
        available_speech = max(0, source_end - (0 if finalize else self.decoder_right))
        speech = cache['mel'].new_zeros(1, 0)
        if available_speech > emitted:
            start = max(0, emitted - self.history)
            features = cache['mel'][:, :, start - mel_offset:source_end - mel_offset]
            source = cache['source'][:, :, (start - source_offset) * self.hop:]
            self._observe(decoder_input_frames=features.shape[-1])
            speech = self.model.decode(features, source, finalize=finalize)
            speech = speech[:, (emitted - start) * self.hop:]
            if speech.shape[-1] != (available_speech - emitted) * self.hop:
                raise RuntimeError('Bounded vocoder returned an unexpected sample count')
            emitted = available_speech
            cache['speech_offset'].fill_(emitted * self.hop)
        keep_mel = max(0, min(emitted - self.history, source_end - self.f0_left))
        keep_source = max(0, emitted - self.history)
        cache['mel'] = cache['mel'][:, :, keep_mel - mel_offset:].clone()
        cache['source'] = cache['source'][:, :, (keep_source - source_offset) * self.hop:].clone()
        cache['mel_offset'].fill_(keep_mel)
        cache['source_offset'].fill_(keep_source)
        self._observe(mel_cache_frames=cache['mel'].shape[-1],
                      source_cache_frames=cache['source'].shape[-1] // self.hop)
        return speech

    @torch.inference_mode()
    def stream(self, mel, finalize=False):
        if mel.ndim != 3 or mel.shape[:2] != self.cache['mel'].shape[:2]:
            raise ValueError('Require fresh mel with shape [1, channels, frames]')
        if bool(self.cache['finalized'].item()):
            if mel.shape[-1] or not finalize:
                raise ValueError('Stream already finalized; call reset() for a new utterance')
            return mel.new_zeros(1, 0)
        chunks = []
        with torch.amp.autocast(mel.device.type, enabled=False):
            for part in mel.split(self.block_frames, dim=2):
                if not part.shape[-1]:
                    continue
                self.cache['mel'] = torch.cat([self.cache['mel'], part.float()], dim=2)
                self._observe(mel_buffer_frames=self.cache['mel'].shape[-1])
                chunks.append(self._process(False))
            if finalize:
                chunks.append(self._process(True))
                self.cache['finalized'].fill_(1)
        return torch.cat(chunks, dim=1) if chunks else mel.new_zeros(1, 0)
