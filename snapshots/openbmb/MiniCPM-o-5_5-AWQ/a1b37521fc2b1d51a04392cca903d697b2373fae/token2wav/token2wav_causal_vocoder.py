"""Step-Audio2 FM with original non-stream and causal streaming vocoders.

See README.md for upstream versions and checkpoint provenance.
"""
import io
from pathlib import Path

import numpy as np
import onnxruntime
import s3tokenizer
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import yaml
from hyperpyyaml import load_hyperpyyaml

from .bounded_vocoder import BoundedVocoder
from .cv3_f0_predictor import CausalConvRNNF0Predictor
from .cv3_generator import CausalHiFTGenerator
from .original_hift import HiFTGenerator
from .t2w_audio import mel_spectrogram
from .t2w_dit import DiT
from .t2w_flow import CausalMaskedDiffWithXvec
from .t2w_flow_matching import CausalConditionalCFM
from .t2w_upsample_encoder import UpsampleConformerEncoderV2


def _load_config(path, overrides=None):
    # Keep upstream/training YAML unchanged; resolve its object tags inside the
    # current model package, including Hugging Face's dynamic module namespace.
    targets = {
        'cosyvoice2.flow.flow.CausalMaskedDiffWithXvec': CausalMaskedDiffWithXvec,
        'cosyvoice2.flow.flow_matching.CausalConditionalCFM': CausalConditionalCFM,
        'cosyvoice2.flow.decoder_dit.DiT': DiT,
        'cosyvoice2.transformer.upsample_encoder_v2.UpsampleConformerEncoderV2': UpsampleConformerEncoderV2,
        'cosyvoice.hifigan.generator.CausalHiFTGenerator': CausalHiFTGenerator,
        'cosyvoice.hifigan.f0_predictor.CausalConvRNNF0Predictor': CausalConvRNNF0Predictor,
        'matcha.utils.audio.mel_spectrogram': mel_spectrogram,
    }
    with Path(path).open() as source:
        root = yaml.compose(source)

    def localize(node):
        for prefix in ('!new:', '!name:'):
            if node.tag.startswith(prefix):
                target = targets.get(node.tag[len(prefix):])
                if target is not None:
                    node.tag = prefix + target.__module__ + '.' + target.__name__
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                localize(key)
                localize(value)
        elif isinstance(node, yaml.SequenceNode):
            for value in node.value:
                localize(value)

    localize(root)
    return load_hyperpyyaml(yaml.serialize(root), overrides=overrides or {},
                           overrides_must_match=False)


def load_causal_vocoder(model_path, device):
    checkpoint = model_path / 'hift.pt'
    config_path = model_path / 'config.yaml'
    config = _load_config(config_path, {'hifigan': None})
    expected = dict(n_fft=1920, num_mels=80, sampling_rate=24000, hop_size=480,
                    win_size=1920, fmin=0, fmax=8000, center=False)
    if any(config['feat_extractor'].keywords.get(key) != value
           for key, value in expected.items()):
        raise ValueError(f'Vocoder mel configuration must match Step-Audio2: {expected}')
    model = config['hift']
    if not isinstance(model, CausalHiFTGenerator):
        raise TypeError('Require CosyVoice3 CausalHiFTGenerator')
    hop = int(np.prod(model.upsample_rates) * model.istft_params['hop_len'])
    if model.sampling_rate != 24000 or hop != 480:
        raise ValueError('Require 24 kHz audio and 480 samples per mel frame')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.float().to(device).eval(), checkpoint, config_path


class Token2wav:
    """Use original HiFT for whole utterances and causal CV3 for streaming.

    float16 controls FM only. CV3 uses bounded mel/source history, float64 F0
    and continuous float64 modulo phase. Each call vocodes only fresh mel
    plus the fixed history required by the original model's receptive field.
    """

    CONFORMER_HISTORY_FRAMES = 100

    def __init__(self, model_path, float16=False, n_timesteps=10):
        self.float16 = float16
        self.n_timesteps = int(n_timesteps)
        if self.n_timesteps <= 0:
            raise ValueError('n_timesteps must be positive')
        self.device = torch.device('cuda', torch.cuda.current_device())
        model_path = Path(model_path).resolve(strict=True)
        self.model_path = model_path
        required = ('speech_tokenizer_v2_25hz.onnx', 'campplus.onnx', 'flow.yaml',
                    'flow.pt', 'config.yaml', 'hift.pt', 'hift_original.pt')
        missing = [name for name in required if not (model_path / name).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing Step-Audio2 model files under {model_path}: {missing}')
        self.audio_tokenizer = s3tokenizer.load_model(
            str(model_path / 'speech_tokenizer_v2_25hz.onnx')).cuda().eval()
        option = onnxruntime.SessionOptions()
        option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        option.intra_op_num_threads = 1
        self.spk_model = onnxruntime.InferenceSession(
            str(model_path / 'campplus.onnx'), sess_options=option, providers=['CPUExecutionProvider'])
        self.flow = _load_config(model_path / 'flow.yaml')['flow']
        if float16:
            self.flow.half()
        self.flow.load_state_dict(torch.load(model_path / 'flow.pt', map_location='cpu', weights_only=True), strict=True)
        self.flow.cuda().eval()
        self.hift, self.vocoder_checkpoint, self.vocoder_config = load_causal_vocoder(
            model_path, self.device)
        self.bounded_vocoder = BoundedVocoder(self.hift)
        self.sample_rate = 24000
        self.hop_samples = 480
        # F0 right context + conv_pre right context + final ISTFT trim frame.
        self.vocoder_delay_frames = (self.hift.f0_predictor.condnet[0].causal_padding
                                     + self.hift.conv_pre_look_right + 1)
        if self.vocoder_delay_frames != 8:
            raise ValueError(f'Require the validated 8-frame causal delay, got {self.vocoder_delay_frames}')
        self.vocoder_delay_samples = self.vocoder_delay_frames * self.hop_samples
        self.source_cache_len = self.vocoder_delay_samples
        self.original_vocoder_checkpoint = model_path / 'hift_original.pt'
        self.original_hift = None
        self.cache = {}
        self.stream_cache = None
        self.hift_cache_dict = {}
        self._stream_prompt = None

    def _prepare_prompt(self, prompt_wav):
        audio = s3tokenizer.load_audio(prompt_wav, sr=16000)  # [T]
        mels = s3tokenizer.log_mel_spectrogram(audio)
        mels, mels_lens = s3tokenizer.padding([mels])
        prompt_speech_tokens, prompt_speech_tokens_lens = self.audio_tokenizer.quantize(mels.cuda(), mels_lens.cuda())

        spk_feat = kaldi.fbank(audio.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
        spk_emb = torch.tensor(self.spk_model.run(
            None, {self.spk_model.get_inputs()[0].name: spk_feat.unsqueeze(dim=0).cpu().numpy()}
        )[0], device='cuda')

        audio, sample_rate = torchaudio.load(prompt_wav, backend='soundfile')
        audio = audio.mean(dim=0, keepdim=True)  # [1, T]
        if sample_rate != 24000:
            audio = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=24000)(audio)
        prompt_mel = mel_spectrogram(audio).transpose(1, 2).squeeze(0)  # [T, num_mels]
        prompt_mels = prompt_mel.unsqueeze(0).cuda()
        prompt_mels_lens = torch.tensor([prompt_mels.shape[1]], dtype=torch.int32, device='cuda')
        prompt_mels = torch.nn.functional.pad(prompt_mels, (0, 0, 0, prompt_speech_tokens.shape[1] * self.flow.up_rate - prompt_mels.shape[1]), mode='replicate')
        return prompt_speech_tokens, prompt_speech_tokens_lens, spk_emb, prompt_mels, prompt_mels_lens

    def _get_original_vocoder(self):
        if self.original_hift is None:
            model = HiFTGenerator()
            state = torch.load(self.original_vocoder_checkpoint, map_location='cpu', weights_only=True)
            state = {key.removeprefix('generator.'): value for key, value in state.items()}
            model.load_state_dict(state, strict=True)
            self.original_hift = model.to(self.device).eval()
        return self.original_hift

    @torch.inference_mode()
    def __call__(self, generated_speech_tokens, prompt_wav):
        if not len(generated_speech_tokens):
            raise ValueError('Non-stream inference requires at least one speech token')
        prompt_wav = str(prompt_wav)
        if self.cache is None:
            self.cache = {}
        if prompt_wav not in self.cache:
            self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
        prompt_tokens, prompt_token_lens, spk_emb, prompt_mels, prompt_mel_lens = self.cache[prompt_wav]
        tokens = torch.tensor([generated_speech_tokens], dtype=torch.int32, device=self.device)
        token_lens = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=self.device)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.float16):
            mel = self.flow.inference(tokens, token_lens, prompt_tokens, prompt_token_lens,
                                      prompt_mels, prompt_mel_lens, spk_emb, self.n_timesteps)
        with torch.amp.autocast(self.device.type, enabled=False):
            wav, _ = self._get_original_vocoder()(speech_feat=mel.float())
        output = io.BytesIO()
        torchaudio.save(output, wav.cpu(), sample_rate=self.sample_rate, format='wav')
        return output.getvalue()

    @torch.inference_mode()
    def set_stream_cache(self, prompt_wav):
        prompt_wav = str(prompt_wav)
        if self.cache is None:
            self.cache = {}
        if prompt_wav not in self.cache:
            self.cache[prompt_wav] = self._prepare_prompt(prompt_wav)
        prompt_tokens, _, spk_emb, prompt_mels, _ = self.cache[prompt_wav]
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.float16):
            self.stream_cache = self.flow.setup_cache(
                torch.cat([prompt_tokens, prompt_tokens[:, :3]], dim=1),
                prompt_mels, spk_emb, n_timesteps=self.n_timesteps)
        self.bounded_vocoder.reset()
        self.hift_cache_dict = self.bounded_vocoder.cache
        self.hift_cache_dict['first_chunk'] = torch.ones(1, dtype=torch.long)
        self._stream_prompt = prompt_wav
        return self.stream_cache, self.hift_cache_dict

    def _stream_vocode(self, chunk_mel, last_chunk):
        cache = self.hift_cache_dict
        # MiniCPM restores this tensor dictionary directly on turn reset or rollback.
        self.bounded_vocoder.cache = cache
        speech = self.bounded_vocoder.stream(chunk_mel, finalize=last_chunk)
        if not torch.isfinite(speech).all():
            raise RuntimeError('Causal vocoder returned non-finite audio')
        if speech.shape[-1] and bool(cache['first_chunk'].item()):
            cache['first_chunk'].zero_()
            if not last_chunk:
                silence = speech.new_zeros(1, self.source_cache_len)
                speech = torch.cat([silence, speech], dim=1)
        return speech

    def _trim_estimator_cache(self, prompt_frames):
        limit = prompt_frames + 100
        att = self.stream_cache['estimator_att_cache']
        if att.shape[4] > limit:
            self.stream_cache['estimator_att_cache'] = torch.cat([
                att[:, :, :, :, :prompt_frames], att[:, :, :, :, -100:],
            ], dim=4)

    def _trim_conformer_cache(self, prompt_frames):
        # Match the wheel's 20260107 history limit, preserving both packed scales.
        limit = prompt_frames + self.CONFORMER_HISTORY_FRAMES
        att = self.stream_cache['conformer_att_cache']
        if att.shape[3] > limit:
            tail_frames = self.CONFORMER_HISTORY_FRAMES
            # The token-rate layers are packed as [cache, cache], while the
            # upsampled layers use mel-rate frames. Trim separately and repack.
            depth = len(self.flow.encoder.encoders)
            token_cache = att[:depth, :, :, :att.shape[3] // 2]
            token_cache = torch.cat([
                token_cache[:, :, :, :prompt_frames // 2],
                token_cache[:, :, :, token_cache.shape[3] - tail_frames // 2:],
            ], dim=3)
            mel_cache = torch.cat([
                att[depth:, :, :, :prompt_frames], att[depth:, :, :, att.shape[3] - tail_frames:],
            ], dim=3)
            self.stream_cache['conformer_att_cache'] = torch.cat([
                token_cache.repeat(1, 1, 1, 2, 1), mel_cache,
            ], dim=0)

    @torch.inference_mode()
    def stream(self, generated_speech_tokens, prompt_wav=None, last_chunk=False,
               return_waveform=False):
        prompt_wav = self._stream_prompt if prompt_wav is None else str(prompt_wav)
        if self.stream_cache is None:
            raise ValueError('Call set_stream_cache(prompt_wav) before stream()')
        if prompt_wav is None:
            raise ValueError('No stream prompt is active; call set_stream_cache(prompt_wav)')
        if prompt_wav != self._stream_prompt:
            raise ValueError('Prompt changed; call set_stream_cache() to start a new stream')
        _, _, spk_emb, prompt_mels, _ = self.cache[prompt_wav]
        count = len(generated_speech_tokens)
        if not last_chunk and count <= self.flow.pre_lookahead_len:
            raise ValueError('Non-final chunk requires fresh tokens plus three lookahead tokens')
        if count:
            tokens = torch.tensor([generated_speech_tokens], dtype=torch.int32, device=self.device)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=self.float16):
                chunk_mel, self.stream_cache = self.flow.inference_chunk(
                    token=tokens, spk=spk_emb, cache=self.stream_cache,
                    last_chunk=last_chunk, n_timesteps=self.n_timesteps)
            self._trim_estimator_cache(prompt_mels.shape[1])
            self._trim_conformer_cache(prompt_mels.shape[1])
        else:
            # Empty final calls only flush the vocoder, without advancing FM.
            chunk_mel = self.hift_cache_dict['mel'][:, :, :0]
        speech = self._stream_vocode(chunk_mel, last_chunk)
        wav_np = speech.cpu().numpy()
        if return_waveform:
            return wav_np
        wav_np = np.clip(wav_np, -1.0, 1.0)
        return (wav_np * 32767.0).astype('<i2').tobytes()
