"""Unpadded Whisper log-mel features for the Jev-Tiny speech command decision head."""
import numpy as np
from transformers import WhisperFeatureExtractor


class JevSpeechCommandFeatureExtractor(WhisperFeatureExtractor):
    """Extract each recording before padding so silence cannot change its features."""

    def __call__(self, raw_speech, *, sampling_rate=None, return_tensors=None,
                 padding=True):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected {self.sampling_rate} Hz, received {sampling_rate} Hz")
        if isinstance(raw_speech, (list, tuple)):
            batched = len(raw_speech) > 0 and not np.isscalar(raw_speech[0])
        else:
            batched = getattr(raw_speech, "ndim", 1) == 2
        waveforms = raw_speech if batched else [raw_speech]
        features = []
        for waveform in waveforms:
            waveform = np.asarray(waveform, dtype=np.float32)
            if waveform.ndim != 1 or len(waveform) <= self.n_fft // 2:
                raise ValueError("Expected a mono recording with more than 200 samples at 16 kHz")
            if not np.isfinite(waveform).all():
                raise ValueError("Audio samples must be finite")
            mel = super().__call__(
                waveform, sampling_rate=self.sampling_rate, padding=False,
                truncation=False, return_attention_mask=False, return_tensors="np",
            ).input_features[0]
            features.append({"input_features": mel.T})
        return self.pad(features, padding=padding, return_attention_mask=True,
                        return_tensors=return_tensors)
