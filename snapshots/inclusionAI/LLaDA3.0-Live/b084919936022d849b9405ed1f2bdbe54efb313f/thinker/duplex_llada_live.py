"""Self-contained 400 ms duplex sessions for a LLaDA3 Live Thinker."""

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor

from .decoding_llada_live import SpeechPolicy
from .duplex_protocol import MAX_DUPLEX_TOKENS, DuplexProtocol
from .system_prompt import session_prompt


def _session_prompt(value, default):
    return session_prompt(value, default)["text"]


def _audio_forward(thinker, mel, previous):
    encoder = thinker.audio_encoder
    current = encoder.cnn(mel)[0, :5]
    window = torch.cat((previous, current))
    hidden = encoder.window(window, len(window))
    return current, thinker.multi_modal_projector(hidden[-5:])[None]


@torch.inference_mode()
def prepare_duplex_audio(model):
    """Capture the nine audio window shapes before serving the first call."""
    thinker = model.thinker
    weight = thinker.audio_encoder.conv1.weight
    if not getattr(model.config, "duplex", None) or not weight.is_cuda:
        raise ValueError("Duplex audio graphs require a CUDA duplex checkpoint")
    with thinker._generation_lock, torch.cuda.device(weight.device):
        if getattr(thinker, "_duplex_audio_graphs", None) is not None:
            return
        stream = torch.cuda.Stream(device=weight.device)
        stream.wait_stream(torch.cuda.current_stream())
        graphs = {}
        cfg = thinker.audio_encoder.config
        with torch.cuda.stream(stream):
            for n in range(9):
                mel = weight.new_zeros((1, cfg.num_mel_bins, 2 * cfg.n_window))
                previous = weight.new_zeros((5 * n, cfg.d_model))
                for _ in range(2):
                    _audio_forward(thinker, mel, previous)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    current, result = _audio_forward(thinker, mel, previous)
                graphs[n] = graph, mel, previous, current, result
        stream.synchronize()
        thinker._duplex_audio_graphs = graphs


class _AudioWindow:
    """Keep the last eight positioned CNN chunks local to this session."""

    def __init__(self):
        self.history = deque(maxlen=8)
        self.seen = 0

    def encode(self, thinker, mel):
        previous = (
            torch.cat(list(self.history))
            if self.history
            else mel.new_empty((0, thinker.audio_encoder.config.d_model))
        )
        graphs = getattr(thinker, "_duplex_audio_graphs", None)
        if graphs is None:
            current, result = _audio_forward(thinker, mel, previous)
        else:
            with thinker._generation_lock, torch.cuda.device(mel.device):
                graph, buf, history, cnn, vectors = graphs[len(self.history)]
                buf.copy_(mel)
                history.copy_(previous)
                graph.replay()
                # Replay buffers are shared. Finish both copies before releasing
                # the lock to a caller using a different CUDA stream.
                current, result = cnn.clone(), vectors.clone()
                torch.cuda.current_stream().synchronize()
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite audio embedding")
        self.history.append(current)
        self.seen += 1
        return result

    def context(self):
        n = min(9, self.seen)
        return dict(
            current_chunk=self.seen - 1,
            first_visible_chunk=self.seen - n,
            visible_chunks=n,
            encoder_tokens=n * 5,
            emitted_tokens=5,
        )


class LLaDA3LiveDuplexSession:
    """One ordered stream with an independent KV/KDA cache and audio history."""

    @torch.inference_mode()
    def __init__(
        self, model, tokenizer, *, system_prompt=None, mode="ar", capacity=32768,
        sampling="greedy", temperature=0.3, top_k=10, top_p=0.9,
        repetition_penalty=1.05, history_window=128, seed=None,
    ):
        cfg = getattr(model.config, "duplex", None)
        if not cfg or cfg.get("audio_left_context_chunks") != 8:
            raise ValueError("Expected a duplex checkpoint with CNN Left8 context")
        if mode not in ("ar", "self_spec"):
            raise ValueError("Expected ar or self_spec")
        self.model = model
        if sampling not in ("greedy", "rejection") or (sampling == "rejection" and mode != "self_spec"):
            raise ValueError("Use greedy, or rejection with mode=self_spec")
        self.sampling = sampling
        self.generation_options = {}
        self.mode = mode
        self.tokenizer = tokenizer
        self.protocol = DuplexProtocol(tokenizer, cfg["protocol"])
        if self.protocol.pad != model.thinker.config.audio_token_id:
            raise ValueError("Audio placeholder does not match the model")
        self.max_new_tokens = MAX_DUPLEX_TOKENS
        text = model.thinker.config.text_config
        self.reserve = self.max_new_tokens + (
            text.self_spec_config["block_size"] if mode == "self_spec" else 0
        )
        prompt = _session_prompt(system_prompt, cfg["system_prompt"])
        system = self.protocol.system_ids(prompt)
        self.prompt = dict(text=prompt, prefix_tokens=len(system))
        minimum = len(system) + len(self.protocol.chunk_ids(first=True)[0]) + self.reserve
        if type(capacity) is not int or not minimum <= capacity <= text.max_position_embeddings:
            raise ValueError("Invalid context capacity for this prompt and model")
        self.extractor = WhisperFeatureExtractor.from_dict(dict(cfg["feature_extractor"]))
        self.audio = _AudioWindow()
        if sampling == "rejection":
            if not (
                0 < temperature <= 2
                and type(top_k) is int
                and 2 <= top_k <= 64
                and 0 < top_p <= 1
            ):
                raise ValueError(
                    "Expected temperature in (0,2], top_k in [2,64], top_p in (0,1]"
                )
            rng = torch.Generator(device=model.device)
            if seed is None:
                rng.seed()
            else:
                rng.manual_seed(seed)
            policy = SpeechPolicy(
                self.protocol.ids,
                self.protocol.special | set(self.protocol.attrs),
                self.protocol.tags,
                text.vocab_size,
                model.device,
                repetition_penalty,
                history_window,
            )
            self.generation_options = dict(
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=rng,
                speech_policy=policy,
            )
        self.cache = model.new_cache(capacity)
        model(input_ids=self._tensor(system), past_key_values=self.cache, logits_to_keep=1)
        if self.cache.length != len(system):
            raise RuntimeError("System prefill did not commit the full prefix")

    def _tensor(self, ids):
        return torch.tensor([ids], device=self.model.device, dtype=torch.long)

    @torch.inference_mode()
    def _encode(self, wave):
        mel = self.extractor(
            wave, sampling_rate=16000, padding=False, truncation=False, return_tensors="pt"
        ).input_features
        encoder = self.model.thinker.audio_encoder
        if mel.shape != (1, encoder.config.num_mel_bins, 40):
            raise ValueError("Expected 40 mel frames per 400 ms chunk")
        mel = F.pad(mel, (0, 2 * encoder.config.n_window - 40)).to(encoder.conv1.weight)
        return self.audio.encode(self.model.thinker, mel)

    @torch.inference_mode()
    def step(self, audio, *, prefix=""):
        """Consume 6400 normalized mono samples at 16 kHz and an optional feedback event."""
        if self.cache is None:
            raise RuntimeError("Duplex session closed")
        wave = np.asarray(audio, dtype=np.float32)
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected exactly 6400 finite samples at 16 kHz")
        seq = self.audio.seen
        ids, offset = self.protocol.chunk_ids(first=seq == 0, prefix=prefix)
        before = self.cache.length
        if before + len(ids) + self.reserve > self.cache.capacity:
            raise ValueError("Context exhausted. Open a new session")
        try:
            vectors = self._encode(wave)
            embeds = self.model.get_input_embeddings()(self._tensor(ids))
            embeds[:, offset : offset + 5] = vectors
            generate = self.model.generate_self_spec if self.mode == "self_spec" else self.model.generate
            reply = generate(
                inputs_embeds=embeds,
                past_key_values=self.cache,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=self.protocol.im_end,
                use_cuda_graph=False,
                return_stats=True,
                **self.generation_options,
            )
            output = reply.sequences[0].tolist()
            if self.cache.length != before + len(ids) + len(output):
                raise RuntimeError("Incorrect duplex KV commit boundary")
            if not output or output[-1] != self.protocol.im_end:
                raise RuntimeError("Missing duplex im_end. Check checkpoint and system prompt")
            parsed = self.protocol.parse(output)
            reply.stats["sampling"] = self.sampling
            if self.generation_options:
                self.generation_options["speech_policy"].finish(parsed)
            return dict(
                **parsed,
                seq=seq,
                cache_tokens=self.cache.length,
                audio_context=self.audio.context(),
                stats=reply.stats,
            )
        except Exception:
            # The recurrent audio and language caches may have advanced independently.
            self.close()
            raise

    def close(self):
        self.cache = None
        self.audio.history.clear()
        self.generation_options.clear()
        self.protocol.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
