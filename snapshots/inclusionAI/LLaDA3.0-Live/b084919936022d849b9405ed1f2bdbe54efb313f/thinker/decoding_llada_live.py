"""AR and self-spec decoding for both PyTorch and the fused CUDA backend.

Adapted from the Tiny HF sampler and decoder (4414be6) and the Live
retained-prefix adapter (a43efb8). Both backends publish only clean tokens.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch


def draw(probs, u):
    """Inverse CDF with zero mass and endpoint protection, including sparse residuals."""
    cdf = probs.cumsum(-1)
    total = cdf[..., -1:]
    n = (cdf <= u[..., None] * total).sum(-1)
    return torch.minimum(n, (cdf < total).sum(-1))


def reject(p, q, draft, coins, u):
    # Last P row is the bonus distribution, never part of the p/q comparison.
    px = p[:-1].gather(1, draft[:, None]).flatten()
    qx = q.gather(1, draft[:, None]).flatten()
    accept = ((coins * qx < px) & (qx > 0)).int().cumprod(0).sum().view(1)
    target = p.index_select(0, accept)
    proposal = q.index_select(0, accept.clamp_max(draft.numel() - 1))
    residual = (target - proposal).clamp_min_(0)
    full = accept == draft.numel()
    correction = torch.where(full[:, None], target, residual)
    valid = (
        px.isfinite().all()
        & qx.isfinite().all()
        & (qx > 0).all()
        & (correction.sum() > 0)
        & correction.isfinite().all()
    )
    return torch.where(valid, accept, -1), draw(correction, u)


class SparseDistribution(NamedTuple):
    weights: torch.Tensor
    ids: torch.Tensor

    def sample(self, u):
        index = draw(self.weights[0], u)
        return (
            self.ids[0]
            .gather(-1, index[:, None])
            .flatten()
            .masked_fill(~self.weights[0, :, 0].isfinite(), -1)
        )


class Sampler:
    kernels = None

    def compact(self, logits):
        probs = (self.legal(logits) / self.temperature).softmax(-1)
        top, ids = self.kernels[0](probs)
        ranks = torch.arange(32, device=logits.device)
        invalid = (ranks >= self.k) | (top.cumsum(-1) - top > self.p)
        weights = top.masked_fill(invalid, 0.0)
        weights /= weights.sum(-1, keepdim=True)
        return SparseDistribution(weights[None], ids[None])

    def __init__(self, config, sample, temperature, top_k, top_p, generator):
        if sample and (
            not math.isfinite(temperature)
            or temperature <= 0
            or not 0 < top_p <= 1
            or type(top_k) is not int
            or top_k < 0
        ):
            raise ValueError("Expected temperature > 0, top_k >= 0, 0 < top_p <= 1")
        self.valid = config.self_spec_config["valid_vocab_size"]
        self.mask = config.mask_token_id
        self.sample = sample
        self.temperature, self.k, self.p = temperature, top_k, top_p
        self.generator = generator

    def legal(self, logits):
        # logits belong to this call (possibly an output slot in a CUDA graph).
        logits[..., self.mask] = -torch.inf
        logits[..., self.valid :] = -torch.inf
        return logits

    def distribution(self, logits):
        probs = (self.legal(logits).float() / self.temperature).softmax(-1)
        vocab = probs.size(-1)
        if self.k == 0 and self.p == 1:
            return probs
        if 0 < self.k < vocab:
            # Same tie-break as the pinned SGLang sampler, prefer lower token IDs.
            keys = probs.view(torch.int32).long().bitwise_left_shift_(32)
            keys.sub_(torch.arange(vocab, device=probs.device))
            idx = keys.topk(self.k, dim=-1).indices
            sorted_p = probs.gather(-1, idx)
        else:
            sorted_p, idx = probs.sort(dim=-1, descending=True, stable=True)
        # Nucleus cutoff uses original mass, before top-k renormalization.
        sorted_p.masked_fill_(sorted_p.cumsum(-1) - sorted_p > self.p, 0)
        sorted_p.div_(sorted_p.sum(-1, keepdim=True))
        return probs.zero_().scatter_(-1, idx, sorted_p)

    def propose(self, logits):
        if self.sample:
            if self.kernels and self.kernels[1](logits, self.k):
                q = self.compact(logits)
                u = torch.rand(logits.size(0), device=logits.device, generator=self.generator)
                return q.sample(u), q
            q = self.distribution(logits)
            u = torch.rand(q.shape[:-1], device=q.device, generator=self.generator)
            ids = draw(q, u)
            return ids.masked_fill(~q.gather(1, ids[:, None]).flatten().isfinite(), -1), q
        values, ids = self.legal(logits).max(-1)
        return ids.masked_fill(~values.isfinite(), -1), None

    def verify(self, logits, draft, q):
        if self.sample:
            u = torch.rand(draft.numel() + 1, device=logits.device, generator=self.generator)
            if isinstance(q, SparseDistribution):
                p = self.compact(logits)
                count, weights, ids = self.kernels[2](p, q, draft[None], u[None, :-1])
                nxt = ids.gather(1, draw(weights, u[-1:])[:, None]).flatten()
                return count, nxt
            p = self.distribution(logits)
            return reject(p, q, draft, u[:-1], u[-1:])
        target, _ = self.propose(logits)
        k = (target[:-1] == draft).int().cumprod(0).sum().view(1)
        return torch.where((target >= 0).all(), k, -1), target.index_select(0, k)


class SpeechPolicy:
    """Session-local target distribution for streaming SelfSpec verification."""

    def __init__(self, ids, special, tags, vocab_size, device, penalty, window):
        if not 1 <= penalty <= 2 or type(window) is not int or not 1 <= window <= 1024:
            raise ValueError(
                "Expected repetition_penalty in [1, 2], history_window in [1, 1024]"
            )
        self.tags = tags
        self.states = {ids["response"], ids["backchannel"]}
        self.stop = {ids["turn_eos"], ids["im_end"], tags.opening, tags.closing} - {
            None
        }
        self.special = set(special) | set(ids.values()) | self.stop
        self.control = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        self.control[list(self.special)] = True
        self.boundary = torch.zeros_like(self.control)
        self.boundary[list(self.stop)] = True
        self.penalty, self.window = penalty, window
        self.history = []
        self.eos = ids["im_end"]

    def active(self, generated):
        return (
            generated[0] in self.states
            and not self.tags.depth
            and self.stop.isdisjoint(generated)
        )

    def finish(self, result):
        if (
            result["turn_eos"]
            or result["state"] == "listen"
            or result["protocol_errors"]
        ):
            self.history.clear()
        elif result["state"] in ("response", "backchannel"):
            self.history = (self.history + result["text_token_ids"])[-self.window :]

    def target(self, scores, candidates, generated):
        """Mask each causal row in place. The first candidate is already in generated."""
        width = scores.shape[0]
        best = scores.argmax(-1, keepdim=True)
        forced = self.control[best] | (self.boundary[candidates].cumsum(0)[:, None] > 0)
        if self.penalty != 1:
            history = self.history + [t for t in generated[1:] if t not in self.special]
            prior = candidates.new_tensor(history[-self.window :])
            tokens = torch.cat((prior, candidates[1:]))
            ordinary = ~self.control[tokens]
            rank = ordinary.long().cumsum(0)
            end = torch.arange(width, device=scores.device)[:, None] + prior.numel()
            visible = torch.arange(tokens.numel(), device=scores.device) < end
            lengths = torch.cat((rank.new_zeros(1), rank))[end]
            recent = visible & ordinary & (rank > lengths - self.window)
            # Gather before writing so repeated tokens incur the penalty once.
            index = torch.where(recent, tokens, self.eos)
            values = scores.gather(1, index)
            changed = torch.where(
                values < 0, values * self.penalty, values / self.penalty
            )
            scores.scatter_(1, index, torch.where(recent, changed, values))
        winner = scores.gather(1, best)
        scores.masked_fill_(self.control | forced, -torch.inf)
        return scores.scatter_(1, best, winner)


@dataclass
class Generation:
    sequences: torch.Tensor
    stats: dict


class Session:
    def __init__(self, model, capacity, cache=None):
        self.cache = cache if cache is not None else model.new_cache(capacity)
        self.graphs = {}
        self.prefill = None

    def capture(self, model, shapes):
        # Warm up only on an empty disposable prefix. Capture never consumes RNG.
        stream = model._generation_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for mode, n, lo, hi in shapes:
                key = mode, n, lo, hi
                if key in self.graphs:
                    continue
                inputs = torch.zeros(n, device=model.device, dtype=torch.long)
                rows = None if hi == 0 else slice(lo, hi)
                self.cache.reset()
                for _ in range(2):
                    model._run(inputs, self.cache, mode, rows=rows)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = model._run(inputs, self.cache, mode, rows=rows)
                self.graphs[key] = graph, inputs, result
        torch.cuda.current_stream().wait_stream(stream)

    def step(self, model, mode, x, lo, hi, graphs):
        if not graphs:
            return model._run(x, self.cache, mode, rows=None if hi == 0 else slice(lo, hi))
        graph, buf, result = self.graphs[mode, x.numel(), lo, hi]
        buf.copy_(x)
        graph.replay()
        return result


def prefill_chunks(n):
    """Pair full 128-row tiles, preserving the original tail GEMM shapes."""
    start = 0
    while start < n:
        end = min(n, start + (256 if n - start >= 256 else 128))
        yield start, end
        start = end


def generate_tokens(
    model,
    prompt,
    embeds,
    sampler,
    *,
    max_new_tokens,
    stops,
    block_size,
    verify_width,
    past_key_values,
    use_cuda_graph,
    streamer,
    speech_policy=None,
):
    """Decode a single unpadded row. The caller handles masks and batch padding."""
    device = embeds.device
    n = len(embeds)
    prefix = past_key_values.length if past_key_values is not None else 0
    b, w = block_size, verify_width
    spec = w > 1
    sampled_rounds = corrections = 0
    if speech_policy is not None:
        if not spec or not sampler.sample:
            raise ValueError("Speech sampling requires sampled SelfSpec")
        # The first token is always a greedy state decision.
        sampler.sample = False
    # W12 uses a 16-row tile for the same GEMM reduction order as W16.
    tile = 16 if w == 12 else w
    capacity = min(
        model.config.max_position_embeddings, max(512, 1 << (n + max_new_tokens + 31).bit_length())
    )
    if use_cuda_graph:
        if model._session is None or model._session.cache.capacity != capacity:
            model._session = Session(model, capacity)
        session = model._session
        shapes = [("preview", b, 1, w), ("verify", tile, 0, w)] if spec else [("clean", 1, 0, 1)]
        if any(key not in session.graphs for key in shapes):
            session.capture(model, shapes)
        if n >= 1024 and session.prefill is None:
            session.prefill = model._capture_prefill(session.cache)
        session.cache.reset()
    else:
        session = Session(model, capacity, cache=past_key_values)
    cache = session.cache
    counters = dict(prefill=0, ar=0, preview=0, verify=0, commit=0)
    prefill_replays = 0
    accepted, emitted, steps = [], [], []

    def emit(tokens):
        start = len(emitted)
        for token in tokens:
            if token < 0:
                raise RuntimeError("Invalid logits or sampling probabilities")
            emitted.append(token)
            if token in stops or len(emitted) == max_new_tokens:
                break
        steps.append(len(emitted) - start)
        if streamer is not None:
            streamer.put(torch.tensor(emitted[start:], dtype=torch.long))
        return emitted[-1] in stops or len(emitted) == max_new_tokens

    if streamer is not None:
        streamer.put(prompt[None].cpu() if prompt is not None else torch.empty((1, 0), dtype=torch.long))
    for i, j in prefill_chunks(n):
        rows = slice(-1, None) if j == n else None
        prefill = session.prefill if j - i == 256 and rows is None else None
        logits, _ = model._run(None, cache, embeds=embeds[i:j], rows=rows, span=prefix + j, prefill=prefill)
        if prefill is not None:
            prefill_replays += len(prefill.stages)
        cache.advance(j - i)
        counters["prefill"] += 1

    pending, _ = sampler.propose(logits)
    done = emit(pending.tolist())
    if spec:
        block = torch.full((b,), model.config.mask_token_id, device=device, dtype=torch.long)
    while not done:
        if not spec:
            logits, _ = session.step(model, "clean", pending, 0, 1, use_cuda_graph)
            cache.advance(1)
            counters["ar"] += 1
            pending, _ = sampler.propose(logits)
            done = emit(pending.tolist())
            continue

        block[:1].copy_(pending)
        q_logits, _ = session.step(model, "preview", block, 1, w, use_cuda_graph)
        if speech_policy is not None:
            sampler.sample = speech_policy.active(emitted)
        draft, q = sampler.propose(q_logits)
        verify = torch.cat((pending, draft.clamp_min(0), block[w:tile]))
        p_logits, records = session.step(model, "verify", verify, 0, w, use_cuda_graph)
        if speech_policy is not None and sampler.sample:
            # Q is the actual proposal. Condition only P on audible text history.
            p_logits = speech_policy.target(sampler.legal(p_logits), verify[:w], emitted)
            sampled_rounds += 1
        k, bonus = sampler.verify(p_logits, draft.clamp_min(0), q)
        counters["preview"] += 1
        counters["verify"] += 1
        count, next_id, *candidates = torch.cat((k, bonus, draft)).tolist()
        if count < 0 or next_id < 0 or min(candidates) < 0:
            raise RuntimeError("Invalid speculative distribution")
        done = emit(candidates[:count] + [next_id])
        # Index zero is the anchor. Truncate at EOS/budget before publishing,
        # even if more draft tokens happened to match the causal pass.
        used = min(steps[-1], count)
        accepted.append(used)
        if speech_policy is not None and sampler.sample:
            corrections += int(count < w - 1 and steps[-1] > count)
        cache.publish(records, k.fill_(used))
        cache.advance(1 + used)
        pending = bonus

    if past_key_values is not None:
        missing = prefix + n + len(emitted) - cache.length
        if missing not in (0, 1):
            raise RuntimeError("Unexpected clean-cache commit boundary")
        if missing:
            # Match the normal decode width to keep the next block's recurrent state stable.
            model._run(pending, cache, rows=None)
            cache.advance(1)
    if streamer is not None:
        streamer.end()
    stats = dict(
        mode="self_spec" if spec else "ar",
        block_size=b if spec else None,
        verify_width=w if spec else None,
        output_tokens=len(emitted),
        forwards=counters,
        accepted=accepted,
        commit_sizes=steps,
        stop="eos" if emitted[-1] in stops else "length",
        graph=use_cuda_graph,
        prefill_graph_replays=prefill_replays,
        prefix_tokens=prefix,
        cache_tokens=cache.length,
    )
    if speech_policy is not None:
        stats.update(sampled_rounds=sampled_rounds, corrections=corrections)
    return torch.tensor(emitted, device=device, dtype=torch.long), stats
