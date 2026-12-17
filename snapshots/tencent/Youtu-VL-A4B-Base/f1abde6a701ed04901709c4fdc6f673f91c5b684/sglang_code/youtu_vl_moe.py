# SPDX-License-Identifier: Apache-2.0
"""SGLang native inference for Youtu-VL-A4B-Base.

Architecture: 32B-A4B FP8 PLE LLM (KDA + gated MLA hybrid attention,
GatedResidual multi-stream transport, sigmoid MoE with Quantile Balancing,
interleaved MRoPE) plus a vision frontend selected by
config.vision_embedder_type (native embedder or Qwen3-VL ViT).

MLA layers include a trained DeepSeek-style lightning indexer
(index_n_heads / index_head_dim / index_topk in config.json).

EntryClass = YoutuVLMoEForConditionalGeneration must match
architectures[0] in the checkpoint config. Register with
SGLANG_EXTERNAL_MODEL_PACKAGE=<adapter_package>.
"""

import inspect
import logging
import math
import os
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.layernorm import RMSNorm
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.distributed.parallel_state import get_pp_group
from sglang.srt.distributed import (
    moe_expert_parallel_all_reduce,
    moe_tensor_model_parallel_all_reduce,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.moe import should_skip_post_experts_all_reduce
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.multimodal.mm_utils import materialize_multimodal_features
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.layers.communicator import (
    AttentionInputs,
    get_attn_tp_context,
)
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
import sglang.srt.models.qwen4_exp as _qwen4_exp
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.common import BumpAllocator, add_prefix, set_weight_attrs

from . import (
    utu_dsa_policy,
    utu_gr,
    utu_graph,
    utu_kda,
    utu_kda_cp,
    utu_kda_prep,
    utu_kda_scan,
    utu_linear,
    utu_mla,
    utu_mla_prefix,
    utu_mla_proj,
    utu_mm_shared,
    utu_moe,
    utu_opt,
    utu_ple,
    utu_ple_cp,
    utu_smfree,
    utu_sp,
)
from .fp8_engram_gather import fp8_engram_gather
from native_embedder import NativeVisualEmbedder
from qb_router import select_quantile_topk

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# LLM 组件
# ──────────────────────────────────────────────────────────────────────────────


def _get_swiglu_limit(config) -> Optional[float]:
    """Resolve Megatron and DeepSeek names for the same SwiGLU clamp.

    Converted UTU-VL checkpoints use ``activation_func_clamp_value``; DeepSeek
    V4 configs use ``swiglu_limit``.  The HF config keeps the aliases in sync,
    while this helper also supports a hand-authored config containing either
    spelling.
    """
    clamp_value = getattr(config, "activation_func_clamp_value", None)
    swiglu_limit = getattr(config, "swiglu_limit", None)
    if clamp_value is None:
        return swiglu_limit
    if swiglu_limit is None or clamp_value == swiglu_limit:
        return clamp_value
    raise ValueError(
        "activation_func_clamp_value and swiglu_limit must match when both are set."
    )


def _fused_moe_accepts_swiglu_limit() -> bool:
    """Whether the installed SGLang FusedMoE exposes DeepSeek-V4 clamp support."""
    try:
        return "swiglu_limit" in inspect.signature(FusedMoE.__init__).parameters
    except (TypeError, ValueError):
        return False


def _get_situ_activation_config(config) -> tuple[bool, float, float]:
    """Resolve the common K3 SiTU-GLU contract for decoder MLP branches."""
    mode = getattr(config, "hidden_act", "swiglu")
    if mode not in ("swiglu", "situ"):
        raise ValueError(
            "hidden_act must be 'swiglu' or 'situ', got "
            f"{mode!r}."
        )
    beta = float(getattr(config, "activation_situ_beta", 4.0))
    linear_beta = float(
        getattr(config, "activation_situ_linear_beta", 25.0)
    )
    if mode == "situ" and (
        not math.isfinite(beta)
        or not math.isfinite(linear_beta)
        or beta <= 0.0
        or linear_beta <= 0.0
    ):
        raise ValueError("SiTU beta and linear_beta must be finite and positive.")
    return mode == "situ", beta, linear_beta


class YoutuVLMLP(nn.Module):
    """Decoder MLP used by dense layers and shared-expert branches.

    当作为 shared expert 时传 intermediate_size 覆盖 + reduce_results=False，
    由调用方在 MoE 末尾统一做 TP all-reduce。
    """

    def __init__(
        self,
        config,
        intermediate_size: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
    ):
        super().__init__()
        intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
        )
        self.swiglu_limit = _get_swiglu_limit(config)
        self.uses_situ_activation = getattr(config, "hidden_act", "swiglu") == "situ"
        self.situ_beta = float(getattr(config, "activation_situ_beta", 4.0))
        self.situ_linear_beta = float(
            getattr(config, "activation_situ_linear_beta", 25.0)
        )
        if self.uses_situ_activation:
            if self.swiglu_limit is not None:
                raise ValueError(
                    "MoE expert SiTU-GLU cannot be combined with swiglu_limit."
                )
            if (
                not math.isfinite(self.situ_beta)
                or not math.isfinite(self.situ_linear_beta)
                or self.situ_beta <= 0.0
                or self.situ_linear_beta <= 0.0
            ):
                raise ValueError("SiTU beta and linear_beta must be finite and positive.")
            self.act_fn = None
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self._act(gate_up))
        return x

    def prepare_cp(self) -> int:
        """Full (unsharded) weights for SP layers that run this MLP on their token shard
        (``UTU_OPT_SP_EARLY``); returns the bytes added."""
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()

        def gather(x):
            x = x.contiguous()
            out = x.new_empty((tp.world_size * x.shape[0],) + tuple(x.shape[1:]))
            dist.all_gather_into_tensor(out, x, group=tp.device_group)
            return out

        gate, up = self.gate_up_proj.weight.data.chunk(2)
        self.cp_gate_up = torch.cat([gather(gate), gather(up)])
        self.cp_down = gather(self.down_proj.weight.data.t()).t().contiguous()
        return sum(t.numel() * t.element_size() for t in (self.cp_gate_up, self.cp_down))

    def forward_cp(self, x: torch.Tensor) -> torch.Tensor:
        """[local, hidden] shard -> [local, hidden] with the full weights, no collective."""
        return F.linear(self._act(F.linear(x, self.cp_gate_up)), self.cp_down)

    def _act(self, gate_up: torch.Tensor) -> torch.Tensor:
        if self.uses_situ_activation and utu_opt.FUSED_SITU:
            x = utu_opt.situ_and_mul(gate_up, self.situ_beta, self.situ_linear_beta)
        elif self.uses_situ_activation:
            gate, linear = gate_up.float().chunk(2, dim=-1)
            x = (
                self.situ_beta
                * torch.tanh(gate / self.situ_beta)
                * torch.sigmoid(gate)
                * self.situ_linear_beta
                * torch.tanh(linear / self.situ_linear_beta)
            ).to(gate_up.dtype)
        elif self.swiglu_limit is None:
            x = self.act_fn(gate_up)
        else:
            # Keep the same activation contract as Megatron/HF/DeepSeek:
            # clamp the gate only above the limit, clamp the linear half
            # symmetrically, then compute SiLU(x_gate) * x_linear in FP32.
            # A Python fallback is intentional here: it supports dense and
            # shared MLPs on SGLang versions without the DSv4 fused kernel.
            gate, linear = gate_up.float().chunk(2, dim=-1)
            x = (
                F.silu(gate.clamp(max=self.swiglu_limit))
                * linear.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            ).to(gate_up.dtype)
        return x


class YoutuVLGate(nn.Module):
    """MoE router: sigmoid weighting + Quantile Balancing expert selection.

    ``qb_beta`` is persistent FP32 score-domain router state. It is added to
    sigmoid(router_logits) only to select global Top-K experts; the original
    sigmoid(router_logits) still supplies the weights for those experts.
    """

    def __init__(self, config, prefix: str = ""):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((config.n_routed_experts, config.hidden_size))
        )
        bias_shape = (
            (2, config.n_routed_experts)
            if getattr(config, "moe_router_modality_aware_expert_bias", False)
            else (config.n_routed_experts,)
        )
        self.register_buffer(
            "qb_beta",
            torch.zeros(bias_shape, dtype=torch.float32),
        )
        self.weight_bf16: Optional[torch.Tensor] = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # HF router computes logits in fp32. Weight is cached as fp32 when
        # FUSED_QB is on (see post_load_weights), so .float() is then a no-op.
        # A custom Triton GEMV was tried and was slower than cuBLAS (~28 us
        # vs ~4 us); keep cuBLAS.
        if (
            utu_opt.ROUTER_PREFILL
            and self.weight_bf16 is not None
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
        ):
            # bf16 operands are exact, accumulation and output stay fp32.
            return torch.mm(hidden_states, self.weight_bf16.t(), out_dtype=torch.float32)
        return F.linear(hidden_states.float(), self.weight.float(), None)

    def _apply(self, fn):
        super()._apply(fn)
        # Match Megatron/HF: QB state stays fp32 even when all model weights
        # are cast to bf16/fp16 for serving.
        if self.qb_beta.dtype != torch.float32:
            self.qb_beta.data = self.qb_beta.data.float()
        return self


class YoutuVLMultiModalSharedExperts(nn.Module):
    """Dual shared experts selected by token modality.

    SGLang forwards flattened hidden states [tokens, hidden]; modality_id is a
    flattened int8 tensor where 0=text, 1=vision, -1=padding.  Decode steps and
    text-only callers default to all-text.
    """

    def __init__(
        self,
        config,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.text = YoutuVLMLP(
            config,
            intermediate_size=intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("text", prefix),
            reduce_results=False,
        )
        self.vision = YoutuVLMLP(
            config,
            intermediate_size=intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("vision", prefix),
            reduce_results=False,
        )

    def selected_supported(self, hidden_states) -> bool:
        return (
            hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] > utu_moe.MAX_ROWS
            and hidden_states.shape[1] >= 1024 and hidden_states.shape[1] % 1024 == 0
            and self.text.uses_situ_activation and self.vision.uses_situ_activation
            and all(mlp.gate_up_proj.weight.dtype == mlp.down_proj.weight.dtype == torch.bfloat16
                    for mlp in (self.text, self.vision))
            and self.text.situ_beta == self.vision.situ_beta
            and self.text.situ_linear_beta == self.vision.situ_linear_beta
            and self.text.gate_up_proj.weight.shape == self.vision.gate_up_proj.weight.shape
        )

    def selected_weights(self):
        pair = getattr(self, "_selected_weights", None)
        if pair is None:
            pair = (
                torch.stack((self.text.gate_up_proj.weight, self.vision.gate_up_proj.weight)).contiguous(),
                torch.stack((self.text.down_proj.weight, self.vision.down_proj.weight)).contiguous(),
            )
            self._selected_weights = pair
        return pair

    def forward(
        self, hidden_states: torch.Tensor, modality_id: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if modality_id is None and utu_opt.TEXT_ONLY:
            return self.text(hidden_states)
        if modality_id is None:
            modality_id = torch.zeros(
                hidden_states.shape[0], dtype=torch.int8, device=hidden_states.device
            )
        modality_id = modality_id.reshape(-1).to(device=hidden_states.device)
        if modality_id.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "modality_id must align with flattened hidden states, got "
                f"{tuple(modality_id.shape)} vs {tuple(hidden_states.shape)}"
            )
        if utu_opt.SHARED_MM_SELECT and self.selected_supported(hidden_states):
            w13, w2 = self.selected_weights()
            return utu_mm_shared.forward(
                hidden_states.contiguous(),
                modality_id,
                w13,
                w2,
                self.text.situ_beta,
                self.text.situ_linear_beta,
            )
        text_out = self.text(hidden_states)
        vision_out = self.vision(hidden_states)
        text_mask = (modality_id == 0).unsqueeze(-1).to(dtype=text_out.dtype)
        vision_mask = (modality_id == 1).unsqueeze(-1).to(dtype=vision_out.dtype)
        return text_out * text_mask + vision_out * vision_mask


# Diagnostics (eager only, syncs): per-layer routed-expert pair counts of this rank's SP
# shards, saved to $UTU_OPT_MOE_STATS/rank<r>.pt after every forward.
_MOE_STATS = os.environ.get("UTU_OPT_MOE_STATS", "")
_moe_counts = {}


def _moe_stats(layer_id, topk_ids, num_experts):
    c = torch.bincount(topk_ids.flatten().long(), minlength=num_experts).cpu()
    _moe_counts.setdefault(layer_id, []).append(c)
    if layer_id == max(_moe_counts):
        os.makedirs(_MOE_STATS, exist_ok=True)
        rank = torch.distributed.get_rank()
        torch.save({k: torch.stack(v) for k, v in _moe_counts.items()}, f"{_MOE_STATS}/rank{rank}.pt")


class YoutuVLMoE(nn.Module):
    """Sigmoid routing MoE + shared expert with optional routed-expert Latent MoE.

    路由在本模块内按 Megatron K3-style Quantile Balancing 直接实现：每个 token 用
    ``sigmoid(router_logits) + qb_beta`` 做 global Top-K 选择，仍从原始 sigmoid
    scores 取得专家组合权重。标准 ``FusedMoE`` dispatcher 仍负责静态 EP
    local-expert 映射；该路径不接入 SGLang ``TopK`` 的 EPLB/A2A 路由分支。
    """

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.swiglu_limit = _get_swiglu_limit(config)
        (
            self.routed_expert_uses_situ,
            self.routed_expert_situ_beta,
            self.routed_expert_situ_linear_beta,
        ) = _get_situ_activation_config(config)
        if self.routed_expert_uses_situ and self.swiglu_limit is not None:
            raise ValueError(
                "routed-expert SiTU-GLU cannot be combined with swiglu_limit."
            )
        if self.swiglu_limit is not None and not _fused_moe_accepts_swiglu_limit():
            raise RuntimeError(
                "This SGLang FusedMoE version does not expose the DeepSeek-V4 "
                "swiglu_limit kernel required by activation_func_clamp_value. "
                "Upgrade SGLang or use the HF remote-code path for this "
                "clamped checkpoint."
            )
        if self.swiglu_limit is not None and float(self.swiglu_limit) != 10.0:
            raise ValueError(
                "The validated SGLang DeepSeek-V4 FusedMoE kernel currently "
                f"supports swiglu_limit=10.0 only, got {self.swiglu_limit!r}. "
                "Use 10.0 for SGLang serving, or validate this checkpoint "
                "through the HF remote-code path."
            )
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.routed_scaling_factor = config.routed_scaling_factor
        self.tp_size = get_parallel().moe_tp_size
        self.ep_size = get_parallel().moe_ep_size
        self.n_shared_experts = getattr(config, "n_shared_experts", 0)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.moe_latent_size = getattr(config, "moe_latent_size", None)
        expert_hidden_size = self.moe_latent_size or config.hidden_size

        self.gate = YoutuVLGate(config, prefix=add_prefix("gate", prefix))

        fused_moe_kwargs = dict(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=expert_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=quant_config,
            routed_scaling_factor=config.routed_scaling_factor,
            activation="situ" if self.routed_expert_uses_situ else "silu",
            prefix=add_prefix("experts", prefix),
        )
        if self.routed_expert_uses_situ:
            fused_moe_kwargs["gemm1_alpha"] = self.routed_expert_situ_beta
            fused_moe_kwargs["gemm1_clamp_limit"] = (
                self.routed_expert_situ_linear_beta
            )
        elif self.swiglu_limit is not None:
            fused_moe_kwargs["swiglu_limit"] = self.swiglu_limit
        self.experts = FusedMoE(**fused_moe_kwargs)
        self.fc1_latent_proj = None
        self.fc2_latent_proj = None
        self.routed_expert_rmsnorm = None
        if self.moe_latent_size:
            self.fc1_latent_proj = nn.Linear(
                config.hidden_size, self.moe_latent_size, bias=False
            )
            self.fc2_latent_proj = nn.Linear(
                self.moe_latent_size, config.hidden_size, bias=False
            )
        if self.moe_latent_size and getattr(config, "moe_routed_expert_rmsnorm", False):
            self.routed_expert_rmsnorm = RMSNorm(
                expert_hidden_size, eps=config.rms_norm_eps
            )

        # Shared expert path. The 32B-A4B checkpoint uses dual text/vision shared
        # branches; both are dense MLPs selected by token modality before the
        # final EP/TP all-reduce.
        if self.n_shared_experts is not None and self.n_shared_experts > 0:
            shared_intermediate = getattr(
                config, "moe_shared_experts_intermediate_size",
                config.moe_intermediate_size * self.n_shared_experts,
            )
            if getattr(config, "enable_multimodal_shared_experts", False):
                self.shared_experts = YoutuVLMultiModalSharedExperts(
                    config,
                    intermediate_size=shared_intermediate,
                    quant_config=quant_config,
                    prefix=add_prefix("shared_experts", prefix),
                )
            else:
                self.shared_experts = YoutuVLMLP(
                    config,
                    intermediate_size=shared_intermediate,
                    quant_config=quant_config,
                    prefix=add_prefix("shared_experts", prefix),
                    reduce_results=False,
                )
        else:
            self.shared_experts = None
        self.alt_stream = None

    def _route(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        qb_route_group: Optional[torch.Tensor],
    ) -> StandardTopKOutput:
        """MG-aligned sigmoid-weighted global Top-K Quantile Balancing."""
        if utu_opt.FUSED_QB:
            topk_weights, topk_ids = utu_opt.qb_topk(
                router_logits,
                self.gate.qb_beta,
                self.top_k,
                route_group=qb_route_group,
                normalize=self.norm_topk_prob,
                scale=self._topk_scale(),
            )
            return StandardTopKOutput(topk_weights, topk_ids, router_logits)
        scores = router_logits.sigmoid()
        topk_ids = select_quantile_topk(
            scores,
            self.gate.qb_beta,
            self.top_k,
            route_group_mask=qb_route_group,
        )
        topk_weights = scores.gather(1, topk_ids)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        if self.experts.should_fuse_routed_scaling_factor_in_topk:
            topk_weights = topk_weights * self.routed_scaling_factor
        return StandardTopKOutput(
            topk_weights.to(torch.float32), topk_ids.to(torch.int32), router_logits
        )

    def _topk_scale(self) -> float:
        if self.experts.should_fuse_routed_scaling_factor_in_topk:
            return self.routed_scaling_factor
        return 1.0

    def _gate_and_route(
        self, hidden_states: torch.Tensor, qb_route_group: Optional[torch.Tensor]
    ) -> StandardTopKOutput:
        if utu_opt.FUSED_ROUTER and utu_opt.router_qb_topk_supported(
            hidden_states, self.gate.weight_bf16
        ):
            topk_weights, topk_ids, router_logits = utu_opt.router_qb_topk(
                hidden_states,
                self.gate.weight_bf16,
                self.gate.qb_beta,
                self.top_k,
                route_group=qb_route_group,
                normalize=self.norm_topk_prob,
                scale=self._topk_scale(),
            )
            return StandardTopKOutput(topk_weights, topk_ids, router_logits)
        return self._route(hidden_states, self.gate(hidden_states), qb_route_group)

    def _routed_forward(self, hidden_states: torch.Tensor, topk_output: StandardTopKOutput):
        """Routed experts; a ``utu_moe.RoutedPartial`` on the decode fast path."""
        experts = self.experts
        if (
            utu_opt.FUSED_MOE_DECODE
            and self.routed_expert_uses_situ
            and not experts.should_fuse_routed_scaling_factor_in_topk
            and not experts._has_fused_shared
            and utu_moe.supported(hidden_states, experts.w13_weight, experts.w2_weight)
        ):
            return utu_moe.decode_moe(
                hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                experts.w13_weight,
                experts.w2_weight,
                experts.moe_ep_rank * experts._num_local_routed,
                self.routed_expert_situ_beta,
                self.routed_expert_situ_linear_beta,
                experts.moe_runner_config.routed_scaling_factor or 1.0,
            )
        if (
            utu_opt.MOE_PREFILL
            and self.routed_expert_uses_situ
            and not experts.should_fuse_routed_scaling_factor_in_topk
            and not experts._has_fused_shared
            and utu_moe.prefill_supported(hidden_states, experts.w13_weight, experts.w2_weight)
        ):
            return utu_moe.prefill_moe(
                hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                experts.w13_weight,
                experts.w2_weight,
                experts.moe_ep_rank * experts._num_local_routed,
                self.routed_expert_situ_beta,
                self.routed_expert_situ_linear_beta,
                experts.moe_runner_config.routed_scaling_factor or 1.0,
            )
        return experts(hidden_states, topk_output)

    @staticmethod
    def _add_routed_shared(routed, shared_out: torch.Tensor) -> torch.Tensor:
        if isinstance(routed, utu_moe.RoutedPartial):
            return routed.combine(shared_out)
        return routed + shared_out

    def set_alt_stream(self, stream: torch.cuda.Stream) -> None:
        self.alt_stream = stream
        self.experts.moe_runner_config.inplace = False

    def _shared_forward(
        self, hidden_states: torch.Tensor, modality_id: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(self.shared_experts, YoutuVLMultiModalSharedExperts):
            return self.shared_experts(hidden_states, modality_id)
        return self.shared_experts(hidden_states)

    def _all_reduce_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the same EP/TP reductions as the reference final MoE output."""
        if utu_sp.active():
            return utu_sp.reduce(hidden_states)
        if self.ep_size > 1 and not should_skip_post_experts_all_reduce(
            is_tp_path=False,
        ):
            hidden_states = moe_expert_parallel_all_reduce(hidden_states)
        if self.tp_size > 1 and not should_skip_post_experts_all_reduce(
            is_tp_path=True,
        ):
            hidden_states = moe_tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states

    def supports_partial(self) -> bool:
        return (
            utu_opt.MOE_SINGLE_AR
            and self.shared_experts is not None
            and self.fc1_latent_proj is None
            and self.routed_expert_rmsnorm is None
        )

    def forward_partial(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Text-only routed + shared partial sum, before the cross-rank reduction."""
        shared_out = self._shared_forward(hidden_states, None)
        topk_output = self._gate_and_route(hidden_states, None)
        routed_out = self._routed_forward(hidden_states, topk_output)
        return self._add_routed_shared(routed_out, shared_out)

    def _text_shared_mlp(self):
        if isinstance(self.shared_experts, YoutuVLMultiModalSharedExperts):
            return self.shared_experts.text
        return self.shared_experts

    def supports_megamoe(self) -> bool:
        experts = self.experts
        shared = self._text_shared_mlp()
        return (
            self.supports_partial()
            and self.routed_expert_uses_situ
            and not experts.should_fuse_routed_scaling_factor_in_topk
            and not experts._has_fused_shared
            and isinstance(shared, YoutuVLMLP)
            and shared.uses_situ_activation
            and experts.w13_weight.dtype == torch.bfloat16
        )

    def _full_shared_weights(self, vision=False):
        """Shared expert with its TP shards gathered (collective, once per layer):
        gate_up [2 * I, H] as [gate; up] and down [H, I]."""
        key = "_megamoe_vision_shared" if vision else "_megamoe_shared"
        full = getattr(self, key, None)
        if full is None:
            group = utu_sp.group()
            w = group.world_size
            mlp = self.shared_experts.vision if vision else self._text_shared_mlp()
            gu = mlp.gate_up_proj.weight.contiguous()
            i_local, h = gu.shape[0] // 2, gu.shape[1]
            g = gu.new_empty((w * 2 * i_local, h))
            group.all_gather_into_tensor(g, gu)
            gate_up = g.view(w, 2, i_local, h).transpose(0, 1).reshape(2 * w * i_local, h).contiguous()
            dt = mlp.down_proj.weight.t().contiguous()
            d = dt.new_empty((w * i_local, h))
            group.all_gather_into_tensor(d, dt)
            full = (gate_up, d.t().contiguous())
            setattr(self, key, full)
        return full

    def supports_megamoe_mm(self):
        shared = self.shared_experts
        return (
            self.supports_megamoe()
            and isinstance(shared, YoutuVLMultiModalSharedExperts)
            and shared.vision.uses_situ_activation
            and shared.text.gate_up_proj.weight.shape == shared.vision.gate_up_proj.weight.shape
        )

    def _full_mm_shared_weights(self):
        pair = getattr(self, "_megamoe_mm_shared", None)
        if pair is None:
            text = self._full_shared_weights()
            vision = self._full_shared_weights(vision=True)
            pair = (
                torch.stack((text[0], vision[0])).contiguous(),
                torch.stack((text[1], vision[1])).contiguous(),
            )
            self._megamoe_mm_shared = pair
            # Reuse the stacked storage, retaining the text-only fast path.
            self._megamoe_shared = (pair[0][0], pair[1][0])
            self._megamoe_vision_shared = (pair[0][1], pair[1][1])
        return pair

    def forward_megamoe_mm(self, hidden_states, modality_id, qb_route_group):
        """Modality-aware routing/shared experts on the local SP token shard."""
        from . import utu_megamoe

        local_modality = utu_sp.shard(modality_id).reshape(-1)
        local_qb = utu_sp.shard(qb_route_group) if qb_route_group is not None else None
        w13, w2 = self._full_mm_shared_weights()
        experts = self.experts
        shared_mlp = self.shared_experts
        selected = (
            utu_opt.SHARED_MM_SELECT
            and hidden_states.shape[0] >= 1024
            and shared_mlp.text.situ_beta == shared_mlp.vision.situ_beta
            and shared_mlp.text.situ_linear_beta == shared_mlp.vision.situ_linear_beta
        )

        def route(h):
            output = self._gate_and_route(h, local_qb)
            return output.topk_weights.contiguous(), output.topk_ids.contiguous()

        def shared(h):
            if selected:
                return utu_mm_shared.forward(
                    h,
                    local_modality,
                    w13,
                    w2,
                    shared_mlp.text.situ_beta,
                    shared_mlp.text.situ_linear_beta,
                )
            outputs = []
            for i, mlp in enumerate((shared_mlp.text, shared_mlp.vision)):
                act = utu_opt.situ_and_mul(
                    torch.mm(h, w13[i].t()), mlp.situ_beta, mlp.situ_linear_beta
                )
                outputs.append(torch.mm(act, w2[i].t()) * (local_modality == i).unsqueeze(1))
            return outputs[0] + outputs[1]

        group = utu_sp.group()
        return utu_megamoe.forward(
            hidden_states,
            route,
            shared,
            experts.w13_weight,
            experts.w2_weight,
            experts.moe_ep_rank * experts._num_local_routed,
            self.routed_expert_situ_beta,
            self.routed_expert_situ_linear_beta,
            experts.moe_runner_config.routed_scaling_factor or 1.0,
            group.device_group.group_name,
            group.world_size,
            group.rank_in_group,
            peers=getattr(experts, "_utu_peers", None),
            slots=utu_opt.MEGAMOE_EPLB,
            rows=utu_sp.rows_dev(),
        )

    def forward_megamoe(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Text-only MoE sub-layer on this rank's SP shard -> reduced shard (utu_megamoe)."""
        from . import utu_megamoe

        experts = self.experts
        mlp = self._text_shared_mlp()
        gate_up, down = self._full_shared_weights()

        def route(h):
            o = self._gate_and_route(h, None)
            if _MOE_STATS:
                _moe_stats(self.layer_id, o.topk_ids, experts.num_experts)
            return o.topk_weights.contiguous(), o.topk_ids.contiguous()

        def shared(h):
            act = utu_opt.situ_and_mul(torch.mm(h, gate_up.t()), mlp.situ_beta, mlp.situ_linear_beta)
            return torch.mm(act, down.t())

        group = utu_sp.group()
        return utu_megamoe.forward(
            hidden_states, route, shared, experts.w13_weight, experts.w2_weight,
            experts.moe_ep_rank * experts._num_local_routed, self.routed_expert_situ_beta,
            self.routed_expert_situ_linear_beta, experts.moe_runner_config.routed_scaling_factor or 1.0,
            group.device_group.group_name, group.world_size, group.rank_in_group,
            peers=getattr(experts, "_utu_peers", None), slots=utu_opt.MEGAMOE_EPLB, rows=utu_sp.rows_dev(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        modality_id: Optional[torch.Tensor] = None,
        qb_route_group: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, self.hidden_size)
        if self.supports_partial():
            # Both branches are rank-local partial sums over the same group, so
            # one reduction of their sum equals the sum of two reductions.
            if (
                self.alt_stream is not None
                and torch.cuda.is_current_stream_capturing()
                and not utu_sp.active()
            ):
                # Decode graphs only: inside a captured graph the side-stream
                # buffers belong to the graph pool, so no record_stream is
                # needed. FusedMoE runs out-of-place here (see set_alt_stream)
                # because the shared branch reads the same input concurrently.
                current = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current)
                with torch.cuda.stream(self.alt_stream):
                    shared_out = self._shared_forward(hidden_states, modality_id)
                topk_output = self._gate_and_route(hidden_states, qb_route_group)
                routed_out = self._routed_forward(hidden_states, topk_output)
                current.wait_stream(self.alt_stream)
            else:
                # The shared branch runs first because FusedMoE may write in place.
                shared_out = self._shared_forward(hidden_states, modality_id)
                topk_output = self._gate_and_route(hidden_states, qb_route_group)
                routed_out = self._routed_forward(hidden_states, topk_output)
            return self._all_reduce_expert_output(
                self._add_routed_shared(routed_out, shared_out)
            )

        router_logits = self.gate(hidden_states)
        topk_output = self._route(
            hidden_states, router_logits, qb_route_group
        )

        # FusedMoE may mutate its input; keep the original hidden states for the
        # shared expert path.
        expert_input = hidden_states
        if self.fc1_latent_proj is not None:
            expert_input = self.fc1_latent_proj(hidden_states)
        # First reconstruct the global routed branch. The optional output norm
        # is intentionally deferred until after the full-hidden shared branch
        # has been reduced and added below.
        final_hidden_states = self._all_reduce_expert_output(
            self.experts(expert_input.clone(), topk_output)
        )
        if self.routed_expert_rmsnorm is not None:
            final_hidden_states = self.routed_expert_rmsnorm(final_hidden_states)
        if self.fc2_latent_proj is not None:
            final_hidden_states = self.fc2_latent_proj(final_hidden_states)

        if self.shared_experts is not None:
            if isinstance(self.shared_experts, YoutuVLMultiModalSharedExperts):
                shared_out = self.shared_experts(hidden_states, modality_id)
            else:
                shared_out = self.shared_experts(hidden_states)
            final_hidden_states = final_hidden_states + self._all_reduce_expert_output(shared_out)
        return final_hidden_states



def _is_kda_layer(config, layer_id: int) -> bool:
    """Whether ``layer_id`` follows the Megatron KDA branch.

    The converted HF config keeps the training-side binary pattern: ``1`` is
    KDA and ``0`` is full MLA.  Keep this predicate local so the SGLang adapter
    remains usable with a remote-code config that has not imported the HF
    modeling module.
    """

    pattern = getattr(config, "linear_attention_pattern", None)
    if pattern is None:
        pattern = [1, 1, 1, 0] * (config.num_hidden_layers // 4)
    if len(pattern) != config.num_hidden_layers:
        raise ValueError(
            "linear_attention_pattern must have one item per decoder layer; "
            f"got {len(pattern)} for {config.num_hidden_layers} layers."
        )
    return (
        getattr(config, "experimental_attention_variant", None) == "kda"
        and int(pattern[layer_id]) == 1
    )


class YoutuVLCausalConv1dWeights(nn.Module):
    """Depth-wise causal-conv parameter container with HF-compatible naming.

    ``KDAAttnBackend`` owns the causal-conv execution and receives this
    parameter as a `[channels, kernel]` view.  Keeping the registered
    parameter at `conv1d.weight` in native Conv1d layout `[channels, 1, kernel]`
    makes the converted HF checkpoint load without any name or shape rewrite.
    Fused KDA decode needs the static weights in FP32.
    """

    def __init__(
        self, channels: int, kernel_size: int, dtype: Optional[torch.dtype] = None
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(channels, 1, kernel_size, dtype=dtype or torch.get_default_dtype())
        )


class YoutuVLMLARotaryEmbedding(nn.Module):
    """Megatron MLA RoPE ordering on top of SGLang MRoPE.

    Megatron's MLA path first changes `[d0, d1, d2, d3, ...]` into
    `[d0, d2, ..., d1, d3, ...]`, then applies Neox half-rotation.  SGLang's
    generic MLA assumes its input is already in that layout, while UTU's
    separate ``q_b_proj`` / ``kv_a_proj`` outputs are not.  Kimi K3 does not
    need this conversion; UTU does.
    """

    def __init__(self, rotary_emb: nn.Module):
        super().__init__()
        self.base_rotary_emb = rotary_emb

    @property
    def cos_sin_cache(self):
        return self.base_rotary_emb.cos_sin_cache

    @property
    def is_neox_style(self):
        return self.base_rotary_emb.is_neox_style

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, **kwargs
    ):
        # DeepseekMLAForwardMixin supplies MLA RoPE tensors as [T, H, D].
        # SGLang's MRotaryEmbedding native path accepts that shape, but its
        # CUDA Triton path (selected for 2-D MRoPE positions) intentionally
        # operates on flattened [T, H * D] Q/K tensors.  Flatten before
        # dispatching to the base embedding and restore the MLA shapes
        # afterwards.  This is required for both MQA K ([T, 1, D]) and the
        # TP-local Q heads; otherwise triton_mrope_fused fails to unpack q.shape.
        query_shape = query.shape
        key_shape = key.shape
        query = torch.cat((query[..., 0::2], query[..., 1::2]), dim=-1)
        key = torch.cat((key[..., 0::2], key[..., 1::2]), dim=-1)
        if query.ndim > 2:
            query = query.flatten(start_dim=1)
        if key.ndim > 2:
            key = key.flatten(start_dim=1)
        query, key = self.base_rotary_emb(positions, query, key, **kwargs)
        return query.reshape(query_shape), key.reshape(key_shape)


class YoutuVLMLANoopRotaryEmbedding(nn.Module):
    """MLA RoPE identity used by ``MLA_ROPE_TYPE=nope`` checkpoints."""

    @property
    def cos_sin_cache(self):
        return None

    @property
    def is_neox_style(self):
        return True

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, **kwargs
    ):
        del positions, kwargs
        return query, key


class YoutuVLKDAAttention(nn.Module):
    """Kimi-style KDA layer backed by SGLang's radix linear-attention cache.

    This is the same KDA recurrence/cache path used by SGLang's Kimi K3.  UTU
    differs in checkpoint layout only: q/k/v are already fused as
    ``qkv_proj``. The output gate follows ``config.use_full_rank_gate``:
    full-rank ``g_proj`` or FLA's low-rank ``g_a_proj`` / ``g_b_proj``.
    """

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.projection_size = self.num_heads * self.head_dim
        self.attn_tp_size = get_parallel().attn_tp_size
        self.attn_tp_rank = get_parallel().attn_tp_rank
        if self.num_heads % self.attn_tp_size:
            raise ValueError(
                f"KDA num_attention_heads={self.num_heads} must be divisible by "
                f"attn_tp_size={self.attn_tp_size}."
            )
        self.local_num_heads = self.num_heads // self.attn_tp_size
        self.use_full_rank_gate = getattr(config, "use_full_rank_gate", True)

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_heads,
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            v_head_size=self.head_dim,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.f_a_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("f_a_proj", prefix),
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("f_b_proj", prefix),
        )
        self.b_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("b_proj", prefix),
        )
        if self.use_full_rank_gate:
            self.g_proj = ColumnParallelLinear(
                self.hidden_size,
                self.projection_size,
                bias=False,
                quant_config=quant_config,
                tp_rank=self.attn_tp_rank,
                tp_size=self.attn_tp_size,
                prefix=add_prefix("g_proj", prefix),
            )
        else:
            # Match FLA KimiDeltaAttention:
            #   hidden -> head_dim -> num_heads * head_dim (+ bias).
            # The first projection is replicated and the second is sharded by
            # output heads, exactly as the Megatron training implementation.
            self.g_a_proj = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("g_a_proj", prefix),
            )
            self.g_b_proj = ColumnParallelLinear(
                self.head_dim,
                self.projection_size,
                bias=True,
                quant_config=quant_config,
                tp_rank=self.attn_tp_rank,
                tp_size=self.attn_tp_size,
                prefix=add_prefix("g_b_proj", prefix),
            )

        self.conv1d = YoutuVLCausalConv1dWeights(
            3 * self.projection_size // self.attn_tp_size,
            config.short_conv_kernel_size,
            dtype=torch.float32 if utu_opt.FUSED_KDA_DECODE else None,
        )
        # Conv channels are ordered [all Q, all K, all V].  They must be
        # sharded independently per block, exactly like QKVParallelLinear;
        # slicing the flat concatenation would incorrectly give rank 0 only Q
        # channels (and rank 1 a Q/K boundary).
        local_projection_size = self.projection_size // self.attn_tp_size

        def _load_qkv_conv_weight(param: torch.Tensor, loaded_weight: torch.Tensor):
            if loaded_weight.shape == param.shape:
                param.data.copy_(loaded_weight)
                return
            expected = 3 * self.projection_size
            if loaded_weight.shape[0] != expected:
                raise ValueError(
                    "Unexpected KDA conv1d weight shape: expected first dimension "
                    f"{expected} or local {param.shape[0]}, got "
                    f"{tuple(loaded_weight.shape)}."
                )
            start = self.attn_tp_rank * local_projection_size
            shards = [
                loaded_weight.narrow(0, block * self.projection_size + start, local_projection_size)
                for block in range(3)
            ]
            param.data.copy_(torch.cat(shards, dim=0))

        set_weight_attrs(self.conv1d.weight, {"weight_loader": _load_qkv_conv_weight})
        self.A_log = nn.Parameter(torch.empty(self.local_num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.empty(
                self.projection_size // self.attn_tp_size,
                dtype=torch.float32,
            )
        )
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.out_norm = FusedRMSNormGated(
            self.head_dim, eps=config.rms_norm_eps, activation="sigmoid"
        )
        self.out_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("out_proj", prefix),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.local_num_heads,
            num_k_heads=self.local_num_heads,
            num_v_heads=self.local_num_heads,
            head_q_dim=self.head_dim,
            head_k_dim=self.head_dim,
            head_v_dim=self.head_dim,
            conv_weights=self.conv1d.weight.squeeze(1),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.attn.lower_bound = getattr(config, "kda_gate_lower_bound", None)
        self.fused_in_weight = None
        self.fused_in_sizes = None
        self._kda_fused_decode_ready = False

    def fuse_input_projections(self) -> None:
        """Merged qkv/g/f_a/b GEMM (all read the same hidden state).

        Rows are padded to a multiple of 8 so every column slice of the output
        starts 16-byte aligned; ``fused_in_sizes`` lists qkv, g, f_a, b.
        """
        if not self.use_full_rank_gate:
            return
        layers = (self.qkv_proj, self.g_proj, self.f_a_proj, self.b_proj)
        if any(
            hasattr(layer, "weight_scale")
            or layer.weight.dtype not in (torch.bfloat16, torch.float16)
            for layer in layers
        ):
            return
        self.fused_in_weight, self.fused_in_sizes = utu_opt.fuse_linear_weights(
            *layers, row_multiple=8
        )

    def prepare_cp(self) -> int:
        """Full-head copies of the prefill weights for the context-parallel KDA path
        (``utu_kda_cp``), gathered from the TP shards; returns the bytes added."""
        if self.fused_in_weight is None or self.attn_tp_size == 1:
            return 0
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        assert tp.world_size == self.attn_tp_size and tp.rank_in_group == self.attn_tp_rank

        def gather(x):
            x = x.contiguous()
            out = x.new_empty((tp.world_size * x.shape[0],) + tuple(x.shape[1:]))
            dist.all_gather_into_tensor(out, x, group=tp.device_group)
            return out

        p = self.local_num_heads * self.head_dim
        q, k, v = self.qkv_proj.weight.data.split(p)
        rows = [gather(q), gather(k), gather(v), gather(self.g_proj.weight.data),
                self.f_a_proj.weight.data, gather(self.b_proj.weight.data)]
        self.cp_in_sizes = [3 * self.projection_size, self.projection_size, self.head_dim, self.num_heads]
        pad = -sum(self.cp_in_sizes) % 8
        if pad:
            rows.append(q.new_zeros(pad, q.shape[1]))
        self.cp_in_weight = torch.cat(rows)
        self.cp_fb_weight = gather(self.f_b_proj.weight.data)
        conv = self.attn.conv_weights
        self.cp_conv_w = torch.cat([gather(c) for c in conv.split(p)])
        if utu_opt.KDA_CONV_PREP:
            # conv_prep loads one tap of all columns at a time: tap-major storage, (D, W) view.
            self.cp_conv_w = self.cp_conv_w.t().contiguous().t()
        bias = getattr(self.attn, "bias", None)
        self.cp_conv_b = None if bias is None else torch.cat([gather(c) for c in bias.split(p)])
        self.cp_A_log = gather(self.A_log.data)
        self.cp_dt_bias = gather(self.dt_bias.data)
        self.cp_out_weight = gather(self.out_proj.weight.data.t()).t().contiguous()
        return sum(t.numel() * t.element_size() for t in (
            self.cp_in_weight, self.cp_fb_weight, self.cp_conv_w, self.cp_A_log, self.cp_dt_bias, self.cp_out_weight))

    def forward_cp(self, hidden_states, forward_batch) -> torch.Tensor:
        """This rank's token shard through the layer with all heads (``utu_kda_cp``):
        [local, hidden] -> [local, hidden], no collective."""
        out = F.linear(hidden_states, self.cp_in_weight)
        parts, offset = [], 0
        for size in self.cp_in_sizes:
            parts.append(out[:, offset : offset + size])
            offset += size
        mixed_qkv, output_gate, forget_a, beta = parts
        forget_gate = F.linear(forget_a, self.cp_fb_weight).unflatten(-1, (-1, self.head_dim)).unsqueeze(0)
        beta = beta.float().sigmoid().unsqueeze(0)
        if utu_sp.bucketed():
            core_attn_out = self._cp_core_graph(mixed_qkv, forget_gate, beta)
        else:
            core_attn_out = utu_graph.eager(self._cp_core, mixed_qkv, forget_gate, beta)
        core_attn_out = utu_kda_prep.gated_rmsnorm(core_attn_out, output_gate, self.out_norm.weight, self.out_norm.eps)
        return F.linear(core_attn_out.squeeze(0).flatten(-2), self.cp_out_weight)

    def _cp_core(self, ctx, mixed_qkv, forget_gate, beta):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        fb = ctx.forward_batch
        backend = get_attn_backend()
        backend = getattr(backend, "linear_attn_backend", backend)
        cache = backend.req_to_token_pool.mamba2_layer_cache(self.layer_id)
        return utu_kda_cp.core(
            utu_sp.group(), utu_sp.tokens(), mixed_qkv.shape[0], mixed_qkv, forget_gate, beta,
            self.cp_conv_w, self.cp_conv_b, self.cp_A_log, self.cp_dt_bias, self.attn.lower_bound,
            cache.conv[0], cache.temporal, backend.forward_metadata.mamba_cache_indices[:1],
            fb.extend_prefix_lens_cpu[0] > 0,
        )

    @staticmethod
    def _linear_backend():
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        return getattr(backend, "linear_attn_backend", backend)

    @classmethod
    def set_cp_batch(cls, forward_batch, conv_size: int) -> None:
        """Batch state of ``_cp_core_graph`` (outside the prefill graphs)."""
        utu_kda_cp.set_batch(
            cls._linear_backend().forward_metadata.mamba_cache_indices[:1], utu_sp.rows(),
            forward_batch.extend_prefix_lens_cpu[0] > 0, conv_size - 1,
        )

    def _cp_core_graph(self, mixed_qkv, forget_gate, beta):
        cache = self._linear_backend().req_to_token_pool.mamba2_layer_cache(self.layer_id)
        return utu_kda_cp.core_graph(
            utu_sp.group(), mixed_qkv, forget_gate, beta, self.cp_conv_w, self.cp_conv_b, self.cp_A_log,
            self.cp_dt_bias, self.attn.lower_bound, cache.conv[0], cache.temporal,
        )

    def _fused_input_projections(self, hidden_states, decode: bool):
        linear = utu_linear.linear if decode and utu_opt.DECODE_GEMV else F.linear
        out = linear(hidden_states, self.fused_in_weight)
        parts, offset = [], 0
        for size in self.fused_in_sizes:
            parts.append(out[:, offset : offset + size])
            offset += size
        mixed_qkv, output_gate, forget_a, beta = parts
        return mixed_qkv, beta, forget_a, output_gate

    def prepare_fused_decode(self) -> None:
        """Hand FP32 static tensors to SGLang's fused KDA decode kernel."""
        if not utu_opt.FUSED_KDA_DECODE:
            return
        layer = self.attn
        w = layer.conv_weights
        seg = self.local_num_heads * self.head_dim
        if (
            w is None
            or w.ndim != 2
            or tuple(w.shape) != (3 * seg, 4)
            or w.dtype != torch.float32
            or layer.A_log is None
            or layer.A_log.numel() != self.local_num_heads
            or layer.A_log.dtype != torch.float32
            or layer.dt_bias is None
            or tuple(layer.dt_bias.shape) != (seg,)
            or layer.dt_bias.dtype != torch.float32
        ):
            logger.warning(
                "fused KDA decode disabled: unexpected static layout "
                "conv=%s A_log=%s dt_bias=%s",
                None if w is None else (tuple(w.shape), w.dtype),
                None if layer.A_log is None else (tuple(layer.A_log.shape), layer.A_log.dtype),
                None if layer.dt_bias is None else (tuple(layer.dt_bias.shape), layer.dt_bias.dtype),
            )
            return
        wt = w.t().contiguous()
        bias = getattr(layer, "bias", None)
        conv_bias = (
            bias.float().contiguous()
            if bias is not None
            else torch.zeros(3 * seg, dtype=torch.float32, device=w.device)
        )
        layer._k3_fused_decode_args = (
            wt[:, :seg].contiguous(),
            wt[:, seg : 2 * seg].contiguous(),
            wt[:, 2 * seg :].contiguous(),
            conv_bias,
            layer.A_log.detach().reshape(-1),
            self.out_norm.weight.data.float().contiguous(),
            float(self.out_norm.eps),
        )
        self._kda_fused_decode_ready = True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
    ) -> torch.Tensor:
        del positions, zero_allocator
        if utu_sp.active() and utu_sp.kda_cp():
            return self.forward_cp(hidden_states, forward_batch)
        if self.fused_in_weight is not None and forward_batch.forward_mode.is_decode():
            mixed_qkv, beta, forget_a, output_gate = self._fused_input_projections(
                hidden_states, decode=True
            )
            # Column slices of a multi-row output are strided; for one row
            # (bs=1 decode) these are no-ops.
            mixed_qkv = mixed_qkv.contiguous()
            beta = beta.contiguous()
            forget_a = forget_a.contiguous()
            output_gate = output_gate.contiguous()
            forget_gate, _ = self.f_b_proj(forget_a)
        elif (
            self.fused_in_weight is not None
            and utu_opt.KDA_FUSED_PROJ_PREFILL
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            # The Triton causal conv takes any token stride; beta / gate are
            # re-materialized by their first consumer.
            mixed_qkv, beta, forget_a, output_gate = self._fused_input_projections(
                hidden_states, decode=False
            )
            forget_gate, _ = self.f_b_proj(forget_a)
        else:
            mixed_qkv, _ = self.qkv_proj(hidden_states)
            beta, _ = self.b_proj(hidden_states)
            forget_gate, _ = self.f_b_proj(self.f_a_proj(hidden_states)[0])
            if self.use_full_rank_gate:
                output_gate, _ = self.g_proj(hidden_states)
            else:
                output_gate, _ = self.g_b_proj(self.g_a_proj(hidden_states)[0])

        if not forward_batch.forward_mode.is_decode():
            forget_gate = forget_gate.unflatten(-1, (-1, self.head_dim))
            # KDA chunk prefill expects a pre-activated beta; decode and verify
            # apply sigmoid inside their recurrent kernels (matching Kimi K3).
            if not forward_batch.forward_mode.is_target_verify():
                beta = beta.float().sigmoid()
            forget_gate = forget_gate.unsqueeze(0)
        beta = beta.unsqueeze(0)

        fused_onorm = self._kda_fused_decode_ready and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        if fused_onorm:
            self.attn._k3_onorm_gate = output_gate
            self.attn._k3_onorm_consumed = False

        try:
            if utu_sp.active() and not fused_onorm:
                core_attn_out = utu_graph.eager(self._attn_core, mixed_qkv, forget_gate, beta)
            else:
                core_attn_out = self.attn(
                    forward_batch,
                    mixed_qkv=mixed_qkv,
                    a=forget_gate,
                    b=beta,
                )
        finally:
            if fused_onorm:
                self.attn._k3_onorm_gate = None
        if fused_onorm:
            fused_onorm = self.attn._k3_onorm_consumed
        if not fused_onorm:
            output_gate = output_gate.unflatten(-1, (-1, self.head_dim))
            core_attn_out = self.out_norm(core_attn_out, output_gate)
        core_attn_out = core_attn_out.squeeze(0).flatten(-2)
        output, _ = self.out_proj(core_attn_out)
        if utu_sp.active():
            output = utu_sp.reduce(output)
        elif self.attn_tp_size > 1:
            output = get_parallel().attn_tp_group.all_reduce(output)
        return output

    def _attn_core(self, ctx, mixed_qkv, a, b):
        return self.attn(ctx.forward_batch, mixed_qkv=mixed_qkv, a=a, b=b)


class YoutuVLMLAAttention(DeepseekV2AttentionMLA):
    """UTU MLA with separate q/kv latent projections and a *head-wise* gate.

    SGLang's Kimi K3 wrapper gates the full `[heads, v_dim]` output
    channel-wise.  UTU's HF/Megatron implementation instead predicts one gate
    per head, hence `g_proj: hidden -> num_heads` and a broadcast over
    `v_head_dim` before ``o_proj``.
    """

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.quant_config = quant_config
        self.is_nextn = False
        self.num_heads = config.num_attention_heads
        self.attn_tp_rank = get_parallel().attn_tp_rank
        self.attn_tp_size = get_parallel().attn_tp_size
        if self.num_heads % self.attn_tp_size:
            raise ValueError(
                f"MLA num_attention_heads={self.num_heads} must be divisible by "
                f"attn_tp_size={self.attn_tp_size}."
            )
        self.num_local_heads = self.num_heads // self.attn_tp_size
        self.scaling = self.qk_head_dim**-0.5
        self.rope_theta = config.rope_theta
        self.max_position_embeddings = config.max_position_embeddings
        self.mla_rope_type = getattr(config, "mla_rope_type", "nope")
        self.kv_cache_dtype = get_model().kv_cache_dtype

        # The standard DeepSeek MLA implementation fuses q_a and kv_a into one
        # replicated GEMM.  UTU's checkpoint stores them separately, so retain
        # separate modules while reusing DeepseekMLAForwardMixin below.
        self.q_a_proj = ReplicatedLinear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_a_proj", prefix),
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("q_b_proj", prefix),
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("kv_a_proj_with_mqa", prefix),
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("kv_b_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("o_proj", prefix),
        )
        self.g_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=quant_config,
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            prefix=add_prefix("g_proj", prefix),
        )

        if self.mla_rope_type == "mrope":
            rope_scaling = {
                "rope_type": "default",
                "mrope_section": list(getattr(config, "mrope_section", [24, 20, 20])),
                "mrope_interleaved": True,
            }
            self.rotary_emb = YoutuVLMLARotaryEmbedding(
                get_rope(
                    self.qk_rope_head_dim,
                    rotary_dim=self.qk_rope_head_dim,
                    max_position=self.max_position_embeddings,
                    base=self.rope_theta,
                    is_neox_style=True,
                    rope_scaling=rope_scaling,
                )
            )
        elif self.mla_rope_type == "nope":
            self.rotary_emb = YoutuVLMLANoopRotaryEmbedding()
        else:
            raise ValueError(
                f"Unsupported mla_rope_type={self.mla_rope_type!r}; "
                "expected 'mrope' or 'nope'."
            )
        from sglang.srt.layers.radix_attention import RadixAttention

        self.attn_mqa = RadixAttention(
            self.num_local_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.scaling,
            num_kv_heads=1,
            layer_id=layer_id,
            v_head_dim=self.kv_lora_rank,
            quant_config=quant_config,
            prefix=add_prefix("attn_mqa", prefix),
        )
        self.attn_mha = RadixAttention(
            self.num_local_heads,
            self.qk_head_dim,
            self.scaling,
            num_kv_heads=self.num_local_heads,
            layer_id=layer_id,
            v_head_dim=self.v_head_dim,
            quant_config=quant_config,
            prefix=add_prefix("attn_mha", prefix),
        )
        self.attn_mha.kv_b_proj = None
        self.w_kc = None
        self.w_vc = None
        self.w_kc_qrep = None
        self.q_b_proj_qrep_weight = None
        self.w_scale = 1.0
        self.w_scale_k = None
        self.w_scale_v = None
        self.use_deep_gemm_bmm = False
        self.current_attention_backend = None
        self.alt_stream = None
        self.use_dsa = False
        self.dsa_enable_prefill_cp = False
        self.mla_enable_prefill_cp = False
        self.skip_topk = None
        self.next_skip_topk = None
        self.use_deepseek_yarn_rope = False
        self.has_fused_proj = False
        self.is_packed_weight = False
        self._use_min_latency_fused_a_gemm = False
        self._use_min_latency_q_b_gemm = False
        self._q_b_proj_verified_shape = False
        self.fused_a_gemm_backend = "auto"

        # DeepseekV2AttentionMLA's dispatcher/mixins use these initialization
        # hooks but do not require the fused q_a+kv_a module.
        self.init_mha_forward()
        self.init_mla_forward()
        self.init_mla_fused_rope_rocm_forward()
        self.init_mla_fused_rope_cpu_forward()
        # ROCm's fused MLA path requires the DeepSeek-specific
        # ``fused_qkv_a_proj_with_mqa`` layout.  UTU deliberately keeps
        # separate q_a/kv_a checkpoint tensors, so always use the generic
        # absorbed MLA route there.
        self.rocm_fused_decode_mla = False
        self.fused_qkv_a_weight = None
        self._latent_dim = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
        self._proj_wkc = None
        self._proj_wvc = None
        # UTU_OPT_MLA_SP (prepare_sp): SP extend takes the token shard, not gathered rows.
        self.sp_shard_input = False
        self.sp_latent_weight = None
        self.sp_out_weight = None
        self.indexer = None
        self._index_key_buffer = None
        self._index_key_scale = None
        if getattr(config, "index_topk", None) is not None:
            from .youtu_dsa_runtime import attach_indexer

            attach_indexer(self, config, quant_config, prefix)
        self._install_head_wise_output_gate()
        if utu_opt.MLA_DECODE:
            self._install_mla_decode()

    def prepare_qkv_latent(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        del forward_batch
        if self.fused_qkv_a_weight is not None:
            if utu_opt.DECODE_GEMV:
                latent = utu_linear.linear(hidden_states, self.fused_qkv_a_weight)
            else:
                latent = F.linear(hidden_states, self.fused_qkv_a_weight)
            # MLA_PROJ appends the g_proj rows.
            if (
                utu_opt.MLA_GATE_LATENT
                and hidden_states is self._gate_hidden_states
                and latent.shape[1] >= self._latent_dim + self.num_local_heads
            ):
                self._gate_logits = latent[
                    :, self._latent_dim : self._latent_dim + self.num_local_heads
                ]
            return latent[:, : self._latent_dim]
        q, _ = self.q_a_proj(hidden_states)
        kv, _ = self.kv_a_proj_with_mqa(hidden_states)
        return torch.cat([q, kv], dim=-1)

    def fuse_latent_projections(self) -> None:
        layers = (self.q_a_proj, self.kv_a_proj_with_mqa)
        if utu_opt.MLA_PROJ:
            layers += (self.g_proj,)
        if any(hasattr(layer, "weight_scale") for layer in layers):
            return
        # Prefill RMSNorm (flashinfer) needs the latent row stride % 8 == 0.
        self.fused_qkv_a_weight, _ = utu_opt.fuse_linear_weights(*layers, row_multiple=8)

    def prepare_sp(self) -> int:
        """Shard-side SP prefill weights (UTU_OPT_MLA_SP): [q_a | kv_a | all-head g_proj] and
        the full o_proj, gathered from the TP shards; returns the bytes added."""
        # Trained DSA keeps the gathered full-token MLA layout (layer already
        # gathers when sp_shard_input is false) so indexer top-k sees the request.
        if getattr(self, "indexer", None) is not None:
            return 0
        layers = (self.q_a_proj, self.kv_a_proj_with_mqa, self.g_proj, self.o_proj)
        if self.attn_tp_size == 1 or any(
            hasattr(m, "weight_scale") or m.weight.dtype != torch.bfloat16 for m in layers
        ):
            return 0
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        assert tp.world_size == self.attn_tp_size and tp.rank_in_group == self.attn_tp_rank

        def gather(x):
            x = x.contiguous()
            out = x.new_empty((tp.world_size * x.shape[0],) + tuple(x.shape[1:]))
            dist.all_gather_into_tensor(out, x, group=tp.device_group)
            return out

        rows = [self.q_a_proj.weight.data, self.kv_a_proj_with_mqa.weight.data, gather(self.g_proj.weight.data)]
        pad = -sum(r.shape[0] for r in rows) % 8
        if pad:
            rows.append(rows[0].new_zeros(pad, rows[0].shape[1]))
        self.sp_latent_weight = torch.cat(rows)
        self.sp_out_weight = gather(self.o_proj.weight.data.t()).t().contiguous()
        self.sp_shard_input = True
        added = [self.sp_latent_weight, self.sp_out_weight]
        return sum(t.numel() * t.element_size() for t in added)

    def _forward_sp_shard(self, hidden_states):
        """SP extend on this rank's shard [local, hidden] -> [local, hidden]: shard latent
        GEMM, latent all-gather, head-parallel attention core, all-to-all of the attention
        output, all-head gate and full o_proj on the shard."""
        heads, v = self.num_local_heads, self.v_head_dim
        latent = F.linear(hidden_states, self.sp_latent_weight)
        out = utu_graph.eager(self._prefill_core_sp, utu_sp.gather(latent))
        out = utu_sp.all_to_all(out.view(-1, heads * v))
        out = out.view(-1, latent.shape[0], heads, v).transpose(0, 1).reshape(latent.shape[0], -1)
        gate = latent[:, self._latent_dim : self._latent_dim + self.num_heads]
        if utu_opt.MLA_GATE:
            out = utu_opt.head_gate_mul(out, gate, self.num_heads, v)
        else:
            out = (out.view(-1, self.num_heads, v) * torch.sigmoid(gate.float()).to(out.dtype).unsqueeze(-1)).flatten(-2)
        return F.linear(out, self.sp_out_weight)

    def _prefill_core_sp(self, ctx, latent):
        """Eager part of ``_forward_sp_shard``: gathered latent rows -> attention output of the
        local heads (ungated, before o_proj), in the gathered row layout."""
        rows = latent.shape[0]
        latent = utu_sp.compact(latent)
        dim = self._latent_dim
        tp_ctx = get_attn_tp_context()
        tp_ctx.set_attn_inputs(AttentionInputs(latent, ctx.forward_batch, lambda x, _: x[:, :dim]))
        self._defer_o_proj = True
        try:
            out = super().forward(ctx.positions, latent, ctx.forward_batch, ctx.zero_allocator)
            return utu_sp.expand(out) if rows != out.shape[0] else out
        finally:
            tp_ctx.clear_attn_inputs()
            self._defer_o_proj = False
            self._deferred_gate = None
            self._gate_hidden_states = None
            self._gate_logits = None

    def prepare_decode_proj(self) -> None:
        """Absorbed W_kc / W_vc as row-major per-head GEMV weights."""
        if (
            self.fused_qkv_a_weight is None
            or self.fused_qkv_a_weight.shape[0] < self._latent_dim + self.num_local_heads
            or self.w_kc is None
            or self.w_kc.dtype != torch.bfloat16
            or self.o_proj.weight.dtype != torch.bfloat16
        ):
            return
        heads = self.num_local_heads
        self._proj_wkc = self.w_kc.transpose(1, 2).reshape(heads * self.kv_lora_rank, -1)
        self._proj_wvc = self.w_vc.transpose(1, 2).reshape(heads * self.v_head_dim, -1)
        assert self._proj_wkc.is_contiguous() and self._proj_wvc.is_contiguous()

    def _forward_decode_proj(self, hidden_states, forward_batch):
        from sglang.srt.model_executor.forward_context import (
            get_req_to_token_pool,
            get_token_to_kv_pool,
        )

        t, heads = hidden_states.shape[0], self.num_local_heads
        rank, rope = self.kv_lora_rank, self.qk_rope_head_dim
        kv = get_token_to_kv_pool().get_key_buffer(self.attn_mqa.layer_id)
        latent = utu_linear.gemv(hidden_states, self.fused_qkv_a_weight)
        q = utu_mla_proj.qb_norm(
            latent,
            self.q_a_layernorm.weight,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
            self.q_b_proj.weight,
            kv,
            forward_batch.out_cache_loc,
            rank,
            rope,
        ).view(t, heads, self.qk_head_dim)
        q_abs = utu_mla_proj.head_gemv(q, self._proj_wkc).view(t, heads, rank)
        o = utu_mla.decode(
            q_abs,
            q[..., self.qk_nope_head_dim :],
            kv,
            get_req_to_token_pool().req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            self.attn_mqa.scaling,
        )
        x = utu_mla_proj.head_gemv(
            o.view(t, heads, rank),
            self._proj_wvc,
            gate=latent[:, self._latent_dim : self._latent_dim + heads],
        )
        out = utu_linear.gemv(x, self.o_proj.weight)
        if self.attn_tp_size > 1:
            out = get_parallel().attn_tp_group.all_reduce(out)
        return out

    def _use_decode_proj(self, hidden_states, forward_batch) -> bool:
        if self._proj_wkc is None or not isinstance(hidden_states, torch.Tensor):
            return False
        if not forward_batch.forward_mode.is_decode():
            return False
        if get_attn_tp_context().input_scattered:
            return False
        if not utu_linear.supported(hidden_states, self.fused_qkv_a_weight):
            return False
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        kv = get_token_to_kv_pool().get_key_buffer(self.attn_mqa.layer_id)
        return kv.dtype == torch.bfloat16 and kv.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim

    def _dsa_projected_qkv(self, hidden_states, forward_batch):
        """Fused q_a+kv_a (and optional GEMV q_b) then the same latents the indexer reads."""
        num_tokens = hidden_states.shape[0]
        latent = self.prepare_qkv_latent(hidden_states, forward_batch)
        ql = self.q_lora_rank
        q_latent = self.q_a_layernorm(latent[:, :ql].contiguous())
        kv = latent[:, ql : ql + self.kv_lora_rank + self.qk_rope_head_dim]
        kv_a, k_pe = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_a = self.kv_a_layernorm(kv_a.contiguous())
        if utu_opt.DECODE_GEMV and utu_linear.supported(q_latent, self.q_b_proj.weight):
            q = utu_linear.linear(q_latent, self.q_b_proj.weight)
        else:
            q, _ = self.q_b_proj(q_latent)
        q = q.view(num_tokens, self.num_local_heads, self.qk_head_dim)
        return q_latent, q, kv_a, k_pe

    def _dsa_absorb_and_sparse(self, positions, hidden_states, forward_batch, q_latent, q, kv_a, k_pe):
        """Trained indexer top-k + sparse MLA; absorb uses opti head_gemv when prepared."""
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        pool = get_token_to_kv_pool()
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        pool.set_mla_kv_buffer(self.attn_mqa, forward_batch.out_cache_loc, kv_a.unsqueeze(1), k_pe)
        if self._proj_wkc is not None and q.shape[0] <= utu_linear.MAX_ROWS:
            q_absorbed = utu_mla_proj.head_gemv(q, self._proj_wkc).view(
                q.shape[0], self.num_local_heads, self.kv_lora_rank
            )
        else:
            q_absorbed = torch.bmm(q_nope.transpose(0, 1), self.w_kc).transpose(0, 1)
        index_q, index_w = self._run_indexer(
            positions, hidden_states, forward_batch, q_latent
        )
        latent = self._dsa_select_attend(
            pool,
            forward_batch,
            q_absorbed,
            q_pe.to(q_absorbed.dtype),
            index_q,
            index_w,
            self._get_index_key_buffer(pool),
        )
        if self._proj_wvc is not None and latent.shape[0] <= utu_linear.MAX_ROWS:
            return utu_mla_proj.head_gemv(latent, self._proj_wvc)
        return torch.bmm(latent.transpose(0, 1), self.w_vc).transpose(0, 1).flatten(1)

    def _dsa_sparse_forward(self, positions, hidden_states, forward_batch) -> torch.Tensor:
        """Trained DSA on the long_opti projection kernels (fused qkv / GEMV / head_gemv)."""
        q_latent, q, kv_a, k_pe = self._dsa_projected_qkv(hidden_states, forward_batch)
        attn = self._dsa_absorb_and_sparse(
            positions, hidden_states, forward_batch, q_latent, q, kv_a, k_pe
        )
        if attn.dim() > 2:
            attn = attn.flatten(1)
        if (
            forward_batch.forward_mode.is_decode()
            and self.fused_qkv_a_weight is not None
            and utu_linear.supported(attn, self.o_proj.weight)
        ):
            gate = self._gate_logits
            if gate is None and self._gate_hidden_states is not None:
                gate, _ = self.g_proj(self._gate_hidden_states)
            if gate is not None:
                attn = self._apply_head_gate(attn, gate)
                self._gate_hidden_states = None
                self._gate_logits = None
            return self._reduce_o_proj(utu_linear.gemv(attn, self.o_proj.weight))
        output, _ = self.o_proj(attn)
        return output

    # UTU needs the Megatron MLA even/odd reorder before MRoPE.  Do not let
    # backend-specific fused paths bypass ``YoutuVLMLARotaryEmbedding`` and
    # apply ordinary DeepSeek MLA RoPE to the un-reordered tensors.
    def _fuse_rope_for_trtllm_mla(self, forward_batch: ForwardBatch) -> bool:
        del forward_batch
        return False

    def _skip_rope_for_dsa_tilelang_fused(self) -> bool:
        return False

    def _skip_rope_for_aiter_fused_mla(self) -> bool:
        return False

    def _install_head_wise_output_gate(self) -> None:
        original_o_proj_forward = self.o_proj.forward

        def _gated_o_proj_forward(x, *args, **kwargs):
            gate_hidden_states = self._gate_hidden_states
            gate_logits = self._gate_logits
            self._gate_hidden_states = None
            self._gate_logits = None
            if self._defer_o_proj and not isinstance(x, tuple):
                # _prefill_core: gate + o_proj + reduce run after the eager core.
                self._deferred_gate = gate_logits
                return x, None
            if gate_hidden_states is not None and not isinstance(x, tuple):
                if gate_logits is None:
                    gate_logits, _ = self.g_proj(gate_hidden_states)
                x = self._apply_head_gate(x, gate_logits)
            output, bias = original_o_proj_forward(x, *args, **kwargs)
            return self._reduce_o_proj(output), bias

        self._gate_hidden_states = None
        self._gate_logits = None
        self._defer_o_proj = False
        self._deferred_gate = None
        self._raw_o_proj_forward = original_o_proj_forward
        self.o_proj.forward = _gated_o_proj_forward

    def _apply_head_gate(self, x, gate):
        if utu_opt.MLA_GATE:
            return utu_opt.head_gate_mul(x, gate, self.num_local_heads, self.v_head_dim)
        gate = torch.sigmoid(gate.float()).to(dtype=x.dtype)
        x = x.view(-1, self.num_local_heads, self.v_head_dim)
        return (x * gate.unsqueeze(-1)).flatten(-2)

    def _reduce_o_proj(self, output):
        if utu_sp.active():
            return utu_sp.reduce(output)
        if self.attn_tp_size > 1:
            return get_parallel().attn_tp_group.all_reduce(output)
        return output

    def _use_prefix_kernel(self, q, kv_buffer, forward_batch) -> bool:
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
            resolve_attn_backend,
        )

        w = self.kv_b_proj.weight
        return (
            utu_opt.MLA_PREFIX
            and q.dtype == torch.bfloat16
            and not get_parallel().dcp_enabled
            and getattr(resolve_attn_backend(forward_batch), "pack_prefix_chunk_kv", None) is None
            and not hasattr(self.kv_b_proj, "weight_scale")
            and kv_buffer.is_contiguous()
            and utu_mla_prefix.supported(
                kv_buffer.view(kv_buffer.shape[0], -1), w, self.num_local_heads, self.kv_lora_rank,
                self.qk_rope_head_dim, self.qk_nope_head_dim, self.v_head_dim,
            )
        )

    def _chunked_prefix_attn_mha(self, q, accum_output, accum_lse, forward_batch):
        """SGLang's chunked-prefix loop with each piece's K / V from ``utu_mla_prefix``."""
        from sglang.srt.layers.attention.merge_state import merge_state
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        kv_buffer = get_token_to_kv_pool().get_key_buffer(self.attn_mha.layer_id)
        if not self._use_prefix_kernel(q, kv_buffer, forward_batch):
            return super()._chunked_prefix_attn_mha(q, accum_output, accum_lse, forward_batch)
        kv_buffer = kv_buffer.view(kv_buffer.shape[0], -1)
        for i in range(forward_batch.num_prefix_chunks):
            forward_batch.set_prefix_chunk_idx(i)
            k, v = utu_mla_prefix.prefix_kv(
                kv_buffer, forward_batch.prefix_chunk_kv_indices[i], self.kv_b_proj.weight,
                self.num_local_heads, self.kv_lora_rank, self.qk_rope_head_dim,
                self.qk_nope_head_dim, self.v_head_dim,
            )
            output, lse = self.attn_mha(
                q, k, v, forward_batch, save_kv_cache=False, key_value_num_tokens=k.shape[0]
            )
            merged_output = torch.empty_like(accum_output)
            merged_lse = torch.empty_like(accum_lse)
            merge_state(output, lse, accum_output, accum_lse, merged_output, merged_lse)
            accum_output, accum_lse = merged_output, merged_lse
        return accum_output

    def _prefill_core(self, ctx, hidden_states):
        """SP extend up to (excluding) the gated o_proj: the eager part of an SP MLA layer
        (utu_graph).  Returns the attention output and the gate logits when the fused latent
        GEMM produced them (else None), in the gathered row layout (utu_sp.expand)."""
        hidden_states = utu_sp.compact(hidden_states)
        tp_ctx = get_attn_tp_context()
        tp_ctx.set_attn_inputs(AttentionInputs(hidden_states, ctx.forward_batch, self.prepare_qkv_latent))
        self._gate_hidden_states = hidden_states
        self._defer_o_proj = True
        try:
            out = super().forward(ctx.positions, hidden_states, ctx.forward_batch, ctx.zero_allocator)
            gate = self._deferred_gate
            return utu_sp.expand(out), None if gate is None else utu_sp.expand(gate)
        finally:
            tp_ctx.clear_attn_inputs()
            self._defer_o_proj = False
            self._deferred_gate = None
            self._gate_hidden_states = None
            self._gate_logits = None

    def _install_mla_decode(self) -> None:
        """Decode-only: absorbed MLA through ``utu_mla`` instead of the backend."""

        from sglang.srt.model_executor.forward_context import (
            get_req_to_token_pool,
            get_token_to_kv_pool,
        )

        attn = self.attn_mqa
        original_forward = attn.forward
        heads, rank, rope = self.num_local_heads, self.kv_lora_rank, self.qk_rope_head_dim

        def _forward(q, k, v, forward_batch, save_kv_cache=True, **kwargs):
            q_rope = kwargs.get("q_rope")
            k_rope = kwargs.get("k_rope")
            if (
                forward_batch.forward_mode.is_decode()
                and save_kv_cache
                and q_rope is not None
                and k is not None
                and kwargs.keys() <= {"q_rope", "k_rope"}
            ):
                pool = get_token_to_kv_pool()
                kv = pool.get_key_buffer(attn.layer_id)
                q_nope = q.view(-1, heads, rank)
                q_pe = q_rope.view(-1, heads, rope)
                if utu_mla.supported(q_nope, q_pe, kv):
                    pool.set_mla_kv_buffer(
                        attn, forward_batch.out_cache_loc, k.view(-1, 1, rank), k_rope
                    )
                    return utu_mla.decode(
                        q_nope,
                        q_pe,
                        kv,
                        get_req_to_token_pool().req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        attn.scaling,
                    )
            return original_forward(
                q, k, v, forward_batch, save_kv_cache=save_kv_cache, **kwargs
            )

        attn.forward = _forward

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
        **kwargs,
    ) -> torch.Tensor:
        if getattr(self, "indexer", None) is not None and hidden_states.shape[0] > 0:
            self._gate_hidden_states = hidden_states
            try:
                if self._dsa_write_or_sparse(positions, hidden_states, forward_batch):
                    return self._dsa_sparse_forward(
                        positions, hidden_states, forward_batch
                    )
            except Exception:
                self._gate_hidden_states = None
                self._gate_logits = None
                raise
        if self._use_decode_proj(hidden_states, forward_batch):
            return self._forward_decode_proj(hidden_states, forward_batch)
        if utu_sp.active() and isinstance(hidden_states, torch.Tensor):
            if self.sp_shard_input:
                return self._forward_sp_shard(hidden_states)
            out, gate = utu_graph.eager(self._prefill_core, hidden_states)
            if gate is None:
                gate, _ = self.g_proj(hidden_states)
            out = self._apply_head_gate(out, gate)
            return self._reduce_o_proj(self._raw_o_proj_forward(out)[0])
        self._gate_hidden_states = hidden_states
        try:
            return super().forward(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                **kwargs,
            )
        finally:
            # Empty-token/exception paths may bypass o_proj.
            self._gate_hidden_states = None
            self._gate_logits = None


_PLEBatch = _qwen4_exp._PLEBatch


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: int,
    eos_token_id: int,
) -> Optional[_PLEBatch]:
    """Use SGLang 0.5.20's graph-safe PLE layout."""

    return _qwen4_exp._prepare_ple_batch(
        input_ids,
        forward_batch,
        ngram_size=ngram_size,
        ngram_eos_token_id=eos_token_id,
    )


def _commit_ple_batch(
    batch: Optional[_PLEBatch], forward_batch: ForwardBatch
) -> None:
    """Commit PLE history and extra-buffer snapshots through the native path."""

    _qwen4_exp._commit_ple_batch(batch, forward_batch)


class YoutuVLBlockScaledFP8Embedding(VocabParallelEmbedding):
    """TP-row-sharded E4M3 table with per-row, per-block E8M0 scales."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        block_size: int,
        *,
        prefix: str = "",
    ) -> None:
        if block_size <= 0 or embedding_dim % block_size:
            raise ValueError(
                "FP8 Engram embedding width must be divisible by a positive "
                f"block size: width={embedding_dim}, block_size={block_size}."
            )
        if not hasattr(torch, "float8_e8m0fnu"):
            raise RuntimeError(
                "FP8 Engram requires a PyTorch build with torch.float8_e8m0fnu."
            )
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=torch.float8_e4m3fn,
            quant_config=None,
            prefix=prefix,
        )
        self.block_size = int(block_size)
        self.num_blocks = int(embedding_dim) // self.block_size
        scale = nn.Parameter(
            torch.empty(
                self.num_embeddings_per_partition,
                self.num_blocks,
                dtype=torch.float8_e8m0fnu,
                device=self.weight.device,
            ),
            requires_grad=False,
        )
        self.register_parameter("scale", scale)
        set_weight_attrs(
            scale,
            {
                "input_dim": 1,
                "output_dim": 0,
                "weight_loader": self.weight_loader,
            },
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        maybe_detect_oob(
            input_ids, 0, self.num_embeddings, "FP8 Engram embedding input id"
        )
        flat_ids = input_ids.reshape(-1).long()
        start = self.shard_indices.org_vocab_start_index
        end = self.shard_indices.org_vocab_end_index
        output = fp8_engram_gather(
            self.weight,
            self.scale,
            flat_ids,
            self.block_size,
            row_lo=start,
            row_hi=end,
        )
        output = output.reshape(*input_ids.shape, self.embedding_dim)
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            output = tensor_model_parallel_all_reduce(output)
        return output


class YoutuVLNgramEmbedding(_qwen4_exp.Qwen4ExpNGramEmbedding):
    """SGLang PLE hashing with block-scaled FP8 Engram table."""

    def __init__(
        self,
        config,
        *,
        ple_layer_index: int,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.ngram_embed_dim = int(config.ple_embed_dim)
        self.ngram_size = int(config.ple_ngram_size)
        self.heads_per_ngram = int(config.ple_heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        self.eos_token_id = int(config.ple_eos_token_id)
        self.embedding_dim = self.ngram_embed_dim
        self.ngram_vocab_size_base = int(config.ple_ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(config.ple_vocab_size_divisor)
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.enable_ple_fusion = _qwen4_exp.envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()
        # The validated UTU serving topology rejects DP attention. Keep these
        # explicit so inherited Qwen4 lookup helpers remain no-op for DP gather.
        self.use_attn_tp_ngram = False
        self.gather_dp_tokens = False

        if self.ngram_embed_dim % self.ngram_heads:
            raise ValueError("PLE embedding dimension must divide evenly across N-gram heads.")
        max_long = (1 << 63) - 1
        half_bound = max(1, (max_long // max(int(config.vocab_size), 1)) // 2)
        base_seed = int(config.ple_seed) + 10007 * ple_layer_index
        multipliers = []
        for index in range(self.ngram_size):
            value = (base_seed + 0x9E3779B97F4A7C15 * (index + 1)) & ((1 << 64) - 1)
            value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            value = (value ^ (value >> 31)) & ((1 << 64) - 1)
            multipliers.append(2 * (value % half_bound) + 1)
        self.register_buffer(
            "layer_multipliers", torch.tensor(multipliers, dtype=torch.long), persistent=False
        )

        vocab_sizes, offsets, total = [], [], 0
        for head_idx in range(self.ngram_heads):
            target = ple_layer_index * self.ngram_heads + head_idx + 1
            candidate = int(config.ple_ngram_vocab_size_base) - 1
            for _ in range(target):
                candidate += 1
                while candidate < 2 or any(
                    candidate % divisor == 0
                    for divisor in range(2, int(candidate**0.5) + 1)
                ):
                    candidate += 1
            vocab_sizes.append(candidate)
            offsets.append(total)
            total += candidate
        divisor = int(config.ple_vocab_size_divisor)
        logical_total = ((total + divisor - 1) // divisor) * divisor
        total = int(getattr(config, "ple_fp8_table_rows", 0) or logical_total)
        if total < logical_total or total % divisor:
            raise ValueError(
                "ple_fp8_table_rows must be a divisor-aligned physical row count "
                f">= logical PLE rows ({logical_total}), got {total}."
            )
        self.logical_num_embeddings = logical_total
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor(vocab_sizes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        head_dim = self.head_dim_per_ngram
        if bool(getattr(config, "ple_fp8_storage", False)):
            self.engram_embedding = YoutuVLBlockScaledFP8Embedding(
                total,
                head_dim,
                int(config.ple_fp8_block_size),
                prefix=add_prefix("engram_embedding", prefix),
            )
        else:
            self.engram_embedding = VocabParallelEmbedding(
                total,
                head_dim,
                params_dtype=torch.bfloat16,
            )

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        # Same result as the base cummax form: the shifted token is kept iff the n
        # positions before the target exist and hold no EOS (prefill contexts are
        # [tokens, ngram] windows, where torch's cummax runs at ~170 us per call).
        if n == 0 or not utu_opt.SP_EARLY:
            return super()._shift_right_ignore_eos(tensor, n)
        rows, width = tensor.shape
        eos = tensor == self.eos_token_id
        drop = eos.new_ones(rows, width)
        if n < width:
            drop = eos[:, : width - n].clone()
            for s in range(1, n):
                drop |= eos[:, n - s : width - s]
            drop = torch.cat([eos.new_ones(rows, n), drop], dim=1)
        shifted = torch.cat([tensor.new_full((rows, min(n, width)), self.eos_token_id), tensor[:, : max(width - n, 0)]], dim=1)
        return torch.where(drop, tensor.new_full((), self.eos_token_id), shifted)

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.engram_embedding(lookup_ids)
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )


class YoutuVLNgramPLE(_qwen4_exp.Qwen4ExpPLELayer):
    """SGLang PLE execution with the block-scaled FP8 embedding backend."""

    def __init__(
        self,
        config,
        *,
        layer_id: int,
        ple_layer_index: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.layer_id = layer_id
        self.hidden_size = int(config.hidden_size)
        self.ple_embed_dim = int(config.ple_embed_dim)
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.hc_count = int(config.gr_stream_count) if config.gr_enabled else 1
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.multimodal_policy = getattr(
            config, "ple_multimodal_policy", "qwen_pad_value"
        )
        self._current_visual_reset_mask = None
        self.ple_embedding = YoutuVLNgramEmbedding(
            config,
            ple_layer_index=ple_layer_index,
            prefix=add_prefix("ple_embedding", prefix),
        )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("key_proj", prefix),
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("value_proj", prefix),
        )
        self.norm_key = _qwen4_exp.Qwen4ExpPLEGroupedNorm(
            self.hc_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.norm_query = _qwen4_exp.Qwen4ExpPLEGroupedNorm(
            self.hc_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.norm_conv = _qwen4_exp.Qwen4ExpPLEGroupedNorm(
            self.hc_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.conv1d = nn.Conv1d(
            self.conv_channels,
            self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        self._prefetch_stream = None
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None
        # UTU_OPT_SP_EARLY: this forward's PLE batch and the shard's N-gram embeddings.
        self.sp_batch = None
        self.sp_embeddings = None

    def embeddings(self, batch: _PLEBatch, forward_batch: ForwardBatch) -> torch.Tensor:
        if self._prefetch_state is not None:
            return self._consume_prefetched_embeddings(forward_batch)
        return self.ple_embedding(batch, forward_batch)

    def forward_sp(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_states + PLE`` on this rank's token shard (``utu_ple_cp``)."""
        key, _ = self.key_proj(self.sp_embeddings)
        value, _ = self.value_proj(self.sp_embeddings)
        return utu_graph.eager(self._sp_core, hidden_states, key, value)

    def _sp_core(self, ctx, hidden_states, key, value):
        conv_state = _qwen4_exp.get_req_to_token_pool().short_conv_layer_cache(self.layer_id)
        return utu_ple_cp.core(
            self, utu_sp.group(), utu_sp.tokens(), hidden_states, key, value, conv_state,
            self.sp_batch.state_indices[:1],
        )

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        reset_mask = self._current_visual_reset_mask
        if reset_mask is None:
            return super()._short_conv(x, forward_batch, batch)
        if batch.mode.is_target_verify():
            if bool(reset_mask.any()):
                raise NotImplementedError(
                    "PLE deepseek_boundary does not support visual tokens inside "
                    "speculative target-verify batches."
                )
            return super()._short_conv(x, forward_batch, batch)

        pool = _qwen4_exp.get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)
        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        sequence_count = batch.lengths.shape[0]
        padded_seq = x.new_zeros(
            (sequence_count, batch.row_width, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        padded_reset = torch.zeros(
            (sequence_count, batch.row_width),
            dtype=torch.bool,
            device=x.device,
        )
        padded_reset[batch.req_indices, batch.token_offsets] = reset_mask

        state_values = state.transpose(1, 2)
        full_values = torch.cat((state_values, padded_seq), dim=1)
        full_reset = torch.cat(
            (
                padded_reset.new_zeros(sequence_count, self.short_conv_state_len),
                padded_reset,
            ),
            dim=1,
        )
        segment_ids = torch.cumsum(full_reset.to(torch.int64), dim=1)
        target_positions = (
            self.short_conv_state_len
            + torch.arange(batch.row_width, device=x.device, dtype=torch.long)
        )
        output = torch.zeros_like(padded_seq)
        weights = self.conv1d.weight[:, 0, :].to(dtype=x.dtype)
        valid_rows = (
            torch.arange(batch.row_width, device=x.device).unsqueeze(0)
            < batch.lengths.unsqueeze(1)
        )
        target_segments = segment_ids.index_select(1, target_positions)
        target_resets = full_reset.index_select(1, target_positions)
        for kernel_index in range(self.conv_kernel_size):
            lag = (
                self.conv_kernel_size - 1 - kernel_index
            ) * self.short_conv_dilation
            source_positions = target_positions - lag
            source = full_values.index_select(1, source_positions)
            source_segments = segment_ids.index_select(1, source_positions)
            source_resets = full_reset.index_select(1, source_positions)
            valid = (
                valid_rows
                & ~target_resets
                & ~source_resets
                & (source_segments == target_segments)
            )
            output = output + (
                source
                * valid.unsqueeze(-1).to(dtype=source.dtype)
                * weights[:, kernel_index].view(1, 1, -1)
            )
        output = F.silu(output)

        state_cols = torch.arange(
            self.short_conv_state_len, device=x.device, dtype=torch.long
        )

        def _state_at(offsets: torch.Tensor) -> torch.Tensor:
            positions = offsets.unsqueeze(1) + state_cols.unsqueeze(0)
            gathered = full_values.gather(
                1, positions.unsqueeze(-1).expand(-1, -1, self.conv_channels)
            )
            gathered_segments = segment_ids.gather(1, positions)
            gathered_resets = full_reset.gather(1, positions)
            boundary_positions = (
                self.short_conv_state_len + offsets - 1
            ).clamp_min(0)
            boundary_segments = segment_ids.gather(
                1, boundary_positions.unsqueeze(1)
            )
            keep = (gathered_segments == boundary_segments) & ~gathered_resets
            return (gathered * keep.unsqueeze(-1).to(gathered.dtype)).transpose(1, 2)

        next_state = _state_at(batch.lengths)
        conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)
        track = _qwen4_exp._ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, track_offsets = track
            conv_state[track_indices] = _state_at(track_offsets).to(
                dtype=conv_state.dtype
            )
        return output[batch.req_indices, batch.token_offsets]

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
        modality_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.multimodal_policy != "deepseek_boundary":
            return super().forward(hidden_states, forward_batch, batch)
        if modality_id is None and utu_opt.TEXT_ONLY:
            # No visual token means no boundary reset: the native short conv
            # (including its fused decode fast path) is exact.
            return super().forward(hidden_states, forward_batch, batch)
        if modality_id is None:
            raise RuntimeError(
                "PLE deepseek_boundary policy requires token-level modality_id."
            )
        flat_modality = modality_id.reshape(-1).to(device=hidden_states.device)
        if flat_modality.numel() < batch.processed_tokens:
            raise RuntimeError(
                "PLE modality/token mismatch: "
                f"{flat_modality.numel()} < {batch.processed_tokens}."
            )
        visual_mask = flat_modality[: batch.processed_tokens].eq(1)
        self._current_visual_reset_mask = visual_mask
        try:
            output = super().forward(hidden_states, forward_batch, batch)
        finally:
            self._current_visual_reset_mask = None
        keep = torch.ones(output.shape[0], dtype=torch.bool, device=output.device)
        keep[: batch.processed_tokens] = ~visual_mask
        return output * keep.unsqueeze(-1).to(dtype=output.dtype)


def _build_gr_gated_residual(
    config, *, use_combine: bool
) -> GatedResidual:
    """Build SGLang 0.5.20's native GatedResidual module."""

    hc_config = HyperConnectionConfig(
        hc_count=int(config.gr_stream_count),
        hidden_size=int(config.hidden_size),
        params_dtype=torch.bfloat16,
        hc_lowrank=int(config.gr_lowrank),
        rms_norm_eps=float(config.rms_norm_eps),
        hc_per_branch_norm=True,
    )
    gr_cls = utu_gr.FusedGatedResidual if utu_opt.FUSED_GR else GatedResidual
    return gr_cls(
        hc_config,
        use_mix=True,
        use_combine=use_combine,
    )


def _gr_combine_maybe_deferred(module: GatedResidual, block_output, residuals):
    deferred = getattr(module, "combine_deferred", None)
    if deferred is not None:
        return deferred(block_output, residuals)
    return module.combine(block_output, residuals)


def _ensure_gr_stream_states(
    hidden_states: torch.Tensor, *, hc_count: int, hidden_size: int
) -> torch.Tensor:
    """Pack the first decoder input into GR streams exactly as multi-stream.

    The model embedding / multimodal merger remain ordinary ``H``-wide
    tensors.  The first GR decoder layer expands them only when needed, which
    matches SGLang's native multi-stream implementation and avoids allocating the
    ``hc_count * H`` activation before the first real decoder invocation.
    """

    stream_width = hc_count * hidden_size
    if hidden_states.shape[-1] == stream_width:
        return hidden_states
    if hidden_states.shape[-1] != hidden_size:
        raise ValueError(
            "GatedResidual decoder input width must be either hidden_size "
            f"({hidden_size}) or stream width ({stream_width}), got "
            f"{hidden_states.shape[-1]}."
        )
    return torch.cat([hidden_states] * hc_count, dim=-1)


class YoutuVLDecoderLayer(nn.Module):
    """参考 qwen3_moe.Qwen3MoeDecoderLayer（去掉 deepstack / fused 优化）。"""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.gr_enabled = bool(getattr(config, "gr_enabled", False))
        self.gr_stream_count = int(getattr(config, "gr_stream_count", 1))

        attn_cls = (
            YoutuVLKDAAttention if _is_kda_layer(config, layer_id) else YoutuVLMLAAttention
        )
        self.self_attn = attn_cls(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )

        first_k_dense = getattr(config, "first_k_dense_replace", 1)
        if layer_id >= first_k_dense:
            self.mlp = YoutuVLMoE(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = YoutuVLMLP(
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )

        self.ple = (
            YoutuVLNgramPLE(
                config,
                layer_id=layer_id,
                ple_layer_index=config.ple_layer_ids.index(layer_id + 1),
                quant_config=quant_config,
                prefix=add_prefix("ple", prefix),
            )
            if (layer_id + 1) in getattr(config, "ple_layer_ids", [])
            else None
        )
        if self.gr_enabled:
            self.attn_hyper_connection = _build_gr_gated_residual(
                config, use_combine=True
            )
            self.mlp_hyper_connection = _build_gr_gated_residual(
                config, use_combine=True
            )
        else:
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        modality_id: Optional[torch.Tensor] = None,
        qb_route_group: Optional[torch.Tensor] = None,
        ple_batch: Optional[_PLEBatch] = None,
        zero_allocator: Optional[BumpAllocator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.gr_enabled:
            if self.ple is not None:
                hidden_states = utu_gr.materialize(hidden_states)
            if not isinstance(hidden_states, utu_gr.PendingGR):
                hidden_states = _ensure_gr_stream_states(
                    hidden_states,
                    hc_count=self.gr_stream_count,
                    hidden_size=self.hidden_size,
                )
            if self.ple is not None:
                if ple_batch is None:
                    raise RuntimeError("Selected PLE layer received no PLE batch state.")
                fused = None
                if utu_sp.active():
                    fused = self.ple.forward_sp(hidden_states)
                elif utu_opt.PLE_FUSED and modality_id is None:
                    fused = utu_ple.fused_residual(
                        self.ple, hidden_states, forward_batch, ple_batch
                    )
                if fused is not None:
                    hidden_states = fused
                else:
                    hidden_states = hidden_states + self.ple(
                        hidden_states,
                        forward_batch,
                        ple_batch,
                        modality_id=modality_id,
                    )
            # Native GatedResidual returns the packed residual and its
            # normalized view together. Keeping that pair avoids recomputing
            # grouped RMSNorm for the injection gate in ``combine``.
            attn_input, residuals = self.attn_hyper_connection.mix(hidden_states)
            if (
                utu_sp.active()
                and not (utu_sp.kda_cp() and isinstance(self.self_attn, YoutuVLKDAAttention))
                and not getattr(self.self_attn, "sp_shard_input", False)
            ):
                attn_input = utu_sp.gather(attn_input)
            # SP MLA layers set the attention inputs inside their eager core (utu_graph).
            qkv_latent_func = (
                None if utu_sp.active() else getattr(self.self_attn, "prepare_qkv_latent", None)
            )
            if qkv_latent_func is not None:
                get_attn_tp_context().set_attn_inputs(
                    AttentionInputs(attn_input, forward_batch, qkv_latent_func)
                )
            try:
                attn_output = self.self_attn(
                    positions=positions,
                    hidden_states=attn_input,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                )
            finally:
                if qkv_latent_func is not None:
                    get_attn_tp_context().clear_attn_inputs()
            # UTU's KDA and MLA wrappers already materialize the attention-TP
            # reduction in their output projections, unlike the native
            # multi-stream base layers. Do not reduce again here.
            hidden_states = _gr_combine_maybe_deferred(
                self.attn_hyper_connection, attn_output, residuals
            )

            mlp_input, residuals = self.mlp_hyper_connection.mix(hidden_states)
            if (
                utu_opt.SP_MEGAMOE
                and utu_sp.active()
                and isinstance(self.mlp, YoutuVLMoE)
                and modality_id is None
                and qb_route_group is None
                and self.mlp.supports_megamoe()
            ):
                mlp_output = self.mlp.forward_megamoe(mlp_input)
            elif (
                utu_opt.SP_MEGAMOE_MM
                and utu_sp.active()
                and isinstance(self.mlp, YoutuVLMoE)
                and modality_id is not None
                and utu_sp.tokens() % utu_sp.group().world_size == 0
                and self.mlp.supports_megamoe_mm()
            ):
                mlp_output = self.mlp.forward_megamoe_mm(mlp_input, modality_id, qb_route_group)
            elif (
                utu_opt.SP_OVERLAP
                and utu_sp.active()
                and isinstance(self.mlp, YoutuVLMoE)
                and modality_id is None
                and qb_route_group is None
                and self.mlp.supports_partial()
            ):
                mlp_output = utu_sp.moe_overlapped(mlp_input, self.mlp.forward_partial)
            elif utu_sp.active() and isinstance(self.mlp, YoutuVLMLP):
                mlp_output = self.mlp.forward_cp(mlp_input)
            else:
                if utu_sp.active():
                    mlp_input = utu_sp.gather(mlp_input)
                if isinstance(self.mlp, YoutuVLMoE):
                    mlp_output = self.mlp(
                        mlp_input,
                        modality_id=modality_id,
                        qb_route_group=qb_route_group,
                    )
                else:
                    mlp_output = self.mlp(mlp_input)
            return (
                _gr_combine_maybe_deferred(
                    self.mlp_hyper_connection, mlp_output, residuals
                ),
                None,
            )

        if self.ple is not None:
            if ple_batch is None:
                raise RuntimeError("Selected PLE layer received no PLE batch state.")
            # Match training and SGLang PLE: the gate query sees the
            # complete layer input even though SGLang keeps branch and residual
            # separate until the fused add-RMSNorm below.
            ple_query = hidden_states if residual is None else hidden_states + residual
            hidden_states = hidden_states + self.ple(
                ple_query, forward_batch, ple_batch, modality_id=modality_id
            )

        # sglang 风格：residual 在下一层开头并入 layernorm
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # MLA's forward mixin expects the same communicator context normally
        # supplied by SGLang's LayerCommunicator.  Mirror the Kimi K3 path
        # here without disturbing the custom multimodal MoE data flow.
        qkv_latent_func = getattr(self.self_attn, "prepare_qkv_latent", None)
        if qkv_latent_func is not None:
            get_attn_tp_context().set_attn_inputs(
                AttentionInputs(hidden_states, forward_batch, qkv_latent_func)
            )
        try:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
            )
        finally:
            if qkv_latent_func is not None:
                get_attn_tp_context().clear_attn_inputs()

        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        if isinstance(self.mlp, YoutuVLMoE):
            hidden_states = self.mlp(
                hidden_states,
                modality_id=modality_id,
                qb_route_group=qb_route_group,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class YoutuVLLMModel(nn.Module):
    """UTU-VL 32B-A4B MoE LLM 骨干（参考 qwen3_vl_moe.Qwen3MoeLLMModel，去 deepstack）。"""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.gr_enabled = bool(getattr(config, "gr_enabled", False))
        self.has_ple = bool(getattr(config, "ple_layer_ids", []))
        self.ple_multimodal_policy = getattr(
            config, "ple_multimodal_policy", "qwen_pad_value"
        )
        self.ple_ngram_size = int(config.ple_ngram_size) if self.has_ple else 0
        self.ple_eos_token_id = int(config.ple_eos_token_id) if self.has_ple else 0
        self.pp_group = get_pp_group()

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )

        self.layers = nn.ModuleList(
            [
                YoutuVLDecoderLayer(
                    config=config,
                    layer_id=i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        # SP needs replicated tokens through the dense MLP layers (their down
        # projection all-reduces internally) and through every PLE layer
        # (short conv along the token axis).
        self._sp_start_layer = max(
            [int(getattr(config, "first_k_dense_replace", 1))]
            + [int(i) for i in getattr(config, "ple_layer_ids", [])]
        )
        # Every SP KDA layer has its full-head prefill weights (post_load_weights).
        self._kda_cp_ready = False
        # KDA-CP forwards may start SP at layer 0 (UTU_OPT_SP_EARLY, post_load_weights).
        self._sp_early_ready = False
        self._ple_layers = [i for i, layer in enumerate(self.layers) if layer.ple is not None]
        if utu_opt.SHARED_STREAM and utu_opt.MOE_SINGLE_AR and torch.cuda.is_available():
            alt_stream = torch.cuda.Stream()
            for layer in self.layers:
                if isinstance(layer.mlp, YoutuVLMoE):
                    layer.mlp.set_alt_stream(alt_stream)

        self.norm = (
            None
            if self.gr_enabled
            else RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        )
        self.hyper_connection_mixer = (
            _build_gr_gated_residual(config, use_combine=False)
            if self.gr_enabled
            else None
        )
        # The top-level multimodal wrapper computes the token-level QB route
        # group before entering general_mm_embed_routine.
        self._current_qb_route_group = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        modality_id: Optional[torch.Tensor] = None,
        qb_route_group: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if qb_route_group is None:
            qb_route_group = self._current_qb_route_group
        if self.pp_group.is_first_rank:
            hidden_states = (
                input_embeds if input_embeds is not None else self.embed_tokens(input_ids)
            )
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            residual = pp_proxy_tensors["residual"]

        zero_allocator = BumpAllocator(
            buffer_size=(self.end_layer - self.start_layer) * 2,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        ple_input_ids = input_ids if input_ids is not None else forward_batch.input_ids
        text_only = modality_id is None and utu_opt.TEXT_ONLY
        if (
            self.has_ple
            and self.ple_multimodal_policy == "deepseek_boundary"
            and not text_only
        ):
            if modality_id is None:
                # SGLang CUDA-graph capture calls the language backbone directly
                # with synthetic text-only tokens, bypassing the top-level VLM
                # wrapper that normally constructs modality ids. Treat this
                # warmup path as all-text; real multimodal requests still pass
                # an explicit vision mask and reset PLE at visual boundaries.
                modality_id = torch.zeros_like(
                    ple_input_ids, dtype=torch.int8, device=ple_input_ids.device
                )
            flat_modality = modality_id.reshape(-1).to(device=ple_input_ids.device)
            if flat_modality.numel() != ple_input_ids.numel():
                raise RuntimeError(
                    "PLE modality/token mismatch: "
                    f"{flat_modality.numel()} vs {ple_input_ids.numel()}."
                )
            ple_input_ids = ple_input_ids.clone()
            ple_input_ids.reshape(-1)[flat_modality == 1] = self.ple_eos_token_id
        ple_batch = (
            _prepare_ple_batch(
                ple_input_ids,
                forward_batch,
                ngram_size=self.ple_ngram_size,
                eos_token_id=self.ple_eos_token_id,
            )
            if self.has_ple
            else None
        )
        num_tokens = hidden_states.shape[0]
        sp = (
            self.gr_enabled
            and self.start_layer == 0
            and self.pp_group.is_last_rank
            and utu_sp.eligible(num_tokens, forward_batch)
        )
        kda_cp = sp and self._kda_cp_ready and utu_kda_cp.eligible(forward_batch)
        early = (
            kda_cp
            and self._sp_early_ready
            and residual is None
            and modality_id is None
            and qb_route_group is None
            and ple_batch is not None
            and ple_batch.processed_tokens == num_tokens
        )
        sp_start = 0 if early else self._sp_start_layer
        # Trained DSA runs its own full-token indexer/sparse path without utu_graph.eager/compact.
        prefill_graph = (
            utu_opt.PREFILL_GRAPH and getattr(self.config, "index_topk", None) is None
        )
        # Single-sequence forwards run as the next captured graph length (pad rows per shard).
        bucket = utu_graph.bucket(num_tokens) if early and prefill_graph else None
        try:
            for layer_id in range(self.start_layer, self.end_layer):
                if sp and layer_id == sp_start:
                    hidden_states = utu_sp.start(hidden_states, num_tokens, kda_cp=kda_cp, bucket=bucket)
                    if bucket is not None:
                        YoutuVLKDAAttention.set_cp_batch(forward_batch, self.config.short_conv_kernel_size)
                    utu_graph.set_ctx(positions, forward_batch, zero_allocator)
                    ples = [self.layers[i].ple for i in self._ple_layers] if early else []
                    for ple in ples:
                        ple.sp_batch = ple_batch
                    inputs = (hidden_states, *[utu_sp.shard(ple.embeddings(ple_batch, forward_batch)) for ple in ples])

                    def sp_region(inputs):
                        hidden_states = inputs[0]
                        for ple, emb in zip(ples, inputs[1:]):
                            ple.sp_embeddings = emb
                        for i in range(layer_id, self.end_layer):
                            hidden_states, _ = self.layers[i](
                                positions=positions,
                                hidden_states=hidden_states,
                                forward_batch=forward_batch,
                                residual=None,
                                modality_id=modality_id,
                                qb_route_group=qb_route_group,
                                ple_batch=ple_batch,
                                zero_allocator=zero_allocator,
                            )
                        utu_smfree.end_forward()
                        hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
                        return utu_sp.gather(hidden_states)

                    if (
                        prefill_graph
                        and residual is None
                        and modality_id is None
                        and qb_route_group is None
                    ):
                        hidden_states = utu_graph.run(
                            bucket or num_tokens, sp_region, inputs, variant=int(kda_cp) + int(early)
                        )
                    else:
                        hidden_states = sp_region(inputs)
                    hidden_states = utu_sp.compact(hidden_states)
                    _commit_ple_batch(ple_batch, forward_batch)
                    return hidden_states
                hidden_states, residual = self.layers[layer_id](
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    residual=residual,
                    modality_id=modality_id,
                    qb_route_group=qb_route_group,
                    ple_batch=ple_batch,
                    zero_allocator=zero_allocator,
                )
        finally:
            utu_sp.finish()

        if not self.pp_group.is_last_rank:
            hidden_states = utu_gr.materialize(hidden_states)
            return PPProxyTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        _commit_ple_batch(ple_batch, forward_batch)

        if self.gr_enabled:
            if residual is not None:
                raise RuntimeError(
                    "GatedResidual must not carry SGLang's ordinary residual tensor."
                )
            assert self.hyper_connection_mixer is not None
            hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
            return hidden_states

        assert self.norm is not None
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


# ──────────────────────────────────────────────────────────────────────────────
# 顶层多模态模型
# ──────────────────────────────────────────────────────────────────────────────


class YoutuVLMoEForConditionalGeneration(nn.Module):
    """UTU-VL-MoE-32B-A4B SGLang 推理模型。

    视觉前端由 config.vision_embedder_type 决定：native raw-patch embedder
    （HF `model.native_embedder.*` -> `native_embedder.*`）或 Qwen3-VL ViT
    （HF `model.visual.*` -> `visual.*`）；LLM 骨干为自定义 YoutuVLLMModel。
    """

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.pp_group = get_pp_group()
        self.quant_config = quant_config
        if getattr(config, "index_topk", None) is not None:
            from .youtu_dsa_runtime import _apply_index_n_heads_override

            _apply_index_n_heads_override(config)
        self.config = config

        self.vision_embedder_type = getattr(
            config, "vision_embedder_type", "native_embedder"
        )
        self.visual = None
        self.native_embedder = None
        if self.vision_embedder_type == "qwen3_vit":
            # Training disables DeepStack; build the tower without its mergers.
            config.vision_config.deepstack_visual_indexes = []
            self.visual = Qwen3VLMoeVisionModel(
                config.vision_config,
                quant_config=None,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                prefix=add_prefix("model.visual", prefix),
                use_data_parallel=False,
            )
        elif self.vision_embedder_type != "native_embedder":
            raise RuntimeError(
                "vision_embedder_type must be native_embedder or qwen3_vit, "
                f"got {self.vision_embedder_type!r}."
            )
        else:
            self.native_embedder = self._build_native_embedder(config)

        self.model = YoutuVLLMModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model.language_model", prefix),
        )

        if self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
        else:
            self.lm_head = nn.Identity()  # 占位，PP 中间 rank 不用

        # utu 始终启用 MRoPE：rope_parameters 含 mrope_section（sglang 框架据此
        # 自动计算 forward_batch.mrope_positions）。
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        self.is_mrope_enabled = "mrope_section" in rope_parameters

        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    @staticmethod
    def _build_native_embedder(config) -> NativeVisualEmbedder:
        return NativeVisualEmbedder(
            patch_size=config.native_embedder_patch_size,
            hidden_size=config.hidden_size,
            pos_emb_size=config.native_embedder_pos_emb_size,
            init_std=config.native_embedder_init_std,
            dtype=torch.bfloat16,
            position_encoding_type=config.native_embedder_position_encoding_type,
            use_fine_patch=config.native_embedder_use_fine_patch,
            sub_dim=config.native_embedder_sub_dim,
            mm_embed_dim=config.native_embedder_mm_embed_dim,
            conv_kernel_sizes=config.native_embedder_conv_kernel_sizes,
            mlp_ratio=config.native_embedder_mlp_ratio,
            rope_theta=config.native_embedder_rope_theta,
            rms_norm_eps=config.native_embedder_rms_norm_eps,
            use_pre_conv=config.native_embedder_use_pre_conv,
            pre_conv_kernel_size=config.native_embedder_pre_conv_kernel_size,
            use_coarse_pos_emb=config.native_embedder_use_coarse_pos_emb,
            coarse_pos_emb_size=config.native_embedder_coarse_pos_emb_size,
        )

    # ── PP 层范围 ──────────────────────────────────────────────────────────────
    @property
    def start_layer(self) -> int:
        return getattr(self.model, "start_layer", 0)

    @property
    def end_layer(self) -> int:
        return getattr(self.model, "end_layer", self.config.num_hidden_layers)

    # ── 多模态 embedding 入口（供 general_mm_embed_routine 调用）──────────────
    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
        return self._get_visual_feature(items, image_grid_thw)

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)
        return self._get_visual_feature(items, video_grid_thw)

    def _get_visual_feature(
        self,
        items: List[MultimodalDataItem],
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Materialize image/video inputs using SGLang's IPC-safe path.

        The old direct ``torch.cat(item.feature)`` implementation worked only
        when every tokenizer-side tensor was already materialized on the model
        GPU.  In normal multi-process SGLang serving an item may instead carry
        a CUDA-IPC proxy, and individual images can have different token
        lengths.  Mirror Qwen3-VL's standard materialization logic so each
        TP rank acknowledges/reconstructs IPC features correctly and copies
        all items directly into one correctly typed device buffer.
        """

        if grid_thw.dim() != 2:
            raise ValueError(
                "Expected image/video grid_thw to have shape [items, 3], got "
                f"{tuple(grid_thw.shape)}."
            )
        frontend = self.visual if self.visual is not None else self.native_embedder
        frontend_param = next(frontend.parameters())
        device = frontend_param.device
        device_index = device.index
        if device.type == "cuda" and device_index is None:
            device_index = torch.cuda.current_device()
        consumer_count = max(get_parallel().tp_size, 1)

        features = []
        for item in items:
            if device.type == "cuda":
                item.reconstruct(device_index, ipc_consumer_count=consumer_count)
            features.append(item.feature)
        pixel_values = materialize_multimodal_features(
            features,
            device=device,
            dtype=frontend_param.dtype,
        )
        if pixel_values.dim() != 2:
            raise ValueError(
                "Expected packed vision pixel_values to be rank-2, got "
                f"{tuple(pixel_values.shape)}."
            )
        if self.visual is not None:
            return self.visual(pixel_values, grid_thw=grid_thw.to(device=device))
        pixel_positions = torch.cat(
            [item.pixel_position_ids for item in items], dim=0
        ).to(device=device, dtype=torch.long)
        fine_grid_thw = torch.cat(
            [item.pixel_fine_grid_thw for item in items], dim=0
        ).to(device=device, dtype=torch.long)
        coarse_grid_thw = grid_thw.to(device=device, dtype=torch.long)
        return self.native_embedder(
            pixel_values=pixel_values,
            pixel_position_ids=pixel_positions,
            image_grid_thw=coarse_grid_thw,
            pixel_fine_grid_thw=fine_grid_thw,
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def pad_input_ids(self, input_ids: List[int], mm_inputs):
        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        return pattern.pad_input_tokens(input_ids, mm_inputs)


    def build_decoder_modality_id(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """Build flattened token-level modality ids for shared experts.

        0=text, 1=vision placeholder, -1=padding.  SGLang has already replaced
        placeholder token embeddings before calling the language model, but the
        original input_ids are still aligned with the flattened hidden states.
        """
        if not (
            getattr(self.config, "enable_multimodal_shared_experts", False)
            or getattr(self.config, "moe_router_modality_aware_expert_bias", False)
            or (
                bool(getattr(self.config, "ple_layer_ids", []))
                and getattr(
                    self.config, "ple_multimodal_policy", "qwen_pad_value"
                )
                == "deepseek_boundary"
            )
        ):
            return None
        modality_id = torch.zeros_like(input_ids, dtype=torch.int8, device=input_ids.device)
        vision_mask = input_ids == int(self.config.image_token_id)
        if getattr(self.config, "video_token_id", None) is not None:
            vision_mask = vision_mask | (input_ids == int(self.config.video_token_id))

        # After pad_input_ids(), SGLang may replace image/video placeholder IDs
        # with per-item pad_value sentinels.  Use the still-aligned mm_items
        # metadata to keep modality ids correct for prefills with images.
        mm_inputs = getattr(getattr(self, "_current_forward_batch", None), "mm_inputs", None)
        if mm_inputs is not None:
            for mm_input in mm_inputs:
                if mm_input is None:
                    continue
                for item in getattr(mm_input, "mm_items", []) or []:
                    if item.modality in (Modality.IMAGE, Modality.VIDEO):
                        # pad_input_ids replaces placeholder spans with per-item
                        # pad_value sentinels before batching.  Match those
                        # sentinels in the flattened batch to recover vision
                        # token modality without relying on per-request offsets.
                        if getattr(item, "pad_value", None) is not None:
                            vision_mask = vision_mask | (input_ids == int(item.pad_value))

        modality_id = torch.where(
            vision_mask,
            torch.full_like(modality_id, 1),
            modality_id,
        )
        return modality_id.contiguous()

    def build_qb_route_group(
        self,
        input_ids: torch.Tensor,
        token_modality_id: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Build flattened Megatron-style token-level text/vision QB flags."""
        if not getattr(self.config, "moe_router_modality_aware_expert_bias", False):
            return None
        if token_modality_id is None:
            token_modality_id = self.build_decoder_modality_id(input_ids)
        return (token_modality_id.reshape(-1) == 1).to(
            device=input_ids.device, dtype=torch.bool
        )

    # ── 前向 ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if getattr(self.config, "index_topk", None) is not None and forward_batch.forward_mode.is_extend():
            utu_dsa_policy.prepare(forward_batch)
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions

        self._current_forward_batch = forward_batch
        try:
            if utu_opt.TEXT_ONLY and (
                forward_batch.forward_mode.is_decode_or_idle()
                or not forward_batch.contains_mm_inputs()
            ):
                # Text-only batch decided on the host: no per-step modality
                # tensors, and every modality-aware branch takes its text path.
                decoder_modality_id = None
                qb_route_group = None
            else:
                decoder_modality_id = self.build_decoder_modality_id(input_ids)
                qb_route_group = self.build_qb_route_group(
                    input_ids, decoder_modality_id
                )
            self.model._current_qb_route_group = qb_route_group
        finally:
            self._current_forward_batch = None

        try:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
                pp_proxy_tensors=pp_proxy_tensors,
                modality_id=decoder_modality_id,
            )
        finally:
            self.model._current_qb_route_group = None

        if self.pp_group.is_last_rank:
            if not get_embedding:
                return self.logits_processor(
                    input_ids, hidden_states, self.lm_head, forward_batch, None
                )
        return hidden_states

    # ── 权重加载（参考 qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration.load_weights）
    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("gate_up_proj", "up_proj", 1),
            ("gate_up_proj", "gate_proj", 0),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )

        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale",
            "_weight_scale",
            ".input_scale",
            "_input_scale",
        )

        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        # qb_beta may be a 1-D or [2, E] FP32 persistent buffer.
        params_dict.update(buffers_dict)
        expected_gr_params = {
            key
            for key in params_dict
            if (
                ".attn_hyper_connection." in key
                or ".mlp_hyper_connection." in key
                or ".hyper_connection_mixer." in key
            )
        }
        if getattr(self.config, "gr_enabled", False) and not expected_gr_params:
            raise RuntimeError(
                "gr_enabled=true but the SGLang model has no "
                "GatedResidual parameters. Check the external adapter/config "
                "pair before loading checkpoint weights."
            )
        loaded_gr_params = set()

        for weight_item in weights:
            name, loaded_weight = weight_item[:2]
            load_kwargs = weight_item[2] if len(weight_item) > 2 else {}
            # HF 命名 model.language_model.* -> sglang model.*
            name = name.replace(r"model.language_model.", r"model.")
            name = name.replace(r"model.native_embedder.", r"native_embedder.")
            # The formal 32B-A4B checkpoint has no MTP module.  Silently
            # ignoring an MTP tensor would make a structurally incompatible
            # checkpoint appear to load successfully, so reject it here even
            # when this adapter is called without the shell preflight.
            if ".mtp" in name or name.startswith("mtp"):
                raise ValueError(
                    "UTU-VL-MoE-32B-A4B does not support MTP checkpoint "
                    f"weights; found {name}."
                )
            # Ignore only the known obsolete non-model tensor.
            if "softmax_offset" in name:
                continue
            if "deepstack_merger_list" in name:
                continue

            layer_id = get_layer_id(name)
            if (
                "visual" not in name
                and layer_id is not None
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue

            # GR tensors are architecture-defining but do not live below
            # ``self_attn``. The previous loader only fail-fast'ed unknown
            # attention names, so a spelling/prefix mismatch here could be
            # silently skipped and leave random residual transport weights.
            # Load these direct state-dict names explicitly and require the
            # complete expected set once all shards have been consumed.
            is_gr_weight = (
                ".attn_hyper_connection." in name
                or ".mlp_hyper_connection." in name
                or ".hyper_connection_mixer." in name
            )
            if is_gr_weight:
                if name not in expected_gr_params:
                    raise KeyError(
                        "Unrecognized UTU GatedResidual checkpoint weight: "
                        f"{name}. Expected a key in the SGLang GR skeleton."
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, **load_kwargs)
                loaded_gr_params.add(name)
                continue

            used = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # 跳过 expert 的 stacked（由 expert_params_mapping 处理）
                if "mlp.experts" in name:
                    continue
                if "visual" in name or "native_embedder" in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(ignore_suffixes) and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                used = True
                break

            if used:
                continue

            is_expert_weight = False
            for mapping in expert_params_mapping:
                # shared_experts weights are handled by stacked/fallthrough paths,
                # not by routed expert mapping.
                if "shared_experts" in name:
                    continue
                param_name, weight_name, expert_id, shard_id = mapping
                if weight_name not in name:
                    continue
                if "visual" in name or "native_embedder" in name:
                    continue
                is_expert_weight = True
                name_mapped = name.replace(weight_name, param_name)
                if (
                    name_mapped.endswith(ignore_suffixes)
                    and name_mapped not in params_dict
                ):
                    continue
                if name_mapped not in params_dict:
                    continue
                param = params_dict[name_mapped]
                weight_loader = param.weight_loader
                weight_loader(
                    param,
                    loaded_weight,
                    name_mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
                name = name_mapped
                used = True
                break

            if used:
                continue

            if is_expert_weight:
                # expert 权重但不属于本 rank，跳过
                continue

            # 视觉权重对齐 sglang VisionAttention 命名
            if "visual" in name:
                name = name.replace(r"attn.qkv.", r"attn.qkv_proj.")
                name = name.replace(r"model.visual.", r"visual.")
            # 顶层 visual.* 已含 visual 前缀（sglang 模块即 self.visual）
            if name.startswith("model.visual."):
                name = name.replace(r"model.visual.", r"visual.")

            if name.endswith(ignore_suffixes) and name not in params_dict:
                continue

            if name in params_dict:
                param = params_dict[name]
                if "indexer." in name:
                    from .youtu_dsa_runtime import _slice_indexer_loaded_weight

                    loaded_weight = _slice_indexer_loaded_weight(name, param, loaded_weight)
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, **load_kwargs)
            else:
                # A final converted artifact is architecture-specific: every
                # non-ignored tensor must reach the matching SGLang module.
                # The older loader only failed for attention names, allowing
                # a typo in GR/MMOE/vision prefixes to leave random weights in
                # service while silently continuing. Optional quantization
                # suffixes and obsolete DeepStack tensors have already been
                # skipped above, so anything reaching here is a genuine
                # conversion/adapter mismatch.
                raise KeyError(
                    "Unrecognized UTU converted checkpoint weight after "
                    f"SGLang name mapping: {name}"
                )

        missing_gr_params = sorted(expected_gr_params - loaded_gr_params)
        if missing_gr_params:
            preview = ", ".join(missing_gr_params[:8])
            suffix = " ..." if len(missing_gr_params) > 8 else ""
            raise RuntimeError(
                "Converted checkpoint is missing "
                f"{len(missing_gr_params)} required GatedResidual tensor(s): "
                f"{preview}{suffix}"
            )

        # DefaultModelLoader invokes model.load_weights() directly and does not
        # call the loader-only _post_load_weights hook afterwards. Materialize
        # the MLA absorbed K/V views before CUDA-graph capture, otherwise every
        # full-attention layer reaches DeepseekMLAForwardMixin with w_kc=None.
        self.post_load_weights()

    def post_load_weights(self):
        """Materialize MLA's absorbed-K/V matrices after checkpoint loading.

        ``DeepseekMLAForwardMixin`` attends over the cached KV latent and uses
        these views instead of expanding ``kv_b_proj`` for every token.  Keep
        the same derivation used by Kimi K3, but run it only on the pattern's
        full-attention MLA layers.
        """

        for layer_id in range(self.model.start_layer, self.model.end_layer):
            if _is_kda_layer(self.config, layer_id):
                continue
            self_attn = self.model.layers[layer_id].self_attn
            if not isinstance(self_attn, YoutuVLMLAAttention):
                continue
            w_kc, w_vc = self_attn.kv_b_proj.weight.unflatten(
                0,
                (-1, self_attn.qk_nope_head_dim + self_attn.v_head_dim),
            ).split([self_attn.qk_nope_head_dim, self_attn.v_head_dim], dim=1)
            self_attn.w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
            self_attn.w_vc = w_vc.contiguous().transpose(1, 2)
            if hasattr(self_attn.kv_b_proj, "weight_scale"):
                self_attn.w_scale = self_attn.kv_b_proj.weight_scale

        fused_kda_layers = 0
        for layer_id in range(self.model.start_layer, self.model.end_layer):
            self_attn = self.model.layers[layer_id].self_attn
            if isinstance(self_attn, YoutuVLKDAAttention):
                if utu_opt.KDA_FUSED_PROJ:
                    self_attn.fuse_input_projections()
                if utu_opt.FUSED_KDA_DECODE:
                    self_attn.prepare_fused_decode()
                    fused_kda_layers += int(self_attn._kda_fused_decode_ready)
            if utu_opt.MLA_FUSED_A and isinstance(self_attn, YoutuVLMLAAttention):
                self_attn.fuse_latent_projections()
                if utu_opt.MLA_PROJ:
                    self_attn.prepare_decode_proj()
        if utu_opt.KDA_SPLIT and fused_kda_layers:
            utu_kda.install()
        if utu_opt.KDA_CP and self.model.start_layer == 0:
            layers = self.model.layers
            early = utu_opt.SP_EARLY and self.model.gr_enabled and all(
                layers[i].ple.hidden_size & (layers[i].ple.hidden_size - 1) == 0
                and layers[i].ple.conv_channels == layers[i].ple.hc_hidden_size
                and layers[i].ple.short_conv_state_len
                == (layers[i].ple.conv_kernel_size - 1) * layers[i].ple.short_conv_dilation
                for i in self.model._ple_layers
            )
            first = 0 if early else self.model._sp_start_layer
            sp_kda = [
                layers[i].self_attn
                for i in range(first, self.model.end_layer)
                if isinstance(layers[i].self_attn, YoutuVLKDAAttention)
            ]
            nbytes = [m.prepare_cp() for m in sp_kda]
            self.model._kda_cp_ready = bool(sp_kda) and all(nbytes)
            dense = [layers[i].mlp for i in range(first, self.model._sp_start_layer) if isinstance(layers[i].mlp, YoutuVLMLP)]
            nbytes += [m.prepare_cp() for m in dense]
            self.model._sp_early_ready = early and self.model._kda_cp_ready
            torch.cuda.empty_cache()
            logger.info("UTU KDA CP: ready=%d sp_early=%d, %d KDA layers' full-head weights + %d dense MLPs (%.2f GB)",
                        int(self.model._kda_cp_ready), int(self.model._sp_early_ready), len(sp_kda), len(dense),
                        sum(nbytes) / 2**30)
        if utu_opt.MLA_SP:
            mla = [
                layer.self_attn
                for layer in self.model.layers[self.model.start_layer : self.model.end_layer]
                if isinstance(layer.self_attn, YoutuVLMLAAttention)
            ]
            nbytes = [m.prepare_sp() for m in mla]
            torch.cuda.empty_cache()
            logger.info("UTU MLA SP: %d / %d MLA layers with shard-side weights (%.2f GB)",
                        sum(bool(b) for b in nbytes), len(mla), sum(nbytes) / 2**30)

        if utu_opt.FUSED_QB:
            # The router GEMM runs in fp32; holding the (bf16-valued) weight in
            # fp32 removes a 1 MB cast per MoE layer per step.
            for module in self.modules():
                if not isinstance(module, YoutuVLGate):
                    continue
                if utu_opt.FUSED_ROUTER:
                    # The checkpoint router weight is bf16, so this copy is exact.
                    module.weight_bf16 = module.weight.data.to(torch.bfloat16).contiguous()
                if module.weight.dtype != torch.float32:
                    module.weight.data = module.weight.data.float()
        fused_gr_modules = 0
        if utu_opt.FUSED_GR:
            for module in self.modules():
                if isinstance(module, utu_gr.FusedGatedResidual):
                    fused_gr_modules += int(module.prepare_fused())
                    module.fuse_norm = utu_opt.GR_FUSE_NORM
                    module.tiled = utu_opt.GR_PREFILL
        gemv_linears = 0
        if utu_opt.DECODE_GEMV:
            for layer_id in range(self.model.start_layer, self.model.end_layer):
                gemv_linears += utu_linear.install(self.model.layers[layer_id])
        if utu_opt.MEGAMOE_EPLB:
            from sglang.srt.distributed import get_tp_group

            from . import utu_megamoe

            tp = get_tp_group()
            experts = [
                self.model.layers[i].mlp.experts
                for i in range(self.model.start_layer, self.model.end_layer)
                if isinstance(self.model.layers[i].mlp, YoutuVLMoE) and self.model.layers[i].mlp.supports_megamoe()
                and not hasattr(self.model.layers[i].mlp.experts, "_utu_peers")
            ]
            if experts:
                assert all(m.moe_ep_rank == tp.rank_in_group for m in experts)
                nbytes = utu_megamoe.share_expert_weights(experts, tp.device_group.group_name, tp.rank_in_group)
                logger.info("UTU MegaMoE EPLB: %d layers' routed experts in symmetric memory (%.2f GB)",
                            len(experts), nbytes / 2**30)
        routed_situ = utu_opt.patch_routed_situ()
        kda_nosync = utu_opt.patch_kda_extend_sync()
        kda_scan = utu_opt.KDA_SCAN and utu_kda_scan.patch()
        kda_prep = utu_opt.KDA_PREP and utu_kda_prep.patch()
        logger.info(
            "UTU opt: %s routed_situ_patched=%d kda_nosync_patched=%d kda_scan_patched=%d kda_prep_patched=%d "
            "fused_kda_layers=%d fused_gr_modules=%d gemv_linears=%d",
            utu_opt.describe(),
            int(routed_situ),
            int(kda_nosync),
            int(kda_scan),
            int(kda_prep),
            fused_kda_layers,
            fused_gr_modules,
            gemv_linears,
        )



EntryClass = YoutuVLMoEForConditionalGeneration
