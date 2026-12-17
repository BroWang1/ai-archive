"""Shared inference-time K3-style Quantile Balancing router helpers.

Megatron's Quantile Balancing (QB) deliberately separates expert selection
from routed-expert weighting:

* select Top-K in sigmoid-score space after adding ``qb_beta``;
* retain the original router score function (sigmoid for UTU-VL) when
  calculating the weights of those selected experts.

``route_group_mask`` follows Megatron's canonical token-level router modality:
false selects the text ``qb_beta`` row and true selects the image/video
placeholder vision row. Ordinary text and decode tokens use the text row.

The HF remote-code model and the SGLang external model import this module so
the two serving paths cannot silently diverge on QB Top-K semantics.
"""

from __future__ import annotations

from typing import Optional

import torch


def select_modality_aware_qb_beta(
    qb_beta: torch.Tensor,
    *,
    num_tokens: int,
    device: torch.device,
    route_group_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return a global ``[E]`` or token-aligned ``[T, E]`` QB beta tensor.

    Megatron stores one persistent vector for normal routing, or two rows when
    ``--moe-router-modality-aware-expert-bias`` is enabled. The ordinary
    layout is ``[text, vision]``. Generation decode calls without image/video
    placeholders are text by definition.
    """

    qb_beta = qb_beta.float()
    if qb_beta.dim() == 1:
        return qb_beta
    if qb_beta.dim() != 2 or qb_beta.shape[0] != 2:
        raise ValueError(
            "qb_beta must have shape [num_experts] or [2, num_experts], got "
            f"{tuple(qb_beta.shape)}"
        )
    if route_group_mask is None:
        return qb_beta[0].unsqueeze(0)

    route_group_mask = route_group_mask.reshape(-1).to(
        device=device, dtype=torch.bool
    )
    if route_group_mask.shape[0] != num_tokens:
        raise ValueError(
            "route_group_mask must align with router tokens, got "
            f"{tuple(route_group_mask.shape)} for {num_tokens} tokens"
        )
    bias_row = route_group_mask.long()
    return qb_beta.index_select(0, bias_row)


def select_quantile_topk(
    router_scores: torch.Tensor,
    qb_beta: torch.Tensor,
    top_k: int,
    *,
    route_group_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select K3-style QB Top-K experts for inference.

    Training additionally retrieves the ``(k+1)``-th adjusted score as the QB
    cutoff used to update the next-step bias. Inference neither computes that
    cutoff nor updates ``qb_beta``, so it selects exactly ``top_k`` experts.
    Callers must gather combination weights from their unmodified router
    scores.
    """

    if router_scores.dim() != 2:
        raise ValueError(
            "router_scores must be [tokens, experts], got "
            f"{tuple(router_scores.shape)}"
        )
    num_tokens, num_experts = router_scores.shape
    if top_k <= 0 or top_k >= num_experts:
        raise ValueError(
            "QB requires 0 < top_k < num_experts, got "
            f"top_k={top_k}, num_experts={num_experts}"
        )

    beta_for_routing = select_modality_aware_qb_beta(
        qb_beta,
        num_tokens=num_tokens,
        device=router_scores.device,
        route_group_mask=route_group_mask,
    )
    adjusted_scores = router_scores.detach().float() + beta_for_routing
    return torch.topk(adjusted_scores, k=top_k, dim=-1).indices
