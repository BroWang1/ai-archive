# SPDX-License-Identifier: Apache-2.0
"""Modality-selected SiTU shared experts with device-side grouped GEMM routing."""
import torch

from . import utu_moe, utu_opt


def forward(hidden_states, modality_id, w13, w2, beta, linear_beta):
    """Run exactly one of the two shared experts per real token; padding is zero.

    The fixed-size expert IDs and packing buffers keep changing modality masks
    compatible with CUDA replay, without nonzero() or a device-to-host count.
    """
    modality_id = modality_id.reshape(-1)
    if modality_id.numel() != hidden_states.shape[0]:
        raise ValueError("Shared-expert modality/token mismatch")
    ids = torch.where((modality_id == 0) | (modality_id == 1), modality_id, 2)
    ids = ids.to(torch.int32).unsqueeze(1).contiguous()
    weights = torch.ones(ids.shape, dtype=torch.float32, device=hidden_states.device)
    partial = utu_moe.prefill_moe(
        hidden_states,
        weights,
        ids,
        w13,
        w2,
        0,
        beta,
        linear_beta,
        1.0,
        activation_fn=lambda raw: utu_opt.situ_and_mul(raw, beta, linear_beta),
    )
    return partial.combine()
