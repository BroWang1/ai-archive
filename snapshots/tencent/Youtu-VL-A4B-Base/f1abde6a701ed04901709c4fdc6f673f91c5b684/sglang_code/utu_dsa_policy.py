# SPDX-License-Identifier: Apache-2.0
"""Dense prefill below ``UTU_OPT_DSA_MIN_CONTEXT`` prompt tokens for the trained DSA indexer.

The route is decided once per extend batch from the original prompt lengths, so
every chunk of a request takes the same route. Index keys are written on both
routes, so decode stays sparse. ``0`` keeps sparse prefill above ``index_topk``.
"""
import os

MIN_CONTEXT = int(os.environ.get("UTU_OPT_DSA_MIN_CONTEXT", "0"))
if MIN_CONTEXT < 0:
    raise ValueError("UTU_OPT_DSA_MIN_CONTEXT must be nonnegative")


def prepare(forward_batch) -> None:
    if MIN_CONTEXT == 0:
        forward_batch.utu_dsa_sparse_prefill = True
        return
    lengths = getattr(forward_batch, "orig_seq_lens", None)
    if lengths is None or lengths.numel() == 0:
        forward_batch.utu_dsa_sparse_prefill = True
        return
    forward_batch.utu_dsa_sparse_prefill = int(lengths.max()) >= MIN_CONTEXT
