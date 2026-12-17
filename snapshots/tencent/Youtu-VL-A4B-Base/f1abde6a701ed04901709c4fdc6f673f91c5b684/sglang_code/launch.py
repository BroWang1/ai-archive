# coding=utf-8
"""SGLang launch entry point for Youtu-VL-A4B-Base.

为什么不用 ``python -m sglang.launch_server`` 直接启动？
  ``YoutuVLMoEConfig.text_config`` 属性返回 ``self``（vLLM 兼容别名）。
  sglang 的 ``normalize_rope_scaling_compat``（hf_transformers_patches._patch）会递归
  遍历 ``text_config`` 等子配置，遇到 ``text_config is self`` 会无限递归 →
  ``RecursionError``。该函数在 ``ServerArgs.__init__ → ModelConfig → get_hf_text_config``
  阶段就被调用，**早于**外部 package 扫描（即早于 ``youtu_vl_moe.py`` 被 import），
  所以不能靠模型模块里的 monkeypatch 修复。

  本入口在 sglang 任何 config 加载之前，把 ``normalize_rope_scaling_compat`` 替换为
  带 ``visited`` 防环的等价实现（对其它模型行为不变），然后再走标准的
  ``prepare_server_args → run_server`` 流程。

用法（由 serve_youtu_vl_moe_sglang.sh 调用）：
  python -m <adapter_pkg>.launch --model-path <MODEL_PATH> --tp-size 8 ...
"""

import json
import os
import sys
from pathlib import Path


# SGLang 0.5.20 eagerly scans every bundled model and multimodal processor.
# Several unrelated bundled modules still import Transformers' pre-5.17 rotary
# names (Qwen2_5_VisionRotaryEmbedding / PixtralRotaryEmbedding). Transformers
# 5.17.0 renamed those APIs, so the scan emits a large warning traceback once
# per TP rank even though UTU-VL uses its own Qwen3-VL-based processor. Do not
# alias the new classes to the old names: their constructors and forward APIs
# changed, so that would register broken Moss/Pixtral/MiMo implementations.
# Instead, skip exactly those unrelated modules before SGLang builds its
# registry; YoutuVLImageProcessor remains registered from this external package.
_TF517_INCOMPATIBLE_MODEL_MODULES = (
    "lightonocr",
    "mimo_v2",
    "mimo_v2_nextn",
    "mimo_vl",
    "moss_vl",
    "pixtral",
)
_TF517_INCOMPATIBLE_PROCESSOR_MODULES = (
    "inkling",
    "lightonocr",
    "mimo_audio",
    "mimo_v2",
    "mimo_v2_asr",
    "moss_vl",
    "pixtral",
)


def _append_csv_env(name: str, values: tuple[str, ...]) -> None:
    current = [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]
    current.extend(value for value in values if value not in current)
    os.environ[name] = ",".join(current)


def _needs_transformers_517_registry_compat() -> bool:
    try:
        from transformers.models.pixtral import modeling_pixtral
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl
    except Exception:
        return False
    return (
        not hasattr(modeling_qwen2_5_vl, "Qwen2_5_VisionRotaryEmbedding")
        or not hasattr(modeling_pixtral, "PixtralRotaryEmbedding")
    )


_TF517_REGISTRY_COMPAT = _needs_transformers_517_registry_compat()
if _TF517_REGISTRY_COMPAT:
    # ModelRegistry honors this environment variable while it scans built-in
    # model modules. Set it before importing any SGLang module that can load
    # the registry, so forked scheduler workers inherit the same filter.
    _append_csv_env("SGLANG_DISABLED_MODEL_ARCHS", _TF517_INCOMPATIBLE_MODEL_MODULES)

# KDA prefill state recurrence (chunk_gated_delta_rule_fwd_h): the default
# BV=32 gives only V/BV * H = 16 CTAs at 4 local heads, each walking every
# 64-token chunk serially.  BV=16 with a 5-stage pipeline is 1.8x faster at a
# 16K chunk and bitwise identical.  SGLang reads these
# at import time, so they must be set before any SGLang import.
if os.environ.get("UTU_OPT_KDA_PREFILL_H", os.environ.get("UTU_OPT", "1")).strip().lower() not in (
    "0", "false", "off", ""
):
    for _key, _value in (
        ("SGLANG_GDN_CHUNK_H_BV", "16"),
        ("SGLANG_GDN_CHUNK_H_NUM_WARPS", "4"),
        ("SGLANG_GDN_CHUNK_H_NUM_STAGES", "5"),
    ):
        os.environ.setdefault(_key, _value)

from sglang.srt.utils.hf_transformers import common as _common
from sglang.srt.utils import hf_transformers_patches as _patches
from .ar_pdl import apply_ar_early_pdl_patch
from .utu_argmax import apply_argmax_patch
from .kda_decode import apply_kda_fused_decode_h4_patch
from .linear_attn_registry import apply_linear_attn_registration

_SUB_ATTRS = (
    "text_config",
    "llm_config",
    "language_config",
    "vision_config",
    "thinker_config",
)


def _safe_normalize(config) -> None:
    visited = set()

    def _patch(cfg):
        cid = id(cfg)
        if cid in visited:
            return
        visited.add(cid)
        rs = getattr(cfg, "rope_scaling", None)
        if isinstance(rs, dict) and "rope_type" in rs and "type" not in rs:
            rs["type"] = rs["rope_type"]
        for attr in _SUB_ATTRS:
            try:
                sub = getattr(cfg, attr, None)
            except Exception:
                sub = None
            if sub is not None and sub is not cfg:
                _patch(sub)

    _patch(config)


def apply_compat_patch() -> None:
    """把 sglang 的 normalize_rope_scaling_compat 替换为防环版本（幂等）。"""
    _patches.normalize_rope_scaling_compat = _safe_normalize
    _common.normalize_rope_scaling_compat = _safe_normalize


def apply_transformers_517_processor_compat() -> None:
    """Skip unrelated SGLang processors that require removed Transformers APIs.

    Keep SGLang's original processor registration and exception handling. Only
    filter its ``pkgutil.iter_modules`` input for the built-in processor
    package; forked scheduler/tokenizer workers inherit the same module hook.
    """

    if not _TF517_REGISTRY_COMPAT:
        return

    from sglang.srt.managers import multimodal_processor as mm_processor

    if getattr(mm_processor, "_youtu_transformers_517_compat", False):
        return

    original_iter_modules = mm_processor.pkgutil.iter_modules

    def iter_modules_compat(path=None, prefix=""):
        for module_info in original_iter_modules(path, prefix):
            name = module_info.name
            if (
                prefix == "sglang.srt.multimodal.processors."
                and name.rsplit(".", 1)[-1] in _TF517_INCOMPATIBLE_PROCESSOR_MODULES
            ):
                continue
            yield module_info

    mm_processor.pkgutil.iter_modules = iter_modules_compat
    mm_processor._youtu_transformers_517_compat = True
    print(
        "[UTU] Transformers 5.17 compatibility: skipped unrelated SGLang "
        "Moss/Pixtral/MiMo processor modules.",
        flush=True,
    )


def validate_supported_parallelism(server_args) -> None:
    """Reject unsupported distributed modes before model loading.

    The adapter supports the validated single-node TP/EP serving topology. It
    does not partition decoder layers across pipeline stages, and its custom
    KDA/MLA/GR execution does not implement the token sharding and cache
    exchanges needed by SGLang DP-attention or context-parallel modes. Fail
    early rather than starting a server with mismatched collectives/cache
    geometry.
    """

    if server_args.pp_size != 1:
        raise ValueError(
            "Youtu-VL-A4B-Base SGLang adapter does not support pipeline "
            f"parallelism; require --pp-size 1, got --pp-size {server_args.pp_size}."
        )
    if bool(getattr(server_args, "enable_dp_attention", False)):
        raise ValueError(
            "Youtu-VL-A4B-Base SGLang adapter does not support "
            "--enable-dp-attention. Use the validated plain TP/EP topology."
        )
    if int(getattr(server_args, "attn_cp_size", 1)) != 1:
        raise ValueError(
            "Youtu-VL-A4B-Base SGLang adapter does not support attention context "
            "parallelism; require --attn-cp-size 1."
        )
    if int(getattr(server_args, "dcp_size", 1)) != 1:
        raise ValueError(
            "Youtu-VL-A4B-Base SGLang adapter does not support decode context "
            "parallelism; require --dcp-size 1."
        )
    if bool(
        getattr(server_args, "enable_prefill_cp", False)
        or getattr(server_args, "enable_prefill_context_parallel", False)
    ):
        raise ValueError(
            "Youtu-VL-A4B-Base SGLang adapter does not support prefill context "
            "parallelism. Disable --enable-prefill-cp."
        )

    # UTU PLE side states are attached to the ordinary HybridReqToTokenPool.
    # SGLang's unified-memory pool has no slot-state side-pool implementation,
    # while PD transfer currently does not include these PLE states in its
    # handshake. Refuse them explicitly rather than allowing history/conv
    # state to disappear between requests or workers.
    config_path = Path(server_args.model_path) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("ple_layer_ids", []):
        if bool(getattr(server_args, "enable_unified_memory", False)):
            raise ValueError(
                "UTU PLE does not support SGLang --enable-unified-memory because "
                "its short-conv and n-gram side states require HybridReqToTokenPool."
            )
        if getattr(server_args, "disaggregation_mode", "null") != "null":
            raise ValueError(
                "UTU PLE does not yet support PD disaggregation: PLE side states "
                "are not part of the prefill/decode transfer protocol."
            )


def apply_native_mrope_patch() -> None:
    """可选：强制 MRotaryEmbedding 走 forward_native（PyTorch 参考实现）而非 triton kernel。

    默认使用 SGLang Triton MRoPE kernel（不在运行时替换 MRoPE 实现）。当 MLA
    显式改为 mRoPE 时，其半维 positional subspace 为 rotary_dim=64，对应
    mrope_section=[24,20,20]；正式训练默认 MLA noPE，VLM 级 MRoPE 也由
    config.json 中的 [24,20,20] 定义。相关实现已在 youtu_vl_moe.py 的
    get_rope(...) 中与训练侧语义对齐。

    仅当显式设 UTU_NATIVE_MROPE=1 时才用 PyTorch native 实现（用于对照排查）。
    """
    import os as _os
    if _os.environ.get("UTU_NATIVE_MROPE", "0") != "1":
        print("[UTU] native MRoPE patch NOT applied (default: SGLang Triton kernel).", flush=True)
        return
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    def _forward_cuda_native(self, positions, query, key, fused_set_kv_buffer_arg=None):
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    MRotaryEmbedding.forward_cuda = _forward_cuda_native
    print("[UTU] native MRoPE patch applied (triton kernel disabled, matches HF/MG).", flush=True)



# import 本模块即施加补丁（早于任何 ServerArgs/config 加载）
apply_compat_patch()
apply_transformers_517_processor_compat()
apply_native_mrope_patch()
apply_kda_fused_decode_h4_patch()
apply_ar_early_pdl_patch()
apply_argmax_patch()
# KDA state cache and MLA KV-cache geometry are selected while ServerArgs
# creates ModelConfig, earlier than SGLANG_EXTERNAL_MODEL_PACKAGE discovery.
apply_linear_attn_registration()


if __name__ == "__main__":
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.launch_server import run_server

    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    validate_supported_parallelism(server_args)
    run_server(server_args)
