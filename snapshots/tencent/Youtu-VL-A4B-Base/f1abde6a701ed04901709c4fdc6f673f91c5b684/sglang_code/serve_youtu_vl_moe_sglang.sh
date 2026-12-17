#!/usr/bin/env bash
# Launch an SGLang server for Youtu-VL-A4B-Base.
#
# Usage:
#   MODEL_PATH=/path/to/Youtu-VL-A4B-Base bash serve_youtu_vl_moe_sglang.sh
#   MODEL_PATH=/path/to/Youtu-VL-A4B-Base TP_SIZE=8 EP_SIZE=8 DP_SIZE=1 bash serve_youtu_vl_moe_sglang.sh
#   bash serve_youtu_vl_moe_sglang.sh --model-path /path --port 8000 --tp-size 2 --ep-size 2 --dp-size 4
#
# Supports both environment variables and CLI flags (CLI takes precedence).
# Defaults: TP_SIZE=2, EP_SIZE=2, DP_SIZE=4 (8 GPUs total, 4 replicas).

set -euo pipefail

DEFAULT_TP_SIZE="${TP_SIZE:-2}"
DEFAULT_EP_SIZE="${EP_SIZE:-$DEFAULT_TP_SIZE}"
DEFAULT_PP_SIZE="${PP_SIZE:-1}"
# External DP: DP_SIZE independent TP replicas behind one port (GPUs = TP*DP).
DEFAULT_DP_SIZE="${DP_SIZE:-4}"
DEFAULT_PORT="${PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-}"
MOE_TP_SIZE="${DEFAULT_TP_SIZE}"
MOE_EP_SIZE="${DEFAULT_EP_SIZE}"
MOE_PP_SIZE="${DEFAULT_PP_SIZE}"
MOE_DP_SIZE="${DEFAULT_DP_SIZE}"
MOE_PORT="${DEFAULT_PORT}"
MOE_MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.75}"
MOE_SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Youtu-VL-A4B-Base}"
# Keep decode CUDA graphs, but default to eager prefill. Multimodal PLE carries
# per-image boundary state and requires an explicit validation before a prefill
# CUDA graph is enabled for a deployment.
MOE_DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-0}"
MOE_CUDA_GRAPH_BACKEND_DECODE="${CUDA_GRAPH_BACKEND_DECODE:-full}"
MOE_CUDA_GRAPH_BACKEND_PREFILL="${CUDA_GRAPH_BACKEND_PREFILL:-disabled}"
MOE_CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-128}"
# Native visual features are not represented in SGLang's stock radix prefix
# key. Disable cache reuse across images unless that key is proven complete.
MOE_DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-1}"
# Let SGLang overlap prefill with decode by default.  This is especially
# important for mixed eval traffic, where serial scheduling leaves GPU gaps.
MOE_DISABLE_OVERLAP_SCHEDULE="${DISABLE_OVERLAP_SCHEDULE:-0}"
# 训练和 checkpoint 权重均为 BF16。config 若未声明 dtype，SGLang 的 auto
# 会把它当作 FP32 模型并默认降到 FP16，长上下文 prefill 可能产生 NaN。
MOE_DTYPE="${DTYPE:-bfloat16}"
MOE_KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-bfloat16}"
# prefill chunk / 单次 prefill 上限。默认翻倍：8192 -> 16384 / 16384 -> 32768，
# 让每个 prefill batch 装下更多序列（原来 #new-seq 只有 5），提升 MoE prefill MFU。
# loglikelihood 任务（短序列、无生成）尤其受益。KV 余量充足（334k），不会 OOM。
MOE_CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MOE_MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-32768}"
# Empty: follow the model config. Long-context eval passes CONTEXT_LENGTH /
# --context-length (e.g. 134144 for 128k, native C+2048 for 256k) because the
# config's max_position_embeddings is the trained window, not the eval window.
MOE_CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-${SGLANG_MOE_RUNNER_BACKEND:-auto}}"

# ---- CLI 参数解析（CLI > env > 默认） ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-path)        MODEL_PATH="$2"; shift 2;;
        --port)              MOE_PORT="$2"; shift 2;;
        --tp-size|--tp)      MOE_TP_SIZE="$2"; shift 2;;
        --ep-size|--ep)      MOE_EP_SIZE="$2"; shift 2;;
        --pp-size|--pp)      MOE_PP_SIZE="$2"; shift 2;;
        --dp-size|--dp)      MOE_DP_SIZE="$2"; shift 2;;
        --mem-fraction-static) MOE_MEM_FRACTION_STATIC="$2"; shift 2;;
        --chunked-prefill-size) MOE_CHUNKED_PREFILL_SIZE="$2"; shift 2;;
        --max-prefill-tokens) MOE_MAX_PREFILL_TOKENS="$2"; shift 2;;
        --context-length)    MOE_CONTEXT_LENGTH="$2"; shift 2;;
        --moe-runner-backend) MOE_RUNNER_BACKEND="$2"; shift 2;;
        --served-model-name) MOE_SERVED_MODEL_NAME="$2"; shift 2;;
        --dtype)              MOE_DTYPE="$2"; shift 2;;
        --kv-cache-dtype)     MOE_KV_CACHE_DTYPE="$2"; shift 2;;
        --disable-cuda-graph) MOE_DISABLE_CUDA_GRAPH=1; shift;;
        --disable-radix-cache) MOE_DISABLE_RADIX_CACHE=1; shift;;
        --disable-overlap-schedule) MOE_DISABLE_OVERLAP_SCHEDULE=1; shift;;
        --tag)               shift 2;;  # ignored (legacy compatibility)
        --host)              shift 2;;  # host 固定 0.0.0.0，忽略
        -h|--help) sed -n '2,10p' "$0"; exit 0;;
        *) echo "[ERROR] unknown arg: $1" >&2; exit 1;;
    esac
done

if [[ -z "${MODEL_PATH}" ]]; then
    echo "[ERROR] MODEL_PATH is required; pass MODEL_PATH=/path/to/hf_ckpt or --model-path /path/to/hf_ckpt." >&2
    exit 1
fi
MODEL_PATH="${MODEL_PATH%/}"
if [[ ! -d "${MODEL_PATH}" || ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "[ERROR] MODEL_PATH must be a local converted HF directory containing config.json: ${MODEL_PATH}" >&2
    exit 1
fi
MODEL_PATH="$(cd "${MODEL_PATH}" && pwd)"

if [[ "${MOE_PP_SIZE}" != "1" ]]; then
    echo "[ERROR] This Youtu-VL-A4B-Base SGLang adapter supports only PP_SIZE=1." >&2
    echo "[HINT] TP/EP are supported; pipeline parallelism is intentionally disabled." >&2
    exit 1
fi

if [[ "${MOE_DISABLE_CUDA_GRAPH}" != "0" && "${MOE_DISABLE_CUDA_GRAPH}" != "1" ]]; then
    echo "[ERROR] DISABLE_CUDA_GRAPH must be 0 or 1 (got '${MOE_DISABLE_CUDA_GRAPH}')." >&2
    exit 1
fi
if [[ "${MOE_DISABLE_RADIX_CACHE}" != "0" && "${MOE_DISABLE_RADIX_CACHE}" != "1" ]]; then
    echo "[ERROR] DISABLE_RADIX_CACHE must be 0 or 1 (got '${MOE_DISABLE_RADIX_CACHE}')." >&2
    exit 1
fi
if [[ "${MOE_DISABLE_OVERLAP_SCHEDULE}" != "0" && "${MOE_DISABLE_OVERLAP_SCHEDULE}" != "1" ]]; then
    echo "[ERROR] DISABLE_OVERLAP_SCHEDULE must be 0 or 1 (got '${MOE_DISABLE_OVERLAP_SCHEDULE}')." >&2
    exit 1
fi
if ! [[ "${MOE_CUDA_GRAPH_MAX_BS_DECODE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] CUDA_GRAPH_MAX_BS_DECODE must be a positive integer (got '${MOE_CUDA_GRAPH_MAX_BS_DECODE}')." >&2
    exit 1
fi
for backend_var in MOE_CUDA_GRAPH_BACKEND_DECODE MOE_CUDA_GRAPH_BACKEND_PREFILL; do
    case "${!backend_var}" in
        full|breakable|tc_piecewise|disabled) ;;
        *)
            echo "[ERROR] ${backend_var#MOE_} must be full, breakable, tc_piecewise, or disabled (got '${!backend_var}')." >&2
            exit 1
            ;;
    esac
done

# Drop inherited FastAPI handler overrides
unset CUSTOM_FASTAPI_PING_HANDLER
unset CUSTOM_FASTAPI_INVOCATION_HANDLER
unset CUSTOM_SCRIPT_FILENAME

# Serving Python: SGLANG_ENV (conda/venv prefix), else PYTHON, else python3/python on PATH.
# Requires SGLang 0.5.20 with the GatedResidual / PLE runtime APIs this adapter uses.
__explicit_env=0
if [[ -n "${SGLANG_ENV:-}" ]]; then
    if [[ ! -d "${SGLANG_ENV}" ]]; then
        echo "[ERROR] SGLANG_ENV directory does not exist: ${SGLANG_ENV}" >&2
        echo "[HINT] Example: SGLANG_ENV=/path/to/conda/envs/sglang" >&2
        exit 1
    fi
    __explicit_env=1
    __conda_env="$(cd "${SGLANG_ENV}" && pwd)"
    if [[ -x "${__conda_env}/bin/python" ]]; then
        __py="${__conda_env}/bin/python"
    elif [[ -x "${__conda_env}/bin/python3" ]]; then
        __py="${__conda_env}/bin/python3"
    else
        echo "[ERROR] SGLANG_ENV does not contain an executable python: ${__conda_env}/bin/python" >&2
        echo "[HINT] Example: SGLANG_ENV=/path/to/conda/envs/sglang" >&2
        exit 1
    fi
else
    __py="${PYTHON:-$(command -v python3 || command -v python || true)}"
    if [[ -z "${__py}" || ! -x "${__py}" ]]; then
        echo "[ERROR] No python found. Set SGLANG_ENV=/path/to/env or PYTHON=/path/to/python." >&2
        exit 1
    fi
    __conda_env="$(cd "$(dirname "${__py}")/.." && pwd)"
fi

if ! "${__py}" - "${MODEL_PATH}/config.json" "${MODEL_PATH}" <<'PY'
import json
import sys
from pathlib import Path

from safetensors import safe_open

config = json.load(open(sys.argv[1], encoding="utf-8"))
model_dir = Path(sys.argv[2])
expected = {
    "vocab_size": 129280,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "moe_intermediate_size": 768,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "head_dim": 128,
    "first_k_dense_replace": 1,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "moe_shared_experts_intermediate_size": 768,
    "moe_latent_size": None,
    "moe_routed_expert_rmsnorm": False,
    "enable_multimodal_shared_experts": True,
    "multimodal_shared_expert_execution": "dense",
    "moe_router_enable_expert_bias": True,
    "moe_router_expert_bias_update_method": "quantile",
    "topk_method": "quantile_balancing",
    "moe_router_modality_aware_expert_bias": True,
    "moe_router_token_level_modality": True,
    "moe_router_quantile_global_histogram": True,
    "moe_router_quantile_histogram_bins": 1000,
    "moe_router_quantile_bias_ema": 0.0,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.83,
    "hidden_act": "situ",
    "activation_func_clamp_value": None,
    "swiglu_limit": None,
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "rope_theta": 100000.0,
    "rotary_percent": 1.0,
    "mrope_section": [24, 20, 20],
    "linear_attention_pattern": [1, 1, 1, 0] * 12,
    "multi_latent_attention": True,
    "experimental_attention_variant": "kda",
    "q_lora_rank": 512,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "attention_output_gate": True,
    "short_conv_kernel_size": 4,
    "kda_gate_lower_bound": -5.0,
    "kda_backend": "fla",
    "kda_use_fla_short_conv": True,
    "kda_use_fused_rmsnorm_gated": True,
    "mla_output_gate_type": "head_wise",
    "mla_rope_type": "nope",
    "use_full_rank_gate": True,
    "gr_enabled": True,
    "gr_stream_count": 4,
    "gr_lowrank": 256,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ple_ngram_size": 3,
    "ple_heads_per_ngram": 8,
    "ple_ngram_vocab_size_base": 4096000,
    "ple_vocab_size_divisor": 128,
    "ple_seed": 1234,
    "ple_eos_token_id": 1,
    "ple_multimodal_policy": "deepseek_boundary",
    "ple_fp8_storage": True,
    "ple_fp8_block_size": 32,
    "mtp_num_layers": 0,
    "mtp_loss_scaling_factor": 0.3,
    "pad_token_id": 2,
}
vision_frontend = config.get("vision_embedder_type")
if vision_frontend == "native_embedder":
    expected.update({
        "native_embedder_patch_size": 16,
        "native_embedder_position_encoding_type": "none",
        "native_embedder_use_fine_patch": True,
        "native_embedder_sub_dim": 1024,
        "native_embedder_mm_embed_dim": 1536,
        "native_embedder_conv_kernel_sizes": [3, 5],
        "native_embedder_use_pre_conv": True,
        "native_embedder_pre_conv_kernel_size": 3,
        "native_embedder_use_coarse_pos_emb": True,
        "native_embedder_coarse_pos_emb_size": 512,
        "legacy_spatial_merge_size": 2,
    })
    expected_spatial_merge_size = 1
elif vision_frontend == "qwen3_vit":
    expected_spatial_merge_size = 2
else:
    raise RuntimeError(
        "config.json vision_embedder_type must be native_embedder or qwen3_vit, "
        f"got {vision_frontend!r}."
    )
mismatches = {
    key: (config.get(key), value)
    for key, value in expected.items()
    if config.get(key) != value
}
# Dist-ckpt row grid depends on train PP/CP. Accept any positive multiple of
# ple_vocab_size_divisor (logical 65538304 or padded 65538560).
ple_rows = config.get("ple_fp8_table_rows")
ple_div = int(config.get("ple_vocab_size_divisor") or 128)
if not isinstance(ple_rows, int) or ple_rows <= 0 or ple_rows % ple_div != 0:
    mismatches["ple_fp8_table_rows"] = (
        ple_rows,
        f"positive multiple of {ple_div}",
    )
vision_config = config.get("vision_config", {})
vision_out_hidden_size = vision_config.get("out_hidden_size")
if vision_out_hidden_size != 2048:
    mismatches["vision_config.out_hidden_size"] = (vision_out_hidden_size, 2048)
vision_spatial_merge_size = vision_config.get("spatial_merge_size")
if vision_spatial_merge_size != expected_spatial_merge_size:
    mismatches["vision_config.spatial_merge_size"] = (
        vision_spatial_merge_size, expected_spatial_merge_size
    )
if vision_frontend == "qwen3_vit" and vision_config.get("deepstack_visual_indexes"):
    mismatches["vision_config.deepstack_visual_indexes"] = (
        vision_config.get("deepstack_visual_indexes"), []
    )
if mismatches:
    details = "; ".join(
        f"{key}: got={got!r}, expected={want!r}"
        for key, (got, want) in sorted(mismatches.items())
    )
    raise RuntimeError(
        "MODEL_PATH is not a Youtu-VL-A4B-Base "
        f"inference artifact: {details}"
    )

index_path = model_dir / "model.safetensors.index.json"
if index_path.exists():
    weight_map = json.load(open(index_path, encoding="utf-8")).get("weight_map", {})
    key_to_shard = {key: model_dir / shard for key, shard in weight_map.items()}
else:
    key_to_shard = {}
    for shard in model_dir.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                key_to_shard[key] = shard

native_prefix = "model.native_embedder."
native_keys = sorted(key for key in key_to_shard if key.startswith(native_prefix))
mtp_keys = sorted(
    key
    for key in key_to_shard
    if ".mtp" in key or key.startswith("mtp")
)
if mtp_keys:
    preview = ", ".join(mtp_keys[:4])
    suffix = " ..." if len(mtp_keys) > 4 else ""
    raise RuntimeError(
        "Converted checkpoint contains MTP tensors, but formal "
        "Youtu-VL-A4B-Base has no MTP head: " + preview + suffix
    )
vit_keys = sorted(
    key for key in key_to_shard if key.startswith(("model.visual.", "visual."))
)
if vision_frontend == "qwen3_vit":
    if native_keys:
        raise RuntimeError(
            "ViT inference artifact unexpectedly contains native embedder tensors: "
            + ", ".join(native_keys[:4])
        )
    if not any(".merger." in key for key in vit_keys) or not any(
        ".blocks." in key for key in vit_keys
    ):
        raise RuntimeError(
            "ViT inference config has no complete model.visual.* tower/merger in the "
            f"converted checkpoint (found {len(vit_keys)} visual tensors)."
        )
    deepstack_keys = [key for key in vit_keys if "deepstack_merger_list" in key]
    if deepstack_keys:
        raise RuntimeError(
            "ViT artifact contains DeepStack tensors, but DeepStack is disabled: "
            + ", ".join(deepstack_keys[:4])
        )
    expected_native_shapes = {}
else:
    if not native_keys:
        raise RuntimeError(
            "Native inference config has no model.native_embedder.* tensors in the "
            "converted checkpoint. Re-run conversion with the native synchronizer."
        )
    if len(native_keys) != 38:
        raise RuntimeError(
            "Converted checkpoint has an incomplete native visual state: "
            f"found {len(native_keys)} tensors, expected 38."
        )
    if vit_keys:
        raise RuntimeError(
            "Native inference artifact unexpectedly contains Qwen ViT tensors: "
            + ", ".join(vit_keys[:4])
        )
    expected_native_shapes = {
        "model.native_embedder.sub_proj.weight": (1024, 768),
        "model.native_embedder.merger.proj.weight": (1536, 4096),
        "model.native_embedder.multimodal_embedder.embedding_projection.weight": (2048, 1536),
    }
for key, expected_shape in expected_native_shapes.items():
    shard = key_to_shard.get(key)
    if shard is None:
        raise RuntimeError(f"Converted checkpoint is missing native tensor: {key}")
    with safe_open(shard, framework="pt", device="cpu") as handle:
        try:
            actual_shape = tuple(handle.get_slice(key).get_shape())
        except AttributeError:
            actual_shape = tuple(handle.get_tensor(key).shape)
    if actual_shape != expected_shape:
        raise RuntimeError(
            f"Native tensor shape mismatch for {key}: "
            f"got={actual_shape}, expected={expected_shape}."
        )
if config.get("gr_enabled", False):
    if int(config.get("gr_stream_count", 0)) <= 1:
        raise RuntimeError("gr_stream_count must be > 1 for GatedResidual serving.")
    if int(config.get("gr_lowrank", 0)) <= 0:
        raise RuntimeError("gr_lowrank must be positive for GatedResidual serving.")
if config.get("ple_layer_ids", []):
    ple_eos_token_id = int(config.get("ple_eos_token_id", config.get("eos_token_id", 1)))
    vocab_size = int(config.get("vocab_size", 0))
    if not 0 <= ple_eos_token_id < vocab_size:
        raise RuntimeError(
            "ple_eos_token_id must be in [0, vocab_size), got "
            f"{ple_eos_token_id} for vocab_size={vocab_size}."
        )
PY
then
    echo "[ERROR] MODEL_PATH does not match the Youtu-VL-A4B-Base architecture contract." >&2
    echo "[HINT] Point MODEL_PATH at the converted Hugging Face checkpoint that ships with this adapter." >&2
    exit 1
fi

# sglang's deep_gemm loads libnvrtc.so.13 from pip-installed nvidia cu13 wheels.
# Add every nvidia/*/lib directory under the selected Python's site-packages.
__nvidia_libs="$("${__py}" - <<'PY' 2>/dev/null || true
import glob, os, site
dirs = []
roots = []
if hasattr(site, "getsitepackages"):
    roots.extend(site.getsitepackages())
if hasattr(site, "getusersitepackages"):
    roots.append(site.getusersitepackages())
for r in roots:
    for d in sorted(glob.glob(os.path.join(r, "nvidia", "*", "lib"))):
        if os.path.isdir(d) and d not in dirs:
            dirs.append(d)
if dirs:
    print(":".join(dirs))
PY
)"
if [[ -n "${__nvidia_libs}" ]]; then
    export LD_LIBRARY_PATH="${__nvidia_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
unset __nvidia_libs

# ── Register external SGLang model / multimodal processor package ─────────────
# Derive the package name from this directory so the adapter works cleanly
# whether checked out as `sglang_adapt`, `sglang_code`, or mounted read-only.
__this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
__pkg_name="$(basename "${__this_dir}")"
__parent_dir="$(cd "${__this_dir}/.." && pwd)"
export PYTHONPATH="${__parent_dir}${PYTHONPATH:+:${PYTHONPATH}}"

export SGLANG_EXTERNAL_MODEL_PACKAGE="${__pkg_name}"
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE="${__pkg_name}"
export SGLANG_EXTERNAL_MM_MODEL_ARCH=YoutuVLMoEForConditionalGeneration

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# PLE hashes SGLang's per-item multimodal pad sentinels. Disable preprocess
# caching and keep hashing enabled; GPU pre-transfer hashing can be opted in
# via UTU_OPT_GPU_MM_HASH=1 (safe under ple_multimodal_policy=deepseek_boundary).
export SGLANG_MM_BUFFER_SIZE_MB=0
export SGLANG_MM_SKIP_COMPUTE_HASH=0

# 必须用本 package 的 launch 入口（而非 python -m sglang.launch_server）：
# YoutuVLMoEConfig.text_config 返回 self，会导致 sglang 的
# normalize_rope_scaling_compat 无限递归 RecursionError。launch.py 在 sglang
# 任何 config 加载之前施加防环 patch，再走标准 run_server 流程。
#
# If SGLANG_ENV was explicitly provided, activate it and prepend its bin dir.
# Otherwise keep the caller's active Python interpreter and PATH intact.
if [[ "${__explicit_env}" == "1" ]]; then
    if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
        __conda_sh="${CONDA_SH}"
    else
        __conda_sh="$(cd "${__conda_env}/../.." 2>/dev/null && pwd)/etc/profile.d/conda.sh"
    fi
    if [[ -f "${__conda_sh}" ]]; then
        set +e +u
        source "${__conda_sh}" 2>/dev/null || true
        conda activate "${__conda_env}" >/dev/null 2>&1 || true
        set -euo pipefail
    fi
    unset __conda_sh
    export PATH="${__conda_env}/bin:${PATH}"
fi

# SGLang's custom all-reduce JIT links against the CUDA driver API (`-lcuda`).
# CUDA toolkits provide libcudart but not the driver library; the NVIDIA driver
# typically mounts libcuda under a system library directory.
# Put the resolved directory on both compile-time and runtime search paths so
# the JIT does not silently fall back to NCCL after a linker failure.
__cuda_driver_dirs=()
for __cuda_driver_dir in /lib64 /lib /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    if [[ -e "${__cuda_driver_dir}/libcuda.so" ]]; then
        __cuda_driver_dirs+=("${__cuda_driver_dir}")
    fi
done
if [[ "${#__cuda_driver_dirs[@]}" -gt 0 ]]; then
    printf -v __cuda_driver_path '%s:' "${__cuda_driver_dirs[@]}"
    export LIBRARY_PATH="${__cuda_driver_path}${LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="${__cuda_driver_path}${LD_LIBRARY_PATH:-}"
else
    echo "[WARN] libcuda.so was not found in the standard driver paths; SGLang custom all-reduce may fall back." >&2
fi
unset __cuda_driver_dir __cuda_driver_dirs __cuda_driver_path

# If CUDA_HOME is set, keep nvcc and its host compiler as a consistent pair
# after PATH was rewritten to the serving env.
if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    case ":${PATH}:" in
        *:"${CUDA_HOME}/bin":*) ;;
        *) export PATH="${PATH}:${CUDA_HOME}/bin" ;;
    esac

    __cuda_library_dirs=()
    [[ -d "${CUDA_HOME}/lib" ]] && __cuda_library_dirs+=("${CUDA_HOME}/lib")
    [[ -d "${CUDA_HOME}/targets/x86_64-linux/lib" ]] \
        && __cuda_library_dirs+=("${CUDA_HOME}/targets/x86_64-linux/lib")
    if [[ "${#__cuda_library_dirs[@]}" -gt 0 ]]; then
        printf -v __cuda_library_path '%s:' "${__cuda_library_dirs[@]}"
        export LIBRARY_PATH="${__cuda_library_path}${LIBRARY_PATH:-}"
        export LD_LIBRARY_PATH="${__cuda_library_path}${LD_LIBRARY_PATH:-}"
    fi
    unset __cuda_library_dirs __cuda_library_path
fi

# Exercise the same nvcc host-compiler discovery used by SGLang JIT kernels.
# This catches a partially switched conda environment before eight scheduler
# workers load the model and fail independently during the first health check.
if [[ "${SGLANG_SKIP_NVCC_PREFLIGHT:-0}" != "1" ]]; then
    __nvcc="$(command -v nvcc 2>/dev/null || true)"
    if [[ -n "${__nvcc}" ]]; then
        __cuda_home="${CUDA_HOME:-$(cd "$(dirname "${__nvcc}")/.." 2>/dev/null && pwd || true)}"
        __cuda_link_flags=()
        if [[ -n "${__cuda_home}" && -d "${__cuda_home}/lib64" ]]; then
            __cuda_link_flags+=(-L"${__cuda_home}/lib64")
        elif [[ -n "${__cuda_home}" && -d "${__cuda_home}/targets/x86_64-linux/lib" ]]; then
            __cuda_link_flags+=(-L"${__cuda_home}/targets/x86_64-linux/lib")
        fi
        __nvcc_tmp="$(mktemp -d "${TMPDIR:-/tmp}/utu_sglang_nvcc.XXXXXX")"
        if ! "${__nvcc}" -x cu -c /dev/null -o "${__nvcc_tmp}/empty.o" >/dev/null 2>"${__nvcc_tmp}/stderr" \
            || ! c++ "${__nvcc_tmp}/empty.o" -shared ${__cuda_link_flags[@]+"${__cuda_link_flags[@]}"} -lcudart -lcuda \
                -o "${__nvcc_tmp}/empty.so" >/dev/null 2>>"${__nvcc_tmp}/stderr"; then
            echo "[ERROR] CUDA compiler preflight failed: ${__nvcc}" >&2
            cat "${__nvcc_tmp}/stderr" >&2 || true
            echo "[HINT] Ensure nvcc, its host C++ compiler, libcudart, and libcuda are available (or set SGLANG_SKIP_NVCC_PREFLIGHT=1 to skip)." >&2
            rm -rf -- "${__nvcc_tmp}"
            exit 1
        fi
        rm -rf -- "${__nvcc_tmp}"
        echo "[INFO] CUDA compiler preflight passed: ${__nvcc}"
        unset __cuda_home __cuda_link_flags
    fi
    unset __nvcc __nvcc_tmp
fi

# Import the external adapter before allocating a model so an incompatible
# SGLang version fails before workers load the checkpoint.
if ! "${__py}" - <<'PY'
import importlib
import inspect
import os

from sglang.srt.configs.linear_attn_model_registry import LinearAttnModelSpec
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.models import qwen4_exp

adapter = importlib.import_module(
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] + ".youtu_vl_moe"
)

required_spec_fields = {
    "config_class",
    "backend_class_name",
    "arch_names",
    "uses_mamba_radix_cache",
    "support_mamba_cache",
    "support_mamba_cache_extra_buffer",
}
missing_spec_fields = sorted(
    field for field in required_spec_fields
    if field not in getattr(LinearAttnModelSpec, "__dataclass_fields__", {})
)
if missing_spec_fields:
    raise RuntimeError(
        "SGLang LinearAttnModelSpec is missing required fields: "
        + ", ".join(missing_spec_fields)
    )

fused_moe_api = inspect.signature(FusedMoE.__init__).parameters
missing_fused_moe_args = sorted(
    {"activation", "routed_scaling_factor"} - set(fused_moe_api)
)
if missing_fused_moe_args:
    raise RuntimeError(
        "SGLang FusedMoE is missing required adapter arguments: "
        + ", ".join(missing_fused_moe_args)
    )
if not hasattr(FusedMoE, "make_expert_params_mapping"):
    raise RuntimeError("SGLang FusedMoE lacks make_expert_params_mapping().")
if not inspect.isclass(GatedResidual) or not inspect.isclass(HyperConnectionConfig):
    raise RuntimeError("SGLang lacks native GatedResidual support (requires SGLang 0.5.20+).")
required_ple_api = {
    "_PLEBatch",
    "_prepare_ple_batch",
    "_commit_ple_batch",
    "Qwen4ExpNGramEmbedding",
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
}
missing_ple_api = sorted(name for name in required_ple_api if not hasattr(qwen4_exp, name))
if missing_ple_api:
    raise RuntimeError(
        "SGLang PLE runtime is missing required APIs: "
        + ", ".join(missing_ple_api)
    )
if not hasattr(adapter, "EntryClass"):
    raise RuntimeError("UTU external adapter did not expose EntryClass.")

print(
    "[INFO] SGLang external-adapter API preflight passed "
    "(native GatedResidual + PLE runtime)."
)
PY
then
    echo "[ERROR] The selected Python environment is API-incompatible with this SGLang adapter." >&2
    echo "[HINT] Install SGLang 0.5.20 with GatedResidual and PLE runtime support." >&2
    exit 1
fi

if ! "${__py}" - "${MODEL_PATH}/config.json" <<'PY'
import inspect
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
if config.get("hidden_act", "swiglu") != "situ":
    raise SystemExit(0)

from sglang.srt.layers.activation import SituAndMul
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe

signature = inspect.signature(fused_moe_layer.FusedMoE.__init__).parameters
required = {"activation", "gemm1_alpha", "gemm1_clamp_limit"}
missing = sorted(required - set(signature))
if missing:
    raise RuntimeError(
        "The loaded SGLang FusedMoE lacks K3 SiTU constructor fields: "
        + ", ".join(missing)
    )
source = inspect.getsource(fused_moe._fused_moe_kernel_sequence)
if 'activation == "situ"' not in source:
    raise RuntimeError(
        "The loaded SGLang generic FusedMoE runner lacks the SiTU activation branch."
    )
assert SituAndMul is not None
print("[INFO] SGLang K3 SiTU-GLU decoder-MLP support detected.")
PY
then
    echo "[ERROR] The selected SGLANG_ENV does not support this checkpoint's SiTU decoder MLPs." >&2
    echo "[HINT] Install SGLang 0.5.20 with SiTU activation support." >&2
    exit 1
fi

# The specialized external ``triton_kernel`` runner only implements SiLU/GELU
# activation in the validated SGLang tree. Use generic Triton / DeepGEMM for a
# routed SiTU checkpoint.
if [[ "${MOE_RUNNER_BACKEND}" == "triton_kernel" ]]; then
    if "${__py}" - "${MODEL_PATH}/config.json" <<'PY'
import json
import sys
raise SystemExit(
    0 if json.load(open(sys.argv[1], encoding="utf-8")).get(
        "hidden_act", "swiglu"
    ) == "situ" else 1
)
PY
    then
        echo "[ERROR] --moe-runner-backend triton_kernel does not support routed SiTU-GLU." >&2
        echo "[HINT] Use --moe-runner-backend triton or a separately validated deep_gemm path." >&2
        exit 1
    fi
fi

# flashinfer import happens before SGLang can start.  Fail early with the
# actionable package versions instead of emitting a deep import traceback.
# No cubin package is also valid (FlashInfer can use JIT/artifact paths), but
# an installed cubin package must match flashinfer-python exactly.
if [[ "${SGLANG_SKIP_FLASHINFER_PREFLIGHT:-0}" != "1" ]]; then
    if ! "${__py}" - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

def package_version(*names):
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            pass
    return None

flashinfer_version = package_version("flashinfer-python", "flashinfer")
cubin_version = package_version("flashinfer-cubin")
if flashinfer_version is None:
    print("[ERROR] flashinfer-python is not installed in the selected SGLANG_ENV.", file=sys.stderr)
    sys.exit(1)
if cubin_version is not None and cubin_version != flashinfer_version:
    print(
        "[ERROR] Incompatible FlashInfer packages in SGLANG_ENV: "
        f"flashinfer-python={flashinfer_version}, flashinfer-cubin={cubin_version}.",
        file=sys.stderr,
    )
    print(
        "[HINT] Remove/replace the stale flashinfer-cubin package so it matches "
        "flashinfer-python, then verify with: python -m flashinfer show-config",
        file=sys.stderr,
    )
    sys.exit(2)
PY
    then
        echo "[HINT] Do not use FLASHINFER_DISABLE_VERSION_CHECK=1 for a benchmark run unless this exact package pair has been validated." >&2
        exit 1
    fi
fi

launch_args=(
    --model-path "${MODEL_PATH}"
    --tp-size "${MOE_TP_SIZE}"
    --ep-size "${MOE_EP_SIZE}"
    --pp-size "${MOE_PP_SIZE}"
    --trust-remote-code
    --dtype "${MOE_DTYPE}"
    --kv-cache-dtype "${MOE_KV_CACHE_DTYPE}"
    --chat-template "${MODEL_PATH}/chat_template.jinja"
    --host 0.0.0.0
    --port "${MOE_PORT}"
    --mem-fraction-static "${MOE_MEM_FRACTION_STATIC}"
    --served-model-name "${MOE_SERVED_MODEL_NAME}"
    --chunked-prefill-size "${MOE_CHUNKED_PREFILL_SIZE}"
    --max-prefill-tokens "${MOE_MAX_PREFILL_TOKENS}"
    --mm-preprocess-cache-size-mb 0
    --mm-feature-transport cpu
    --page-size 1
)
if [[ "${MOE_DP_SIZE}" -gt 1 ]]; then
    echo "[INFO] external DP: tp=${MOE_TP_SIZE} ep=${MOE_EP_SIZE} dp=${MOE_DP_SIZE} (gpus=$((MOE_TP_SIZE * MOE_DP_SIZE)))"
    launch_args+=(--dp-size "${MOE_DP_SIZE}")
fi
if [[ "${MOE_DISABLE_RADIX_CACHE}" == "1" ]]; then
    launch_args+=(--disable-radix-cache)
fi
if [[ "${MOE_RUNNER_BACKEND}" != "auto" ]]; then
    launch_args+=(--moe-runner-backend "${MOE_RUNNER_BACKEND}")
fi
if [[ "${MOE_DISABLE_CUDA_GRAPH}" == "1" ]]; then
    launch_args+=(
        --cuda-graph-backend-decode disabled
        --cuda-graph-backend-prefill disabled
    )
else
    launch_args+=(
        --cuda-graph-backend-decode "${MOE_CUDA_GRAPH_BACKEND_DECODE}"
        --cuda-graph-backend-prefill "${MOE_CUDA_GRAPH_BACKEND_PREFILL}"
        --cuda-graph-max-bs-decode "${MOE_CUDA_GRAPH_MAX_BS_DECODE}"
    )
fi
if [[ "${MOE_DISABLE_OVERLAP_SCHEDULE}" == "1" ]]; then
    launch_args+=(--disable-overlap-schedule)
fi

# ``python -m`` prepends the working directory to sys.path[0]. Run from `/`
# so unrelated packages in the caller's working directory cannot shadow imports
# or trigger optional plugins; the adapter is resolved via PYTHONPATH.
if [[ -n "${MOE_CONTEXT_LENGTH}" ]]; then
    echo "[INFO] overriding context-length=${MOE_CONTEXT_LENGTH} (config max_position_embeddings may be smaller)"
    export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}"
    launch_args+=(--context-length "${MOE_CONTEXT_LENGTH}")
fi
# Extra raw SGLang flags for A/B runs, e.g. MOE_EXTRA_ARGS="--enable-torch-symm-mem".
if [[ -n "${MOE_EXTRA_ARGS:-}" ]]; then
    read -r -a __extra_args <<< "${MOE_EXTRA_ARGS}"
    launch_args+=("${__extra_args[@]}")
fi

cd /
exec "${__py}" -m "${__pkg_name}.launch" "${launch_args[@]}"
