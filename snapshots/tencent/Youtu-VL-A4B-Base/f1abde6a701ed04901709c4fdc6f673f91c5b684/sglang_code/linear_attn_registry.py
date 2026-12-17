"""Early SGLang bootstrap for the UTU-VL KDA + MLA hybrid architecture.

This module is intentionally imported by ``launch.py`` before
``prepare_server_args``.  At that point SGLang must already know that
``YoutuVLMoEForConditionalGeneration`` owns a KDA radix state cache and that
its full-attention layers use MLA's latent KV-cache layout.
"""

from __future__ import annotations

import importlib.util
import sys
from contextvars import ContextVar
from pathlib import Path


_ARCH = "YoutuVLMoEForConditionalGeneration"
_MODEL_TYPE = "youtu_vl_moe"
_PLE_CACHE_KWARGS: ContextVar[dict | None] = ContextVar(
    "youtu_vl_ple_cache_kwargs", default=None
)


class _YoutuConfigMatcherMeta(type):
    """Match both local and Transformers dynamic-module config classes.

    ``trust_remote_code=True`` gives Transformers precedence to ``auto_map``;
    consequently a local ``AutoConfig.register`` alone cannot guarantee the
    class identity used by SGLang's registry ``isinstance`` check.  Match on
    the stable model type and patch the dynamic class with KDA cache helpers
    just before it is consumed.
    """

    def __instancecheck__(cls, instance) -> bool:
        if getattr(instance, "model_type", None) != _MODEL_TYPE:
            return False
        _patch_youtu_config(type(instance))
        return True


class YoutuVLMoEConfigMatcher(metaclass=_YoutuConfigMatcherMeta):
    """Registry-only virtual config type; see :class:`_YoutuConfigMatcherMeta`."""


def _load_youtu_config_class():
    """Load the sibling remote-code config without importing HF modeling."""

    module_name = "configuration_youtu_vl_moe"
    module = sys.modules.get(module_name)
    if module is None:
        config_path = Path(__file__).resolve().parent.parent / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(module_name, config_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load UTU-VL config module from {config_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.YoutuVLMoEConfig


def _patch_youtu_config(config_cls) -> None:
    """Add the linear-attention properties expected by SGLang's cache pools."""

    if not hasattr(config_cls, "is_kda_layer"):

        def is_kda_layer(self, layer_idx: int) -> bool:
            pattern = getattr(self, "linear_attention_pattern", None)
            if pattern is None:
                pattern = [1, 1, 1, 0] * (self.num_hidden_layers // 4)
            return (
                getattr(self, "experimental_attention_variant", None) == "kda"
                and int(pattern[layer_idx]) == 1
            )

        config_cls.is_kda_layer = is_kda_layer

    if not hasattr(config_cls, "linear_layer_ids"):
        config_cls.linear_layer_ids = property(
            lambda self: [
                idx
                for idx in range(self.num_hidden_layers)
                if self.is_kda_layer(idx)
            ]
        )
    if not hasattr(config_cls, "full_attention_layer_ids"):
        config_cls.full_attention_layer_ids = property(
            lambda self: [
                idx
                for idx in range(self.num_hidden_layers)
                if not self.is_kda_layer(idx)
            ]
        )
    if not hasattr(config_cls, "mamba2_cache_params"):

        @property
        def mamba2_cache_params(self):
            from sglang.srt.configs.mamba_utils import (
                KimiLinearCacheParams,
                KimiLinearStateShape,
            )
            from sglang.srt.runtime_context import get_parallel

            shape = KimiLinearStateShape.create(
                tp_world_size=get_parallel().attn_tp_size,
                num_heads=self.num_attention_heads,
                head_dim=self.head_dim,
                conv_kernel_size=self.short_conv_kernel_size,
            )
            return KimiLinearCacheParams(shape=shape, layers=self.linear_layer_ids)

        config_cls.mamba2_cache_params = mamba2_cache_params

    if not hasattr(config_cls, "short_conv_layer_ids"):
        config_cls.short_conv_layer_ids = property(
            lambda self: sorted(
                {int(layer_id) - 1 for layer_id in getattr(self, "ple_layer_ids", [])}
            )
        )
    if not hasattr(config_cls, "short_conv_state_shape"):

        @property
        def short_conv_state_shape(self):
            if not self.short_conv_layer_ids:
                return None
            stream_count = (
                int(self.gr_stream_count) if getattr(self, "gr_enabled", False) else 1
            )
            return (
                int(self.hidden_size) * stream_count,
                (int(self.ple_conv_kernel_size) - 1) * int(self.ple_ngram_size),
            )

        config_cls.short_conv_state_shape = short_conv_state_shape
    if not hasattr(config_cls, "ngram_context_len"):
        config_cls.ngram_context_len = property(
            lambda self: (
                max(int(self.ple_ngram_size) - 1, 0)
                if getattr(self, "ple_layer_ids", [])
                else 0
            )
        )


def _is_youtu_ple_config(config) -> bool:
    return (
        getattr(config, "model_type", None) == _MODEL_TYPE
        and bool(getattr(config, "ple_layer_ids", []))
    )


def _ple_cache_kwargs(config, layer_info) -> dict | None:
    """Return SGLang side-pool settings for this pipeline stage's UTU PLE.

    Stock SGLang recognizes these pools only through ``Qwen4ExpTextConfig``.
    UTU is remote code, so use its explicit PLE capability instead of
    masquerading as that unrelated configuration class.
    """

    if not _is_youtu_ple_config(config):
        return None
    layer_ids = [
        layer_id
        for layer_id in config.short_conv_layer_ids
        if layer_info.start_layer <= layer_id < layer_info.end_layer
    ]
    if not layer_ids:
        return None
    return {
        "short_conv_layer_ids": layer_ids,
        "short_conv_state_shape": config.short_conv_state_shape,
        "ngram_context_len": int(config.ngram_context_len),
        "ngram_eos_token_id": int(config.ple_eos_token_id),
    }


def _patch_sglang_ple_cache_provisioning() -> None:
    """Provision UTU PLE side pools without modifying the SGLang checkout.

    ``KVCacheConfigurator`` invokes ``HybridReqToTokenPool`` before external
    model code is loaded and its upstream implementation only passes PLE pool
    arguments for Qwen4-Exp.  Scope the missing arguments in a ContextVar while
    the UTU hybrid pool is constructed; the pool's existing lifecycle handling
    then keeps PLE state synchronized with its Mamba slot.
    """

    from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    if getattr(KVCacheConfigurator, "_youtu_vl_ple_pool_patch", False):
        return

    original_init_mamba_pool = HybridReqToTokenPool._init_mamba_pool

    def _init_mamba_pool_with_youtu_ple(self, *args, **kwargs):
        ple_kwargs = _PLE_CACHE_KWARGS.get()
        if ple_kwargs is not None:
            kwargs = {**kwargs, **ple_kwargs}
        return original_init_mamba_pool(self, *args, **kwargs)

    HybridReqToTokenPool._init_mamba_pool = _init_mamba_pool_with_youtu_ple
    # The PD decode pool inherits the same helper but overrides its
    # constructor, so it needs the identical scoped arguments when invoked
    # directly.  Serving validation rejects PD today; keeping this wrapper
    # makes the pool contract explicit and avoids a latent omission if that
    # restriction is lifted after state transfer support lands.
    HybridMambaDecodeReqToTokenPool._init_mamba_pool = _init_mamba_pool_with_youtu_ple

    def _wrap_pool_builder(original):
        def wrapped(configurator, *args, **kwargs):
            ple_kwargs = _ple_cache_kwargs(configurator.mambaish_config, configurator.layer_info)
            token = _PLE_CACHE_KWARGS.set(ple_kwargs)
            try:
                return original(configurator, *args, **kwargs)
            finally:
                _PLE_CACHE_KWARGS.reset(token)

        return wrapped

    KVCacheConfigurator._build_hybrid_req_pool = _wrap_pool_builder(
        KVCacheConfigurator._build_hybrid_req_pool
    )
    KVCacheConfigurator._build_hybrid_mamba_decode_req_pool = _wrap_pool_builder(
        KVCacheConfigurator._build_hybrid_mamba_decode_req_pool
    )
    KVCacheConfigurator._youtu_vl_ple_pool_patch = True


def _patch_model_config_shapes() -> None:
    """Teach ModelConfig that UTU's full-attention branch is MLA.

    SGLang's built-in MLA detection is architecture-name based.  This adapter
    uses a remote-code architecture name, so patch exactly that one architecture
    after the stock derivation has initialized common fields.
    """

    from sglang.srt.configs.model_config import AttentionArch, ModelConfig

    if getattr(ModelConfig, "_youtu_vl_moe_mla_patch", False):
        return

    original = ModelConfig._derive_model_shapes

    def _derive_model_shapes(self):
        original(self)
        if _ARCH not in (getattr(self.hf_config, "architectures", None) or []):
            return
        cfg = self.hf_text_config
        _patch_youtu_config(type(cfg))
        self.head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.attention_arch = AttentionArch.MLA
        self.kv_lora_rank = cfg.kv_lora_rank
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.v_head_dim = cfg.v_head_dim
        self.scaling = self.head_dim**-0.5
        # Hybrid KDA + MLA pools and layer setup consume this on the
        # ModelConfig itself (not only on the HF config).
        self.full_attention_layer_ids = list(cfg.full_attention_layer_ids)

    ModelConfig._derive_model_shapes = _derive_model_shapes
    ModelConfig._youtu_vl_moe_mla_patch = True


def _patch_extra_buffer_capability_resolution() -> None:
    """Let SGLang 0.5.20 consume external linear-attention capabilities.

    The 0.5.20 registry exposes ``support_mamba_cache_extra_buffer`` for
    external models, but its automatic radix-cache resolver still checks only
    an internal architecture allowlist.  Teach that resolver to honor the
    registered spec so UTU's KDA backend can use its ping-pong state cache and
    keep overlap scheduling enabled.
    """

    from sglang.srt.arg_groups import overrides
    from sglang.srt.configs.linear_attn_model_registry import (
        get_linear_attn_spec_by_arch,
    )

    if getattr(overrides, "_youtu_vl_extra_buffer_patch", False):
        return

    original = overrides.supports_mamba_cache_extra_buffer

    def supports_mamba_cache_extra_buffer(view, model_arch: str) -> bool:
        spec = get_linear_attn_spec_by_arch(model_arch)
        if spec is not None and spec.support_mamba_cache_extra_buffer:
            from sglang.srt.runtime_context import get_platform

            return not get_platform().is_xpu and view.linear_attn_backend == "triton"
        return original(view, model_arch)

    overrides.supports_mamba_cache_extra_buffer = supports_mamba_cache_extra_buffer
    # mamba_hook imports this helper by name. Patch an already-imported module;
    # later imports naturally receive the replacement from overrides.
    mamba_hook = sys.modules.get("sglang.srt.arg_groups.mamba_hook")
    if mamba_hook is not None:
        mamba_hook.supports_mamba_cache_extra_buffer = (
            supports_mamba_cache_extra_buffer
        )
    overrides._youtu_vl_extra_buffer_patch = True


def apply_linear_attn_registration() -> None:
    """Register UTU-VL before SGLang creates ``ServerArgs`` or ``ModelConfig``."""

    from transformers import AutoConfig
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        register_linear_attn_model,
    )

    config_cls = _load_youtu_config_class()
    _patch_youtu_config(config_cls)
    # ``auto_map`` still takes precedence with --trust-remote-code, but
    # registering the sibling class supports configs with the map removed and
    # lets local tooling instantiate the same config without a dynamic-module
    # cache.  The registry matcher below handles either class identity.
    try:
        AutoConfig.register(_MODEL_TYPE, config_cls, exist_ok=True)
    except TypeError:
        try:
            AutoConfig.register(_MODEL_TYPE, config_cls)
        except ValueError:
            pass

    registry_module = sys.modules[
        "sglang.srt.configs.linear_attn_model_registry"
    ]
    already_registered = any(
        _ARCH in spec.arch_names
        for spec in registry_module._LINEAR_ATTN_MODEL_REGISTRY
    )
    if not already_registered:
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=YoutuVLMoEConfigMatcher,
                backend_class_name=(
                    "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend"
                ),
                arch_names=[_ARCH],
                uses_mamba_radix_cache=True,
                support_mamba_cache=True,
                # UTU reuses SGLang 0.5.20's KDA backend and MambaPool track
                # snapshots, including the extra-buffer ping-pong path needed
                # by overlap scheduling.
                support_mamba_cache_extra_buffer=True,
            )
        )
    _patch_extra_buffer_capability_resolution()
    _patch_model_config_shapes()
    _patch_sglang_ple_cache_provisioning()


__all__ = ["apply_linear_attn_registration"]
