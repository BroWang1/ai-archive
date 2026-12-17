"""Process-local early PDL trigger for SGLang's 1-shot push all-reduce.

Upstream triggers the dependent launch at the very end of the kernel, after
the Lamport polling, so the next kernel (GR norm_mix, which prefetches ~8.5 MB
of weights before its griddepcontrol.wait) cannot start streaming while the
all-reduce waits on its peers.  griddepcontrol.wait in the dependent still
waits for this grid's completion and memory flush, so triggering right after
this kernel's own wait is safe.
"""

import hashlib
import os
from pathlib import Path
import tempfile

_WAIT = """  PDLWaitPrimary<kUsePDL>();
  const auto epoch = distributed::PushEpoch<kWorldSize>{params.ws};
"""
_TRIGGER_END = """  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  epoch.flip();
}"""


def _early_trigger_source(source: str) -> str:
    if source.count(_WAIT) != 1 or source.count(_TRIGGER_END) != 1:
        raise RuntimeError("Unsupported SGLang custom_all_reduce source revision")
    source = source.replace(_WAIT, _WAIT + "  PDLTriggerSecondary<kUsePDL>();\n")
    return source.replace(_TRIGGER_END, "  __syncthreads();\n  epoch.flip();\n}")


def apply_ar_early_pdl_patch() -> None:
    """Compile a private source copy; never modify the installed SGLang tree."""
    if os.environ.get("UTU_OPT_PDL", "0").strip().lower() in ("0", "false", "off", ""):
        return
    if os.environ.get("UTU_OPT_AR_EARLY_PDL", "1").strip().lower() in ("0", "false", "off", ""):
        return

    import sglang.kernels.ops.communication.all_reduce as ar
    from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

    if getattr(ar, "_utu_early_pdl", False):
        return
    source = (
        Path(ar.__file__).resolve().parents[2]
        / "jit" / "csrc" / "distributed" / "custom_all_reduce.cuh"
    )
    patched = _early_trigger_source(source.read_text())
    digest = hashlib.sha256(patched.encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / f"utu-ar-{os.getuid()}" / digest
    cache.mkdir(parents=True, exist_ok=True)
    private_source = cache / "custom_all_reduce.cuh"
    # TP workers initialize concurrently; publish the header atomically.
    if not private_source.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
            tmp.write(patched)
        os.replace(tmp.name, private_source)

    @cache_once
    def _module(dtype, world_size):
        args = make_cpp_args(dtype, world_size, is_arch_support_pdl())
        return load_jit(
            "utu_custom_all_reduce_early_pdl",
            *args,
            cuda_files=[str(private_source)],
            cuda_wrappers=[("all_reduce", f"AllReduceKernel<{args}>::run")],
        )

    ar.get_all_reduce_module = _module
    ar._utu_early_pdl = True
