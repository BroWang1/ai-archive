// Split-KV absorbed-MLA decode (split phase) for 4 local heads, sm90.
//
// One CTA per (split, sequence).  NPROD producer warps gather latent rows
// [c_kv 512 | k_pe 64] bf16 (1152 B, page size 1) with 16 B cp.async into an
// S-stage shared ring and signal a per-stage mbarrier; 4 consumer warps run
//   QK:  S[t, h]   = K[t, :] . Q[h, :]   mma m16n8k16, M = tokens, N = heads (4 of 8),
//                                        each warp a 144-dim slice, partials summed in smem
//   PV:  O^T[d, h] = V^T[d, t] P^T[t, h] mma m16n8k16, M = d, each warp 128 dims of d
// with an online softmax per head.  Partials match utu_mla's Triton layout
// (o_part [splits, H, 512] fp32 = acc / l, lse = m + log2 l) so the Triton
// combine kernel is reused.
//
// Rows are stored unpadded; the 16 B chunk c of row r lives at c ^ (r & 7)
// (72 chunks per row = 9 groups of 8), which keeps 8-row ldmatrix conflict-free.
//
// Only the newest token can be written by a kernel earlier in this decode
// step, so producers stream every tile not containing token seq-1 before
// griddepcontrol.wait; consumers wait before reading q.

#pragma once

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace utu_mla {

namespace device = ::sglang::device;
namespace host = ::sglang::host;

constexpr int kD = 512;
constexpr int kDR = 64;
constexpr int kH = 4;
constexpr int kRowBytes = (kD + kDR) * 2;
constexpr int kChunks = kRowBytes / 16;
constexpr int kCons = 4;
constexpr int kQSteps = (kD + kDR) / 16 / kCons;  // 9 k-steps of 16 dims per consumer warp
constexpr int kDPerWarp = kD / kCons;             // 128

struct Params {
  const __nv_bfloat16* qn;
  const __nv_bfloat16* qp;
  const char* kv;
  const int32_t* r2t;
  const void* req;
  const void* seq;
  float* o_part;
  float* lse;
  int64_t stride_qn_t, stride_qn_h, stride_qp_t, stride_qp_h, stride_kv_bytes, stride_r2t;
  float scale_log2;
  int num_splits, min_split, align;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// Byte offset of 16 B chunk `c` of row `r` inside a stage.
__device__ __forceinline__ int swz(int r, int c) {
  return r * kRowBytes + ((c ^ (r & 7)) << 4);
}

__device__ __forceinline__ void named_bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

template <int BN, int S, int NPROD, typename ReqT, typename SeqT, bool kUsePDL>
__global__ void __launch_bounds__(32 * (kCons + NPROD)) split_kernel(const __grid_constant__ Params p) {
  static_assert(BN % 16 == 0 && BN <= 64, "BN must be 16, 32, 48 or 64");
  constexpr int kMT = BN / 16;
  constexpr int kLocRegs = (BN + 31) / 32;

  extern __shared__ __align__(128) char smem[];
  char* kbuf = smem;
  float* s_part = reinterpret_cast<float*>(smem + S * BN * kRowBytes);  // [2][kCons][BN][kH]
  uint64_t* full = reinterpret_cast<uint64_t*>(s_part + 2 * kCons * BN * kH);
  uint64_t* empty = full + S;

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sid = blockIdx.x;
  const int b = blockIdx.y;

  const int seq = static_cast<int>(static_cast<const SeqT*>(p.seq)[b]);
  int split = max((seq + p.num_splits - 1) / p.num_splits, p.min_split);
  split = (split + p.align - 1) / p.align * p.align;
  const int start = sid * split;
  if (start >= seq) {
    device::PDLWaitPrimary<kUsePDL>();
    return;
  }
  const int end = min(start + split, seq);
  const int nblk = (end - start + BN - 1) / BN;

  if (threadIdx.x == 0) {
    for (int i = 0; i < S; i++) {
      mbar_init(full + i, 32 * NPROD);
      mbar_init(empty + i, kCons);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();

  if (warp >= kCons) {
    // ---------------- producer ----------------
    const int pw = warp - kCons;
    const int32_t* r2t = p.r2t + static_cast<int64_t>(static_cast<const ReqT*>(p.req)[b]) * p.stride_r2t;
    bool waited = false;
    int loc_next[kLocRegs];
    auto load_locs = [&](int i, int (&out)[kLocRegs]) {
#pragma unroll
      for (int j = 0; j < kLocRegs; j++) {
        const int n = min(start + i * BN + j * 32 + lane, end - 1);
        out[j] = (i < nblk) ? __ldg(r2t + n) : 0;
      }
    };
    load_locs(0, loc_next);
    for (int i = 0; i < nblk; i++) {
      int loc[kLocRegs];
#pragma unroll
      for (int j = 0; j < kLocRegs; j++) loc[j] = loc_next[j];
      load_locs(i + 1, loc_next);
      const int st = i % S;
      if (i >= S) mbar_wait(empty + st, ((i / S) - 1) & 1);
      if (!waited && start + (i + 1) * BN >= seq) {
        device::PDLWaitPrimary<kUsePDL>();
        waited = true;
      }
      char* stage = kbuf + st * BN * kRowBytes;
#pragma unroll
      for (int r = pw; r < BN; r += NPROD) {
        const int l = __shfl_sync(0xffffffffu, r < 32 ? loc[0] : loc[kLocRegs - 1], r % 32);
        const char* src = p.kv + static_cast<int64_t>(l) * p.stride_kv_bytes;
#pragma unroll
        for (int c = lane; c < kChunks; c += 32) cp_async16(stage + swz(r, c), src + c * 16);
      }
      cp_async_arrive(full + st);
    }
    if (!waited) device::PDLWaitPrimary<kUsePDL>();
    return;
  }

  // ---------------- consumers ----------------
  device::PDLWaitPrimary<kUsePDL>();
  const int w = warp;
  const int g = lane / 4;
  const int q = lane % 4;
  const int hh = g & 3;

  // QK B fragments: b0 = Q[g][k0+2q, +1], b1 = Q[g][k0+8+2q, +1]; heads 4..7 are zero.
  uint32_t qb[kQSteps][2];
#pragma unroll
  for (int ks = 0; ks < kQSteps; ks++) {
    const int k0 = (w * kQSteps + ks) * 16;
    const __nv_bfloat16* src = k0 < kD ? p.qn + b * p.stride_qn_t + hh * p.stride_qn_h + k0
                                       : p.qp + b * p.stride_qp_t + hh * p.stride_qp_h + (k0 - kD);
    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(src + 2 * q);
    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(src + 8 + 2 * q);
    qb[ks][0] = g < kH ? v0 : 0u;
    qb[ks][1] = g < kH ? v1 : 0u;
  }

  float acc[kDPerWarp / 16][4];
#pragma unroll
  for (int mt = 0; mt < kDPerWarp / 16; mt++) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
  float m_i = -INFINITY;
  float l_i = 0.f;

  // ldmatrix row/chunk assignment.
  const int a_row = lane % 16;                       // QK A: token row
  const int a_chunk_hi = lane / 16;                  // +8 dims
  const int v_row = (lane % 8) + (lane / 16) * 8;    // PV A (trans): token row
  const int v_chunk_hi = (lane / 8) % 2;             // +8 d

  for (int i = 0; i < nblk; i++) {
    const int st = i % S;
    const int n0 = start + i * BN;
    mbar_wait(full + st, (i / S) & 1);
    const char* stage = kbuf + st * BN * kRowBytes;

    float sacc[kMT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; mt++) sacc[mt][0] = sacc[mt][1] = sacc[mt][2] = sacc[mt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < kQSteps; ks++) {
      const int chunk = (w * kQSteps + ks) * 2 + a_chunk_hi;
#pragma unroll
      for (int mt = 0; mt < kMT; mt++) {
        uint32_t a[4];
        ldsm_x4(a, stage + swz(mt * 16 + a_row, chunk));
        mma_bf16(sacc[mt], a, qb[ks][0], qb[ks][1]);
      }
    }

    float* sp = s_part + (i & 1) * kCons * BN * kH;
    if (q < 2) {
#pragma unroll
      for (int mt = 0; mt < kMT; mt++) {
        *reinterpret_cast<float2*>(sp + (w * BN + mt * 16 + g) * kH + 2 * q) = make_float2(sacc[mt][0], sacc[mt][1]);
        *reinterpret_cast<float2*>(sp + (w * BN + mt * 16 + g + 8) * kH + 2 * q) =
            make_float2(sacc[mt][2], sacc[mt][3]);
      }
    }
    named_bar_sync(1, kCons * 32);

    float sv[kMT][4];
    float tmax = -INFINITY;
#pragma unroll
    for (int ks = 0; ks < kMT; ks++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int t = ks * 16 + 2 * q + (j & 1) + (j >> 1) * 8;
        float v = 0.f;
#pragma unroll
        for (int ww = 0; ww < kCons; ww++) v += sp[(ww * BN + t) * kH + hh];
        v = n0 + t < end ? v * p.scale_log2 : -INFINITY;
        sv[ks][j] = v;
        tmax = fmaxf(tmax, v);
      }
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    const float m_new = fmaxf(m_i, tmax);
    const float alpha = exp2f(m_i - m_new);
    m_i = m_new;
    l_i *= alpha;
    uint32_t pb[kMT][2];
#pragma unroll
    for (int ks = 0; ks < kMT; ks++) {
      float pv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        pv[j] = exp2f(sv[ks][j] - m_new);
        l_i += pv[j];
      }
      pb[ks][0] = g < kH ? pack_bf16(pv[0], pv[1]) : 0u;
      pb[ks][1] = g < kH ? pack_bf16(pv[2], pv[3]) : 0u;
    }

    // acc lane holds heads 2q, 2q+1; their alpha lives in lanes 8q and 8q+4.
    const float al0 = __shfl_sync(0xffffffffu, alpha, (8 * q) & 31);
    const float al1 = __shfl_sync(0xffffffffu, alpha, (8 * q + 4) & 31);
#pragma unroll
    for (int mt = 0; mt < kDPerWarp / 16; mt++) {
      acc[mt][0] *= al0;
      acc[mt][1] *= al1;
      acc[mt][2] *= al0;
      acc[mt][3] *= al1;
    }
#pragma unroll
    for (int ks = 0; ks < kMT; ks++) {
#pragma unroll
      for (int mt = 0; mt < kDPerWarp / 16; mt++) {
        uint32_t a[4];
        const int chunk = (w * kDPerWarp + mt * 16) / 8 + v_chunk_hi;
        ldsm_x4_t(a, stage + swz(ks * 16 + v_row, chunk));
        mma_bf16(acc[mt], a, pb[ks][0], pb[ks][1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + st);
  }

  l_i += __shfl_xor_sync(0xffffffffu, l_i, 1);
  l_i += __shfl_xor_sync(0xffffffffu, l_i, 2);
  const float l0 = __shfl_sync(0xffffffffu, l_i, (8 * q) & 31);
  const float l1 = __shfl_sync(0xffffffffu, l_i, (8 * q + 4) & 31);
  const int64_t base = (static_cast<int64_t>(b) * p.num_splits + sid) * kH;
  if (q < 2) {
    const float inv0 = 1.f / l0;
    const float inv1 = 1.f / l1;
    float* o0 = p.o_part + (base + 2 * q) * kD + w * kDPerWarp + g;
    float* o1 = o0 + kD;
#pragma unroll
    for (int mt = 0; mt < kDPerWarp / 16; mt++) {
      o0[mt * 16] = acc[mt][0] * inv0;
      o1[mt * 16] = acc[mt][1] * inv1;
      o0[mt * 16 + 8] = acc[mt][2] * inv0;
      o1[mt * 16 + 8] = acc[mt][3] * inv1;
    }
  }
  if (w == 0 && q == 0 && g < kH) p.lse[base + g] = m_i + log2f(l_i);
}

template <int BN, int S, int NPROD, typename ReqT, typename SeqT, bool kUsePDL>
struct MlaDecodeSplit {
  static constexpr int kSmem = S * BN * kRowBytes + 2 * kCons * BN * kH * 4 + 2 * S * 8;

  static void run(
      const tvm::ffi::TensorView qn,
      const tvm::ffi::TensorView qp,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView r2t,
      const tvm::ffi::TensorView req,
      const tvm::ffi::TensorView seq,
      const tvm::ffi::TensorView o_part,
      const tvm::ffi::TensorView lse,
      int64_t stride_qn_t,
      int64_t stride_qn_h,
      int64_t stride_qp_t,
      int64_t stride_qp_h,
      int64_t stride_kv,
      int64_t stride_r2t,
      double scale_log2,
      int64_t num_tokens,
      int64_t num_splits,
      int64_t min_split,
      int64_t align) {
    using host::LaunchKernel;
    using host::RuntimeCheck;
    auto kernel = split_kernel<BN, S, NPROD, ReqT, SeqT, kUsePDL>;
    static bool configured = false;
    if (!configured) {
      RuntimeCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess,
          "utu_mla: cudaFuncSetAttribute failed");
      configured = true;
    }
    const Params params{
        .qn = static_cast<const __nv_bfloat16*>(qn.data_ptr()),
        .qp = static_cast<const __nv_bfloat16*>(qp.data_ptr()),
        .kv = static_cast<const char*>(kv.data_ptr()),
        .r2t = static_cast<const int32_t*>(r2t.data_ptr()),
        .req = req.data_ptr(),
        .seq = seq.data_ptr(),
        .o_part = static_cast<float*>(o_part.data_ptr()),
        .lse = static_cast<float*>(lse.data_ptr()),
        .stride_qn_t = stride_qn_t,
        .stride_qn_h = stride_qn_h,
        .stride_qp_t = stride_qp_t,
        .stride_qp_h = stride_qp_h,
        .stride_kv_bytes = stride_kv * 2,
        .stride_r2t = stride_r2t,
        .scale_log2 = static_cast<float>(scale_log2),
        .num_splits = static_cast<int>(num_splits),
        .min_split = static_cast<int>(min_split),
        .align = static_cast<int>(align),
    };
    LaunchKernel(
        dim3(static_cast<unsigned>(num_splits), static_cast<unsigned>(num_tokens)),
        dim3(32 * (kCons + NPROD)),
        qn.device(),
        kSmem)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace utu_mla
