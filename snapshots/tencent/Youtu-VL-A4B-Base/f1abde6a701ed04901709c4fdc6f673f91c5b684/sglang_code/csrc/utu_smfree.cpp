// SM-free point-to-point exchange: copy engines move the data, stream memory
// operations (executed by the GPU front end) do the cross-rank handshake.  No
// kernel is launched, so the transfers overlap with full-SM GEMMs.
//
// Every rank owns a symmetric receive buffer and an int32 flag pad [2][world]:
//   ARRIVED[q] : rank q's chunk for epoch e landed in this rank's buffer
//   GO[k]      : ring chain for all-gathers (see send)
// Epochs increase monotonically, so flags never need resetting.  Each memory
// operation costs ~3 us of front-end time on H200 (peer addresses reject
// CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER), so the protocol keeps them to one
// write per copy plus the optional chain; buffer reuse is made safe by double
// buffering one level up (utu_smfree.Exchange).

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace {

enum { ARRIVED = 0, GO = 1 };

void check(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* msg = nullptr;
    cuGetErrorString(r, &msg);
    TORCH_CHECK(false, what, ": ", msg ? msg : "unknown");
  }
}

void check(cudaError_t r, const char* what) { TORCH_CHECK(r == cudaSuccess, what, ": ", cudaGetErrorString(r)); }

inline CUstream as_stream(int64_t s) { return reinterpret_cast<CUstream>(s); }

inline CUdeviceptr flag(const std::vector<int64_t>& pads, int owner, int kind, int slot, int world) {
  return static_cast<CUdeviceptr>(pads[owner] + 4 * (kind * world + slot));
}

class MemOps {
 public:
  explicit MemOps(CUstream s) : s_(s) {}
  ~MemOps() noexcept(false) { flush(); }

  void wait_geq(CUdeviceptr addr, uint32_t v) {
    CUstreamBatchMemOpParams p{};
    p.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    p.waitValue.address = addr;
    p.waitValue.value = v;
    p.waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    ops_.push_back(p);
  }

  void write(CUdeviceptr addr, uint32_t v) {
    CUstreamBatchMemOpParams p{};
    p.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    p.writeValue.address = addr;
    p.writeValue.value = v;
    p.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    ops_.push_back(p);
  }

  void flush() {
    if (ops_.empty()) return;
    check(cuStreamBatchMemOp(s_, static_cast<unsigned>(ops_.size()), ops_.data(), 0), "cuStreamBatchMemOp");
    ops_.clear();
  }

 private:
  CUstream s_;
  std::vector<CUstreamBatchMemOpParams> ops_;
};

cudaEvent_t event() {
  static cudaEvent_t ev = nullptr;
  if (ev == nullptr) check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
  return ev;
}

// Device-to-device copy into a multicast address.  The driver attributes the multicast
// range to the rank that created it, so there a CUDA graph runs it as a copy kernel
// (cudaMemcpyBatchAsync with the overlap-with-compute hint cannot be captured).
void mc_memcpy(int64_t dst, int64_t src, size_t n, cudaStream_t s, const char* what) {
  check(cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), n,
                        cudaMemcpyDeviceToDevice, s),
        what);
}

}  // namespace

void stream_wait_geq(int64_t stream, std::vector<int64_t> addrs, int64_t value) {
  MemOps ops(as_stream(stream));
  for (auto a : addrs) ops.wait_geq(static_cast<CUdeviceptr>(a), static_cast<uint32_t>(value));
}

// On `comm` (after the work queued so far on `compute`): for each i, copy
// nbytes[i] from srcs[i] to the address dsts[i] in rank dests[i]'s receive
// buffer, then set ARRIVED[rank] = epoch on that rank (fenced write, so the data
// is visible first).  With chain set the dests must be the ring rank + 1,
// rank + 2, ...: step k >= 2 also waits for GO[k] from rank + 1, posted once its
// step k - 1 copy to the same destination finished, so each destination ingests
// one copy at a time even when ranks drift apart.
void send(std::vector<int64_t> pads, int64_t rank, int64_t world, int64_t epoch, int64_t compute, int64_t comm,
          std::vector<int64_t> dests, std::vector<int64_t> dsts, std::vector<int64_t> srcs,
          std::vector<int64_t> nbytes, bool chain) {
  const int r = static_cast<int>(rank), w = static_cast<int>(world);
  const uint32_t e = static_cast<uint32_t>(epoch);
  CUstream cs = as_stream(comm);
  check(cudaEventRecord(event(), as_stream(compute)), "record");
  check(cudaStreamWaitEvent(cs, event(), 0), "wait");
  MemOps ops(cs);
  for (size_t i = 0; i < dests.size(); ++i) {
    const int d = static_cast<int>(dests[i]);
    const int k = static_cast<int>(i) + 1;
    if (chain && k >= 2) ops.wait_geq(flag(pads, r, GO, k, w), e);
    ops.flush();
    check(cudaMemcpyAsync(reinterpret_cast<void*>(dsts[i]), reinterpret_cast<const void*>(srcs[i]), nbytes[i],
                          cudaMemcpyDeviceToDevice, cs),
          "send");
    if (chain && k + 1 < w) ops.write(flag(pads, (r + w - 1) % w, GO, k + 1, w), e);
    ops.write(flag(pads, d, ARRIVED, r, w), e);
  }
}

// NVLS multicast all-gather piece by piece on `comm` (after `compute`): copy bytes
// [bounds[p], bounds[p + 1]) of src to the multicast address dst_mc + bounds[p], then
// broadcast flags_mc[p] = *stage (the epoch, kept in device memory so the sequence also
// works inside a CUDA graph).  Stream memops reject multicast addresses, so the flag is
// broadcast by 4-byte copies; the copy engine runs them in stream order, after the piece.
void mc_copy(int64_t compute, int64_t comm, int64_t dst_mc, int64_t src, std::vector<int64_t> bounds,
             int64_t stage, int64_t flags_mc) {
  CUstream cs = as_stream(comm);
  check(cudaEventRecord(event(), as_stream(compute)), "record");
  check(cudaStreamWaitEvent(cs, event(), 0), "wait");
  for (size_t p = 0; p + 1 < bounds.size(); ++p) {
    if (bounds[p + 1] > bounds[p])
      mc_memcpy(dst_mc + bounds[p], src + bounds[p], bounds[p + 1] - bounds[p], cs, "mc piece");
    mc_memcpy(flags_mc + 4 * p, stage, 4, cs, "mc flag");
  }
}

// Broadcast flag_mc = *stage on `stream` once the work queued on it completed.
void mc_signal(int64_t stream, int64_t stage, int64_t flag_mc) {
  mc_memcpy(flag_mc, stage, 4, as_stream(stream), "mc signal");
}

// A view of t's memory that does not keep it alive.
torch::Tensor weak_view(const torch::Tensor& t) {
  return torch::from_blob(t.data_ptr(), t.sizes(), t.strides(), t.options());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stream_wait_geq", &stream_wait_geq);
  m.def("send", &send);
  m.def("mc_copy", &mc_copy);
  m.def("mc_signal", &mc_signal);
  m.def("weak_view", &weak_view);
}
