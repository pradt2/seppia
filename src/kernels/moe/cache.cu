#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/moe/cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::cache {
namespace {

constexpr int k_fill_threads = 256;
constexpr int k_fill_unroll = 4;
constexpr std::size_t k_chunk_vec = static_cast<std::size_t>(k_fill_threads) * k_fill_unroll;
constexpr int k_fill_max_blocks = 16;
constexpr int k_ctl_words = 4;
constexpr std::size_t k_align_bytes = 256;
constexpr uint64_t k_pinned_key = ~uint64_t{0};

struct RemapSmem {
    uint64_t key[k_max_experts];
    int32_t slot_of[k_max_experts];
    int32_t victim[k_max_experts];
    uint8_t state[k_max_experts];
    int warp_base[33];
};

struct SplitSmem {
    int32_t slot_of[k_max_experts];
    uint8_t seen[k_max_experts];
    int warp_base[33];
};

struct StageSelectSmem {
    int32_t slot_of[k_max_experts];
    int warp_base[33];
};

__device__ __forceinline__ int block_rank(bool flag, int* warp_base, int& total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warp_base[warp] = __popc(ballot);
    __syncthreads();
    if (warp == 0) {
        const int v = lane < warps ? warp_base[lane] : 0;
        int incl = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += u;
        }
        if (lane < warps) warp_base[lane] = incl - v;
        if (lane == 31) warp_base[32] = incl;
    }
    __syncthreads();
    total = warp_base[32];
    const int rank = warp_base[warp] + __popc(ballot & ((1u << lane) - 1u));
    __syncthreads();
    return rank;
}

__device__ __forceinline__ void copy_plane_jobs(const Plane& pl, std::size_t jobs,
                                                const int32_t* __restrict__ job_expert,
                                                const int32_t* __restrict__ job_slot) {
    const std::size_t tid = threadIdx.x;
    if ((pl.stride_bytes & 15u) == 0) {
        const std::size_t vec = pl.stride_bytes >> 4;
        const std::size_t chunks = (vec + k_chunk_vec - 1) / k_chunk_vec;
        const std::size_t items = chunks * jobs;
        for (std::size_t it = blockIdx.x; it < items; it += gridDim.x) {
            const std::size_t job = it / chunks;
            const std::size_t v0 = (it - job * chunks) * k_chunk_vec + tid;
            const std::size_t dst_slot =
                job_slot != nullptr ? static_cast<std::size_t>(job_slot[job]) : job;
            int source_expert = job_expert[job];
            if (pl.source_index != nullptr) source_expert = pl.source_index[source_expert];
            if (source_expert < 0) continue;
            const auto* src = reinterpret_cast<const uint4*>(
                pl.src + static_cast<std::size_t>(source_expert) * pl.stride_bytes);
            auto* dst = reinterpret_cast<uint4*>(pl.dst + dst_slot * pl.stride_bytes);
            uint4 r[k_fill_unroll];
#pragma unroll
            for (int u = 0; u < k_fill_unroll; ++u) {
                const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                if (v < vec) r[u] = __ldcs(src + v);
            }
#pragma unroll
            for (int u = 0; u < k_fill_unroll; ++u) {
                const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                if (v < vec) dst[v] = r[u];
            }
        }
    } else {
        for (std::size_t job = blockIdx.x; job < jobs; job += gridDim.x) {
            const std::size_t dst_slot =
                job_slot != nullptr ? static_cast<std::size_t>(job_slot[job]) : job;
            int source_expert = job_expert[job];
            if (pl.source_index != nullptr) source_expert = pl.source_index[source_expert];
            if (source_expert < 0) continue;
            const std::byte* src =
                pl.src + static_cast<std::size_t>(source_expert) * pl.stride_bytes;
            std::byte* dst = pl.dst + dst_slot * pl.stride_bytes;
            for (std::size_t b = tid; b < pl.stride_bytes; b += k_fill_threads) dst[b] = src[b];
        }
    }
}

__global__ void seed_kernel(Table t) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < t.experts) {
        t.expert_slot[tid] = tid < t.slots ? tid : -1;
    }
    if (tid < t.slots) {
        t.slot_expert[tid] = tid;
        t.slot_stamp[tid] = 0;
    }
    if (tid < k_ctl_words) {
        t.ctl[tid] = tid == 3 ? static_cast<uint32_t>(t.slots) : 0u;
    }
    if (tid == 0) *t.stats = Stats{};
}

__global__ void seed_profile_kernel(Table t, const int32_t* ids, int resident_slots,
                                    int static_slots) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < t.experts) t.expert_slot[tid] = -1;
    __syncthreads();
    if (tid < t.slots) {
        t.slot_stamp[tid] = 0;
        if (tid < resident_slots) {
            const int expert = ids[tid];
            t.slot_expert[tid] = expert;
            t.expert_slot[expert] = tid;
        } else {
            t.slot_expert[tid] = -1;
        }
    }
    if (tid < k_ctl_words) t.ctl[tid] = tid == 3 ? static_cast<uint32_t>(t.slots) : 0u;
    if (tid == 0) *t.stats = Stats{};
}

__device__ __forceinline__ void copy_migration_jobs(const Plane& pl, std::size_t jobs,
                                                       const int32_t* __restrict__ old_expert,
                                                       const int32_t* __restrict__ source_slot,
                                                       const int32_t* __restrict__ job_slot) {
    const std::size_t tid = threadIdx.x;
    if ((pl.stride_bytes & 15u) == 0) {
        const std::size_t vec = pl.stride_bytes >> 4;
        const std::size_t chunks = (vec + k_chunk_vec - 1) / k_chunk_vec;
        const std::size_t items = chunks * jobs;
        for (std::size_t it = blockIdx.x; it < items; it += gridDim.x) {
            const std::size_t job = it / chunks;
            const std::size_t v0 = (it - job * chunks) * k_chunk_vec + tid;
            const std::size_t src_slot = static_cast<std::size_t>(source_slot[job]);
            const std::size_t dst_slot = static_cast<std::size_t>(job_slot[job]);
            const auto* host_in = reinterpret_cast<const uint4*>(
                pl.src + src_slot * pl.stride_bytes);
            const auto* gpu_in = reinterpret_cast<const uint4*>(
                pl.dst + dst_slot * pl.stride_bytes);
            auto* gpu_out = reinterpret_cast<uint4*>(pl.dst + dst_slot * pl.stride_bytes);
            auto* host_out = reinterpret_cast<uint4*>(const_cast<std::byte*>(pl.src) +
                src_slot * pl.stride_bytes);
            uint4 in[k_fill_unroll];
            uint4 out[k_fill_unroll];
#pragma unroll
            for (int u = 0; u < k_fill_unroll; ++u) {
                const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                if (v < vec) {
                    in[u] = __ldcs(host_in + v);
                    out[u] = gpu_in[v];
                }
            }
#pragma unroll
            for (int u = 0; u < k_fill_unroll; ++u) {
                const std::size_t v = v0 + static_cast<std::size_t>(u) * k_fill_threads;
                if (v < vec) {
                    gpu_out[v] = in[u];
                    host_out[v] = out[u];
                }
            }
        }
    } else {
        for (std::size_t job = blockIdx.x; job < jobs; job += gridDim.x) {
            const std::size_t src_slot = static_cast<std::size_t>(source_slot[job]);
            const std::size_t dst_slot = static_cast<std::size_t>(job_slot[job]);
            const std::byte* host_in = pl.src + src_slot * pl.stride_bytes;
            const std::byte* gpu_in = pl.dst + dst_slot * pl.stride_bytes;
            std::byte* gpu_out = pl.dst + dst_slot * pl.stride_bytes;
            std::byte* host_out = const_cast<std::byte*>(pl.src) + src_slot * pl.stride_bytes;
            for (std::size_t b = tid; b < pl.stride_bytes; b += blockDim.x) {
                const std::byte in = host_in[b];
                const std::byte out = gpu_in[b];
                gpu_out[b] = in;
                host_out[b] = out;
            }
        }
    }
}

__global__ void migrate_finish_kernel(Table t) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < static_cast<int>(t.ctl[2])) {
        const int incoming = t.job_expert[i];
        const int outgoing = t.job_old_expert[i];
        const int source = t.job_source_slot[i];
        t.source_index[incoming] = -1;
        if (outgoing >= 0) t.source_index[outgoing] = source;
    }
}

__global__ void seed_profile_copy_kernel(Plane pl, const int32_t* ids, int slots) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= slots) return;
    const int expert = ids[slot];
    const std::byte* src = pl.src + static_cast<std::size_t>(expert) * pl.stride_bytes;
    std::byte* dst = pl.dst + static_cast<std::size_t>(slot) * pl.stride_bytes;
    for (std::size_t b = threadIdx.x; b < pl.stride_bytes; b += blockDim.x) dst[b] = src[b];
}

__global__ void resize_kernel(Table t, int new_live) {
    const int tid = static_cast<int>(threadIdx.x);
    const int old_live = static_cast<int>(t.ctl[3]);
    if (new_live < old_live) {
        if (tid >= new_live && tid < old_live) {
            const int e = t.slot_expert[tid];
            if (e >= 0) t.expert_slot[e] = -1;
            t.slot_expert[tid] = -1;
            t.slot_stamp[tid] = 0;
        }
    } else if (new_live > old_live) {
        if (tid >= old_live && tid < new_live) {
            t.slot_expert[tid] = -1;
            t.slot_stamp[tid] = 0;
        }
    }
    __syncthreads();
    if (tid == 0) t.ctl[3] = static_cast<uint32_t>(new_live);
}

__global__ void __launch_bounds__(k_max_experts)
remap_kernel(Table t, const int32_t* __restrict__ idx, int n, int32_t* __restrict__ out_idx) {
    __shared__ RemapSmem sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const uint32_t clock = t.ctl[0] + 1u;
    if (t.collect_expert_stats) {
        for (int i = tid; i < n; i += stride) {
            atomicAdd(&t.stats->expert[idx[i]], 1ULL);
        }
    }

    static_assert(1 + k_max_experts / 32 <= 33);
    if (n <= 64 && n <= stride) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (tid == 0) sh.warp_base[0] = 0;
        if (n > 32 && tid < k_max_experts / 32) sh.warp_base[1 + tid] = 0;
        __syncthreads();
        const bool in = tid < n;
        const int e = in ? idx[tid] : 0;
        const int slot = in ? t.expert_slot[e] : 0;
        if (warp < 2) {
            const bool wmiss = __any_sync(0xffffffffu, in && slot < 0);
            if (lane == 0 && wmiss) sh.warp_base[0] = 1;
        }
        __syncthreads();
        if (sh.warp_base[0] == 0) {
            if (n <= 32) {
                if (in) {
                    out_idx[tid] = slot;
                    t.slot_stamp[slot] = clock;
                    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
                    const unsigned peers = __match_any_sync(active, e);
                    const bool first = (peers & ((1u << tid) - 1u)) == 0u;
                    const int unique_hits = __popc(__ballot_sync(active, first));
                    if (tid == 0) {
                        t.ctl[0] = clock;
                        t.ctl[2] = 0u;
                        t.stats->hits += static_cast<unsigned long long>(unique_hits);
                    }
                }
                return;
            }
            if (in) {
                out_idx[tid] = slot;
                t.slot_stamp[slot] = clock;
                atomicOr(reinterpret_cast<uint32_t*>(&sh.warp_base[1 + (e >> 5)]), 1u << (e & 31));
            }
            __syncthreads();
            if (warp == 0) {
                int cnt = (lane < k_max_experts / 32)
                              ? __popc(static_cast<uint32_t>(sh.warp_base[1 + lane]))
                              : 0;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
                if (lane == 0) {
                    t.ctl[0] = clock;
                    t.ctl[2] = 0u;
                    t.stats->hits += static_cast<unsigned long long>(cnt);
                }
            }
            return;
        }
    }

    const int live = static_cast<int>(t.ctl[3]);
    if (tid < t.experts) sh.state[tid] = 0;
    if (tid < live) {
        const uint64_t stamp =
            t.slot_expert[tid] < 0 ? 0ULL : (static_cast<uint64_t>(t.slot_stamp[tid]) + 1ULL);
        sh.key[tid] = tid < t.static_slots ? k_pinned_key
                                           : ((stamp << 32) | static_cast<uint32_t>(tid));
    }
    __syncthreads();

    for (int i = tid; i < n; i += stride) sh.state[idx[i]] = 1;
    __syncthreads();

    const int e = tid;
    bool want = false;
    int slot = -1;
    if (e < t.experts) {
        slot = t.expert_slot[e];
        want = sh.state[e] != 0;
        sh.slot_of[e] = slot;
    }
    const bool hit = want && slot >= 0;
    const bool miss = want && slot < 0;
    if (hit) {
        sh.key[slot] = k_pinned_key;
        t.slot_stamp[slot] = clock;
    }
    int hits = 0;
    (void)block_rank(hit, sh.warp_base, hits);
    int static_hits = 0;
    (void)block_rank(hit && slot < t.static_slots, sh.warp_base, static_hits);
    int misses = 0;
    const int rank = block_rank(miss, sh.warp_base, misses);
    const int dynamic_hits = hits - static_hits;
    const int accepted = min(misses, max(0, live - t.static_slots - dynamic_hits));
    if (accepted > 0 && tid < live && sh.key[tid] != k_pinned_key) {
        const uint64_t k = sh.key[tid];
        int r = 0;
        for (int j = 0; j < live; ++j) r += sh.key[j] < k ? 1 : 0;
        if (r < accepted) sh.victim[r] = tid;
    }
    __syncthreads();

    const bool take = miss && rank < accepted;
    const int victim = take ? sh.victim[rank] : -1;
    if (take) {
        const int old = t.slot_expert[victim];
        if (t.migrate_source) {
            t.job_old_expert[rank] = old;
            t.job_source_slot[rank] = t.source_index[e];
        }
        if (old >= 0) {
            t.expert_slot[old] = -1;
            sh.slot_of[old] = -1;
        }
    }
    __syncthreads();
    if (take) {
        t.expert_slot[e] = victim;
        t.slot_expert[victim] = e;
        t.slot_stamp[victim] = clock;
        t.job_slot[rank] = victim;
        t.job_expert[rank] = e;
        sh.slot_of[e] = victim;
    }
    __syncthreads();

    for (int i = tid; i < n; i += stride) out_idx[i] = sh.slot_of[idx[i]];
    if (tid == 0) {
        t.ctl[0] = clock;
        t.ctl[2] = static_cast<uint32_t>(accepted);
        t.stats->hits += static_cast<unsigned long long>(hits);
        t.stats->misses += static_cast<unsigned long long>(accepted);
    }
}

__global__ void __launch_bounds__(k_max_experts)
split_tiles_kernel(Table t, const TileDesc* __restrict__ in_tiles,
                   const int32_t* __restrict__ in_tiles_n, TileDesc* __restrict__ hit_tiles,
                   int32_t* __restrict__ hit_n, TileDesc* __restrict__ miss_tiles,
                   int32_t* __restrict__ miss_n, int32_t* __restrict__ miss_experts,
                   int32_t* __restrict__ miss_exp_n) {
    __shared__ SplitSmem sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int tiles = *in_tiles_n;
    if (tid < t.experts) {
        sh.slot_of[tid] = t.expert_slot[tid];
        sh.seen[tid] = 0;
    }
    __syncthreads();

    int hit_base = 0;
    int miss_base = 0;
    for (int i0 = 0; i0 < tiles; i0 += stride) {
        const int i = i0 + tid;
        TileDesc td{};
        int slot = -1;
        bool is_hit = false;
        bool is_miss = false;
        if (i < tiles) {
            td = in_tiles[i];
            if (t.collect_expert_stats) {
                atomicAdd(&t.stats->expert[td.expert], static_cast<unsigned long long>(td.pairs));
            }
            sh.seen[td.expert] = 1;
            slot = sh.slot_of[td.expert];
            is_hit = slot >= 0;
            is_miss = !is_hit;
        }
        int h_cnt = 0;
        const int h_pos = block_rank(is_hit, sh.warp_base, h_cnt);
        if (is_hit) {
            TileDesc htd = td;
            htd.expert = slot;
            hit_tiles[hit_base + h_pos] = htd;
        }
        hit_base += h_cnt;

        int m_cnt = 0;
        const int m_pos = block_rank(is_miss, sh.warp_base, m_cnt);
        if (is_miss) {
            miss_tiles[miss_base + m_pos] = td;
        }
        miss_base += m_cnt;
    }
    __syncthreads();

    const bool seen = tid < t.experts && sh.seen[tid] != 0;
    const bool is_hit_exp = seen && sh.slot_of[tid] >= 0;
    const bool is_miss_exp = seen && sh.slot_of[tid] < 0;
    int hits = 0;
    int misses = 0;
    (void)block_rank(is_hit_exp, sh.warp_base, hits);
    const int miss_rank = block_rank(is_miss_exp, sh.warp_base, misses);
    if (is_miss_exp) miss_experts[miss_rank] = tid;
    if (tid == 0) {
        *hit_n = hit_base;
        *miss_n = miss_base;
        *miss_exp_n = misses;
        t.stats->hits += static_cast<unsigned long long>(hits);
        t.stats->misses += static_cast<unsigned long long>(misses);
    }
}

__global__ void __launch_bounds__(k_max_experts)
stage_select_kernel(int experts, const TileDesc* __restrict__ miss_tiles,
                    const int32_t* __restrict__ miss_n, const int32_t* __restrict__ miss_experts,
                    const int32_t* __restrict__ miss_exp_n, int start, int cap,
                    TileDesc* __restrict__ out_tiles, int32_t* __restrict__ out_n,
                    int32_t* __restrict__ batch_count) {
    __shared__ StageSelectSmem sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int total_exp = *miss_exp_n;
    const int count = max(0, min(cap, total_exp - start));
    if (count == 0) {
        if (tid == 0) {
            *out_n = 0;
            *batch_count = 0;
        }
        return;
    }
    if (tid < experts) sh.slot_of[tid] = -1;
    __syncthreads();
    if (tid < count) sh.slot_of[miss_experts[start + tid]] = tid;
    __syncthreads();

    const int tiles = *miss_n;
    int out_base = 0;
    for (int i0 = 0; i0 < tiles; i0 += stride) {
        const int i = i0 + tid;
        TileDesc td{};
        int slot = -1;
        if (i < tiles) {
            td = miss_tiles[i];
            slot = sh.slot_of[td.expert];
        }
        const bool keep = slot >= 0;
        int cnt = 0;
        const int pos = block_rank(keep, sh.warp_base, cnt);
        if (keep) {
            td.expert = slot;
            out_tiles[out_base + pos] = td;
        }
        out_base += cnt;
    }
    if (tid == 0) {
        *out_n = out_base;
        *batch_count = count;
    }
}

__global__ void __launch_bounds__(k_fill_threads) fill_kernel(Table t) {
    const std::size_t jobs = t.ctl[2];
    if (jobs == 0) return;
    if (t.migrate_source) {
        for (int p = 0; p < t.plane_count; ++p) {
            copy_migration_jobs(t.planes[p], jobs, t.job_old_expert,
                                t.job_source_slot, t.job_slot);
        }
    } else {
        for (int p = 0; p < t.plane_count; ++p) {
            copy_plane_jobs(t.planes[p], jobs, t.job_expert, t.job_slot);
        }
    }
}

__global__ void __launch_bounds__(k_fill_threads)
stage_fill_kernel(StagePlanes stage, const int32_t* __restrict__ miss_experts, int start,
                  const int32_t* __restrict__ batch_count) {
    const std::size_t jobs = static_cast<std::size_t>(*batch_count);
    if (jobs == 0) return;
#pragma unroll
    for (int p = 0; p < k_max_stage_planes; ++p) {
        if (p < stage.plane_count) {
            copy_plane_jobs(stage.planes[p], jobs, miss_experts + start, nullptr);
        }
    }
}

unsigned block_threads(int experts) {
    return static_cast<unsigned>(math::align_up(experts, 32));
}

void validate(const Table& t) {
    SEPPIA_CHECK(t.experts > 0 && t.experts <= k_max_experts, "moe::cache: experts out of range");
    SEPPIA_CHECK(t.slots > 0 && t.slots <= t.experts, "moe::cache: slots out of range");
    SEPPIA_CHECK(t.expert_slot != nullptr && t.ctl != nullptr && t.stats != nullptr,
                 "moe::cache: unbound table");
    SEPPIA_CHECK(t.plane_count >= 0 && t.plane_count <= k_max_planes,
                 "moe::cache: plane count out of range");
}

}  // namespace

std::size_t bytes(int experts, int slots) noexcept {
    const auto e = static_cast<std::size_t>(experts);
    const auto s = static_cast<std::size_t>(slots);
    return math::align_up(e * sizeof(int32_t), k_align_bytes) +
           math::align_up(s * sizeof(int32_t), k_align_bytes) * 6 +
           math::align_up(k_ctl_words * sizeof(uint32_t), k_align_bytes) +
           math::align_up(sizeof(Stats), k_align_bytes);
}

Table bind(void* base, int experts, int slots) {
    SEPPIA_CHECK(base != nullptr, "moe::cache::bind: null base");
    auto* p = static_cast<std::byte*>(base);
    std::size_t off = 0;
    auto take = [&](std::size_t n_bytes) -> void* {
        void* q = p + off;
        off += math::align_up(n_bytes, k_align_bytes);
        return q;
    };
    const auto e = static_cast<std::size_t>(experts);
    const auto s = static_cast<std::size_t>(slots);
    Table t{};
    t.expert_slot = static_cast<int32_t*>(take(e * sizeof(int32_t)));
    t.slot_expert = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.slot_stamp = static_cast<uint32_t*>(take(s * sizeof(uint32_t)));
    t.job_slot = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.job_expert = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.job_old_expert = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.job_source_slot = static_cast<int32_t*>(take(s * sizeof(int32_t)));
    t.ctl = static_cast<uint32_t*>(take(k_ctl_words * sizeof(uint32_t)));
    t.stats = static_cast<Stats*>(take(sizeof(Stats)));
    t.experts = experts;
    t.slots = slots;
    t.live_slots = slots;
    t.min_occupied_slots = slots;
    t.has_remapped = slots < experts;
    return t;
}

void seed(const Table& t, cudaStream_t stream) {
    validate(t);
    seed_kernel<<<1, block_threads(t.experts), 0, stream>>>(t);
    CUDA_CHECK(cudaGetLastError());
    for (int p = 0; p < t.plane_count; ++p) {
        const Plane& pl = t.planes[static_cast<std::size_t>(p)];
        SEPPIA_CHECK(pl.src != nullptr && pl.dst != nullptr && pl.stride_bytes > 0,
                     "moe::cache::seed: invalid plane");
        SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(pl.src) & 15u) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(pl.dst) & 15u) == 0,
                     "moe::cache::seed: plane must be 16-byte aligned");
        CUDA_CHECK(cudaMemcpyAsync(pl.dst, pl.src,
                                   static_cast<std::size_t>(t.slots) * pl.stride_bytes,
                                   cudaMemcpyDefault, stream));
    }
}

void seed_profile(const Table& t, const int32_t* ids, int static_slots, cudaStream_t stream) {
    validate(t);
    SEPPIA_CHECK(ids != nullptr && static_slots > 0 && static_slots <= t.slots,
                 "moe::cache::seed_profile: invalid expert id list");
    Table seeded = t;
    seeded.static_slots = static_slots;
    seed_profile_kernel<<<1, block_threads(t.experts), 0, stream>>>(seeded, ids, static_slots,
                                                                    static_slots);
    CUDA_CHECK(cudaGetLastError());
    for (int p = 0; p < t.plane_count; ++p) {
        const Plane& pl = t.planes[static_cast<std::size_t>(p)];
        SEPPIA_CHECK(pl.src != nullptr && pl.dst != nullptr && pl.stride_bytes > 0,
                     "moe::cache::seed_profile: invalid plane");
        SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(pl.src) & 15u) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(pl.dst) & 15u) == 0,
                     "moe::cache::seed_profile: plane must be 16-byte aligned");
        seed_profile_copy_kernel<<<static_cast<unsigned>(static_slots), 256, 0, stream>>>(
            pl, ids, static_slots);
        CUDA_CHECK(cudaGetLastError());
    }
    const_cast<Table&>(t).static_slots = static_slots;
}

void seed_dynamic(const Table& t, const int32_t* ids, int resident_slots,
                  int32_t* source_index, cudaStream_t stream) {
    validate(t);
    SEPPIA_CHECK(ids != nullptr && resident_slots > 0 && resident_slots <= t.slots &&
                     source_index != nullptr,
                 "moe::cache::seed_dynamic: invalid input");
    Table seeded = t;
    seeded.source_index = source_index;
    seeded.migrate_source = true;
    seed_profile_kernel<<<1, block_threads(t.experts), 0, stream>>>(seeded, ids, resident_slots, 0);
    CUDA_CHECK(cudaGetLastError());
    for (int p = 0; p < t.plane_count; ++p) {
        const Plane& pl = t.planes[static_cast<std::size_t>(p)];
        seed_profile_copy_kernel<<<static_cast<unsigned>(resident_slots), 256, 0, stream>>>(
            pl, ids, resident_slots);
        CUDA_CHECK(cudaGetLastError());
    }
    auto& mut = const_cast<Table&>(t);
    mut.source_index = source_index;
    mut.migrate_source = true;
}

void resize(Table& t, int live_slots, cudaStream_t stream) {
    validate(t);
    SEPPIA_CHECK(live_slots > 0 && live_slots <= t.slots,
                 "moe::cache::resize: live_slots out of range");
    resize_kernel<<<1, block_threads(t.experts), 0, stream>>>(t, live_slots);
    CUDA_CHECK(cudaGetLastError());
    t.live_slots = live_slots;
    t.min_occupied_slots = std::min(t.min_occupied_slots, live_slots);
    if (live_slots < t.experts) t.has_remapped = true;
}

void remap(const Table& t, const int32_t* idx, int n, int32_t* out, cudaStream_t stream) {
    SEPPIA_CHECK(idx != nullptr && out != nullptr && n > 0, "moe::cache::remap: invalid input");
    SEPPIA_CHECK(n <= t.live_slots || t.live_slots == t.experts,
                 "moe::cache::remap: active set may exceed slot pool");
    remap_kernel<<<1, block_threads(t.experts), 0, stream>>>(t, idx, n, out);
    CUDA_CHECK(cudaGetLastError());
}

void split_tiles(const Table& t, const RouteWork& work, TileDesc* hit_tiles, int32_t* hit_n,
                 TileDesc* miss_tiles, int32_t* miss_n, int32_t* miss_experts, int32_t* miss_exp_n,
                 cudaStream_t stream) {
    SEPPIA_CHECK(work.tiles != nullptr && work.tiles_n != nullptr && hit_tiles != nullptr &&
                     hit_n != nullptr && miss_tiles != nullptr && miss_n != nullptr &&
                     miss_experts != nullptr && miss_exp_n != nullptr,
                 "moe::cache::split_tiles: invalid input");
    split_tiles_kernel<<<1, block_threads(t.experts), 0, stream>>>(
        t, work.tiles, work.tiles_n, hit_tiles, hit_n, miss_tiles, miss_n, miss_experts,
        miss_exp_n);
    CUDA_CHECK(cudaGetLastError());
}

void stage_batch(int experts, const TileDesc* miss_tiles, const int32_t* miss_n,
                 const int32_t* miss_experts, const int32_t* miss_exp_n, int start, int cap,
                 TileDesc* out_tiles, int32_t* out_n, int32_t* batch_count,
                 const StagePlanes& stage, int sms, cudaStream_t stream) {
    SEPPIA_CHECK(experts > 0 && experts <= k_max_experts && cap > 0 && start >= 0 &&
                     miss_tiles != nullptr && miss_n != nullptr && miss_experts != nullptr &&
                     miss_exp_n != nullptr && out_tiles != nullptr && out_n != nullptr &&
                     batch_count != nullptr && stage.plane_count >= 0 &&
                     stage.plane_count <= k_max_stage_planes,
                 "moe::cache::stage_batch: invalid input");
    stage_select_kernel<<<1, block_threads(experts), 0, stream>>>(
        experts, miss_tiles, miss_n, miss_experts, miss_exp_n, start, cap, out_tiles, out_n,
        batch_count);
    CUDA_CHECK(cudaGetLastError());
    const unsigned grid = static_cast<unsigned>((sms > 0 && sms < k_fill_max_blocks) ? sms : k_fill_max_blocks);
    stage_fill_kernel<<<grid, k_fill_threads, 0, stream>>>(stage, miss_experts, start, batch_count);
    CUDA_CHECK(cudaGetLastError());
}

void fill(const Table& t, int sms, cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>(
        (sms > 0 && sms < k_fill_max_blocks) ? sms : k_fill_max_blocks);
    fill_kernel<<<grid, k_fill_threads, 0, stream>>>(t);
    CUDA_CHECK(cudaGetLastError());
    if (t.migrate_source) {
        migrate_finish_kernel<<<static_cast<unsigned>((t.slots + k_fill_threads - 1) / k_fill_threads),
                                k_fill_threads, 0, stream>>>(t);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace seppia::kernels::moe::cache
