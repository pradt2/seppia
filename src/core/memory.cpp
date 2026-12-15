#include "core/memory.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

std::atomic<std::size_t> g_pinned_bytes{0};

std::string format_pin_quota_error(std::size_t span, std::size_t cur, std::size_t limit) {
    return "requested " + detail::format_mib(span) + " MiB + currently pinned " +
           detail::format_mib(cur) + " MiB exceeds host pin limit " + detail::format_mib(limit) +
           " MiB (override via SEPPIA_HOST_PIN_LIMIT_MB)";
}

std::size_t align_page_checked(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::PinnedHost: bytes must be nonzero");
    const auto aligned = detail::align_pin_bytes(bytes, os::page_size_bytes());
    if (!aligned) throw std::bad_alloc();
    return *aligned;
}

bool check_ram_headroom(const os::HostMemInfo& mem, std::size_t bytes, std::size_t headroom_bytes,
                        std::string* error_out) {
    if (bytes == 0) {
        if (error_out) *error_out = "requested 0 bytes";
        return false;
    }
    if (mem.total_bytes == 0) return true;
    const std::size_t avail = mem.effective_available_bytes();
    if (bytes > avail || headroom_bytes > avail - bytes) {
        if (error_out) {
            *error_out = "requested " + detail::format_mib(bytes) +
                         " MiB exceeds available host RAM " + detail::format_mib(avail) +
                         " MiB (headroom " + detail::format_mib(headroom_bytes) + " MiB)";
        }
        return false;
    }
    return true;
}

bool can_reserve_pin(std::size_t bytes, std::size_t headroom_bytes, std::string* error_out) {
    if (bytes == 0) {
        if (error_out) *error_out = "requested 0 bytes";
        return false;
    }
    const std::size_t pg = os::page_size_bytes();
    const auto aligned = detail::align_pin_bytes(bytes, pg);
    if (!aligned) {
        if (error_out) *error_out = "requested size overflows page alignment";
        return false;
    }
    const std::size_t span = *aligned;
    if (!check_ram_headroom(os::host_mem_info(), span, headroom_bytes, error_out)) return false;
    const std::size_t limit = os::host_pin_limit_bytes();
    const std::size_t cur = g_pinned_bytes.load(std::memory_order_relaxed);
    if (!detail::fits_pin_quota(span, cur, limit, pg)) {
        if (error_out) *error_out = format_pin_quota_error(span, cur, limit);
        return false;
    }
    return true;
}

bool reserve_pin_quota(std::size_t span, std::string* error_out) {
    const std::size_t limit = os::host_pin_limit_bytes();
    std::size_t cur = g_pinned_bytes.load(std::memory_order_relaxed);
    for (;;) {
        if (span > limit || cur > limit - span) {
            if (error_out) *error_out = format_pin_quota_error(span, cur, limit);
            return false;
        }
        if (g_pinned_bytes.compare_exchange_weak(cur, cur + span, std::memory_order_acq_rel,
                                                 std::memory_order_relaxed)) {
            return true;
        }
    }
}

}  // namespace

DeviceBuffer::DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) return;
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        CUDA_CHECK(err);
    }
    data_ = ptr;
}

DeviceBuffer::~DeviceBuffer() noexcept { reset(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

void DeviceBuffer::require_range(std::size_t offset_bytes, std::size_t count_bytes,
                                 const char* op) const {
    if (offset_bytes > bytes_ || count_bytes > bytes_ - offset_bytes) {
        throw std::out_of_range(std::string("cuda::DeviceBuffer::") + op + ": range out of bounds");
    }
}

void DeviceBuffer::zero_async(Stream stream) {
    if (bytes_ == 0) return;
    CUDA_CHECK(cudaMemsetAsync(data_, 0, bytes_, stream));
}

void DeviceBuffer::copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream,
                                        std::size_t offset_bytes) {
    require_range(offset_bytes, count_bytes, "copy_from_host_async");
    if (count_bytes == 0) return;
    if (data_ == nullptr || src == nullptr) {
        throw std::invalid_argument("cuda::DeviceBuffer::copy_from_host_async: null pointer");
    }
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(data_) + offset_bytes, src, count_bytes,
                               cudaMemcpyHostToDevice, stream));
}

void DeviceBuffer::reset() noexcept {
    if (data_ != nullptr) {
        (void)cudaFree(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
}

PinnedHost::PinnedHost(std::size_t bytes, UnpinnedTag) {
    constexpr std::size_t k_huge_bytes = std::size_t{2} << 20;
    mapped_bytes_ = align_page_checked(bytes);
    data_ = static_cast<std::byte*>(
        mapped_bytes_ >= k_huge_bytes ? os::alloc_host_huge(mapped_bytes_)
                                      : os::alloc_host(mapped_bytes_));
    bytes_ = bytes;
}

PinnedHost PinnedHost::unpinned(std::size_t bytes) { return PinnedHost(bytes, UnpinnedTag{}); }

std::size_t PinnedHost::total_pinned_bytes() noexcept {
    return g_pinned_bytes.load(std::memory_order_relaxed);
}

PinnedHost::PinnedHost(std::size_t bytes, std::size_t headroom_bytes)
    : PinnedHost(bytes, UnpinnedTag{}) {
    (void)pin(0, bytes_, headroom_bytes, "host_pin_pageable");
}

bool PinnedHost::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes,
                     const char* perf_key, std::string* error_out) {
    return pin_impl(offset_bytes, bytes, headroom_bytes, perf_key, error_out, true);
}

bool PinnedHost::pin_impl(std::size_t offset_bytes, std::size_t bytes,
                          std::size_t headroom_bytes, const char* perf_key,
                          std::string* error_out, bool check_available_ram) {
    if (error_out) error_out->clear();
    if (!data_ || bytes == 0 || offset_bytes >= bytes_) {
        unpin();
        return true;
    }
    const std::size_t clamped = std::min(bytes, bytes_ - offset_bytes);
    const std::size_t pg = os::page_size_bytes();
    const std::size_t start = (offset_bytes / pg) * pg;
    const std::size_t end = std::min(mapped_bytes_, math::align_up(offset_bytes + clamped, pg));
    const std::size_t span = end - start;
    if (span == 0) {
        unpin();
        return true;
    }
    if (is_pinned_ && pinned_base_ == data_ + start && pinned_bytes_ == span) return true;

    unpin();
    const os::HostMemInfo mem = os::host_mem_info();
    const std::size_t eff_headroom =
        headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes();
    if (check_available_ram && !check_ram_headroom(mem, span, eff_headroom, error_out)) {
        if (perf_key) perf::state().note(perf_key, "low_host_ram");
        return false;
    }
    if (!reserve_pin_quota(span, error_out)) {
        if (perf_key) perf::state().note(perf_key, "pin_quota");
        return false;
    }

    const std::size_t raw_phys =
        mem.available_bytes >= mem.reclaimable_ws_bytes
            ? (mem.available_bytes - mem.reclaimable_ws_bytes)
            : 0;
    if (mem.reclaimable_ws_bytes > 0 && (span > raw_phys || eff_headroom > raw_phys - span)) {
        os::trim_working_set(std::size_t{256} << 20);
    }

    const cudaError_t err =
        cudaHostRegister(data_ + start, span, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (err == cudaSuccess) {
        pinned_base_ = data_ + start;
        pinned_bytes_ = span;
        is_pinned_ = true;
        return true;
    }
    g_pinned_bytes.fetch_sub(span, std::memory_order_acq_rel);
    (void)cudaGetLastError();
    if (error_out) {
        *error_out = "cudaHostRegister(" + detail::format_mib(span) + " MiB) failed: " +
                     cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")";
    }
    if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    return false;
}

bool PinnedHost::shrink_in_place(std::size_t bytes, std::size_t headroom_bytes,
                                  const char* perf_key, std::string* error_out) {
    if (error_out) error_out->clear();
    if (bytes == 0 || bytes > bytes_ || data_ == nullptr) {
        if (error_out) *error_out = "invalid PinnedHost shrink size";
        return false;
    }
    if (bytes == bytes_) return true;
    unpin();
    const std::size_t new_mapped = align_page_checked(bytes);
    if (new_mapped < mapped_bytes_) {
        os::free_host(data_ + new_mapped, mapped_bytes_ - new_mapped);
    }
    bytes_ = bytes;
    mapped_bytes_ = new_mapped;
    // The compacted range is already committed and resident in this allocation. Re-register
    // it without treating those same pages as a second RAM allocation; pin quota is still checked.
    return pin_impl(0, bytes_, headroom_bytes, perf_key, error_out, false);
}

void PinnedHost::unpin() noexcept {
    if (is_pinned_ && pinned_base_ != nullptr) {
        (void)cudaHostUnregister(pinned_base_);
        g_pinned_bytes.fetch_sub(pinned_bytes_, std::memory_order_acq_rel);
    }
    pinned_base_ = nullptr;
    pinned_bytes_ = 0;
    is_pinned_ = false;
}

void* PinnedHost::device_ptr() const noexcept { return device_ptr(nullptr); }

void* PinnedHost::device_ptr(std::string* error_out) const {
    if (error_out) error_out->clear();
    if (!is_pinned_ || pinned_base_ != data_) {
        if (error_out) *error_out = "cudaHostGetDevicePointer failed: buffer is not pinned";
        return nullptr;
    }
    void* dev = nullptr;
    const cudaError_t err = cudaHostGetDevicePointer(&dev, data_, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        if (error_out) {
            *error_out = std::string("cudaHostGetDevicePointer failed: ") + cudaGetErrorName(err) +
                         " (" + cudaGetErrorString(err) + ")";
        }
        return nullptr;
    }
    return dev;
}

PinnedHost::~PinnedHost() noexcept { reset(); }

PinnedHost::PinnedHost(PinnedHost&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      pinned_base_(std::exchange(other.pinned_base_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      pinned_bytes_(std::exchange(other.pinned_bytes_, 0)),
      is_pinned_(std::exchange(other.is_pinned_, false)) {}

PinnedHost& PinnedHost::operator=(PinnedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        pinned_base_ = std::exchange(other.pinned_base_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        pinned_bytes_ = std::exchange(other.pinned_bytes_, 0);
        is_pinned_ = std::exchange(other.is_pinned_, false);
    }
    return *this;
}

void PinnedHost::reset() noexcept {
    unpin();
    if (data_ != nullptr) {
        os::free_host(data_, mapped_bytes_);
        data_ = nullptr;
    }
    bytes_ = 0;
    mapped_bytes_ = 0;
}

MappedHost::MappedHost(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::MappedHost: bytes must be nonzero");
    const std::size_t reserved_bytes = align_page_checked(bytes);
    std::string quota_err;
    if (!reserve_pin_quota(reserved_bytes, &quota_err)) {
        throw std::runtime_error("cuda::MappedHost: " + quota_err);
    }
    void* ptr = nullptr;
    const cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (err != cudaSuccess) {
        g_pinned_bytes.fetch_sub(reserved_bytes, std::memory_order_acq_rel);
        (void)cudaGetLastError();
        CUDA_CHECK(err);
    }
    void* dev = nullptr;
    const cudaError_t dev_err = cudaHostGetDevicePointer(&dev, ptr, 0);
    if (dev_err != cudaSuccess) {
        (void)cudaFreeHost(ptr);
        g_pinned_bytes.fetch_sub(reserved_bytes, std::memory_order_acq_rel);
        CUDA_CHECK(dev_err);
    }
    std::memset(ptr, 0, bytes);
    data_ = ptr;
    device_ptr_ = dev;
    bytes_ = bytes;
    reserved_bytes_ = reserved_bytes;
}

MappedHost::~MappedHost() noexcept { reset(); }

MappedHost::MappedHost(MappedHost&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      device_ptr_(std::exchange(other.device_ptr_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)) {}

MappedHost& MappedHost::operator=(MappedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        device_ptr_ = std::exchange(other.device_ptr_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
    }
    return *this;
}

void MappedHost::reset() noexcept {
    if (data_ != nullptr) {
        (void)cudaFreeHost(data_);
        g_pinned_bytes.fetch_sub(reserved_bytes_, std::memory_order_acq_rel);
        data_ = nullptr;
    }
    device_ptr_ = nullptr;
    bytes_ = 0;
    reserved_bytes_ = 0;
}

std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes,
                                  std::string* error_out, const char* perf_key) {
    if (error_out) error_out->clear();
    if (!can_reserve_pin(bytes, headroom_bytes, error_out)) return std::nullopt;
    try {
        PinnedHost buf = PinnedHost::unpinned(bytes);
        if (!buf.pin(0, bytes, headroom_bytes, perf_key, error_out)) {
            return std::nullopt;
        }
        return buf;
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        if (error_out && error_out->empty()) *error_out = e.what();
        return std::nullopt;
    } catch (...) {
        (void)cudaGetLastError();
        if (error_out && error_out->empty()) *error_out = "unknown host allocation failure";
        return std::nullopt;
    }
}

std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes) {
    if (!can_reserve_pin(bytes, headroom_bytes, nullptr)) return std::nullopt;
    try {
        return MappedHost(bytes);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

}  // namespace seppia::cuda
