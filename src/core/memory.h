#pragma once

#include "core/math.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>

namespace seppia::cuda {

inline constexpr std::size_t k_default_pin_headroom_bytes = std::size_t{512} << 20;

class DeviceBuffer {
  public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void zero_async(Stream stream);
    void copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream,
                              std::size_t offset_bytes = 0);

    void* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void require_range(std::size_t offset_bytes, std::size_t count_bytes, const char* op) const;

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

class PinnedHost {
  public:
    PinnedHost() noexcept = default;
    explicit PinnedHost(std::size_t bytes, std::size_t headroom_bytes = 0);
    ~PinnedHost() noexcept;

    PinnedHost(const PinnedHost&) = delete;
    PinnedHost& operator=(const PinnedHost&) = delete;
    PinnedHost(PinnedHost&& other) noexcept;
    PinnedHost& operator=(PinnedHost&& other) noexcept;

    static PinnedHost unpinned(std::size_t bytes);
    static std::size_t total_pinned_bytes() noexcept;

    bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
             const char* perf_key = "host_pin_pageable", std::string* error_out = nullptr);
    bool shrink_in_place(std::size_t bytes, std::size_t headroom_bytes = 0,
                         const char* perf_key = "host_pin_pageable",
                         std::string* error_out = nullptr);
    void unpin() noexcept;

    std::byte* data() const noexcept { return data_; }
    void* device_ptr() const noexcept;
    void* device_ptr(std::string* error_out) const;
    std::size_t bytes() const noexcept { return bytes_; }
    bool is_pinned() const noexcept { return is_pinned_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    struct UnpinnedTag {};

    PinnedHost(std::size_t bytes, UnpinnedTag);
    bool pin_impl(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes,
                  const char* perf_key, std::string* error_out, bool check_available_ram);

    std::byte* data_ = nullptr;
    std::byte* pinned_base_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t pinned_bytes_ = 0;
    bool is_pinned_ = false;
};

class MappedHost {
  public:
    MappedHost() noexcept = default;
    explicit MappedHost(std::size_t bytes);
    ~MappedHost() noexcept;

    MappedHost(const MappedHost&) = delete;
    MappedHost& operator=(const MappedHost&) = delete;
    MappedHost(MappedHost&& other) noexcept;
    MappedHost& operator=(MappedHost&& other) noexcept;

    void* data() const noexcept { return data_; }
    void* device_ptr() const noexcept { return device_ptr_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void* data_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t reserved_bytes_ = 0;
};

namespace detail {

inline std::string format_mib(std::size_t bytes) {
    char buf[32];
    const double mib = static_cast<double>(bytes) / static_cast<double>(std::size_t{1} << 20);
    std::snprintf(buf, sizeof(buf), "%.1f", mib);
    return buf;
}

constexpr std::optional<std::size_t> align_pin_bytes(std::size_t bytes,
                                                     std::size_t page_bytes) noexcept {
    if (bytes == 0 || page_bytes == 0) return std::nullopt;
    if (bytes > std::numeric_limits<std::size_t>::max() - (page_bytes - 1)) return std::nullopt;
    return math::align_up(bytes, page_bytes);
}

constexpr bool fits_pin_quota(std::size_t bytes, std::size_t pinned_bytes, std::size_t limit_bytes,
                              std::size_t page_bytes) noexcept {
    const auto span = align_pin_bytes(bytes, page_bytes);
    return span.has_value() && *span <= limit_bytes && pinned_bytes <= limit_bytes - *span;
}

}  // namespace detail

std::optional<PinnedHost> try_pin(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes,
                                  std::string* error_out = nullptr,
                                  const char* perf_key = "host_pin_pageable");
std::optional<MappedHost> try_map(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes);

}  // namespace seppia::cuda
