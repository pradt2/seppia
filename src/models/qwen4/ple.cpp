#include "core/os.h"
#include "models/qwen4/ple.h"

#include "core/check.h"
#include "core/gguf.h"
#include "core/math.h"
#include "models/common/weight_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_prime_stride = 10007ULL;
constexpr std::size_t k_direct_fallback_align_bytes = 4096;

std::size_t ple_ram_headroom_bytes() noexcept {
    const os::HostMemInfo mem = os::host_mem_info();
    if (mem.total_bytes == 0) return 0;
    return std::clamp(mem.total_bytes / 8, std::size_t{1} << 30, std::size_t{4} << 30);
}

struct DirectBounce {
    std::byte* data = nullptr;
    std::size_t capacity_bytes = 0;
    std::size_t align_bytes = 0;

    DirectBounce() noexcept = default;
    ~DirectBounce() noexcept { os::free_aligned(data); }
    DirectBounce(const DirectBounce&) = delete;
    DirectBounce& operator=(const DirectBounce&) = delete;

    std::byte* ensure(std::size_t need_bytes, std::size_t need_align_bytes) {
        if (data == nullptr || capacity_bytes < need_bytes || align_bytes < need_align_bytes) {
            std::byte* fresh =
                static_cast<std::byte*>(os::alloc_aligned(need_bytes, need_align_bytes));
            os::free_aligned(data);
            data = fresh;
            capacity_bytes = need_bytes;
            align_bytes = need_align_bytes;
        }
        return data;
    }
};

template <class Fn>
void dispatch_range(std::size_t count, Fn&& fn) {
    if (count < 1024) {
        fn(0, count);
        return;
    }
    const std::size_t threads = std::min<std::size_t>(
        4, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        fn(0, count);
        return;
    }
    const std::size_t chunk = (count + threads - 1) / threads;
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    try {
        for (std::size_t t = 1; t < threads; ++t) {
            const std::size_t b = t * chunk;
            const std::size_t e = std::min(count, b + chunk);
            if (b < e) {
                workers.emplace_back([&, b, e] {
                    try {
                        fn(b, e);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err_ptr) err_ptr = std::current_exception();
                    }
                });
            }
        }
        fn(0, std::min(count, chunk));
    } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err_ptr) err_ptr = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (err_ptr) std::rethrow_exception(err_ptr);
}

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

inline void touch_row(const std::byte* src, std::size_t rb) noexcept {
    const auto* p = reinterpret_cast<const volatile std::byte*>(src);
    (void)p[0];
    if (rb > 1) (void)p[rb - 1];
}

}  // namespace

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    p.n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.n_heads > 0 ? (p.embed_dim / p.n_heads) : k_ple_head_dim;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;

    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.n_heads > 0 && p.n_heads <= k_max_ple_heads, "ple: invalid n_heads");

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (math::splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    uint64_t prime = base_vocab - 1;
    for (int skip = 0; skip < ple_index * p.n_heads; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    if (bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr) {
        const gguf::File& f = *bundle.gguf();
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        const auto mults = model::gguf_u64_array(f, pfx + "ple.layer_multipliers");
        const auto offs = model::gguf_u64_array(f, pfx + "ple.head_offsets");
        const auto vocs = model::gguf_u64_array(f, pfx + "ple.head_vocab_sizes");
        if (mults.size() >= static_cast<std::size_t>(p.ngram_size)) {
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (offs.size() >= static_cast<std::size_t>(p.n_heads) &&
            vocs.size() >= static_cast<std::size_t>(p.n_heads)) {
            uint64_t max_end = 0;
            for (int h = 0; h < p.n_heads; ++h) {
                p.head_offsets[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
                p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
                max_end = std::max(max_end,
                                   offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
            }
            p.total_rows = std::max(p.total_rows, max_end);
        }
        return p;
    }

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        if (!bundle.contains(base + "layer_multipliers")) continue;
        const auto mults = read_u64_tensor(bundle, base + "layer_multipliers");
        const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets");
        const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes");
        for (int i = 0; i < p.ngram_size && i < static_cast<int>(mults.size()); ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
        }
        uint64_t max_end = 0;
        for (int h = 0; h < p.n_heads && h < static_cast<int>(offs.size()) &&
                        h < static_cast<int>(vocs.size());
             ++h) {
            p.head_offsets[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
            p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
            max_end = std::max(max_end,
                               offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
        }
        if (max_end > 0) p.total_rows = std::max(p.total_rows, max_end);
        break;
    }
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[static_cast<std::size_t>(i - s)];
                } else {
                    const int prev_idx = n_prev - (s - i);
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                const uint64_t row =
                    (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                    params.head_offsets[static_cast<std::size_t>(h)];
                out_rows[static_cast<std::size_t>(i * n_heads + h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    const auto c = static_cast<std::size_t>(cols);
    switch (storage) {
        case weights::Storage::f32:      return c * 4;
        case weights::Storage::f16:
        case weights::Storage::bf16:     return c * 2;
        case weights::Storage::fp8_e4m3:
        case weights::Storage::u8:
        case weights::Storage::i8:       return c;
        case weights::Storage::q4_0:     return (c / 32) * 18;
        case weights::Storage::q5_0:     return (c / 32) * 22;
        case weights::Storage::q8_0:     return (c / 32) * 34;
        case weights::Storage::iq4_nl:   return (c / 32) * 18;
        case weights::Storage::mxfp4:    return (c / 32) * 17;
        case weights::Storage::q4_k:     return (c / 256) * 144;
        case weights::Storage::q5_k:     return (c / 256) * 176;
        case weights::Storage::q6_k:     return (c / 256) * 210;
        case weights::Storage::iq4_xs:   return (c / 256) * 136;
        default:
            throw std::runtime_error("ple: unsupported PLE table storage");
    }
}

PleIoMode select_ple_host_io_mode(std::size_t table_bytes) noexcept {
    const std::string mode = env::str("SEPPIA_PLE_IO");
    if (mode == "mmap") return PleIoMode::mmap;
    if (mode == "direct") return PleIoMode::direct;
    if (table_bytes == 0) return PleIoMode::mmap;
    // Mapping does not fault the whole table into RAM. start_prefault() separately
    // decides whether there is room to warm it; under pressure it advises random I/O
    // and lets the OS page cache retain only the rows that are actually reused.
    // O_DIRECT bypasses that cache and is reserved for an explicit operator choice.
    return PleIoMode::mmap;
}

PleHostTable::~PleHostTable() noexcept { prefaulter_.stop(); }

PleHostTable::PleHostTable(PleHostTable&& other) noexcept
    : params_(other.params_),
      storage_(other.storage_),
      fp8_scale_(other.fp8_scale_),
      row_bytes_(other.row_bytes_),
      total_rows_(other.total_rows_),
      owned_files_(std::move(other.owned_files_)),
      shards_(std::move(other.shards_)),
      direct_align_bytes_(std::move(other.direct_align_bytes_)),
      max_direct_align_bytes_(other.max_direct_align_bytes_),
      io_mode_(other.io_mode_),
      is_unbuffered_direct_(other.is_unbuffered_direct_),
      prefaulter_(std::move(other.prefaulter_)) {
    other.total_rows_ = 0;
    other.row_bytes_ = 0;
    other.max_direct_align_bytes_ = 0;
    other.io_mode_ = PleIoMode::mmap;
    other.is_unbuffered_direct_ = false;
}

PleHostTable& PleHostTable::operator=(PleHostTable&& other) noexcept {
    if (this != &other) {
        prefaulter_.stop();
        shards_.clear();
        owned_files_.clear();
        direct_align_bytes_.clear();
        params_ = other.params_;
        storage_ = other.storage_;
        fp8_scale_ = other.fp8_scale_;
        row_bytes_ = other.row_bytes_;
        total_rows_ = other.total_rows_;
        owned_files_ = std::move(other.owned_files_);
        shards_ = std::move(other.shards_);
        direct_align_bytes_ = std::move(other.direct_align_bytes_);
        max_direct_align_bytes_ = other.max_direct_align_bytes_;
        io_mode_ = other.io_mode_;
        is_unbuffered_direct_ = other.is_unbuffered_direct_;
        prefaulter_ = std::move(other.prefaulter_);
        other.total_rows_ = 0;
        other.row_bytes_ = 0;
        other.max_direct_align_bytes_ = 0;
        other.io_mode_ = PleIoMode::mmap;
        other.is_unbuffered_direct_ = false;
    }
    return *this;
}

void PleHostTable::adopt_external_single_shard(const std::byte* data) noexcept {
    prefaulter_.stop();
    if (data == nullptr || shards_.size() != 1) return;
    const uint64_t rows = shards_[0].row_count;
    shards_[0] = Shard{data, 0, rows, 0, 0};
    owned_files_.clear();
    direct_align_bytes_.clear();
    max_direct_align_bytes_ = 0;
    io_mode_ = PleIoMode::ram;
    is_unbuffered_direct_ = false;
}

bool PleHostTable::enable_direct_io() noexcept {
    prefaulter_.stop();
    if (shards_.empty() || owned_files_.empty()) return false;
    try {
        direct_align_bytes_.assign(owned_files_.size(), k_direct_fallback_align_bytes);
    } catch (...) {
        return false;
    }
    std::size_t max_align = k_direct_fallback_align_bytes;
    bool all_unbuffered = true;
    for (std::size_t f = 0; f < owned_files_.size(); ++f) {
        const std::size_t a = owned_files_[f].direct_align_bytes();
        if (a > 0 && math::is_pow2(a)) {
            direct_align_bytes_[f] = a;
            max_align = std::max(max_align, a);
        } else {
            all_unbuffered = false;
        }
    }
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
    }
    max_direct_align_bytes_ = max_align;
    io_mode_ = PleIoMode::direct;
    is_unbuffered_direct_ = all_unbuffered;
    return all_unbuffered;
}

void PleHostTable::start_prefault() {
    if (io_mode_ != PleIoMode::mmap) return;
    if (shards_.empty() || row_bytes_ == 0 || total_rows_ == 0) return;
    if (owned_files_.empty()) return;
    std::size_t total_bytes = 0;
    std::vector<os::PrefaultRange> ranges;
    ranges.reserve(shards_.size());
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        ranges.push_back(os::PrefaultRange{sh.data, bytes});
        total_bytes += bytes;
    }
    bool should_prefault = true;
    const std::optional<bool> override_flag = env::flag("SEPPIA_PLE_PREFAULT");
    if (override_flag.has_value()) {
        should_prefault = *override_flag;
    } else {
        const os::HostMemInfo mem = os::host_mem_info();
        if (mem.total_bytes > 0) {
            should_prefault = os::has_ram_headroom(total_bytes, ple_ram_headroom_bytes());
        }
    }
    if (!should_prefault) {
        for (const Shard& sh : shards_) {
            const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
            owned_files_[sh.file_index].advise_random(sh.file_offset, bytes);
        }
        return;
    }
    prefaulter_.start(std::move(ranges));
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle,
                                    bool auto_prefault) {
    prefaulter_.stop();
    shards_.clear();
    owned_files_.clear();
    direct_align_bytes_.clear();
    max_direct_align_bytes_ = 0;
    io_mode_ = PleIoMode::mmap;
    is_unbuffered_direct_ = false;
    params_ = params;
    fp8_scale_ = 1.0f;
    total_rows_ = 0;

    std::unordered_map<std::string, std::size_t> file_idx;
    auto map_file = [&](const std::filesystem::path& path) -> std::size_t {
        const std::string key = os::path_utf8(path);
        if (auto it = file_idx.find(key); it != file_idx.end()) {
            return it->second;
        }
        owned_files_.emplace_back(path);
        const std::size_t idx = owned_files_.size() - 1;
        file_idx.emplace(key, idx);
        return idx;
    };

    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        storage_ = gg->storage;
        row_bytes_ = storage_row_bytes(storage_, params.head_dim);
        SEPPIA_CHECK(row_bytes_ > 0 && (gg->bytes % row_bytes_) == 0,
                     "ple: GGUF table byte size mismatch");
        total_rows_ = gg->bytes / row_bytes_;
        const std::size_t fidx = map_file(gg->file_path);
        const os::MappedFile& mf = owned_files_[fidx];
        SEPPIA_CHECK(gg->file_offset + gg->bytes <= mf.size(), "ple: GGUF table out of bounds");
        shards_.push_back(Shard{mf.data() + gg->file_offset, 0, total_rows_, fidx, gg->file_offset});
        if (bundle.contains("per_layer_token_embd.scale")) {
            const std::vector<float> sc = bundle.read_f32("per_layer_token_embd.scale");
            if (!sc.empty()) fp8_scale_ = sc[0];
        }
        if (auto_prefault) start_prefault();
        return true;
    }

    const int lyr = params.layer_idx >= 0 ? params.layer_idx : k_ple_layer;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };

    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight"); single != nullptr) {
            storage_ = single->storage;
            row_bytes_ = storage_row_bytes(storage_, params.head_dim);
            total_rows_ = single->bytes / row_bytes_;
            const std::size_t fidx = map_file(single->file_path);
            const os::MappedFile& mf = owned_files_[fidx];
            SEPPIA_CHECK(single->file_offset + single->bytes <= mf.size(),
                         "ple: safetensors table out of bounds");
            shards_.push_back(
                Shard{mf.data() + single->file_offset, 0, total_rows_, fidx, single->file_offset});
            if (auto_prefault) start_prefault();
            return true;
        }
        if (!bundle.contains(pfx + "shard_0.weight")) continue;

        uint64_t row_cursor = 0;
        for (int s = 0;; ++s) {
            const checkpoint::TensorInfo* ti =
                bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
            if (ti == nullptr) break;
            if (s == 0) {
                storage_ = ti->storage;
                row_bytes_ = storage_row_bytes(storage_, params.head_dim);
            } else {
                SEPPIA_CHECK(ti->storage == storage_, "ple: mixed shard storage");
            }
            SEPPIA_CHECK(row_bytes_ > 0 && (ti->bytes % row_bytes_) == 0,
                         "ple: shard byte size mismatch");
            const uint64_t rows = ti->bytes / row_bytes_;
            const std::size_t fidx = map_file(ti->file_path);
            const os::MappedFile& mf = owned_files_[fidx];
            SEPPIA_CHECK(ti->file_offset + ti->bytes <= mf.size(), "ple: shard out of bounds");
            shards_.push_back(
                Shard{mf.data() + ti->file_offset, row_cursor, rows, fidx, ti->file_offset});
            row_cursor += rows;
        }
        total_rows_ = row_cursor;
        if (!shards_.empty() && auto_prefault) start_prefault();
        return !shards_.empty();
    }

    return false;
}

void PleHostTable::gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    if (io_mode_ == PleIoMode::direct && dst == nullptr) return;
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    constexpr std::size_t k_prefetch_dist = 8;

    auto find_shard = [&](uint64_t r) -> const Shard* {
        if (shards_.size() == 1) {
            return r < shards_[0].row_count ? &shards_[0] : nullptr;
        }
        auto it = std::upper_bound(
            shards_.begin(), shards_.end(), r,
            [](uint64_t row, const Shard& sh) { return row < sh.row_begin + sh.row_count; });
        if (it == shards_.end() || r < it->row_begin || r >= it->row_begin + it->row_count) {
            return nullptr;
        }
        return &*it;
    };

    if (io_mode_ == PleIoMode::direct) {
        const std::size_t max_align =
            max_direct_align_bytes_ > 0 ? max_direct_align_bytes_ : k_direct_fallback_align_bytes;
        const std::size_t bounce_bytes = math::align_up(rb, max_align) + max_align;

        auto gather_direct_range = [&](std::size_t begin, std::size_t end) {
            thread_local DirectBounce bounce;
            std::byte* buf = bounce.ensure(bounce_bytes, max_align);
            for (std::size_t i = begin; i < end; ++i) {
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                const Shard* sh = find_shard(r);
                SEPPIA_CHECK(sh != nullptr, "ple: row index out of range");
                const std::size_t align = direct_align_bytes_[sh->file_index];
                const std::size_t file_off =
                    sh->file_offset + static_cast<std::size_t>(r - sh->row_begin) * rb;
                const std::size_t aligned_off = file_off & ~(align - 1);
                const std::size_t head_off = file_off - aligned_off;
                const std::size_t read_bytes = math::align_up(head_off + rb, align);
                owned_files_[sh->file_index].read_direct(aligned_off, buf, read_bytes);
                std::memcpy(dst + i * rb, buf + head_off, rb);
            }
        };
        dispatch_range(n, gather_direct_range);
        return;
    }

    auto gather_range = [&](std::size_t begin, std::size_t end) {
        if (shards_.size() == 1) {
            const Shard& sh = shards_[0];
            for (std::size_t i = begin; i < end; ++i) {
                if (i + k_prefetch_dist < end) {
                    const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                    if (pr < sh.row_count) os::prefetch_read(sh.data + pr * rb);
                }
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                SEPPIA_CHECK(r < sh.row_count, "ple: row index out of range");
                const std::byte* src = sh.data + r * rb;
                if (dst != nullptr) {
                    std::memcpy(dst + i * rb, src, rb);
                } else {
                    touch_row(src, rb);
                }
            }
            return;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + k_prefetch_dist < end) {
                const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                if (pr < total_rows_) {
                    if (const Shard* psh = find_shard(pr); psh != nullptr) {
                        os::prefetch_read(psh->data + (pr - psh->row_begin) * rb);
                    }
                }
            }
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            SEPPIA_CHECK(r < total_rows_, "ple: sharded row index out of range");
            const Shard* sh = find_shard(r);
            SEPPIA_CHECK(sh != nullptr, "ple: shard lookup failed");
            const std::byte* src = sh->data + (r - sh->row_begin) * rb;
            if (dst != nullptr) {
                std::memcpy(dst + i * rb, src, rb);
            } else {
                touch_row(src, rb);
            }
        }
    };

    dispatch_range(n, gather_range);
}

}  // namespace seppia::models::qwen4
