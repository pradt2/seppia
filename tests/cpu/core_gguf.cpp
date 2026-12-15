#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/gguf.h"
#include "core/math.h"
#include "kernels/common/quant_blocks.cuh"
#include "gguf_writer.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

void test_all_13_kv_types_and_nvfp4_and_alignment() {
    test::TempDir tmp("seppia_gguf_full");
    const auto path = tmp.child("synthetic.gguf");

    test::GgufWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(4);
    w.pod<uint64_t>(14);

    w.kv_header("general.alignment", gguf::ValueType::uint32);
    w.pod<uint32_t>(64);

    w.kv_header("k.u8", gguf::ValueType::uint8);
    w.pod<uint8_t>(200);

    w.kv_header("k.i8", gguf::ValueType::int8);
    w.pod<int8_t>(-42);

    w.kv_header("k.u16", gguf::ValueType::uint16);
    w.pod<uint16_t>(60000);

    w.kv_header("k.i16", gguf::ValueType::int16);
    w.pod<int16_t>(-12345);

    w.kv_header("k.u32", gguf::ValueType::uint32);
    w.pod<uint32_t>(3000000000u);

    w.kv_header("k.i32", gguf::ValueType::int32);
    w.pod<int32_t>(-999999);

    w.kv_header("k.f32", gguf::ValueType::float32);
    w.pod<float>(3.5f);

    w.kv_header("k.bool", gguf::ValueType::bool_);
    w.pod<uint8_t>(1);

    w.kv_header("k.str", gguf::ValueType::string);
    w.str("generic_arch");

    w.kv_header("k.arr_str", gguf::ValueType::array);
    w.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::string));
    w.pod<uint64_t>(2);
    w.str("tok_a");
    w.str("tok_b");

    w.kv_header("k.u64", gguf::ValueType::uint64);
    w.pod<uint64_t>(9000000000000ULL);

    w.kv_header("k.i64", gguf::ValueType::int64);
    w.pod<int64_t>(-9000000000000LL);

    w.kv_header("k.f64", gguf::ValueType::float64);
    w.pod<double>(2.718281828);

    w.str("t.f32");
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(4);
    w.pod<uint32_t>(0);
    w.pod<uint64_t>(0);

    w.str("t.bf16");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(4);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(30);
    w.pod<uint64_t>(64);

    w.str("t.nvfp4");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(64);
    w.pod<uint64_t>(3);
    w.pod<uint32_t>(40);
    w.pod<uint64_t>(128);

    w.str("t.q4k");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(256);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(12);
    w.pod<uint64_t>(256);

    w.pad_to(64);
    const std::size_t data_start = w.buf.size();

    const float f32_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    w.raw(f32_data, sizeof(f32_data));
    w.buf.resize(data_start + 64, std::byte{0});

    uint16_t bf16_data[8];
    for (int i = 0; i < 8; ++i) bf16_data[i] = f32_to_bf16(static_cast<float>(i) - 3.0f);
    w.raw(bf16_data, sizeof(bf16_data));
    w.buf.resize(data_start + 128, std::byte{0});

    std::vector<uint8_t> nvfp4_data(3 * 36, 0x5Au);
    w.raw(nvfp4_data.data(), nvfp4_data.size());
    w.buf.resize(data_start + 256, std::byte{0});

    std::vector<uint8_t> q4k_data(2 * 144, 0x3Cu);
    w.raw(q4k_data.data(), q4k_data.size());

    w.write_to(path);

    gguf::File gf(path);
    SEPPIA_TEST_EQ(gf.version(), uint32_t{3});
    SEPPIA_TEST_EQ(gf.alignment(), std::size_t{64});
    SEPPIA_TEST_EQ(gf.data_offset(), static_cast<uint64_t>(data_start));

    SEPPIA_TEST_EQ(gf.kv_u64("k.u8").value(), uint64_t{200});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i8").value(), int64_t{-42});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u16").value(), uint64_t{60000});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i16").value(), int64_t{-12345});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u32").value(), uint64_t{3000000000u});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i32").value(), int64_t{-999999});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f32").value(), 3.5, 1e-6);
    SEPPIA_TEST_EQ(gf.kv_bool("k.bool").value(), true);
    SEPPIA_TEST_EQ(gf.kv_string("k.str").value(), std::string_view("generic_arch"));
    const auto* arr = gf.kv_string_array("k.arr_str");
    SEPPIA_TEST_CHECK(arr != nullptr && arr->size() == 2 && (*arr)[0] == "tok_a" && (*arr)[1] == "tok_b");
    SEPPIA_TEST_EQ(gf.kv_u64("k.u64").value(), uint64_t{9000000000000ULL});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i64").value(), int64_t{-9000000000000LL});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f64").value(), 2.718281828, 1e-9);

    const gguf::TensorInfo& t_nvfp4 = gf.require("t.nvfp4");
    SEPPIA_TEST_EQ(static_cast<int>(t_nvfp4.storage), static_cast<int>(weights::Storage::nvfp4_ggml));
    SEPPIA_TEST_EQ(t_nvfp4.bytes, std::size_t{108});
    SEPPIA_TEST_EQ(static_cast<uint8_t>(t_nvfp4.data[0]), uint8_t{0x5Au});

    const gguf::TensorInfo& t_q4k = gf.require("t.q4k");
    SEPPIA_TEST_EQ(static_cast<int>(t_q4k.storage), static_cast<int>(weights::Storage::q4_k));
    SEPPIA_TEST_EQ(t_q4k.bytes, std::size_t{288});

    const auto f32_out = gf.read_f32("t.f32");
    SEPPIA_TEST_EQ(f32_out.size(), std::size_t{4});
    SEPPIA_TEST_EQ(f32_out[3], 4.0f);

    const auto bf16_out = gf.read_f32("t.bf16");
    SEPPIA_TEST_EQ(bf16_out.size(), std::size_t{8});
    SEPPIA_TEST_NEAR(bf16_out[0], -3.0f, 1e-6);
    SEPPIA_TEST_NEAR(bf16_out[7], 4.0f, 1e-6);

    checkpoint::Bundle ckpt(path);
    SEPPIA_TEST_EQ(static_cast<int>(ckpt.container()), static_cast<int>(weights::Container::gguf));
    SEPPIA_TEST_CHECK(ckpt.gguf() != nullptr);
    SEPPIA_TEST_CHECK(ckpt.safetensors() == nullptr);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{4});
    SEPPIA_TEST_EQ(ckpt.require("t.nvfp4").bytes, std::size_t{108});
    SEPPIA_TEST_EQ(ckpt.read_f32("t.f32")[2], 3.0f);
}

void test_q5_1_block_layout_and_decode() {
    using namespace seppia;
    SEPPIA_TEST_EQ(weights::storage_bytes(weights::Storage::q5_1, 32).value(), std::size_t{24});
    kernels::BlockQ5_1 blk{};
    blk.d = 0x3c00; // fp16 1.0
    blk.m = 0x3800; // fp16 0.5
    for (int i = 0; i < 16; ++i) blk.qs[i] = 0x21;
    float out[32]{};
    kernels::dequant_block(blk, out);
    for (int i = 0; i < 16; ++i) {
        SEPPIA_TEST_NEAR(out[i], 1.5f, 1e-6);
        SEPPIA_TEST_NEAR(out[i + 16], 2.5f, 1e-6);
    }
}

void test_default_alignment_and_rejections() {
    test::TempDir tmp("seppia_gguf_err");

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        const auto p = tmp.child("v2.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("bad_q4k");
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(128);
        w.pod<uint64_t>(2);
        w.pod<uint32_t>(12);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 512, std::byte{0});
        const auto p = tmp.child("bad_row.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("trunc_nvfp4");
        w.pod<uint32_t>(1);
        w.pod<uint64_t>(64);
        w.pod<uint32_t>(40);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 20, std::byte{0});
        const auto p = tmp.child("trunc.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        const auto p = tmp.child("empty_default_align.gguf");
        w.write_to(p);
        gguf::File gf(p);
        SEPPIA_TEST_EQ(gf.alignment(), std::size_t{32});
        SEPPIA_TEST_EQ(gf.data_offset(), uint64_t{32});
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(1);
        w.kv_header("general.alignment", gguf::ValueType::uint32);
        w.pod<uint32_t>(32);
        const std::size_t metadata_end = w.buf.size();
        const auto p = tmp.child("empty_unpadded_metadata.gguf");
        w.write_to(p);
        gguf::File gf(p);
        SEPPIA_TEST_EQ(gf.data_offset(), static_cast<uint64_t>(metadata_end));
    }
}


void write_single_f32_gguf(const std::filesystem::path& path, std::string_view tensor_name,
                           const std::vector<float>& vals) {
    test::GgufWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(1);
    w.pod<uint64_t>(0);
    w.str(tensor_name);
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(vals.size());
    w.pod<uint32_t>(0);
    w.pod<uint64_t>(0);
    w.pad_to(32);
    w.raw(vals.data(), vals.size() * sizeof(float));
    w.write_to(path);
}

void test_split_and_external_gguf() {
    test::TempDir tmp("seppia_gguf_split");
    const auto shard1 = tmp.child("Qwen4-UD-IQ4_XS-00001-of-00002.gguf");
    const auto shard2 = tmp.child("Qwen4-UD-IQ4_XS-00002-of-00002.gguf");
    write_single_f32_gguf(shard1, "blk.0.attn_q.weight", {1.5f, -2.0f, 3.25f, 4.0f});
    write_single_f32_gguf(shard2, "per_layer_token_embd.weight", {10.0f, 20.0f, 30.0f, 40.0f});

    checkpoint::Bundle ckpt(shard1);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{2});
    SEPPIA_TEST_EQ(ckpt.gguf_files().size(), std::size_t{2});

    const checkpoint::TensorInfo& main_t = ckpt.require("blk.0.attn_q.weight");
    SEPPIA_TEST_CHECK(!main_t.external);
    SEPPIA_TEST_EQ(main_t.file_path, shard1);
    SEPPIA_TEST_EQ(main_t.file_offset, ckpt.gguf_files()[0]->data_offset());
    SEPPIA_TEST_NEAR(ckpt.read_f32("blk.0.attn_q.weight")[2], 3.25f, 1e-6);

    const checkpoint::TensorInfo* ple_t = ckpt.find("per_layer_token_embd.weight");
    SEPPIA_TEST_CHECK(ple_t != nullptr);
    SEPPIA_TEST_CHECK(ple_t->external);
    SEPPIA_TEST_EQ(ple_t->file_path, shard2);
    SEPPIA_TEST_EQ(ple_t->file_offset, ckpt.gguf_files()[1]->data_offset());
    SEPPIA_TEST_NEAR(ckpt.read_f32("per_layer_token_embd.weight")[3], 40.0f, 1e-6);

    checkpoint::Bundle dedup(shard1, shard2);
    SEPPIA_TEST_EQ(dedup.size(), std::size_t{2});
    SEPPIA_TEST_EQ(dedup.gguf_files().size(), std::size_t{2});

    const auto main_gguf = tmp.child("main_model.gguf");
    const auto ext_ple = tmp.child("external_ple.gguf");
    write_single_f32_gguf(main_gguf, "token_embd.weight", {5.0f, 6.0f});
    write_single_f32_gguf(ext_ple, "per_layer_token_embd.weight", {7.0f, 8.0f});

    checkpoint::Bundle explicit_ext(main_gguf, ext_ple);
    SEPPIA_TEST_EQ(explicit_ext.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!explicit_ext.require("token_embd.weight").external);
    SEPPIA_TEST_CHECK(explicit_ext.require("per_layer_token_embd.weight").external);
    SEPPIA_TEST_EQ(explicit_ext.require("per_layer_token_embd.weight").file_path, ext_ple);
    SEPPIA_TEST_NEAR(explicit_ext.read_f32("per_layer_token_embd.weight")[1], 8.0f, 1e-6);

    SEPPIA_TEST_THROWS(checkpoint::Bundle(main_gguf, tmp.child("missing_ple.gguf")),
                       std::runtime_error);
}

}  // namespace

int main() {
    return seppia::test::run("core_gguf", [] {
        test_all_13_kv_types_and_nvfp4_and_alignment();
        test_default_alignment_and_rejections();
        test_q5_1_block_layout_and_decode();
        test_split_and_external_gguf();
    });
}
