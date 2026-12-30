// vk_dflash2.cpp — Vulkan 1.4 RDNA 3/4 implementation of dflash2_gpu.h.
// Preserves 100% of pure-CPU SafeTensors / config.json / Q4 / FP8 / conv helpers and implements
// Vulkan GPU tap capture (dflash_tap_copy, dflash_tap_read_streams) and exact top-K (dflash_topk_rows).
#include "dflash2_gpu.h"
#include "gemm.h"
#include "graph.h"
#include "load/json.h"
#include "vk_runtime.h"

#include "spv/dflash_taps.spv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace nc::gpu {

const char* dflash_quant_name(DFlashQuant q) {
    switch (q) {
        case DFlashQuant::BF16: return "bf16";
        case DFlashQuant::FP8:  return "fp8";
        case DFlashQuant::Q4:   return "q4";
    }
    return "q4";
}

DFlashQuant dflash_quant_parse(const std::string& s) {
    if (s == "bf16" || s == "BF16") return DFlashQuant::BF16;
    if (s == "fp8"  || s == "FP8")  return DFlashQuant::FP8;
    if (s == "q4"   || s == "Q4")   return DFlashQuant::Q4;
    die("dflash2: unknown quant mode '%s' (expected q4, fp8, or bf16)", s.c_str());
}

// =================================================================================================
// Pure CPU helpers (no GPU initialization required)
// =================================================================================================
static int seek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

bool SafeTensorsFile::open(const std::string& path, std::string* err) {
    tensors_.clear();
    path_ = path;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (128u << 20)) {
        fclose(f);
        if (err) *err = "invalid safetensors header length in " + path;
        return false;
    }
    std::vector<char> hdr_buf((size_t)hdr_len);
    if (fread(hdr_buf.data(), 1, (size_t)hdr_len, f) != (size_t)hdr_len) {
        fclose(f);
        if (err) *err = "truncated safetensors header in " + path;
        return false;
    }
    fclose(f);
    data_base_ = 8 + hdr_len;

    Json j = Json::parse(hdr_buf.data(), hdr_buf.size());
    if (!j.is_object()) {
        if (err) *err = "safetensors header is not a JSON object";
        return false;
    }
    for (size_t i = 0; i < j.size(); i++) {
        const std::string& k = j.key(i);
        if (k == "__metadata__") continue;
        const Json& v = j.at(i);
        SafeTensorInfo info;
        info.dtype = v.at("dtype").as_string();
        const Json& sh = v.at("shape");
        for (size_t d = 0; d < sh.size(); d++) info.shape.push_back(sh.at(d).as_i64());
        const Json& off = v.at("data_offsets");
        info.off0 = (uint64_t)off.at(0).as_i64();
        info.off1 = (uint64_t)off.at(1).as_i64();
        if (info.off1 < info.off0) {
            if (err) *err = "invalid data_offsets for tensor " + k;
            return false;
        }
        tensors_.emplace(k, std::move(info));
    }
    return true;
}

const SafeTensorInfo* SafeTensorsFile::info(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

void SafeTensorsFile::read_raw(const std::string& name, void* dst) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s' in %s", name.c_str(), path_.c_str());
    FILE* f = fopen(path_.c_str(), "rb");
    if (!f) die("safetensors: cannot reopen %s", path_.c_str());
    if (seek64(f, data_base_ + ti->off0) != 0) {
        fclose(f);
        die("safetensors: seek failed for '%s'", name.c_str());
    }
    const size_t n = ti->nbytes();
    u8* p = (u8*)dst;
    size_t got = 0;
    while (got < n) {
        const size_t chunk = std::min(n - got, (size_t)(64 << 20));
        const size_t r = fread(p + got, 1, chunk, f);
        if (r == 0) {
            fclose(f);
            die("safetensors: short read for '%s' (%zu / %zu)", name.c_str(), got, n);
        }
        got += r;
    }
    fclose(f);
}

void SafeTensorsFile::read_bf16(const std::string& name, std::vector<u16>& out) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s'", name.c_str());
    if (ti->dtype != "BF16") die("safetensors: tensor '%s' is %s (expected BF16)", name.c_str(), ti->dtype.c_str());
    out.resize(ti->numel());
    if (ti->nbytes() != out.size() * 2) die("safetensors: byte size mismatch for '%s'", name.c_str());
    read_raw(name, out.data());
}

void SafeTensorsFile::read_f32(const std::string& name, std::vector<f32>& out) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s'", name.c_str());
    if (ti->dtype == "F32") {
        out.resize(ti->numel());
        read_raw(name, out.data());
        return;
    }
    if (ti->dtype != "BF16") die("safetensors: tensor '%s' is %s (expected BF16 or F32)", name.c_str(), ti->dtype.c_str());
    std::vector<u16> tmp;
    read_bf16(name, tmp);
    out.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); i++) out[i] = bf16_to_f32(tmp[i]);
}

DFlash2ModelCfg DFlash2ModelCfg::load(const std::string& path) {
    Json j = Json::parse_file(path);
    DFlash2ModelCfg c;
    c.vocab_size = (int)j.i64_or("vocab_size", c.vocab_size);
    c.hidden_size = (int)j.i64_or("hidden_size", c.hidden_size);
    c.intermediate_size = (int)j.i64_or("intermediate_size", c.intermediate_size);
    c.num_hidden_layers = (int)j.i64_or("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = (int)j.i64_or("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = (int)j.i64_or("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = (int)j.i64_or("head_dim", c.hidden_size / std::max(1, c.num_attention_heads));
    c.sliding_window = (int)j.i64_or("sliding_window", c.sliding_window);
    c.rms_norm_eps = (f32)j.double_or("rms_norm_eps", c.rms_norm_eps);
    c.rope_theta = (f32)j.double_or("rope_theta", c.rope_theta);

    c.layer_is_sliding.assign((size_t)c.num_hidden_layers, 0);
    if (const Json* lt = j.find("layer_types"); lt && lt->is_array()) {
        for (size_t i = 0; i < lt->size() && i < (size_t)c.num_hidden_layers; i++)
            c.layer_is_sliding[i] = (lt->at(i).as_string() == "sliding_attention") ? 1 : 0;
    }
    c.layer_no_rope.assign((size_t)c.num_hidden_layers, 0);
    if (const Json* nr = j.find("no_rope_layers"); nr && nr->is_array()) {
        for (size_t i = 0; i < nr->size(); i++) {
            int l = (int)nr->at(i).as_i64();
            if (l >= 0 && l < c.num_hidden_layers) c.layer_no_rope[(size_t)l] = 1;
        }
    }
    if (const Json* dc = j.find("dflash_config"); dc && dc->is_object()) {
        c.block_size = (int)dc->i64_or("block_size", c.block_size);
        c.conv_group_size = (int)dc->i64_or("conv_group_size", c.conv_group_size);
        c.conv_kernel_size = (int)dc->i64_or("conv_kernel_size", c.conv_kernel_size);
        c.mask_token_id = (int)dc->i64_or("mask_token_id", c.mask_token_id);
        c.selector_rank = (int)dc->i64_or("selector_rank", c.selector_rank);
        c.selector_top_k = (int)dc->i64_or("selector_top_k", c.selector_top_k);
        if (const Json* tl = dc->find("target_layer_ids"); tl && tl->is_array()) {
            c.target_layer_ids.clear();
            for (size_t i = 0; i < tl->size(); i++) c.target_layer_ids.push_back((int)tl->at(i).as_i64());
        }
    }
    return c;
}

u16 f32_to_f16(f32 x) {
    u32 f = f32_bits(x);
    u32 sign = (f >> 16) & 0x8000u;
    u32 exp = (f >> 23) & 0xFFu;
    u32 mant = f & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant) return (u16)(sign | 0x7E00u);
        return (u16)(sign | 0x7C00u);
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) return (u16)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return (u16)sign;
        mant |= 0x00800000u;
        int shift = 14 - new_exp;
        u32 round = 1u << (shift - 1);
        u32 rem = mant & ((1u << shift) - 1u);
        u32 m16 = mant >> shift;
        if (rem > round || (rem == round && (m16 & 1u))) m16++;
        return (u16)(sign | m16);
    }
    u32 round = mant & 0x1FFFu;
    u32 m16 = mant >> 13;
    if (round > 0x1000u || (round == 0x1000u && (m16 & 1u))) {
        m16++;
        if (m16 == 0x400u) {
            m16 = 0;
            new_exp++;
            if (new_exp >= 31) return (u16)(sign | 0x7C00u);
        }
    }
    return (u16)(sign | ((u32)new_exp << 10) | m16);
}

f32 f16_to_f32(u16 h) {
    u32 sign = ((u32)h & 0x8000u) << 16;
    u32 exp = ((u32)h >> 10) & 0x1Fu;
    u32 mant = (u32)h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        exp = 1;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        u32 e32 = exp + (127 - 15);
        return bits_f32(sign | (e32 << 23) | (mant << 13));
    }
    if (exp == 31) return bits_f32(sign | 0x7F800000u | (mant << 13));
    u32 e32 = exp + (127 - 15);
    return bits_f32(sign | (e32 << 23) | (mant << 13));
}

void quantize_fp8_mx(const u16* bf16, int rows, int cols, HostMat& out) {
    if (cols % 32 != 0) die("quantize_fp8_mx: cols=%d not divisible by 32", cols);
    const int nb = cols / 32;
    out.kind = MatKind::FP8;
    out.rows = rows;
    out.cols = cols;
    out.w.resize((size_t)rows * (size_t)cols);
    out.s.resize((size_t)rows * (size_t)nb);
    for (int r = 0; r < rows; r++) {
        const u16* src = bf16 + (size_t)r * (size_t)cols;
        u8* dw = out.w.data() + (size_t)r * (size_t)cols;
        u8* ds = out.s.data() + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            f32 vals[32];
            f32 amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                f32 v = bf16_to_f32(src[b * 32 + j]);
                if (!std::isfinite(v)) v = 0.0f;
                vals[j] = v;
                f32 a = std::fabs(v);
                if (a > amax) amax = a;
            }
            int e8 = 127;
            if (amax > 0.0f) {
                int exp_i = (int)std::ceil(std::log2((double)amax / 448.0));
                e8 = std::clamp(exp_i + 127, 1, 254);
            }
            const f32 inv_s = std::ldexp(1.0f, 127 - e8);
            ds[b] = (u8)e8;
            for (int j = 0; j < 32; j++) {
                u8 c = f32_to_e4m3(vals[j] * inv_s);
                if ((c & 0x7Fu) == 0x7Fu) c = (c & 0x80u) | 0x7Eu;
                dw[b * 32 + j] = c;
            }
        }
    }
}

void dequantize_fp8_mx(const HostMat& m, std::vector<f32>& out) {
    const int nb = m.cols / 32;
    out.resize((size_t)m.rows * (size_t)m.cols);
    for (int r = 0; r < m.rows; r++) {
        for (int b = 0; b < nb; b++) {
            const f32 sc = e8m0_to_f32(m.s[(size_t)r * nb + b]);
            for (int j = 0; j < 32; j++) {
                out[(size_t)r * m.cols + b * 32 + j] = e4m3_to_f32(m.w[(size_t)r * m.cols + b * 32 + j]) * sc;
            }
        }
    }
}

void quantize_q4_b32(const u16* bf16, int rows, int cols, std::vector<u8>& q4_out, std::vector<u16>& scales_f16_out) {
    if (cols % 32 != 0) die("quantize_q4_b32: cols=%d not divisible by 32", cols);
    const int nb = cols / 32;
    q4_out.resize((size_t)rows * (size_t)(cols / 2));
    scales_f16_out.resize((size_t)rows * (size_t)nb);
    for (int r = 0; r < rows; r++) {
        const u16* src = bf16 + (size_t)r * (size_t)cols;
        u8* dq = q4_out.data() + (size_t)r * (size_t)(cols / 2);
        u16* ds = scales_f16_out.data() + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            f32 vals[32];
            f32 amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                f32 v = bf16_to_f32(src[b * 32 + j]);
                if (!std::isfinite(v)) v = 0.0f;
                vals[j] = v;
                f32 a = std::fabs(v);
                if (a > amax) amax = a;
            }
            const u16 sf16 = f32_to_f16(amax / 7.0f);
            const f32 sc = f16_to_f32(sf16);
            const f32 inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds[b] = sf16;
            for (int j = 0; j < 32; j += 2) {
                int q0 = (int)std::clamp((f32)std::nearbyint(vals[j] * inv_sc), -7.0f, 7.0f);
                int q1 = (int)std::clamp((f32)std::nearbyint(vals[j + 1] * inv_sc), -7.0f, 7.0f);
                dq[b * 16 + (j >> 1)] = (u8)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

void dequantize_q4_b32(const u8* q4, const u16* scales_f16, int rows, int cols, std::vector<f32>& out) {
    const int nb = cols / 32;
    out.resize((size_t)rows * (size_t)cols);
    for (int r = 0; r < rows; r++) {
        const u8* rq = q4 + (size_t)r * (size_t)(cols / 2);
        const u16* rs = scales_f16 + (size_t)r * (size_t)nb;
        f32* dst = out.data() + (size_t)r * (size_t)cols;
        for (int b = 0; b < nb; b++) {
            const f32 sc = f16_to_f32(rs[b]);
            for (int j = 0; j < 32; j += 2) {
                const u8 byte = rq[b * 16 + (j >> 1)];
                int q0 = (int)((int32_t)(byte & 0x0F) << 28) >> 28;
                int q1 = (int)((int32_t)(byte >> 4) << 28) >> 28;
                dst[b * 32 + j]     = (f32)q0 * sc;
                dst[b * 32 + j + 1] = (f32)q1 * sc;
            }
        }
    }
}

void grouped_dynamic_causal_conv_cpu(const f32* hidden, const f32* dyn, const f32* base,
                                     int seq_len, int hidden_size, int kernel_size,
                                     int group_size, int block_size, int branch, f32* out) {
    const int groups = hidden_size / group_size;
    for (int t = 0; t < seq_len; t++) {
        const int pos_in_block = t % block_size;
        const size_t d_base = ((size_t)t * 2 + (size_t)branch) * (size_t)kernel_size * (size_t)groups;
        const size_t b_base = (size_t)branch * (size_t)kernel_size * (size_t)hidden_size;
        f32* o = out + (size_t)t * (size_t)hidden_size;
        for (int c = 0; c < hidden_size; c++) {
            const int g = c / group_size;
            f32 acc = 0.0f;
            for (int off = 0; off < kernel_size; off++) {
                if (pos_in_block < off) continue;
                const f32 x = hidden[(size_t)(t - off) * (size_t)hidden_size + (size_t)c];
                const f32 w = base[b_base + (size_t)off * (size_t)hidden_size + (size_t)c]
                            + dyn[d_base + (size_t)off * (size_t)groups + (size_t)g];
                acc += w * x;
            }
            o[c] = acc;
        }
    }
}

void q4_gemm_cpu(const u8* q4, const u16* scales_f16, const f32* X, f32* Y, int M, int rows, int cols) {
    const int nb = cols / 32;
    for (int m = 0; m < M; m++) {
        const f32* xm = X + (size_t)m * (size_t)cols;
        f32* ym = Y + (size_t)m * (size_t)rows;
        for (int r = 0; r < rows; r++) {
            const u8* rq = q4 + (size_t)r * (size_t)(cols / 2);
            const u16* rs = scales_f16 + (size_t)r * (size_t)nb;
            f32 acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const f32 sc = f16_to_f32(rs[b]);
                const f32* xb = xm + (size_t)b * 32;
                f32 dot = 0.0f;
                for (int j = 0; j < 32; j += 2) {
                    const u8 byte = rq[b * 16 + (j >> 1)];
                    int q0 = (int)((int32_t)(byte & 0x0F) << 28) >> 28;
                    int q1 = (int)((int32_t)(byte >> 4) << 28) >> 28;
                    dot = std::fma((f32)q0, xb[j], dot);
                    dot = std::fma((f32)q1, xb[j + 1], dot);
                }
                acc = std::fma(dot, sc, acc);
            }
            ym[r] = acc;
        }
    }
}

double cosine_similarity(const f32* a, const f32* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double av = (double)a[i], bv = (double)b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// =================================================================================================
// Vulkan Engine Tap & Top-K GPU Helpers
// =================================================================================================
namespace {

struct DFlashPipes {
    vk::VkPipeline taps = vk::VK_NULL_H;
    dptr ids_d = 0, vals_d = 0;
    size_t cap = 0;

    void ensure() {
        if (!taps) taps = vk::rt().create_pipeline(spv_dflash_taps, sizeof(spv_dflash_taps), 64);
    }

    void ensure_topk(size_t n_elems) {
        if (n_elems > cap) {
            if (ids_d)  release(ids_d);
            if (vals_d) release(vals_d);
            cap = std::max<size_t>(n_elems, 1024);
            ids_d  = alloc(cap * sizeof(u32));
            vals_d = alloc(cap * sizeof(f32));
        }
    }
};
static DFlashPipes g_dfp;

struct PushDFlashTap {
    u64 src_addr;
    u64 dst_addr;
    u64 aux_addr;
    u64 run_if_addr;
    u32 p0;
    u32 p1;
    i32 p2;
    u32 flags;
    f32 r0;
    f32 r1;
    f32 r2;
    f32 eps;
};

} // namespace

void dflash_tap_copy(dptr src, dptr dst_buf, int B, int H, int tap_idx) {
    NC_CHECK(B >= 1 && H >= 1 && tap_idx >= 0 && tap_idx < 5, "dflash_tap_copy: bad args");
    g_dfp.ensure();
    PushDFlashTap pc{};
    pc.src_addr = src;
    pc.dst_addr = dst_buf;
    pc.p0 = (u32)H;
    pc.p1 = (u32)tap_idx;
    pc.flags = 0u;
    vk::dispatch(g_dfp.taps, (u32)B, 1, 1, pc);
}

void dflash_tap_read_streams(dptr S, dptr tap_buf, int B, int H, int tap_idx,
                             const f32* r, dptr gain, f32 eps, bool do_norm,
                             int stream_idx, dptr run_if_d) {
    NC_CHECK(B >= 1 && H >= 1 && tap_idx >= 0 && tap_idx < 5, "dflash_tap_read_streams: bad args");
    g_dfp.ensure();
    PushDFlashTap pc{};
    pc.src_addr = S;
    pc.dst_addr = tap_buf;
    pc.aux_addr = gain;
    pc.run_if_addr = run_if_d;
    pc.p0 = (u32)H;
    pc.p1 = (u32)tap_idx;
    pc.p2 = stream_idx;
    pc.flags = 1u | (do_norm ? 4u : 0u);
    if (r) { pc.r0 = r[0]; pc.r1 = r[1]; pc.r2 = r[2]; }
    pc.eps = eps;
    vk::dispatch(g_dfp.taps, (u32)B, 1, 1, pc);
}

void dflash_topk_rows(dptr logits_d, int n_pos, int vocab, int topk,
                      std::vector<int>& out_ids, std::vector<f32>& out_vals) {
    NC_CHECK(n_pos >= 1 && vocab >= 1 && topk >= 1 && topk <= 64,
             "dflash_topk_rows: n_pos=%d vocab=%d topk=%d", n_pos, vocab, topk);
    g_dfp.ensure();
    const size_t total = (size_t)n_pos * (size_t)topk;
    g_dfp.ensure_topk(total);

    PushDFlashTap pc{};
    pc.src_addr = logits_d;
    pc.dst_addr = g_dfp.ids_d;
    pc.aux_addr = g_dfp.vals_d;
    pc.p0 = (u32)vocab;
    pc.p1 = (u32)topk;
    pc.flags = 2u;
    vk::dispatch(g_dfp.taps, (u32)n_pos, 1, 1, pc);
    sync();

    out_ids.resize(total);
    out_vals.resize(total);
    download(out_ids.data(), g_dfp.ids_d, total * sizeof(i32));
    download(out_vals.data(), g_dfp.vals_d, total * sizeof(f32));
}

// =================================================================================================
// DFlash2Gpu (opt-in speculative drafter — MTP B=2 is the default drafter on nimblechonkRDNA)
// =================================================================================================
DFlash2Gpu::~DFlash2Gpu() { release(); }
void DFlash2Gpu::release() { loaded_ = false; cache_len_ = 0; vram_bytes_ = 0; }
void DFlash2Gpu::load(const std::string&, DFlashQuant, int, bool) {
    die("dflash2: opt-in DFlash2 drafter is not yet ported to Vulkan RDNA 3/4 (use default native MTP B=2 drafter)");
}
void DFlash2Gpu::push_ctx_host(const f32*, int) {
    die("dflash2: DFlash2Gpu not loaded");
}
dptr DFlash2Gpu::forward(dptr, int, const f32*, int, int) {
    die("dflash2: DFlash2Gpu not loaded");
    return 0;
}
int dflash_gpu_selftest(const std::string&) {
    fprintf(stderr, "dflash_gpu_selftest: opt-in DFlash2 drafter not yet ported to Vulkan RDNA 3/4\n");
    return 1;
}

} // namespace nc::gpu
