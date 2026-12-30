// img_decode.cpp — Native Linux PNG (libpng), JPEG (libjpeg), WebP (libwebp), BMP decoder + Pixtral preprocessor.
#include "img_decode.h"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#else
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#endif

namespace nc::vision {

// ================================================================================================ content hash
u64 content_hash64(const void* data, size_t len) {
    const u8* p = (const u8*)data;
    u64 h = 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (u64)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// ================================================================================================ base64 & data URLs
bool base64_decode(std::string_view in, std::vector<u8>& out, std::string* err) {
    static const signed char kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    u32 acc = 0;
    int bits = 0;
    int pad = 0;
    for (size_t i = 0; i < in.size(); i++) {
        const signed char v = kLut[(u8)in[i]];
        if (v == -2) continue;            // whitespace
        if (v == -3) {                    // '='
            pad++;
            if (pad > 2) { if (err) *err = "invalid base64 padding"; return false; }
            continue;
        }
        if (v < 0 || pad > 0) {
            if (err) *err = "invalid character in base64 payload";
            return false;
        }
        acc = (acc << 6) | (u32)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((u8)((acc >> bits) & 0xFF));
        }
    }
    if (bits >= 6) {
        if (err) *err = "truncated base64 payload";
        return false;
    }
    return true;
}

bool parse_data_url(std::string_view url, std::string& mime, std::vector<u8>& bytes, std::string* err) {
    if (url.size() < 5 || url.substr(0, 5) != "data:") {
        if (err) *err = "image URL must be a base64 data: URL (remote HTTP image URLs are not fetched for privacy)";
        return false;
    }
    size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
        if (err) *err = "malformed data: URL (missing comma)";
        return false;
    }
    std::string_view meta = url.substr(5, comma - 5);
    size_t semi = meta.find(';');
    if (semi == std::string_view::npos || meta.substr(semi) != ";base64") {
        if (err) *err = "data: URL must use ;base64 encoding";
        return false;
    }
    mime = std::string(meta.substr(0, semi));
    if (mime.compare(0, 6, "image/") != 0) {
        if (err) *err = "data: URL MIME type must start with image/";
        return false;
    }
    std::string_view payload = url.substr(comma + 1);
    if (payload.empty()) {
        if (err) *err = "empty image data: URL payload";
        return false;
    }
    return base64_decode(payload, bytes, err);
}

// ================================================================================================ Linux native decoders
namespace {

enum class ImgFmt { Unknown, PNG, JPEG, WebP, BMP };

ImgFmt sniff_fmt(const u8* d, size_t n) {
    if (!d) return ImgFmt::Unknown;
    if (n >= 8 && memcmp(d, "\x89PNG\r\n\x1a\n", 8) == 0) return ImgFmt::PNG;
    if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) return ImgFmt::JPEG;
    if (n >= 12 && memcmp(d, "RIFF", 4) == 0 && memcmp(d + 8, "WEBP", 4) == 0) return ImgFmt::WebP;
    if (n >= 14 && d[0] == 'B' && d[1] == 'M') return ImgFmt::BMP;
    return ImgFmt::Unknown;
}

bool png_complete(const u8* d, size_t n) {
    for (size_t p = 8; p + 12 <= n;) {
        const size_t len = (size_t)d[p] << 24 | (size_t)d[p + 1] << 16 | (size_t)d[p + 2] << 8 | d[p + 3];
        if (memcmp(d + p + 4, "IEND", 4) == 0) return len == 0;
        if (len > n - p - 12) return false;
        p += 12 + len;
    }
    return false;
}

bool dims_safe(u64 w, u64 h, std::string* err) {
    if (w == 0 || h == 0) { if (err) *err = "image has invalid dimensions"; return false; }
    if (w > 16384 || h > 16384 || w * h > 64ull * 1024 * 1024) {
        if (err) *err = "image dimensions exceed safety limit (16384 px / 64 MP)";
        return false;
    }
    return true;
}

void rgba_to_rgb_white(const u8* rgba, int w, int h, RgbImage& out) {
    const u64 npix = (u64)w * (u64)h;
    out.width = w;
    out.height = h;
    out.rgb.resize((size_t)(npix * 3));
    for (u64 i = 0; i < npix; i++) {
        const u32 r = rgba[(size_t)(i * 4 + 0)];
        const u32 g = rgba[(size_t)(i * 4 + 1)];
        const u32 b = rgba[(size_t)(i * 4 + 2)];
        const u32 a = rgba[(size_t)(i * 4 + 3)];
        if (a == 255) {
            out.rgb[(size_t)(i * 3 + 0)] = (u8)r;
            out.rgb[(size_t)(i * 3 + 1)] = (u8)g;
            out.rgb[(size_t)(i * 3 + 2)] = (u8)b;
        } else {
            const u32 inv = 255 - a;
            out.rgb[(size_t)(i * 3 + 0)] = (u8)((r * a + 255 * inv + 127) / 255);
            out.rgb[(size_t)(i * 3 + 1)] = (u8)((g * a + 255 * inv + 127) / 255);
            out.rgb[(size_t)(i * 3 + 2)] = (u8)((b * a + 255 * inv + 127) / 255);
        }
    }
}

void turn_upright(RgbImage& m, int o) {
    if (o < 2 || o > 8) return;
    const int w = m.width, h = m.height, W = o >= 5 ? h : w, H = o >= 5 ? w : h;
    std::vector<u8> t(m.rgb.size());
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int a = o >= 5 ? y : x, b = o >= 5 ? x : y;
            const int sx = (o == 2 || o == 3 || o == 7 || o == 8) ? (w - 1 - a) : a;
            const int sy = (o == 3 || o == 4 || o == 6 || o == 7) ? (h - 1 - b) : b;
            memcpy(&t[((size_t)y * W + x) * 3], &m.rgb[((size_t)sy * w + sx) * 3], 3);
        }
    m.rgb.swap(t);
    m.width = W;
    m.height = H;
}

// Parse EXIF orientation tag (0x0112) from JPEG APP1 marker if present.
int jpeg_exif_orientation(const u8* d, size_t n) {
    auto rd16 = [](const u8* p, bool le) -> u16 {
        return le ? (u16)(p[0] | ((u16)p[1] << 8)) : (u16)(((u16)p[0] << 8) | p[1]);
    };
    auto rd32 = [](const u8* p, bool le) -> u32 {
        return le ? ((u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24))
                  : (((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3]);
    };
    size_t pos = 2;
    while (pos + 4 <= n && d[pos] == 0xFF) {
        while (pos < n && d[pos] == 0xFF) pos++;
        if (pos >= n) break;
        const u8 marker = d[pos++];
        if (marker == 0xD9 || marker == 0xDA) break; // EOI / SOS
        if (pos + 2 > n) break;
        const size_t seg_len = ((size_t)d[pos] << 8) | d[pos + 1];
        if (seg_len < 2 || pos + seg_len > n) break;
        if (marker == 0xE1 && seg_len >= 16 && memcmp(d + pos + 2, "Exif\0\0", 6) == 0) {
            const u8* tiff = d + pos + 8;
            const size_t tlen = seg_len - 8;
            if (tlen < 8) return 1;
            const bool le = (tiff[0] == 'I' && tiff[1] == 'I');
            const bool be = (tiff[0] == 'M' && tiff[1] == 'M');
            if (!le && !be) return 1;
            const u32 ifd0 = rd32(tiff + 4, le);
            if ((size_t)ifd0 + 2 > tlen) return 1;
            const u16 count = rd16(tiff + ifd0, le);
            for (u16 i = 0; i < count; i++) {
                const size_t e = (size_t)ifd0 + 2 + (size_t)i * 12;
                if (e + 12 > tlen) break;
                if (rd16(tiff + e, le) == 0x0112) {
                    const int v = (int)rd16(tiff + e + 8, le);
                    return (v >= 1 && v <= 8) ? v : 1;
                }
            }
            return 1;
        }
        pos += seg_len;
    }
    return 1;
}

#ifdef _WIN32

bool decode_wic(const u8* data, size_t len, bool is_jpeg, RgbImage& out, std::string* err) {
    if (len > 0xFFFFFFFFull) {
        if (err) *err = "encoded image exceeds 4 GB WIC stream limit";
        return false;
    }
    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_co = SUCCEEDED(hr_co);
    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    auto cleanup = [&]() {
        if (conv) conv->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (stream) stream->Release();
        if (factory) factory->Release();
        if (did_co) CoUninitialize();
    };

    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        cleanup();
        if (err) *err = "Win32 WIC factory init failed";
        return false;
    }
    hr = factory->CreateStream(&stream);
    if (FAILED(hr) || !stream) {
        cleanup();
        if (err) *err = "Win32 WIC CreateStream failed";
        return false;
    }
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(data), (DWORD)len);
    if (FAILED(hr)) {
        cleanup();
        if (err) *err = "Win32 WIC InitializeFromMemory failed";
        return false;
    }
    hr = factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr) || !decoder) {
        cleanup();
        if (err) *err = "Win32 WIC could not decode image container";
        return false;
    }
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr) || !frame) {
        cleanup();
        if (err) *err = "Win32 WIC GetFrame(0) failed";
        return false;
    }
    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || !dims_safe((u64)w, (u64)h, err)) {
        cleanup();
        return false;
    }
    hr = factory->CreateFormatConverter(&conv);
    if (FAILED(hr) || !conv) {
        cleanup();
        if (err) *err = "Win32 WIC CreateFormatConverter failed";
        return false;
    }
    hr = conv->Initialize(frame, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone,
                          nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        cleanup();
        if (err) *err = "Win32 WIC RGBA format conversion failed";
        return false;
    }
    const UINT stride = w * 4u;
    std::vector<u8> rgba((size_t)stride * (size_t)h);
    hr = conv->CopyPixels(nullptr, stride, (UINT)rgba.size(), rgba.data());
    cleanup();
    if (FAILED(hr)) {
        if (err) *err = "Win32 WIC CopyPixels failed";
        return false;
    }
    rgba_to_rgb_white(rgba.data(), (int)w, (int)h, out);
    if (is_jpeg) turn_upright(out, jpeg_exif_orientation(data, len));
    return true;
}

bool decode_png(const u8* data, size_t len, RgbImage& out, std::string* err) {
    return decode_wic(data, len, false, out, err);
}
bool decode_jpeg(const u8* data, size_t len, RgbImage& out, std::string* err) {
    return decode_wic(data, len, true, out, err);
}
bool decode_webp(const u8* data, size_t len, RgbImage& out, std::string* err) {
    return decode_wic(data, len, false, out, err);
}

#else

bool decode_png(const u8* data, size_t len, RgbImage& out, std::string* err) {
    struct MemReader { const u8* p; size_t len; size_t pos; };
    MemReader mr{data, len, 0};

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { if (err) *err = "libpng init failed"; return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); if (err) *err = "libpng info failed"; return false; }

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        if (err) *err = "corrupted PNG image";
        return false;
    }

    png_set_read_fn(png, &mr, [](png_structp ps, png_bytep dst, png_size_t n) {
        auto* r = (MemReader*)png_get_io_ptr(ps);
        if (r->pos + n > r->len) png_error(ps, "EOF");
        memcpy(dst, r->p + r->pos, n);
        r->pos += n;
    });

    png_read_info(png, info);
    const png_uint_32 w = png_get_image_width(png, info);
    const png_uint_32 h = png_get_image_height(png, info);
    if (!dims_safe(w, h, err)) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }

    const int color_type = png_get_color_type(png, info);
    const int bit_depth = png_get_bit_depth(png, info);
    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    png_read_update_info(png, info);

    std::vector<u8> rgba((size_t)w * (size_t)h * 4);
    std::vector<png_bytep> rows(h);
    for (png_uint_32 y = 0; y < h; y++) rows[y] = rgba.data() + (size_t)y * (size_t)w * 4;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);

    rgba_to_rgb_white(rgba.data(), (int)w, (int)h, out);
    return true;
}

bool decode_jpeg(const u8* data, size_t len, RgbImage& out, std::string* err) {
    struct JpgErr {
        jpeg_error_mgr pub;
        jmp_buf jb;
        char msg[JMSG_LENGTH_MAX];
    } jerr{};

    jpeg_decompress_struct cinfo{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = [](j_common_ptr c) {
        auto* e = (JpgErr*)c->err;
        (*c->err->format_message)(c, e->msg);
        longjmp(e->jb, 1);
    };
    if (setjmp(jerr.jb)) {
        jpeg_destroy_decompress(&cinfo);
        if (err) *err = std::string("corrupted JPEG image: ") + jerr.msg;
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, (unsigned long)len);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    const u64 w = cinfo.output_width;
    const u64 h = cinfo.output_height;
    if (!dims_safe(w, h, err)) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }

    out.width = (int)w;
    out.height = (int)h;
    out.rgb.resize((size_t)(w * h * 3));
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = out.rgb.data() + (size_t)cinfo.output_scanline * (size_t)w * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);

    turn_upright(out, jpeg_exif_orientation(data, len));
    return true;
}

bool decode_webp(const u8* data, size_t len, RgbImage& out, std::string* err) {
    int w = 0, h = 0;
    if (!WebPGetInfo(data, len, &w, &h)) {
        if (err) *err = "corrupted WebP image";
        return false;
    }
    if (!dims_safe((u64)w, (u64)h, err)) return false;

    std::vector<u8> rgba((size_t)w * (size_t)h * 4);
    if (!WebPDecodeRGBAInto(data, len, rgba.data(), rgba.size(), w * 4)) {
        if (err) *err = "WebP decode failed";
        return false;
    }
    rgba_to_rgb_white(rgba.data(), w, h, out);
    return true;
}

#endif // _WIN32

bool decode_bmp(const u8* data, size_t len, RgbImage& out, std::string* err) {
    if (len < 54) { if (err) *err = "truncated BMP image"; return false; }
    auto rd32 = [](const u8* p) -> u32 {
        return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
    };
    auto rd16 = [](const u8* p) -> u16 { return (u16)(p[0] | ((u16)p[1] << 8)); };
    const u32 pix_off = rd32(data + 10);
    const i32 w = (i32)rd32(data + 18);
    const i32 h_signed = (i32)rd32(data + 22);
    const bool top_down = h_signed < 0;
    const i32 h = top_down ? -h_signed : h_signed;
    const u16 bpp = rd16(data + 28);
    const u32 comp = rd32(data + 30);
    if (w <= 0 || h <= 0 || !dims_safe((u64)w, (u64)h, err)) return false;
    if (comp != 0 || (bpp != 24 && bpp != 32)) {
        if (err) *err = "unsupported BMP format (only uncompressed 24/32-bit BI_RGB supported)";
        return false;
    }
    const size_t stride = (((size_t)w * bpp + 31) / 32) * 4;
    if ((size_t)pix_off + stride * (size_t)h > len) {
        if (err) *err = "truncated BMP pixel data";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize((size_t)w * (size_t)h * 3);
    for (int y = 0; y < h; y++) {
        const int sy = top_down ? y : (h - 1 - y);
        const u8* srow = data + pix_off + (size_t)sy * stride;
        u8* drow = out.rgb.data() + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; x++) {
            const u8 b = srow[x * (bpp / 8) + 0];
            const u8 g = srow[x * (bpp / 8) + 1];
            const u8 r = srow[x * (bpp / 8) + 2];
            drow[x * 3 + 0] = r;
            drow[x * 3 + 1] = g;
            drow[x * 3 + 2] = b;
        }
    }
    return true;
}

} // namespace

bool image_container_ok(const u8* data, size_t len, std::string* err) {
    const ImgFmt fmt = sniff_fmt(data, len);
    if (fmt == ImgFmt::Unknown) {
        if (err) *err = "unsupported image format (accepted: PNG, JPEG, WebP, BMP)";
        return false;
    }
    if (fmt == ImgFmt::PNG && !png_complete(data, len)) {
        if (err) *err = "truncated PNG image (no IEND chunk)";
        return false;
    }
    return true;
}

bool decode_image_bytes(const u8* data, size_t len, RgbImage& out, std::string* err) {
    if (!data || len == 0) { if (err) *err = "empty image data"; return false; }
    if (len > (size_t)128 * 1024 * 1024) { if (err) *err = "encoded image exceeds 128 MB limit"; return false; }
    if (!image_container_ok(data, len, err)) return false;
    switch (sniff_fmt(data, len)) {
        case ImgFmt::PNG:  return decode_png(data, len, out, err);
        case ImgFmt::JPEG: return decode_jpeg(data, len, out, err);
        case ImgFmt::WebP: return decode_webp(data, len, out, err);
        case ImgFmt::BMP:  return decode_bmp(data, len, out, err);
        default: break;
    }
    if (err) *err = "unsupported image format";
    return false;
}

// ================================================================================================ Pixtral preprocessing
void pixtral_target_size(int src_w, int src_h, int patch_size, int merge_size, int max_size, int& out_w, int& out_h) {
    const int mult = std::max(1, patch_size * merge_size);
    const int cap = std::max(mult, (max_size / mult) * mult);
    double w = std::max(1, src_w);
    double h = std::max(1, src_h);
    if (w > (double)cap || h > (double)cap) {
        const double scale = (double)cap / std::max(w, h);
        w *= scale;
        h *= scale;
    }
    auto round_mult = [&](double v) {
        int r = (int)std::ceil(v / (double)mult) * mult;
        return std::max(mult, std::min(cap, r));
    };
    out_w = round_mult(w);
    out_h = round_mult(h);
}

namespace {
inline f32 cubic_weight(f32 x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

std::vector<f32> resize_rgb_bicubic(const RgbImage& src, int dst_w, int dst_h) {
    const int sw = src.width, sh = src.height;
    std::vector<f32> tmp((size_t)sh * (size_t)dst_w * 3);
    std::vector<f32> dst((size_t)dst_h * (size_t)dst_w * 3);

    {
        const f32 scale = (f32)sw / (f32)dst_w;
        const f32 filter_scale = scale > 1.0f ? scale : 1.0f;
        const f32 support = 2.0f * filter_scale;
        std::vector<f32> weights;
        for (int dx = 0; dx < dst_w; dx++) {
            const f32 center = ((f32)dx + 0.5f) * scale - 0.5f;
            const int x0 = std::max(0, (int)std::floor(center - support));
            const int x1 = std::min(sw - 1, (int)std::ceil(center + support));
            const int nw = x1 - x0 + 1;
            weights.resize((size_t)nw);
            f32 wsum = 0.0f;
            for (int i = 0; i < nw; i++) {
                const f32 w = cubic_weight(((f32)(x0 + i) - center) / filter_scale);
                weights[(size_t)i] = w;
                wsum += w;
            }
            const f32 inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
            for (int i = 0; i < nw; i++) weights[(size_t)i] *= inv;
            for (int y = 0; y < sh; y++) {
                const u8* row = src.rgb.data() + ((size_t)y * (size_t)sw) * 3;
                f32 r = 0, g = 0, b = 0;
                for (int i = 0; i < nw; i++) {
                    const f32 w = weights[(size_t)i];
                    const u8* px = row + (size_t)(x0 + i) * 3;
                    r += w * (f32)px[0];
                    g += w * (f32)px[1];
                    b += w * (f32)px[2];
                }
                f32* o = tmp.data() + ((size_t)y * (size_t)dst_w + (size_t)dx) * 3;
                o[0] = r; o[1] = g; o[2] = b;
            }
        }
    }

    {
        const f32 scale = (f32)sh / (f32)dst_h;
        const f32 filter_scale = scale > 1.0f ? scale : 1.0f;
        const f32 support = 2.0f * filter_scale;
        std::vector<f32> weights;
        for (int dy = 0; dy < dst_h; dy++) {
            const f32 center = ((f32)dy + 0.5f) * scale - 0.5f;
            const int y0 = std::max(0, (int)std::floor(center - support));
            const int y1 = std::min(sh - 1, (int)std::ceil(center + support));
            const int nw = y1 - y0 + 1;
            weights.resize((size_t)nw);
            f32 wsum = 0.0f;
            for (int i = 0; i < nw; i++) {
                const f32 w = cubic_weight(((f32)(y0 + i) - center) / filter_scale);
                weights[(size_t)i] = w;
                wsum += w;
            }
            const f32 inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
            for (int i = 0; i < nw; i++) weights[(size_t)i] *= inv;
            f32* drow = dst.data() + ((size_t)dy * (size_t)dst_w) * 3;
            for (int x = 0; x < dst_w; x++) {
                f32 r = 0, g = 0, b = 0;
                for (int i = 0; i < nw; i++) {
                    const f32 w = weights[(size_t)i];
                    const f32* px = tmp.data() + ((size_t)(y0 + i) * (size_t)dst_w + (size_t)x) * 3;
                    r += w * px[0];
                    g += w * px[1];
                    b += w * px[2];
                }
                drow[(size_t)x * 3 + 0] = std::max(0.0f, std::min(1.0f, r * (1.0f / 255.0f)));
                drow[(size_t)x * 3 + 1] = std::max(0.0f, std::min(1.0f, g * (1.0f / 255.0f)));
                drow[(size_t)x * 3 + 2] = std::max(0.0f, std::min(1.0f, b * (1.0f / 255.0f)));
            }
        }
    }
    return dst;
}
} // namespace

PreprocessedImage preprocess_pixtral(const RgbImage& img, const VisionConfig& cfg) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * (size_t)img.height * 3)
        die("vision: invalid RgbImage (%dx%d, %zu bytes)", img.width, img.height, img.rgb.size());
    PreprocessedImage out;
    pixtral_target_size(img.width, img.height, cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size, out.width, out.height);
    out.grid_h = out.height / cfg.patch_size;
    out.grid_w = out.width / cfg.patch_size;
    out.merged_h = out.grid_h / cfg.spatial_merge_size;
    out.merged_w = out.grid_w / cfg.spatial_merge_size;

    static constexpr f32 kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr f32 kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};

    const size_t hw = (size_t)out.height * (size_t)out.width;
    out.chw.resize(3 * hw);

    if (img.width == out.width && img.height == out.height) {
        for (size_t i = 0; i < hw; i++) {
            out.chw[0 * hw + i] = ((f32)img.rgb[i * 3 + 0] * (1.0f / 255.0f) - kMean[0]) * kInvStd[0];
            out.chw[1 * hw + i] = ((f32)img.rgb[i * 3 + 1] * (1.0f / 255.0f) - kMean[1]) * kInvStd[1];
            out.chw[2 * hw + i] = ((f32)img.rgb[i * 3 + 2] * (1.0f / 255.0f) - kMean[2]) * kInvStd[2];
        }
    } else {
        std::vector<f32> hwc = resize_rgb_bicubic(img, out.width, out.height);
        for (size_t i = 0; i < hw; i++) {
            out.chw[0 * hw + i] = (hwc[i * 3 + 0] - kMean[0]) * kInvStd[0];
            out.chw[1 * hw + i] = (hwc[i * 3 + 1] - kMean[1]) * kInvStd[1];
            out.chw[2 * hw + i] = (hwc[i * 3 + 2] - kMean[2]) * kInvStd[2];
        }
    }
    return out;
}

} // namespace nc::vision
