// t_compact.cpp — the SIMD kernels of the compact expert record against the scalar canonical evaluator, bit for bit.
//
//   t_compact                             synthetic records: every scale width, group size and batch size 1..8
//   t_compact --file experts2.ncx [N]     N records of a real file (default 16): the same checks, then time per expert
//
// Every kernel this processor has is tested, whatever NC_CPU_KERNEL says. The checks run twice, in the default arithmetic
// (top input digit only) and, in a child process, with NC_EXACT_W1=1. The files are only read.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "common/cpudispatch.h"
#include "expfile/expfile2.h"
#include "kernels/cpu/avx2/compact_avx2.h"
#include "kernels/cpu/avx2/cpuexp_avx2.h"
#include "kernels/cpu/avx512/compact_avx512.h"
#include "kernels/cpu/avxvnni/compact_avxvnni.h"
#include "kernels/cpu/canon.h"
#include "kernels/cpu/compact.h"
#include "kernels/cpu/expert_kernel.h"

using namespace nc;
using Rng = std::mt19937;

static int g_fail = 0;
static bool g_exact = false;
static void check(bool ok, const std::string& name) {
    if (!ok) g_fail++;
    if (!ok || !g_exact) printf("[%s] %s%s\n", ok ? "PASS" : "FAIL", name.c_str(), g_exact ? " (NC_EXACT_W1=1)" : "");
}

struct Buf {                                                 // 4 KiB aligned
    u8* p;
#ifdef _WIN32
    explicit Buf(size_t n) : p((u8*)_aligned_malloc((n + 4095) & ~(size_t)4095, 4096)) {}
    Buf(Buf&& o) noexcept : p(o.p) { o.p = nullptr; }
    ~Buf() { _aligned_free(p); }
#else
    explicit Buf(size_t n) : p((u8*)aligned_alloc(4096, (n + 4095) & ~(size_t)4095)) {}
    Buf(Buf&& o) noexcept : p(o.p) { o.p = nullptr; }
    ~Buf() { free(p); }
#endif
};

struct Kernel { const char* name; const ek::AltKernel* ak; };
static std::vector<Kernel> kernels() {
    std::vector<Kernel> k{{"AVX2", cx::avx2::alt_kernel()}};
    if (cpu_has_avxvnni()) k.push_back({"AVX-VNNI", cx::avxvnni::alt_kernel()});
    if (cpu_has_avx512()) k.push_back({"AVX-512", cx::avx512::alt_kernel()});
    return k;
}

// a raw record: random codes, `distinct` different scale bytes per matrix, a share `dead` of dead units. The whole range of
// live units per task appears (tasks 0 .. 63 keep about u + 1 units when dead < 0).
static Buf synth(Rng& r, int distinct, double dead) {
    std::vector<u8> can(ek::RECORD_BYTES);
    for (auto& b : can) b = (u8)r();
    u8* w1s = can.data() + ek::CANON_W1_NIB;
    u8* w2n = w1s + ek::CANON_W1_SCALE;
    u8* w2s = w2n + ek::CANON_W2_NIB;
    std::vector<u8> pal(256);
    for (int i = 0; i < 256; i++) pal[(size_t)i] = (u8)i;
    pal.pop_back();                                          // 255 is not a legal scale
    if (distinct < 200) pal.assign(pal.begin() + 108, pal.begin() + 132);
    std::shuffle(pal.begin(), pal.end(), r);
    pal.resize(std::min(pal.size(), (size_t)distinct));
    for (size_t i = 0; i < ek::CANON_W1_SCALE; i++) w1s[i] = pal[r() % pal.size()];
    for (size_t i = 0; i < ek::CANON_W2_SCALE; i++) w2s[i] = pal[r() % pal.size()];
    for (int j = 0; j < ek::NH; j++) {
        const double p = dead < 0 ? 1.0 - (j / 64 + 1) / 64.0 : dead;
        if ((double)(r() % 10000) >= p * 10000) continue;
        for (int o = 0; o < ek::NO; o++) { u8& b = w2n[((size_t)o * ek::NH + j) >> 1]; b &= (j & 1) ? 0x8F : 0xF8; }
    }
    Buf raw(ek::RECORD_BYTES);
    ek::convert_expert({can.data(), w1s, w2n, w2s}, raw.p);
    return raw;
}

static std::vector<float> make_input(Rng& r, int kind) {
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> x(ek::NI);
    for (int i = 0; i < ek::NI; i++) {
        x[(size_t)i] = g(r) * (kind == 1 ? 40.0f : kind == 2 ? std::ldexp(1.0f, (int)(r() % 60) - 30) : 1.0f);
        if (kind == 3 && i / 32 % 3 == 0) x[(size_t)i] = 0.0f;
        if (kind == 4) x[(size_t)i] = std::ldexp(x[(size_t)i], -130);     // subnormal
    }
    return x;
}

// The input whose canonical evaluation is the default arithmetic of x: only the top digit of every element kept. Its
// quantisation step may come out a power of two smaller, which changes digits and step but no product.
static std::vector<float> top_digit(const std::vector<float>& x) {
    std::vector<float> y(ek::NI);
    for (int b = 0; b < ek::NB1; b++) {
        int8_t d[3][32];
        float hs;
        canon::quant_block(x.data() + 32 * b, d, &hs);
        for (int i = 0; i < 32; i++) y[(size_t)(32 * b + i)] = (float)d[2][i] * 65536.0f * hs * 2.0f;
    }
    return y;
}

static bool same(const float* a, const float* b) { return !memcmp(a, b, sizeof(float) * ek::NO); }

// every kernel, batches of 1 .. 8 inputs with gaps, against the scalar evaluator
static void check_records(ek::Pool& pool, const std::vector<const u8*>& recs, const std::string& what, Rng& r) {
    const int n = (int)recs.size();
    constexpr int B = 8;
    std::vector<std::vector<float>> xs;
    for (int i = 0; i < B; i++) xs.push_back(make_input(r, i % 4));
    std::vector<float> want((size_t)n * B * ek::NO), got(want.size());
    size_t active = 0;
    for (int e = 0; e < n; e++)
        for (int i = 0; i < B; i++) {
            float* y = &want[(size_t)(e * B + i) * ek::NO];
            cx::eval_canonical(recs[(size_t)e], (g_exact ? xs[(size_t)i] : top_digit(xs[(size_t)i])).data(), y);
            for (int o = 0; o < ek::NO; o++) active += y[o] != 0.0f;
        }
    check(active > 0, what + ": the inputs activate the records");
    const std::vector<u8> alt((size_t)n, 1);
    for (const Kernel& k : kernels()) {
        bool ok = true;
        for (int nin = 1; nin <= B; nin++) {
            std::vector<const float*> xp;
            for (int i = 0; i < nin; i++) xp.push_back(xs[(size_t)i].data());
            std::vector<float*> outs((size_t)(n * nin), nullptr);
            for (int e = 0; e < n; e++)
                for (int i = 0; i < nin; i++)
                    if (i == e % nin || (e + i) % 3) outs[(size_t)(e * nin + i)] = &got[(size_t)(e * B + i) * ek::NO];
            std::fill(got.begin(), got.end(), NAN);
            pool.evaluate_batch_start(xp.data(), nin, recs.data(), alt.data(), k.ak, n, outs.data());
            pool.evaluate_each_join();
            for (int e = 0; e < n; e++)
                for (int i = 0; i < nin; i++)
                    if (const float* o = outs[(size_t)(e * nin + i)]) ok &= same(o, &want[(size_t)(e * B + i) * ek::NO]);
        }
        check(ok, what + ": " + k.name + " = scalar, batches 1..8");
    }
}

static void test_synthetic(ek::Pool& pool) {
    Rng r(1);
    const struct { int distinct; double dead; } cases[] = {{1, 0}, {2, -1}, {4, .3}, {8, -1}, {16, -1}, {24, -1}, {255, .5}, {2, 1}, {4, .97}};
    for (const auto& c : cases) {
        const Buf raw = synth(r, c.distinct, c.dead);
        cx::Info info;
        Buf rec(cx::MAX_BYTES);
        const size_t len = cx::encode(raw.p, rec.p, &info);
        std::string why;
        const std::string what = "synthetic, " + std::to_string(c.distinct) + " scales, " + std::to_string(info.n_live) + " live units";
        check(cx::validate(rec.p, len, &why) && cx::check_against_raw(rec.p, raw.p, &why), what + ": round trip " + why);
        if (c.dead == 1) {                                   // nothing live: every row is +0
            std::vector<float> x = make_input(r, 0), y(ek::NO, NAN), zero(ek::NO, 0.0f);
            for (const Kernel& k : kernels()) {
                const u8 one = 1; const u8* rp = rec.p; float* o = y.data();
                pool.evaluate_each(x.data(), &rp, &one, k.ak, 1, &o);
                check(same(y.data(), zero.data()), what + ": " + k.name + " gives zeros");
            }
            continue;
        }
        check_records(pool, {rec.p}, what, r);
        Buf a(ek::RECORD_BYTES), b(ek::RECORD_BYTES), ex(ek::RECORD_BYTES);
        cx::to_canonical(rec.p, a.p);
        cx::expand(rec.p, ex.p);
        unconvert_fast_avx2(ex.p, b.p);
        check(!memcmp(a.p, b.p, ek::RECORD_BYTES), what + ": to_canonical = expand + unconvert");
    }
}

// the vectorised input quantisation against canon::quant_block, through the raw kernel (exact arithmetic)
static void test_quantisation(ek::Pool& pool) {
    Rng r(2);
    const Buf raw = synth(r, 8, 0);
    const u8* rp = raw.p;
    bool ok = true;
    for (int t = 0; t < 200; t++) {
        std::vector<float> x = make_input(r, t % 5), y0(ek::NO), y1(ek::NO);
        if (t % 7 == 6) x[r() % ek::NI] = t % 2 ? INFINITY : NAN;
        if (t % 11 == 10) x[r() % ek::NI] = 3.4028234e38f;
        float* o = y0.data();
        pool.tuning.vec_quant = false;
        pool.evaluate_each(x.data(), &rp, 1, &o);
        o = y1.data();
        pool.tuning.vec_quant = true;
        pool.evaluate_each(x.data(), &rp, 1, &o);
        ok &= same(y0.data(), y1.data());
    }
    check(ok, "input quantisation: vector = scalar");
}

static void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

static int online_cpus() {
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    return (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
}

static void test_dispatch() {
    const char* old = getenv("NC_CPU_KERNEL");
    const std::string keep = old ? old : "";
    auto name = [](const char* v) { set_env_var("NC_CPU_KERNEL", v); cpu_refresh_dispatch(); return std::string(cpu_kernel_name()); };
    const std::string vnni = cpu_has_avxvnni() ? "AVX-VNNI" : "AVX2", best = cpu_has_avx512() ? "AVX-512" : vnni;
    check(name("auto") == best && name("avx512") == best && name("avxvnni") == vnni && name("AVX2") == "AVX2", "NC_CPU_KERNEL selects the kernel");
    set_env_var("NC_CPU_KERNEL", old ? keep.c_str() : nullptr);
    cpu_refresh_dispatch();
}

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double median_us(int reps, F f) {
    std::vector<double> t;
    for (int i = 0; i < reps; i++) { const double a = now_us(); f(i); t.push_back(now_us() - a); }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static int run_file(const std::string& path, int n) {
    expfile2::Expect want;                                   // the header is trusted for the identity, as for a .ncxmodel
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { printf("cannot open %s\n", path.c_str()); return 1; }
    expfile2::Header h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.layout_version != cx::LAYOUT_VERSION || h.layout_probe != expfile2::compact_probe()) { printf("not a compact file of this layout\n"); return 1; }
    n = (int)std::min<u64>((u64)n, h.n_records);
    std::vector<Buf> store;
    std::vector<const u8*> recs;
    for (int i = 0; i < n; i++) {
        expfile2::Entry e;
        const u64 g = h.n_records * (u64)i / (u64)n;
        std::string why;
        store.emplace_back(cx::MAX_BYTES);
        if (_fseeki64(f, (int64_t)(h.table_offset + g * h.entry_bytes), SEEK_SET) || fread(&e, sizeof e, 1, f) != 1 || e.length > cx::MAX_BYTES ||
            _fseeki64(f, (int64_t)e.offset, SEEK_SET) || fread(store.back().p, 1, e.length, f) != e.length || !cx::validate(store.back().p, e.length, &why)) {
            printf("record %llu: unreadable %s\n", (unsigned long long)g, why.c_str());
            return 1;
        }
        recs.push_back(store.back().p);
    }
    fclose(f);
    Rng r(3);
    ek::Pool::Options po;
    po.leave_first_core = true;
    {
        ek::Pool pool(po);
        check_records(pool, {recs.begin(), recs.begin() + std::min(n, 16)}, path.substr(path.rfind('/') + 1), r);
    }
    if (g_exact) return g_fail != 0;

    std::vector<Buf> raws;
    std::vector<const u8*> rawp;
    for (const u8* c : recs) { raws.emplace_back(ek::RECORD_BYTES); cx::expand(c, raws.back().p); rawp.push_back(raws.back().p); }
    std::vector<std::vector<float>> xs;
    for (int i = 0; i < 8; i++) xs.push_back(make_input(r, 0));
    std::vector<float> y((size_t)20 * ek::NO);
    const std::vector<u8> alt(10, 1);
    printf("\nmicroseconds per expert, 10 different experts per call out of %d (%.0f MB; cold when that exceeds the caches)\n", n, n * 3.1);
    printf("%8s %-22s %10s %10s\n", "threads", "kernel", "1 input", "2 inputs");
    for (int threads : {1, 4, 8, 12, 16, 19, 27}) {
        if (threads > online_cpus()) break;
        po.threads = threads;
        ek::Pool pool(po);
        auto row = [&](const char* name, const std::vector<const u8*>& rs, const u8* a, const ek::AltKernel* ak) {
            double us[2];
            for (int nin = 1; nin <= 2; nin++) {
                const float* xp[2] = {xs[0].data(), xs[1].data()};
                std::vector<float*> outs;
                for (int i = 0; i < 10 * nin; i++) outs.push_back(&y[(size_t)i * ek::NO]);
                int at = 0;
                us[nin - 1] = median_us(threads < 4 ? 30 : 150, [&](int) {
                    const u8* p[10];
                    for (int i = 0; i < 10; i++) p[i] = rs[(size_t)(at++ % n)];
                    pool.evaluate_batch_start(xp, nin, p, a, ak, 10, outs.data());
                    pool.evaluate_each_join();
                }) / 10;
            }
            printf("%8d %-22s %10.1f %10.1f\n", threads, name, us[0], us[1]);
        };
        row("expanded, raw kernel", rawp, nullptr, nullptr);
        for (const Kernel& k : kernels()) row(k.name, recs, alt.data(), k.ak);
    }
    Buf can(ek::RECORD_BYTES), rec(cx::MAX_BYTES);
    printf("\none thread: to_canonical %.0f us, encode %.0f us\n", median_us(40, [&](int i) { cx::to_canonical(recs[(size_t)(i % n)], can.p); }),
           median_us(40, [&](int i) { cx::encode(rawp[(size_t)(i % n)], rec.p); }));
    return g_fail != 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
#ifdef _WIN32
    bool is_child = false;
    std::vector<char*> args;
    for (int i = 0; i < argc; ++i) {
        if (i > 0 && !strcmp(argv[i], "--exact-child")) is_child = true;
        else args.push_back(argv[i]);
    }
    argc = (int)args.size();
    argv = args.data();
    g_exact = is_child;
    set_env_var("NC_EXACT_W1", g_exact ? "1" : nullptr);

    PROCESS_INFORMATION pi{};
    bool spawned = false;
    if (!g_exact) {
        char exe[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string cmd = std::string("\"") + exe + "\" --exact-child";
        for (int i = 1; i < argc; ++i) cmd += std::string(" \"") + argv[i] + "\"";
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        std::vector<char> cmd_mut(cmd.begin(), cmd.end());
        cmd_mut.push_back('\0');
        if (!CreateProcessA(nullptr, cmd_mut.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
            fprintf(stderr, "CreateProcessA failed (%lu)\n", (unsigned long)GetLastError());
            return 1;
        }
        spawned = true;
    }
    auto wait_child = [&]() -> int {
        if (!spawned) return 0;
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        spawned = false;
        return code != 0 ? 1 : 0;
    };

    int rc = 0;
    if (argc >= 3 && !strcmp(argv[1], "--file")) {
        if (!g_exact) rc = wait_child() || rc;
        rc = run_file(argv[2], argc > 3 ? std::max(10, atoi(argv[3])) : 16) || rc;
    } else {
        ek::Pool::Options po;
        po.threads = 4;
        ek::Pool pool(po);
        if (!g_exact) test_dispatch();
        test_quantisation(pool);
        test_synthetic(pool);
        rc = g_fail != 0;
        if (!g_exact) rc = wait_child() || rc;
    }
    if (g_exact) { fflush(stdout); return rc ? 1 : 0; }
    printf("%s\n", rc ? "FAILED" : "OK");
    return rc ? 1 : 0;
#else
    const pid_t child = fork();                              // before any thread exists
    if (child < 0) { perror("fork"); return 1; }
    if (!child) { g_exact = true; setenv("NC_EXACT_W1", "1", 1); } else unsetenv("NC_EXACT_W1");
    int rc = 0;
    if (argc >= 3 && !strcmp(argv[1], "--file")) {
        if (!g_exact) waitpid(child, &rc, 0);                // the timings need a quiet machine
        rc = run_file(argv[2], argc > 3 ? std::max(10, atoi(argv[3])) : 16) || rc;
    } else {
        ek::Pool::Options po;
        po.threads = 4;
        ek::Pool pool(po);
        if (!g_exact) test_dispatch();
        test_quantisation(pool);
        test_synthetic(pool);
        rc = g_fail != 0;
        int crc = 0;
        if (!g_exact) { waitpid(child, &crc, 0); rc = rc || crc; }
    }
    if (g_exact) { fflush(stdout); _exit(rc ? 1 : 0); }
    printf("%s\n", rc ? "FAILED" : "OK");
    return rc ? 1 : 0;
#endif
}
