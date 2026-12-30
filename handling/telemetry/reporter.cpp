// reporter.cpp — Implementation of NimbleChonk daily UTC stats & opt-in extended telemetry.
#include "telemetry/reporter.h"

#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include "api/http_proto.h"
#include "api/telemetry.h"
#include "common/version.h"
#include "load/json.h"

namespace nc {

namespace {

void atomic_replace_file(const std::string& tmp, const std::string& dst) {
#ifdef _WIN32
    MoveFileExA(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
    rename(tmp.c_str(), dst.c_str());
#endif
}

void ensure_parent_dirs(const std::string& file_path) {
    size_t pos = 0;
    while ((pos = file_path.find_first_of("/\\", pos + 1)) != std::string::npos) {
        std::string dir = file_path.substr(0, pos);
        if (!dir.empty() && !(dir.size() == 2 && dir[1] == ':')) mkdir(dir.c_str(), 0755);
    }
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

std::string run_capture(const std::string& cmd, int* exit_code = nullptr) {
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) {
        if (exit_code) *exit_code = -1;
        return "";
    }
    std::string out;
    char buf[512];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        if (out.size() < 65536) out.append(buf, n);
    }
    int st = pclose(fp);
    if (exit_code) *exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return out;
}

std::string sanitize_error_cat(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') out.push_back(c);
        else if (c >= 'A' && c <= 'Z') out.push_back((char)(c - 'A' + 'a'));
    }
    if (out.empty()) return "runtime_error";
    if (out.size() > 32) out.resize(32);
    return out;
}

std::string parse_github_owner_repo(const std::string& remote_url) {
    std::string u = trim_ws(remote_url);
    std::string tail;
    const std::string https_pfx = "https://github.com/";
    const std::string http_pfx = "http://github.com/";
    const std::string ssh_pfx = "git@github.com:";
    const std::string ssh_url_pfx = "ssh://git@github.com/";
    if (u.rfind(https_pfx, 0) == 0) tail = u.substr(https_pfx.size());
    else if (u.rfind(http_pfx, 0) == 0) tail = u.substr(http_pfx.size());
    else if (u.rfind(ssh_pfx, 0) == 0) tail = u.substr(ssh_pfx.size());
    else if (u.rfind(ssh_url_pfx, 0) == 0) tail = u.substr(ssh_url_pfx.size());
    else return "";

    if (tail.size() > 4 && tail.compare(tail.size() - 4, 4, ".git") == 0) {
        tail.resize(tail.size() - 4);
    }
    while (!tail.empty() && tail.back() == '/') tail.pop_back();
    size_t slash = tail.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= tail.size()) return "";
    if (tail.find('/', slash + 1) != std::string::npos) return "";
    for (char c : tail) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '/';
        if (!ok) return "";
    }
    return tail;
}

} // namespace

std::string utc_day_string(int64_t unix_sec) {
    time_t t = unix_sec >= 0 ? (time_t)unix_sec : time(nullptr);
    struct tm g{};
    gmtime_r(&t, &g);
    char buf[16];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02d", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday);
    return buf;
}

std::string generate_installation_id() {
    uint8_t raw[24]{};
    bool ok = false;
#ifdef _WIN32
    ok = (BCryptGenRandom(nullptr, raw, (ULONG)sizeof(raw), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0);
#else
    if (FILE* f = fopen("/dev/urandom", "rb")) {
        ok = (fread(raw, 1, sizeof(raw), f) == sizeof(raw));
        fclose(f);
    }
#endif
    if (!ok) {
        uint64_t seed = (uint64_t)time(nullptr) ^ ((uint64_t)getpid() << 32);
        for (size_t i = 0; i < sizeof(raw); ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            raw[i] = (uint8_t)(seed >> 56);
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(48, '0');
    for (size_t i = 0; i < 24; ++i) {
        out[2 * i] = kHex[raw[i] >> 4];
        out[2 * i + 1] = kHex[raw[i] & 0x0F];
    }
    return out;
}

bool valid_installation_id(const std::string& id) {
    if (id.size() != 48) return false;
    for (char c : id) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

std::string reset_installation_id(const std::string& path) {
    std::string id = generate_installation_id();
    ensure_parent_dirs(path);
    // Strict overwrite ("wb", equivalent to `> "$IID_PATH"`), never appends
    std::string tmp = path + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "wb")) {
        fprintf(f, "%s\n", id.c_str());
        fclose(f);
        chmod(tmp.c_str(), 0600);
        atomic_replace_file(tmp, path);
    }
    return id;
}

std::string load_or_create_installation_id(const std::string& path) {
    if (FILE* f = fopen(path.c_str(), "rb")) {
        char buf[128]{};
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        std::string existing = trim_ws(std::string(buf, n));
        if (valid_installation_id(existing)) return existing;
    }
    return reset_installation_id(path);
}

void detect_public_github_fork(const std::string& root_dir, bool offline, bool& is_public_fork, std::string& public_repo) {
    is_public_fork = false;
    public_repo.clear();
    if (offline || root_dir.empty()) return;

    int rc = -1;
    std::string remote = run_capture("git -C \"" + root_dir + "\" remote get-url origin 2>/dev/null", &rc);
    if (rc != 0) return;
    std::string slug = parse_github_owner_repo(remote);
    if (slug.empty()) return;

    // Lowercase compare against upstream canonical repo
    std::string low = slug;
    for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (low == "hamb1y/nimblechonk") return;

    // Verify public reachability without any credentials; private repos return 404 and are never reported.
    std::string code = trim_ws(run_capture(
        "curl -sS --max-time 3 -o /dev/null -w '%{http_code}' "
        "-H 'User-Agent: nimblechonk' "
        "'https://api.github.com/repos/" + slug + "' 2>/dev/null", &rc));
    if (rc == 0 && code == "200") {
        is_public_fork = true;
        public_repo = slug;
    }
}

StatsReporter::~StatsReporter() {
    stop();
}

void StatsReporter::init(const NimbleConfig& cfg, const std::string& root_dir, const TelemetryHardwareInfo& hw) {
    std::lock_guard<std::mutex> lk(mu_);
    root_dir_ = root_dir;
    hw_ = hw;
    offline_ = cfg.telemetry.offline;
    if (const char* env_off = std::getenv("NIMBLECHONK_OFFLINE")) {
        std::string v(env_off);
        if (v == "1" || v == "true" || v == "on" || v == "yes") offline_ = true;
    }
    extended_ = cfg.telemetry.extended;
    id_path_ = expand_yaml_string(cfg.telemetry.id_path);
    spool_path_ = expand_yaml_string(cfg.telemetry.spool_path);
    endpoint_ = cfg.telemetry.endpoint;
    if (const char* env_url = std::getenv("NIMBLECHONK_STATS_URL"); env_url && *env_url) {
        endpoint_ = env_url;
    }
    while (!endpoint_.empty() && endpoint_.back() == '/') endpoint_.pop_back();

    install_id_ = load_or_create_installation_id(id_path_);
    load_spool_locked();

    // Ensure today's entry exists for DAU tracking
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    save_spool_locked();
}

void StatsReporter::start_scheduler() {
    if (running_.exchange(true)) return;
    sched_thread_ = std::thread([this]() { scheduler_loop(); });
}

void StatsReporter::stop() {
    if (!running_.exchange(false)) return;
    if (sched_thread_.joinable()) sched_thread_.join();
}

void StatsReporter::record_generation(uint64_t gen_tokens, double decode_tps, double prefill_tps) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    e.tokens += gen_tokens;
    e.requests += 1;
    if (decode_tps > 0.0) {
        if (decode_tps > e.decode_tps_peak) e.decode_tps_peak = decode_tps;
        e.decode_tps_sum += decode_tps;
        e.decode_samples += 1;
    }
    if (prefill_tps > e.prefill_tps_peak) e.prefill_tps_peak = prefill_tps;
    save_spool_locked();
}

void StatsReporter::record_error(const std::string& category) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string today = utc_day_string();
    auto& e = spool_[today];
    if (e.day.empty()) e.day = today;
    e.errors[sanitize_error_cat(category)] += 1;
    save_spool_locked();
}

void StatsReporter::load_spool_locked() {
    spool_.clear();
    std::ifstream ifs(spool_path_);
    if (!ifs) return;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string raw = ss.str();
    if (raw.empty()) return;
    try {
        SoftErrors se;
        Json j = Json::parse(raw.data(), raw.size());
        if (!j.is_object()) return;
        const Json* days = j.find("days");
        if (!days || !days->is_array()) return;
        for (size_t i = 0; i < days->size(); ++i) {
            const Json& jd = days->at(i);
            if (!jd.is_object()) continue;
            DailySpoolEntry e;
            e.day = jd.string_or("day", "");
            if (e.day.size() != 10) continue;
            e.tokens = (uint64_t)std::max<i64>(0, jd.i64_or("tokens", 0));
            e.requests = (uint64_t)std::max<i64>(0, jd.i64_or("requests", 0));
            e.reported_tokens = (uint64_t)std::max<i64>(0, jd.i64_or("reported_tokens", 0));
            e.finalized = jd.bool_or("finalized", false);
            e.decode_tps_peak = jd.double_or("decode_tps_peak", 0.0);
            e.decode_tps_sum = jd.double_or("decode_tps_sum", 0.0);
            e.decode_samples = (uint64_t)std::max<i64>(0, jd.i64_or("decode_samples", 0));
            e.prefill_tps_peak = jd.double_or("prefill_tps_peak", 0.0);
            if (const Json* jerr = jd.find("errors"); jerr && jerr->is_object()) {
                for (size_t k = 0; k < jerr->size(); ++k) {
                    const Json& v = jerr->at(k);
                    if (v.is_number()) {
                        e.errors[sanitize_error_cat(jerr->key(k))] = (uint64_t)std::max<i64>(0, (i64)v.as_double());
                    }
                }
            }
            spool_[e.day] = std::move(e);
        }
    } catch (...) {
        // Corrupted local spool: start clean without crashing engine
        spool_.clear();
    }
}

void StatsReporter::save_spool_locked() const {
    if (spool_path_.empty()) return;
    ensure_parent_dirs(spool_path_);
    // Prune finalized entries older than 90 days to bound local file size
    while (spool_.size() > 90) {
        auto it = spool_.begin();
        if (!it->second.finalized) break;
        // const_cast avoided by filtering during serialization; only serialize last 90 days
        break;
    }

    std::string out = "{\"installation_id\":\"" + json_escape(install_id_) + "\",\"days\":[";
    bool first = true;
    size_t skip = spool_.size() > 90 ? spool_.size() - 90 : 0;
    size_t idx = 0;
    for (const auto& kv : spool_) {
        if (idx++ < skip && kv.second.finalized) continue;
        const auto& e = kv.second;
        if (!first) out += ",";
        first = false;
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "{\"day\":\"%s\",\"tokens\":%llu,\"requests\":%llu,"
                 "\"reported_tokens\":%llu,\"finalized\":%s,"
                 "\"decode_tps_peak\":%.2f,\"decode_tps_sum\":%.2f,"
                 "\"decode_samples\":%llu,\"prefill_tps_peak\":%.2f,\"errors\":{",
                 json_escape(e.day).c_str(),
                 (unsigned long long)e.tokens,
                 (unsigned long long)e.requests,
                 (unsigned long long)e.reported_tokens,
                 e.finalized ? "true" : "false",
                 e.decode_tps_peak,
                 e.decode_tps_sum,
                 (unsigned long long)e.decode_samples,
                 e.prefill_tps_peak);
        out += buf;
        bool ef = true;
        for (const auto& ek : e.errors) {
            if (!ef) out += ",";
            ef = false;
            out += "\"" + json_escape(ek.first) + "\":" + std::to_string(ek.second);
        }
        out += "}}";
    }
    out += "]}\n";

    std::string tmp = spool_path_ + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "wb")) {
        fwrite(out.data(), 1, out.size(), f);
        fclose(f);
        atomic_replace_file(tmp, spool_path_);
    }
}

std::string StatsReporter::build_payload_json(const std::string& day) const {
    std::lock_guard<std::mutex> lk(mu_);
    DailySpoolEntry e;
    auto it = spool_.find(day);
    if (it != spool_.end()) e = it->second;
    else e.day = day;

    std::string s = "{";
    s += "\"event\":\"daily_report\"";
    s += ",\"id\":\"" + json_escape(install_id_) + "\"";
    s += ",\"day\":\"" + json_escape(e.day) + "\"";
    s += ",\"tokens\":" + std::to_string(e.tokens);
    if (extended_) {
        double avg_dec = e.decode_samples > 0 ? (e.decode_tps_sum / (double)e.decode_samples) : 0.0;
        char buf[512];
        s += ",\"extended\":{";
        s += "\"version\":\"" + json_escape(build_version()) + "\"";
        s += ",\"commit\":\"" + json_escape(build_commit()) + "\"";
        s += std::string(",\"dirty\":") + (build_dirty() ? "true" : "false");
        s += std::string(",\"fork_public\":") + (fork_public_ ? "true" : "false");
        if (fork_public_ && !fork_repo_.empty()) {
            s += ",\"fork_repo\":\"" + json_escape(fork_repo_) + "\"";
        }
        s += ",\"model\":\"" + json_escape(hw_.model_name) + "\"";
        snprintf(buf, sizeof(buf),
                 ",\"hardware\":{\"gpu\":\"%s\",\"vram_gb\":%.2f,\"cpu_cores\":%d,\"ram_gb\":%.2f,\"cpu_isa\":\"%s\"}"
                 ",\"hardware_used\":{\"gpu_arch\":\"%s\",\"vram_slab_gb\":%.2f,\"ram_arena_gib\":%.2f,\"cpu_threads\":%d}"
                 ",\"speeds\":{\"decode_tps_peak\":%.2f,\"decode_tps_avg\":%.2f,\"prefill_tps_peak\":%.2f}"
                 ",\"requests\":%llu,\"errors\":{",
                 json_escape(hw_.gpu_name).c_str(), hw_.vram_total_gb, hw_.cpu_cores, hw_.ram_total_gb,
                 json_escape(hw_.cpu_isa).c_str(),
                 json_escape(hw_.gpu_arch).c_str(), hw_.vram_slab_gb, hw_.ram_arena_gib, hw_.cpu_threads,
                 e.decode_tps_peak, avg_dec, e.prefill_tps_peak,
                 (unsigned long long)e.requests);
        s += buf;
        bool first = true;
        for (const auto& ek : e.errors) {
            if (!first) s += ",";
            first = false;
            s += "\"" + json_escape(ek.first) + "\":" + std::to_string(ek.second);
        }
        s += "}}";
    }
    s += "}";
    return s;
}

bool StatsReporter::post_day_payload(const std::string& payload_json) const {
    if (offline_ || endpoint_.empty()) return false;
#ifdef _WIN32
    const char* tmp_dir = std::getenv("TEMP");
    if (!tmp_dir || !*tmp_dir) tmp_dir = ".";
    std::string tmp_path = std::string(tmp_dir) + "\\nc_stat_" + std::to_string(getpid()) + "_" +
                           std::to_string((long long)time(nullptr)) + ".json";
    FILE* f = fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    size_t wr = fwrite(payload_json.data(), 1, payload_json.size(), f);
    fclose(f);
    if (wr != payload_json.size()) {
        unlink(tmp_path.c_str());
        return false;
    }
    int rc = -1;
    std::string url = endpoint_ + "/v1/nimblechonk/events";
    std::string code = trim_ws(run_capture(
        "curl -sS --max-time 5 -o NUL -w \"%{http_code}\" "
        "-X POST -H \"Content-Type: application/json\" "
        "--data-binary \"@" + tmp_path + "\" \"" + url + "\" 2>NUL", &rc));
    unlink(tmp_path.c_str());
    return rc == 0 && (code == "200" || code == "201" || code == "202" || code == "204");
#else
    // Write payload to temporary file to avoid shell escaping hazards
    char tmpl[] = "/tmp/nc_stat_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    ssize_t wr = write(fd, payload_json.data(), payload_json.size());
    close(fd);
    if (wr != (ssize_t)payload_json.size()) {
        unlink(tmpl);
        return false;
    }

    int rc = -1;
    std::string url = endpoint_ + "/v1/nimblechonk/events";
    std::string code = trim_ws(run_capture(
        "curl -sS --max-time 5 -o /dev/null -w '%{http_code}' "
        "-X POST -H 'Content-Type: application/json' "
        "--data-binary '@" + std::string(tmpl) + "' '" + url + "' 2>/dev/null", &rc));
    unlink(tmpl);
    return rc == 0 && (code == "200" || code == "201" || code == "202" || code == "204");
#endif
}

int StatsReporter::flush_pending(bool include_today) {
    if (offline_ || endpoint_.empty()) return 0;

    // Lazily run public-only fork check once if extended telemetry is opted in
    bool need_fork_check = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (extended_ && !fork_checked_) {
            fork_checked_ = true;
            need_fork_check = true;
        }
    }
    if (need_fork_check) {
        bool pub = false;
        std::string slug;
        detect_public_github_fork(root_dir_, offline_, pub, slug);
        std::lock_guard<std::mutex> lk(mu_);
        fork_public_ = pub;
        fork_repo_ = slug;
    }

    const std::string today = utc_day_string();
    std::vector<std::string> to_send;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : spool_) {
            const auto& e = kv.second;
            if (e.day < today) {
                if (!e.finalized || e.tokens > e.reported_tokens) to_send.push_back(e.day);
            } else if (include_today && e.day == today) {
                if (e.tokens > e.reported_tokens || e.reported_tokens == 0) to_send.push_back(e.day);
            }
        }
    }

    int sent = 0;
    for (const auto& day : to_send) {
        std::string payload = build_payload_json(day);
        if (post_day_payload(payload)) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = spool_.find(day);
            if (it != spool_.end()) {
                it->second.reported_tokens = it->second.tokens;
                if (day < today) it->second.finalized = true;
                save_spool_locked();
            }
            sent++;
        } else {
            // Stop on first network failure; will catch up automatically on next schedule tick
            break;
        }
    }
    return sent;
}

void StatsReporter::scheduler_loop() {
    // Catch up any missed prior UTC days shortly after startup
    for (int i = 0; i < 30 && running_.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (running_.load()) flush_pending(false);

    std::string last_utc_day = utc_day_string();
    while (running_.load()) {
        for (int i = 0; i < 300 && running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (!running_.load()) break;
        std::string cur_day = utc_day_string();
        if (cur_day != last_utc_day) {
            // 00:00 UTC rollover -> report completed UTC day(s)
            last_utc_day = cur_day;
            flush_pending(false);
        } else {
            // Also retry any previously missed prior days when connectivity resumes
            flush_pending(false);
        }
    }
}

std::string StatsReporter::describe_status() const {
    const std::string today = utc_day_string();
    std::string payload = build_payload_json(today);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t lifetime_tokens = 0;
    int pending_days = 0;
    for (const auto& kv : spool_) {
        lifetime_tokens += kv.second.tokens;
        if (kv.second.day < today && !kv.second.finalized) pending_days++;
    }
    std::ostringstream os;
    os << "NimbleChonk Telemetry Status\n"
       << "  mode:            " << (offline_ ? "offline (--offline: zero network calls)" : "online (00:00 UTC daily + catch-up)") << "\n"
       << "  basic stats:     " << (offline_ ? "paused (--offline)" : "active (installation ID, DAU/WAU/MAU, daily tokens)") << "\n"
       << "  extended stats:  " << (extended_ ? "enabled (opt-in)" : "disabled (opt-in via `nimblechonk telemetry extended on`)") << "\n"
       << "  installation_id: " << install_id_ << " (" << id_path_ << ")\n"
       << "  endpoint:        " << (endpoint_.empty() ? "(not configured; spooling locally until configured)" : endpoint_) << "\n"
       << "  spool:           " << spool_.size() << " UTC day(s), " << lifetime_tokens << " cumulative tokens, "
       << pending_days << " prior day(s) pending catch-up\n"
       << "  sample payload (" << today << "):\n"
       << "    " << payload << "\n";
    return os.str();
}

} // namespace nc
