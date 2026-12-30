// http_server.cpp — Lean POSIX OpenAI-compatible HTTP server, live SSE telemetry,
// JSON stats endpoints (/api/stats, /api/metrics), cache controls, and static SvelteKit console serving.
#include "api/http_server.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
static inline void nc_close_sock(int fd) { closesocket((SOCKET)fd); }
static inline void nc_set_sock_timeout_ms(int fd, int opt, int ms) {
    DWORD v = (DWORD)ms;
    setsockopt((SOCKET)fd, SOL_SOCKET, opt, (const char*)&v, sizeof(v));
}
static inline void nc_set_sock_int(int fd, int level, int opt, int val) {
    setsockopt((SOCKET)fd, level, opt, (const char*)&val, sizeof(val));
}
struct WsaScope {
    WsaScope() { WSADATA wd{}; WSAStartup(MAKEWORD(2, 2), &wd); }
    ~WsaScope() { WSACleanup(); }
};
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <windows.h>
static inline void nc_close_sock(int fd) { close(fd); }
static inline void nc_set_sock_timeout_ms(int fd, int opt, int ms) {
    struct timeval tv{ms / 1000, (ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
}
static inline void nc_set_sock_int(int fd, int level, int opt, int val) {
    setsockopt(fd, level, opt, &val, sizeof(val));
}
struct WsaScope {};
#endif

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "common/cpudispatch.h"
#include "common/version.h"
#include "load/json.h"
#include "telemetry/reporter.h"

namespace nc {
namespace {

struct ActiveReqGuard {
    Telemetry& tele;
    explicit ActiveReqGuard(Telemetry& t, const std::string& cid) : tele(t) {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.active_req_id = cid;
    }
    ~ActiveReqGuard() {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.active_req_id.clear();
        if (tele.state != "ready") tele.state = "ready";
    }
};

struct PrefillHooks {
    std::chrono::steady_clock::time_point last_ping = std::chrono::steady_clock::now();
    std::function<void(int, int)> progress;
    std::function<bool()> cancelled;
};

void init_prefill_hooks(PrefillHooks& h, int cfd, bool stream, bool& client_ok) {
    h.last_ping = std::chrono::steady_clock::now();
    h.progress = [&h, cfd, stream, &client_ok](int done, int total) {
        if (!stream || !client_ok) return;
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - h.last_ping).count() >= 0.5) {
            h.last_ping = now;
            char ka[64];
            snprintf(ka, sizeof(ka), ": prefilling %d/%d\n\n", done, total);
            if (!send_all(cfd, ka, strlen(ka))) client_ok = false;
        }
    };
    h.cancelled = [&h, cfd, stream, &client_ok]() -> bool {
        if (!client_ok) return true;
        if (is_client_disconnected(cfd)) {
            client_ok = false;
            return true;
        }
        if (stream) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - h.last_ping).count() >= 3.0) {
                h.last_ping = now;
                static const char ka[] = ": keepalive\n\n";
                if (!send_all(cfd, ka, sizeof(ka) - 1)) {
                    client_ok = false;
                    return true;
                }
            }
        }
        return false;
    };
}

void parse_stops_json(const Json& j, std::vector<std::string>& stops) {
    if (const Json* js = j.find("stop")) {
        if (js->is_string() && !js->as_string().empty()) {
            stops.push_back(js->as_string());
        } else if (js->is_array()) {
            for (size_t i = 0; i < js->size(); ++i) {
                if (js->at(i).is_string() && !js->at(i).as_string().empty()) {
                    stops.push_back(js->at(i).as_string());
                }
            }
        }
    }
}

void parse_sampler_json(const Json& j, u64 seed_fallback, SamplerParams& sp) {
    sp.temperature = (f32)j.double_or("temperature", 0.6);
    sp.top_p = (f32)j.double_or("top_p", 1.0);
    sp.min_p = (f32)j.double_or("min_p", 0.005);
    sp.top_k = (int)j.i64_or("top_k", 0);
    sp.seed = (u64)j.i64_or("seed", (i64)seed_fallback);
}

std::string usage_json(const RunResult& res) {
    return "{\"prompt_tokens\":" + std::to_string(res.n_prompt) +
           ",\"completion_tokens\":" + std::to_string(res.n_gen) +
           ",\"total_tokens\":" + std::to_string(res.n_prompt + res.n_gen) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(res.n_cached) + "}}";
}

bool serve_static_ui(int cfd, const std::string& req_path,
                     const std::string& svelte_dir, const std::string& web_dir) {
    if (!is_safe_rel_path(req_path)) return false;
    const bool has_svelte = file_exists(svelte_dir + "/index.html");
    const std::string& ui_root = has_svelte ? svelte_dir : web_dir;
    std::string rel = (req_path == "/") ? "/index.html" : req_path;
    std::string full = ui_root + rel;
    std::string data;
    if (read_file_bytes(full, data)) {
        const bool immutable = (rel.rfind("/_app/immutable/", 0) == 0 || rel.rfind("/fonts/", 0) == 0);
        send_http_body(cfd, 200, "OK", mime_for_path(full), data,
                       immutable ? "Cache-Control: public, max-age=31536000, immutable\r\n"
                                 : "Cache-Control: no-cache\r\n");
        return true;
    }
    if (rel.find('.') == std::string::npos &&
        read_file_bytes(ui_root + "/index.html", data) && !data.empty()) {
        send_http_body(cfd, 200, "OK", "text/html; charset=utf-8", data,
                       "Cache-Control: no-cache\r\n");
        return true;
    }
    return false;
}

void handle_tokenize(int cfd, const HttpReq& req, const Runtime& rt,
                     const std::string& model_name, const std::string& def_effort) {
    std::string parse_err;
    std::vector<int> ids;
    bool return_tokens = false;
    try {
        SoftErrors se;
        Json j = Json::parse(req.body.data(), req.body.size());
        if (!j.is_object()) {
            parse_err = "body must be a JSON object";
        } else {
            return_tokens = j.bool_or("return_tokens", false);
            if (const Json* jt = j.find("text"); jt && jt->is_string()) {
                if (j.bool_or("add_bos", false)) ids.push_back(rt.tok.bos >= 0 ? rt.tok.bos : 1);
                rt.tok.encode(jt->as_string(), ids);
            } else if (const Json* jm = j.find("messages")) {
                std::vector<ChatMessage> msgs;
                if (parse_messages_json(*jm, msgs, parse_err)) {
                    std::string effort = normalize_effort(j.string_or("reasoning_effort", def_effort), def_effort);
                    std::string tools_json;
                    if (const Json* jtools = j.find("tools"); jtools && jtools->is_array() && jtools->size() > 0) {
                        std::string te = tools_error(*jtools);
                        if (!te.empty()) parse_err = te;
                        else tools_json = tools_json_canonical(*jtools);
                    }
                    if (parse_err.empty()) {
                        std::string ce = chat_error(msgs, effort);
                        if (!ce.empty()) parse_err = ce;
                        else ids = build_prompt(rt.tok, msgs, effort, tools_json);
                    }
                }
            } else {
                parse_err = "provide either 'text' or 'messages'";
            }
        }
    } catch (const std::exception& ex) {
        parse_err = ex.what()[0] ? ex.what() : "invalid JSON";
    } catch (...) {
        parse_err = "invalid JSON";
    }
    if (!parse_err.empty()) {
        send_http_json(cfd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"" + json_escape(parse_err) + "\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    std::ostringstream oss;
    oss << "{\"model\":\"" << json_escape(model_name) << "\",\"token_count\":" << ids.size()
        << ",\"max_context_length\":" << rt.eo.max_ctx;
    if (return_tokens) {
        oss << ",\"tokens\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) oss << ',';
            oss << ids[i];
        }
        oss << ']';
    }
    oss << '}';
    send_http_json(cfd, 200, "OK", oss.str());
}

} // namespace

int run_http_server(Runtime& rt, const NimbleConfig& cfg, const std::string& root_dir,
                    std::atomic<bool>& stop_flag) {
    Telemetry tele;
    g_tele = &tele;

    const std::string& host = cfg.server.host;
    const int port = cfg.server.port;
    const std::string& model_name = cfg.model.name;
    const std::string& def_effort = cfg.model.effort;
    const int def_max_tokens = cfg.server.default_max_tokens;
    const std::string web_dir = resolve_path(root_dir, cfg.server.web_dir);
    const std::string svelte_dir = resolve_path(root_dir, "handling/web-svelte/build");
    const std::string api_key = cfg.server.api_key;
    const std::string sys_fp = "nc-" + build_version();
    std::atomic<int> sse_clients{0};
    constexpr int kMaxSseClients = 8;

    {
        std::lock_guard<std::mutex> lk(tele.mu);
        tele.model_name = model_name;
        tele.port = port;
    }
    rt.update_telemetry(tele);

    StatsReporter reporter;
    {
        TelemetryHardwareInfo hw;
        std::lock_guard<std::mutex> lk(tele.mu);
        hw.gpu_name = tele.device_name;
        hw.gpu_arch = tele.gpu_arch;
        hw.cpu_isa = cpu_use_avx512_bf16() ? "avx512_bf16"
                   : (cpu_use_avx512() ? "avx512"
                   : (cpu_use_avxvnni() ? "avxvnni" : "avx2"));
        hw.vram_total_gb = tele.vram_total_gb;
        hw.vram_slab_gb = tele.vram_slab_gb;
#ifdef _WIN32
        MEMORYSTATUSEX msx{};
        msx.dwLength = sizeof(msx);
        if (GlobalMemoryStatusEx(&msx)) {
            hw.ram_total_gb = (double)msx.ullTotalPhys / (1024.0 * 1024.0 * 1024.0);
        }
#else
        hw.ram_total_gb = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0 * 1024.0);
#endif
        hw.ram_arena_gib = tele.ram_arena_gb;
        hw.cpu_cores = tele.phys_cores_total;
        hw.cpu_threads = tele.phys_cores_used;
        hw.model_name = model_name;
        reporter.init(cfg, root_dir, hw);
    }
    reporter.start_scheduler();

    WsaScope wsa_guard;
    int srv = (int)socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) die("socket() failed");
    nc_set_sock_int(srv, SOL_SOCKET, SO_REUSEADDR, 1);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) die("invalid host %s", host.c_str());
    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) die("bind(%s:%d) failed", host.c_str(), port);
    if (listen(srv, 16) != 0) die("listen() failed");

    server_log("NimbleChonk v%s console: http://%s:%d/  |  OpenAI API: http://%s:%d/v1  |  Stats JSON: http://%s:%d/api/stats (model=%s, ctx=%d)",
               build_version().c_str(), host.c_str(), port, host.c_str(), port, host.c_str(), port,
               model_name.c_str(), rt.eo.max_ctx);

    // Dedicated engine-thread dispatcher: CUDA Driver API contexts and Tiers/CpuExperts
    // are strictly bound to the thread that called rt.init().
    struct EngJob {
        std::function<void()> fn;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
    };
    std::mutex eng_q_mu;
    std::condition_variable eng_q_cv;
    std::deque<EngJob*> eng_q;
    auto run_on_engine = [&](std::function<void()> fn) -> bool {
        if (stop_flag.load()) return false;
        EngJob job;
        job.fn = std::move(fn);
        {
            std::lock_guard<std::mutex> lk(eng_q_mu);
            if (stop_flag.load()) return false;
            eng_q.push_back(&job);
            tele.queued_count.store((int)eng_q.size());
        }
        eng_q_cv.notify_one();
        std::unique_lock<std::mutex> lk(job.mu);
        job.cv.wait(lk, [&] { return job.done; });
        return true;
    };
    std::atomic<u64> req_seq{1};

    auto handle_client = [&](int cfd) {
        nc_set_sock_int(cfd, IPPROTO_TCP, TCP_NODELAY, 1);
        nc_set_sock_timeout_ms(cfd, SO_RCVTIMEO, 30000);
        nc_set_sock_timeout_ms(cfd, SO_SNDTIMEO, 15000);

        HttpReq req;
        ReqReadStatus rstat = read_http_req(cfd, req);
        if (rstat != ReqReadStatus::OK) {
            if (rstat == ReqReadStatus::TOO_LARGE) {
                send_http_json(cfd, 413, "Payload Too Large",
                               "{\"error\":{\"message\":\"request body exceeds 64 MiB limit\",\"type\":\"invalid_request_error\"}}");
            } else if (rstat == ReqReadStatus::BAD_REQUEST) {
                send_http_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"malformed HTTP request\",\"type\":\"invalid_request_error\"}}");
            }
            nc_close_sock(cfd);
            return;
        }

        if (req.method == "OPTIONS") {
            send_http_json(cfd, 200, "OK", "{}");
            nc_close_sock(cfd);
            return;
        }

        // Public health & panel telemetry JSON endpoints
        if (req.method == "GET" && (req.path == "/health" || req.path == "/api/status")) {
            send_http_json(cfd, 200, "OK", tele.to_health_json());
            nc_close_sock(cfd);
            return;
        }
        if (req.method == "GET" && (req.path == "/api/metrics" || req.path == "/api/metrics.json" ||
                                    req.path == "/api/stats" || req.path == "/api/stats.json")) {
            send_http_json(cfd, 200, "OK", tele.to_metrics_json());
            nc_close_sock(cfd);
            return;
        }
        if (req.method == "GET" && req.path == "/api/events") {
            if (sse_clients.fetch_add(1) >= kMaxSseClients) {
                sse_clients.fetch_sub(1);
                send_http_json(cfd, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"too many concurrent telemetry event streams\"}}");
                nc_close_sock(cfd);
                return;
            }
            std::thread([cfd, &tele, &stop_flag, &sse_clients]() {
                nc_platform_unpin_thread();
                struct SseGuard {
                    int fd;
                    std::atomic<int>& cnt;
                    ~SseGuard() { nc_close_sock(fd); cnt.fetch_sub(1); }
                } guard{cfd, sse_clients};
                const std::string hdr = "HTTP/1.1 200 OK\r\n"
                                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                                        "Cache-Control: no-cache\r\n"
                                        "Access-Control-Allow-Origin: *\r\n"
                                        "X-Accel-Buffering: no\r\n"
                                        "Connection: close\r\n\r\n";
                if (!send_str(cfd, hdr)) return;
                while (!stop_flag.load() && !is_client_disconnected(cfd)) {
                    std::string payload = "event: metrics\ndata: " + tele.to_metrics_json() + "\n\n";
                    if (!send_str(cfd, payload)) break;
                    bool active = false;
                    {
                        std::lock_guard<std::mutex> lk(tele.mu);
                        active = (tele.state != "ready");
                    }
                    const int sleep_ms = active ? 250 : 1000;
                    for (int slept = 0; slept < sleep_ms && !stop_flag.load(); slept += 100) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        if (is_client_disconnected(cfd)) return;
                    }
                }
            }).detach();
            return;
        }

        // Optional API key protection on /v1/* and mutating /api/cache/* endpoints
        if (!api_key.empty() &&
            (req.path.rfind("/v1/", 0) == 0 || req.path == "/chat/completions" ||
             req.path == "/completions" || req.path == "/models" ||
             req.path.rfind("/api/cache/", 0) == 0)) {
            if (!check_api_auth(req, api_key)) {
                send_http_json(cfd, 401, "Unauthorized",
                               "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}");
                nc_close_sock(cfd);
                return;
            }
        }

        // Cache control API
        if (req.method == "POST" && req.path == "/api/cache/clear") {
            std::string body;
            run_on_engine([&]() {
                rt.clear_kv_and_ckpts();
                rt.update_telemetry(tele);
                server_log("cache: live KV & RAM Radix checkpoints cleared via API");
                body = "{\"ok\":true,\"live_tokens\":0,\"checkpoints\":0}";
            });
            send_http_json(cfd, 200, "OK", body.empty() ? "{\"ok\":false}" : body);
            nc_close_sock(cfd);
            return;
        }
        if (req.method == "POST" && req.path == "/api/cache/spill") {
            std::string body;
            run_on_engine([&]() {
                std::string note;
                bool ok = rt.radix.spill_live_to_disk(*rt.eng, &note);
                rt.update_telemetry(tele);
                if (!note.empty()) server_log("cache: %s", note.c_str());
                body = std::string("{\"ok\":") + (ok ? "true" : "false") +
                       ",\"note\":\"" + json_escape(note.empty() ? (ok ? "spilled" : "nothing eligible to spill") : note) +
                       "\",\"disk_entries\":" + std::to_string(rt.radix.disk_entry_count()) +
                       ",\"disk_used_mb\":" + std::to_string((int)std::lround(rt.radix.disk_used_mb())) + "}";
            });
            send_http_json(cfd, 200, "OK", body.empty() ? "{\"ok\":false}" : body);
            nc_close_sock(cfd);
            return;
        }

        // Tokenizer & Models API
        if (req.method == "POST" && (req.path == "/v1/tokenize" || req.path == "/tokenize")) {
            handle_tokenize(cfd, req, rt, model_name, def_effort);
            nc_close_sock(cfd);
            return;
        }
        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) +
                               "\",\"object\":\"model\",\"owned_by\":\"nimblechonk\",\"max_context_length\":" +
                               std::to_string(rt.eo.max_ctx) + ",\"vision\":" +
                               (rt.vision ? "true" : "false") + "}]}";
            send_http_json(cfd, 200, "OK", body);
            nc_close_sock(cfd);
            return;
        }
        if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0) {
            if (req.path.substr(11) == model_name) {
                std::string body = "{\"id\":\"" + json_escape(model_name) +
                                   "\",\"object\":\"model\",\"owned_by\":\"nimblechonk\",\"max_context_length\":" +
                                   std::to_string(rt.eo.max_ctx) + ",\"vision\":" +
                                   (rt.vision ? "true" : "false") + "}";
                send_http_json(cfd, 200, "OK", body);
            } else {
                send_http_json(cfd, 404, "Not Found",
                               "{\"error\":{\"message\":\"model not found\",\"type\":\"invalid_request_error\"}}");
            }
            nc_close_sock(cfd);
            return;
        }

        // Static SvelteKit console serving
        if (req.method == "GET" && req.path.rfind("/v1/", 0) != 0 && req.path.rfind("/api/", 0) != 0) {
            if (serve_static_ui(cfd, req.path, svelte_dir, web_dir)) {
                nc_close_sock(cfd);
                return;
            }
        }

        // OpenAI Chat Completions
        if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
            std::vector<ChatMessage> msgs;
            std::string effort = def_effort;
            std::string tools_json;
            SamplerParams sp;
            int max_new = def_max_tokens;
            bool stream = false;
            bool include_usage = false;
            std::vector<std::string> stops;

            {
                std::string parse_err;
                try {
                    SoftErrors se;
                    Json j = Json::parse(req.body.data(), req.body.size());
                    if (!j.is_object() || !j.has("messages")) {
                        parse_err = "missing messages";
                    } else if (parse_messages_json(j.at("messages"), msgs, parse_err)) {
                        merge_consecutive_user_messages(msgs);
                        if (chat_has_images(msgs) && !rt.vision) {
                            parse_err = "image input received, but this checkpoint has no vision_encoder weights (run tools/ncx_fetch_vision.py to add vision.safetensors)";
                        }
                        effort = normalize_effort(j.string_or("reasoning_effort", def_effort), def_effort);
                        if (const Json* jt = j.find("tools"); jt && jt->is_array() && jt->size() > 0) {
                            std::string te = tools_error(*jt);
                            if (!te.empty()) parse_err = te;
                            else tools_json = tools_json_canonical(*jt);
                        }
                        if (parse_err.empty()) {
                            std::string ce = chat_error(msgs, effort);
                            if (!ce.empty()) parse_err = ce;
                        }
                        if (parse_err.empty()) {
                            parse_sampler_json(j, (u64)time(nullptr) ^ req_seq.load(), sp);
                            max_new = (int)j.i64_or("max_completion_tokens", j.i64_or("max_tokens", def_max_tokens));
                            if (max_new < 1) max_new = def_max_tokens;
                            stream = j.bool_or("stream", false);
                            if (const Json* jso = j.find("stream_options"); jso && jso->is_object()) {
                                include_usage = jso->bool_or("include_usage", false);
                            }
                            parse_stops_json(j, stops);
                        }
                    }
                } catch (const std::exception& ex) {
                    parse_err = ex.what()[0] ? ex.what() : "invalid JSON";
                } catch (...) {
                    parse_err = "invalid JSON";
                }
                if (!parse_err.empty()) {
                    reporter.record_error("parse_error");
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(parse_err) + "\"}}");
                    nc_close_sock(cfd);
                    return;
                }
            }

            std::string cid = "chatcmpl-" + std::to_string(req_seq.fetch_add(1));
            long long created = (long long)time(nullptr);

            run_on_engine([&]() {
                if (is_client_disconnected(cfd)) return;
                rt.enforce_resource_guardrails();
                ActiveReqGuard active_guard(tele, cid);
                OutputParser parser(rt.tok);
                if (is_client_disconnected(cfd)) return;
                bool client_ok = true;

                if (stream) {
                    const std::string hdr = "HTTP/1.1 200 OK\r\n"
                                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                                            "Cache-Control: no-cache\r\n"
                                            "Access-Control-Allow-Origin: *\r\n"
                                            "Connection: close\r\n\r\n";
                    client_ok = send_str(cfd, hdr);
                    if (client_ok) {
                        std::string first_ev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                               std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                               "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                               "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                        client_ok = send_str(cfd, first_ev);
                    }
                }

                int pending_tool_idx = -1;
                std::string pending_tool_name;
                auto append_chunk = [&](std::string& wire, const std::string& delta_json) {
                    if (delta_json.empty()) return;
                    wire += "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                            "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":null}]}\n\n";
                };
                auto flush_pending_tool = [&](std::string& wire, bool empty_args_fallback) {
                    if (pending_tool_idx < 0) return;
                    size_t a = 0, b = pending_tool_name.size();
                    while (a < b && (pending_tool_name[a] == ' ' || pending_tool_name[a] == '\t' ||
                                     pending_tool_name[a] == '\n' || pending_tool_name[a] == '\r')) a++;
                    while (b > a && (pending_tool_name[b - 1] == ' ' || pending_tool_name[b - 1] == '\t' ||
                                     pending_tool_name[b - 1] == '\n' || pending_tool_name[b - 1] == '\r')) b--;
                    std::string full_name = pending_tool_name.substr(a, b - a);
                    if (!full_name.empty()) {
                        const char* init_args = empty_args_fallback ? "{}" : "";
                        std::string delta_json = "{\"tool_calls\":[{\"index\":" + std::to_string(pending_tool_idx) +
                                                 ",\"id\":\"call_" + cid + "_" + std::to_string(pending_tool_idx) +
                                                 "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                                 json_escape(full_name) + "\",\"arguments\":\"" + init_args + "\"}}]}";
                        append_chunk(wire, delta_json);
                    }
                    pending_tool_idx = -1;
                    pending_tool_name.clear();
                };
                auto send_deltas = [&](const std::vector<OutputParser::Delta>& deltas, bool flush_final = false) {
                    if (!stream || !client_ok) return;
                    if (deltas.empty() && !(flush_final && pending_tool_idx >= 0)) return;
                    std::vector<OutputParser::Delta> coalesced;
                    coalesced.reserve(deltas.size());
                    for (const auto& d : deltas) {
                        if (d.text.empty()) continue;
                        if (!coalesced.empty() &&
                            coalesced.back().channel == d.channel &&
                            coalesced.back().tool_index == d.tool_index &&
                            (d.channel == OutputParser::CONTENT ||
                             d.channel == OutputParser::REASONING ||
                             d.channel == OutputParser::TOOL_NAME ||
                             d.channel == OutputParser::TOOL_ARGS)) {
                            coalesced.back().text += d.text;
                        } else {
                            coalesced.push_back(d);
                        }
                    }
                    std::string wire;
                    wire.reserve(256 * (coalesced.size() + 1));
                    for (const auto& d : coalesced) {
                        if (d.channel == OutputParser::TOOL_NAME) {
                            if (pending_tool_idx >= 0 && d.tool_index != pending_tool_idx) {
                                flush_pending_tool(wire, true);
                            }
                            pending_tool_idx = d.tool_index;
                            pending_tool_name += d.text;
                            continue;
                        }
                        if (pending_tool_idx >= 0) {
                            // OpenAI streaming clients expect the complete function.name in one opening chunk.
                            flush_pending_tool(wire, d.channel != OutputParser::TOOL_ARGS || d.tool_index != pending_tool_idx);
                        }
                        std::string delta_json;
                        if (d.channel == OutputParser::REASONING) {
                            delta_json = "{\"reasoning_content\":\"" + json_escape(d.text) + "\"}";
                        } else if (d.channel == OutputParser::CONTENT) {
                            delta_json = "{\"content\":\"" + json_escape(d.text) + "\"}";
                        } else if (d.channel == OutputParser::TOOL_ARGS) {
                            delta_json = "{\"tool_calls\":[{\"index\":" + std::to_string(d.tool_index) +
                                         ",\"function\":{\"arguments\":\"" + json_escape(d.text) + "\"}}]}";
                        }
                        append_chunk(wire, delta_json);
                    }
                    if (flush_final && pending_tool_idx >= 0) {
                        flush_pending_tool(wire, true);
                    }
                    if (!wire.empty() && !send_str(cfd, wire)) client_ok = false;
                };

                PrefillHooks hooks;
                init_prefill_hooks(hooks, cfd, stream, client_ok);

                std::string acc_content;
                StopFilter stop_filter(stops);
                int non_stream_tok = 0;
                auto res = rt.run_chat_completion(msgs, effort, tools_json, sp, max_new, &tele, [&](int tid) -> bool {
                    std::vector<OutputParser::Delta> deltas;
                    bool cont = parser.feed(tid, &deltas);
                    std::vector<OutputParser::Delta> safe_deltas;
                    safe_deltas.reserve(deltas.size());
                    for (auto& d : deltas) {
                        if (d.channel == OutputParser::CONTENT && !stops.empty()) {
                            std::string safe = stop_filter.push(d.text);
                            if (!safe.empty()) {
                                acc_content += safe;
                                d.text = std::move(safe);
                                safe_deltas.push_back(std::move(d));
                            }
                            if (stop_filter.hit) break;
                        } else {
                            if (d.channel == OutputParser::CONTENT) acc_content += d.text;
                            safe_deltas.push_back(std::move(d));
                        }
                    }
                    send_deltas(safe_deltas);
                    if (!stream && ((++non_stream_tok & 3) == 0) && is_client_disconnected(cfd)) client_ok = false;
                    if (!client_ok || stop_filter.hit) return false;
                    return cont;
                }, hooks.progress, hooks.cancelled);

                std::vector<OutputParser::Delta> tail;
                parser.finish(&tail);
                std::vector<OutputParser::Delta> safe_tail;
                for (auto& d : tail) {
                    if (d.channel == OutputParser::CONTENT && !stops.empty()) {
                        std::string safe = stop_filter.push(d.text);
                        if (!safe.empty()) {
                            acc_content += safe;
                            d.text = std::move(safe);
                            safe_tail.push_back(std::move(d));
                        }
                    } else {
                        if (d.channel == OutputParser::CONTENT) acc_content += d.text;
                        safe_tail.push_back(std::move(d));
                    }
                }
                if (!stops.empty()) {
                    std::string rem = stop_filter.flush();
                    if (!rem.empty()) {
                        acc_content += rem;
                        OutputParser::Delta fd;
                        fd.channel = OutputParser::CONTENT;
                        fd.text = std::move(rem);
                        safe_tail.push_back(std::move(fd));
                    }
                }
                send_deltas(safe_tail, /*flush_final=*/true);
                auto parsed = parser.result();
                if (!stops.empty()) parsed.content = acc_content;
                std::string fr = !parsed.tool_calls.empty() ? "tool_calls" : (stop_filter.hit ? "stop" : res.finish_reason);
                res.finish_reason = fr;

                if (client_ok) {
                    rt.radix.record_turn(*rt.eng, msgs, effort, tools_json,
                                         parsed.content, parsed.reasoning, parsed.tool_calls,
                                         res.hit_eos, (size_t)res.n_prompt);
                }

                if (stream) {
                    if (client_ok) {
                        std::string end_ev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                             std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                             "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                             "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\n";
                        if (include_usage) {
                            end_ev += "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                      std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                      "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                      "\",\"choices\":[],\"usage\":" + usage_json(res) + "}\n\n";
                        }
                        end_ev += "data: [DONE]\n\n";
                        send_str(cfd, end_ev);
                    }
                } else {
                    std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(parsed.content) + "\"";
                    if (!parsed.reasoning.empty()) {
                        msg_json += ",\"reasoning_content\":\"" + json_escape(parsed.reasoning) + "\"";
                    }
                    if (!parsed.tool_calls.empty()) {
                        msg_json += ",\"tool_calls\":[";
                        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                            if (i) msg_json += ",";
                            msg_json += "{\"id\":\"call_" + cid + "_" + std::to_string(i) + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                        json_escape(parsed.tool_calls[i].name) + "\",\"arguments\":\"" +
                                        json_escape(parsed.tool_calls[i].arguments) + "\"}}";
                        }
                        msg_json += "]";
                    }
                    msg_json += "}";
                    std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
                                       std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                       "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                       "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                                       ",\"finish_reason\":\"" + fr + "\"}],\"usage\":" + usage_json(res) + "}";
                    send_http_json(cfd, 200, "OK", resp);
                }

                tele.record_request(cid, "/v1/chat/completions", res.n_prompt, res.n_cached, res.n_gen,
                                    res.t_prefill, res.t_gen, res.finish_reason, res.cache_mode);
                rt.update_telemetry(tele);

                double gen_tps = res.t_gen > 0 ? res.n_gen / res.t_gen : 0.0;
                double pre_tps = res.t_prefill > 0 ? (res.n_prompt - res.n_cached) / res.t_prefill : 0.0;
                reporter.record_generation((uint64_t)std::max(0, res.n_gen), gen_tps, pre_tps);
                server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                           cid.c_str(), res.cache_mode.c_str(), res.n_prompt, res.n_cached,
                           res.n_gen, res.t_gen, gen_tps,
                           Runtime::tier_summary(res.t1, res.t2, res.n_gen).c_str());
            });
            nc_close_sock(cfd);
            return;
        }

        // OpenAI Legacy Text Completions
        if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
            std::string prompt;
            SamplerParams sp;
            int max_new = def_max_tokens;
            bool stream = false;
            bool include_usage = false;
            std::vector<std::string> stops;

            {
                std::string parse_err;
                try {
                    SoftErrors se;
                    Json j = Json::parse(req.body.data(), req.body.size());
                    const Json* jp = j.is_object() ? j.find("prompt") : nullptr;
                    if (!jp || !jp->is_string()) {
                        parse_err = "prompt must be a string";
                    } else {
                        prompt = jp->as_string();
                        parse_sampler_json(j, (u64)time(nullptr) ^ req_seq.load(), sp);
                        max_new = (int)j.i64_or("max_tokens", def_max_tokens);
                        if (max_new < 1) max_new = def_max_tokens;
                        stream = j.bool_or("stream", false);
                        if (const Json* jso = j.find("stream_options"); jso && jso->is_object()) {
                            include_usage = jso->bool_or("include_usage", false);
                        }
                        parse_stops_json(j, stops);
                    }
                } catch (const std::exception& ex) {
                    parse_err = ex.what()[0] ? ex.what() : "invalid JSON";
                } catch (...) {
                    parse_err = "invalid JSON";
                }
                if (!parse_err.empty()) {
                    reporter.record_error("parse_error");
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(parse_err) + "\"}}");
                    nc_close_sock(cfd);
                    return;
                }
            }

            std::vector<int> ids;
            ids.push_back(rt.tok.bos >= 0 ? rt.tok.bos : 1);
            rt.tok.encode(prompt, ids);

            std::string cid = "cmpl-" + std::to_string(req_seq.fetch_add(1));
            long long created = (long long)time(nullptr);

            run_on_engine([&]() {
                if (is_client_disconnected(cfd)) return;
                rt.enforce_resource_guardrails();
                ActiveReqGuard active_guard(tele, cid);
                bool client_ok = true;
                if (stream) {
                    const std::string hdr = "HTTP/1.1 200 OK\r\n"
                                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                                            "Cache-Control: no-cache\r\n"
                                            "Access-Control-Allow-Origin: *\r\n"
                                            "Connection: close\r\n\r\n";
                    client_ok = send_str(cfd, hdr);
                }

                std::string raw_pending;
                std::string acc_text;
                StopFilter stop_filter(stops);
                auto emit_piece = [&](const std::string& safe) {
                    if (safe.empty()) return;
                    acc_text += safe;
                    if (stream && client_ok) {
                        std::string ev = "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                         std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                         "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                         "\",\"choices\":[{\"text\":\"" + json_escape(safe) +
                                         "\",\"index\":0,\"finish_reason\":null}]}\n\n";
                        if (!send_str(cfd, ev)) client_ok = false;
                    }
                };
                auto emit_valid_utf8 = [&](bool flush_all) {
                    std::string piece;
                    size_t i = 0;
                    while (i < raw_pending.size()) {
                        u32 cp = 0;
                        int len = 0;
                        Utf8 st = utf8_next((const u8*)raw_pending.data() + i, raw_pending.size() - i, &cp, &len);
                        if (st == Utf8::INCOMPLETE && !flush_all) break;
                        if (st == Utf8::OK) {
                            piece.append(raw_pending, i, (size_t)len);
                            i += (size_t)len;
                        } else {
                            utf8_append(piece, 0xFFFDu);
                            i += (size_t)(len > 0 ? len : 1);
                        }
                    }
                    raw_pending.erase(0, i);
                    if (!piece.empty()) emit_piece(stops.empty() ? piece : stop_filter.push(piece));
                    if (flush_all && !stops.empty()) emit_piece(stop_filter.flush());
                };

                PrefillHooks hooks;
                init_prefill_hooks(hooks, cfd, stream, client_ok);

                auto res = rt.run_completion(ids, sp, max_new, true, [&](int tid) -> bool {
                    if (tid == rt.eos_id || rt.tok.is_special(tid)) return tid != rt.eos_id;
                    raw_pending += rt.tok.token_bytes(tid);
                    emit_valid_utf8(false);
                    return client_ok && !stop_filter.hit;
                }, &tele, hooks.progress, hooks.cancelled);
                emit_valid_utf8(true);
                if (stop_filter.hit) res.finish_reason = "stop";

                if (stream) {
                    if (client_ok) {
                        std::string end_ev = "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                             std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                             "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                             "\",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":\"" +
                                             res.finish_reason + "\"}]}\n\n";
                        if (include_usage) {
                            end_ev += "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                      std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                      "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                      "\",\"choices\":[],\"usage\":" + usage_json(res) + "}\n\n";
                        }
                        end_ev += "data: [DONE]\n\n";
                        send_str(cfd, end_ev);
                    }
                } else {
                    std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                       std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                                       "\",\"system_fingerprint\":\"" + json_escape(sys_fp) +
                                       "\",\"choices\":[{\"text\":\"" + json_escape(acc_text) +
                                       "\",\"index\":0,\"finish_reason\":\"" + res.finish_reason + "\"}],\"usage\":" +
                                       usage_json(res) + "}";
                    send_http_json(cfd, 200, "OK", resp);
                }

                tele.record_request(cid, "/v1/completions", res.n_prompt, res.n_cached, res.n_gen,
                                    res.t_prefill, res.t_gen, res.finish_reason, res.cache_mode);
                rt.update_telemetry(tele);

                double gen_tps = res.t_gen > 0 ? res.n_gen / res.t_gen : 0.0;
                double pre_tps = res.t_prefill > 0 ? (res.n_prompt - res.n_cached) / res.t_prefill : 0.0;
                reporter.record_generation((uint64_t)std::max(0, res.n_gen), gen_tps, pre_tps);
                server_log("[%s] %s prompt=%d (cached=%d) gen=%d in %.2fs = %.1f tok/s | %s",
                           cid.c_str(), res.cache_mode.c_str(), res.n_prompt, res.n_cached,
                           res.n_gen, res.t_gen, gen_tps,
                           Runtime::tier_summary(res.t1, res.t2, res.n_gen).c_str());
            });
            nc_close_sock(cfd);
            return;
        }

        send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        nc_close_sock(cfd);
    };

    // Bounded 12-thread HTTP worker pool (unpinned off engine core C11 so /health, /api/stats, and UI never stall)
    constexpr int kHttpWorkers = 12;
    std::mutex sock_mu;
    std::condition_variable sock_cv;
    std::deque<int> sock_q;
    bool sock_stop = false;

    std::vector<std::thread> http_workers;
    http_workers.reserve(kHttpWorkers);
    for (int i = 0; i < kHttpWorkers; ++i) {
        http_workers.emplace_back([&]() {
            nc_platform_unpin_thread();
            for (;;) {
                int cfd = -1;
                {
                    std::unique_lock<std::mutex> lk(sock_mu);
                    sock_cv.wait(lk, [&] { return !sock_q.empty() || sock_stop; });
                    if (sock_q.empty() && sock_stop) return;
                    cfd = sock_q.front();
                    sock_q.pop_front();
                }
                if (cfd >= 0) {
                    try {
                        handle_client(cfd);
                    } catch (const std::exception& ex) {
                        server_log("http worker caught exception: %s", ex.what());
                        reporter.record_error("runtime_error");
                        nc_close_sock(cfd);
                    } catch (...) {
                        server_log("http worker caught unknown exception");
                        reporter.record_error("runtime_error");
                        nc_close_sock(cfd);
                    }
                }
            }
        });
    }

    nc_set_sock_timeout_ms(srv, SO_RCVTIMEO, 1000);
    std::thread accept_thr([&]() {
        nc_platform_unpin_thread();
        while (!stop_flag.load()) {
            int cfd = (int)accept((SOCKET)srv, nullptr, nullptr);
            if (cfd < 0) continue;
            {
                std::lock_guard<std::mutex> lk(sock_mu);
                if (sock_stop || sock_q.size() >= 64) {
                    nc_close_sock(cfd);
                    continue;
                }
                sock_q.push_back(cfd);
            }
            sock_cv.notify_one();
        }
    });

    auto last_active_ts = std::chrono::steady_clock::now();
    bool idle_spilled = false;
    while (!stop_flag.load()) {
        EngJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(eng_q_mu);
            eng_q_cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !eng_q.empty() || stop_flag.load(); });
            if (!eng_q.empty()) {
                job = eng_q.front();
                eng_q.pop_front();
                tele.queued_count.store((int)eng_q.size());
            }
        }
        if (job) {
            try {
                job->fn();
            } catch (const std::exception& ex) {
                server_log("engine job caught exception: %s", ex.what());
                reporter.record_error("runtime_error");
            } catch (...) {
                server_log("engine job caught unknown exception");
                reporter.record_error("runtime_error");
            }
            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->done = true;
                job->cv.notify_one();
            }
            last_active_ts = std::chrono::steady_clock::now();
            idle_spilled = false;
        } else if (!idle_spilled && rt.radix.opts.disk_spillover) {
            double idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_active_ts).count();
            if (idle_s >= 300.0) {
                idle_spilled = true;
                std::string note;
                bool spilled = rt.radix.spill_live_to_disk(*rt.eng, &note);
                size_t evicted = rt.radix.evict_ram_checkpoints(1, true);
                if (spilled || evicted > 0) {
                    server_log("idle shedding (%.0fs idle): %s, evicted %zu host RAM checkpoints",
                               idle_s, spilled ? note.c_str() : "no live spill needed", evicted);
                    rt.update_telemetry(tele);
                }
            }
        }
    }

    if (accept_thr.joinable()) accept_thr.join();
    {
        std::lock_guard<std::mutex> lk(sock_mu);
        sock_stop = true;
        while (!sock_q.empty()) {
            nc_close_sock(sock_q.front());
            sock_q.pop_front();
        }
    }
    sock_cv.notify_all();
    {
        std::lock_guard<std::mutex> lk(eng_q_mu);
        while (!eng_q.empty()) {
            EngJob* job = eng_q.front();
            eng_q.pop_front();
            {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->done = true;
                job->cv.notify_one();
            }
        }
    }
    for (auto& w : http_workers) {
        if (w.joinable()) w.join();
    }
    nc_close_sock(srv);
    reporter.stop();
    rt.save_usage();
    g_tele = nullptr;
    fprintf(stderr, "NimbleChonk server stopped cleanly.\n");
    return 0;
}

} // namespace nc
