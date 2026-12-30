// http_proto.cpp — POSIX HTTP/1.1 framing, static asset safety, auth, and OpenAI message parsing.
#include "api/http_proto.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#else
#include <poll.h>
#include <strings.h>
#include <sys/socket.h>
#endif

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "vision/img_decode.h"

namespace nc {

std::string resolve_path(const std::string& root_dir, const std::string& p) {
    if (p.empty()) return p;
    if (p[0] == '/' || p[0] == '\\') return p;
    if (p.size() >= 2 && p[1] == ':') return p;
    return root_dir + "/" + p;
}

std::string find_data_file(const std::string& exe_d, const std::string& root_d, const std::string& name) {
    const std::vector<std::string> cands = {
        root_d + "/data/" + name,
        exe_d + "/data/" + name,
        root_d + "/assets/" + name,
        exe_d + "/assets/" + name,
        exe_d + "/" + name,
    };
    for (const auto& c : cands) {
        if (file_exists(c)) return c;
    }
    return "";
}

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return ifs.good() || ifs.eof();
}

bool is_safe_rel_path(const std::string& p) {
    if (p.empty() || p[0] != '/') return false;
    if (p.find("..") != std::string::npos) return false;
    if (p.find('\\') != std::string::npos) return false;
    for (unsigned char c : p) {
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

const char* mime_for_path(const std::string& p) {
    size_t dot = p.find_last_of('.');
    if (dot == std::string::npos) return "application/octet-stream";
    std::string ext = p.substr(dot);
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json" || ext == ".map") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".woff2") return "font/woff2";
    if (ext == ".woff") return "font/woff";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".ico") return "image/x-icon";
    if (ext == ".txt") return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int chunk = (int)std::min<size_t>(len - off, 1u << 20);
        int w = send((SOCKET)fd, data + off, chunk, 0);
#else
        ssize_t w = send(fd, data + off, len - off, MSG_NOSIGNAL);
#endif
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

bool is_client_disconnected(int fd) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = (SOCKET)fd;
    pfd.events = POLLRDNORM;
    int r = WSAPoll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLRDNORM) {
        u_long avail = 0;
        if (ioctlsocket((SOCKET)fd, FIONREAD, &avail) == 0 && avail == 0) return true;
    }
    return false;
#else
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLERR | POLLHUP | POLLRDHUP;
    int r = poll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char peek = 0;
        ssize_t n = recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
#endif
}

void send_http_body(int fd, int status, const char* status_text,
                    const char* content_type, const std::string& body,
                    const char* extra_headers) {
    char hdr[768];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "%s"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n\r\n",
                     status, status_text, content_type, extra_headers, body.size());
    send_all(fd, hdr, (size_t)n);
    send_str(fd, body);
}

void send_http_json(int fd, int status, const char* status_text, const std::string& body) {
    send_http_body(fd, status, status_text, "application/json; charset=utf-8", body,
                   "Cache-Control: no-cache\r\n");
}

ReqReadStatus read_http_req(int fd, HttpReq& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return ReqReadStatus::EOF_OR_IO;
        buf.append(tmp, (size_t)r);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return ReqReadStatus::TOO_LARGE;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    size_t body_start = hdr_end + 4;

    std::istringstream iss(hdrs);
    std::string line;
    if (!std::getline(iss, line)) return ReqReadStatus::BAD_REQUEST;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream rl(line);
        rl >> req.method >> req.path;
    }
    if (req.method.empty() || req.path.empty()) return ReqReadStatus::BAD_REQUEST;
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);

    size_t content_len = 0;
    bool is_chunked = false;
    bool expect_100 = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = line.substr(0, col);
        for (char& ch : k) ch = (char)tolower((unsigned char)ch);
        size_t vs = col + 1;
        while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) vs++;
        std::string v = line.substr(vs);
        req.headers[k] = v;
        if (k == "content-length") content_len = (size_t)std::strtoull(v.c_str(), nullptr, 10);
        if (k == "transfer-encoding") {
            std::string lv = v;
            for (char& ch : lv) ch = (char)tolower((unsigned char)ch);
            if (lv.find("chunked") != std::string::npos) is_chunked = true;
        }
        if (k == "expect") {
            std::string lv = v;
            for (char& ch : lv) ch = (char)tolower((unsigned char)ch);
            if (lv.find("100-continue") != std::string::npos) expect_100 = true;
        }
    }

    constexpr size_t kMaxBody = 64u << 20;
    if (!is_chunked && content_len > kMaxBody) return ReqReadStatus::TOO_LARGE;
    if (expect_100 && buf.size() == body_start) {
        static const char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all(fd, k100, sizeof(k100) - 1)) return ReqReadStatus::EOF_OR_IO;
    }

    if (is_chunked) {
        std::string raw = buf.substr(body_start);
        size_t pos = 0;
        auto ensure_more = [&]() -> bool {
            if (raw.size() > kMaxBody + pos) return false;
            ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            raw.append(tmp, (size_t)r);
            return true;
        };
        for (;;) {
            size_t crlf = raw.find("\r\n", pos);
            while (crlf == std::string::npos) {
                if (!ensure_more()) return ReqReadStatus::BAD_REQUEST;
                crlf = raw.find("\r\n", pos);
            }
            std::string sz_line = raw.substr(pos, crlf - pos);
            size_t semi = sz_line.find(';');
            if (semi != std::string::npos) sz_line.resize(semi);
            char* endp = nullptr;
            unsigned long long chunk_sz = std::strtoull(sz_line.c_str(), &endp, 16);
            if (endp == sz_line.c_str()) return ReqReadStatus::BAD_REQUEST;
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            if (req.body.size() + chunk_sz > kMaxBody) return ReqReadStatus::TOO_LARGE;
            size_t need = pos + (size_t)chunk_sz + 2;
            while (raw.size() < need) {
                if (!ensure_more()) return ReqReadStatus::EOF_OR_IO;
            }
            req.body.append(raw, pos, (size_t)chunk_sz);
            pos += (size_t)chunk_sz;
            if (raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;
            if (pos > 65536) {
                raw.erase(0, pos);
                pos = 0;
            }
        }
        return ReqReadStatus::OK;
    }

    req.body = buf.substr(body_start);
    while (req.body.size() < content_len) {
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return ReqReadStatus::EOF_OR_IO;
        req.body.append(tmp, (size_t)r);
    }
    if (content_len > 0 && req.body.size() > content_len) req.body.resize(content_len);
    return ReqReadStatus::OK;
}

bool check_api_auth(const HttpReq& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    auto it = req.headers.find("authorization");
    if (it != req.headers.end()) {
        const std::string& v = it->second;
        if (v.size() > 7 && strncasecmp(v.c_str(), "Bearer ", 7) == 0 && v.substr(7) == api_key) return true;
        if (v == api_key) return true;
    }
    auto it2 = req.headers.find("x-api-key");
    if (it2 != req.headers.end() && it2->second == api_key) return true;
    return false;
}

std::string normalize_effort(const std::string& raw, const std::string& fallback) {
    if (raw == "low" || raw == "high" || raw == "max") return raw;
    if (raw == "none" || raw == "minimal") return "low";
    if (raw == "medium") return "high";
    return fallback;
}

bool parse_messages_json(const Json& jmsgs, std::vector<ChatMessage>& out, std::string& err) {
    if (!jmsgs.is_array() || jmsgs.size() == 0) {
        err = "messages must be a non-empty array";
        return false;
    }
    for (size_t i = 0; i < jmsgs.size(); ++i) {
        const Json& jm = jmsgs.at(i);
        if (!jm.is_object()) {
            err = "message must be an object";
            return false;
        }
        ChatMessage m;
        m.role = jm.string_or("role", "");
        if (m.role == "developer") m.role = "system";
        if (const Json* jc = jm.find("content")) {
            if (jc->is_string()) {
                m.content = jc->as_string();
            } else if (jc->is_array()) {
                bool saw_image = false;
                for (size_t k = 0; k < jc->size(); ++k) {
                    const Json& p = jc->at(k);
                    if (!p.is_object()) continue;
                    const std::string ptype = p.string_or("type", "");
                    if (ptype == "text" || ptype == "input_text") {
                        const std::string t = p.string_or("text", "");
                        m.content += t;
                        if (!t.empty()) {
                            ContentPart cp;
                            cp.kind = ContentPart::TEXT;
                            cp.text = t;
                            m.parts.push_back(std::move(cp));
                        }
                    } else if (ptype == "image_url" || ptype == "input_image") {
                        std::string url;
                        if (const Json* ju = p.find("image_url")) {
                            if (ju->is_string()) url = ju->as_string();
                            else if (ju->is_object()) url = ju->string_or("url", "");
                        } else if (const Json* ju2 = p.find("url"); ju2 && ju2->is_string()) {
                            url = ju2->as_string();
                        }
                        if (url.empty()) {
                            err = "image_url part is missing url";
                            return false;
                        }
                        ContentPart cp;
                        cp.kind = ContentPart::IMAGE;
                        if (!vision::parse_data_url(url, cp.mime, cp.image, &err)) return false;
                        if (!vision::image_container_ok(cp.image.data(), cp.image.size(), &err)) return false;
                        cp.hash = vision::content_hash64(cp.image.data(), cp.image.size());
                        m.parts.push_back(std::move(cp));
                        saw_image = true;
                    } else if (ptype == "image") {
                        const Json* src = p.find("source");
                        if (!src || !src->is_object() || src->string_or("type", "") != "base64") {
                            err = "image part requires base64 source";
                            return false;
                        }
                        ContentPart cp;
                        cp.kind = ContentPart::IMAGE;
                        cp.mime = src->string_or("media_type", "image/png");
                        if (!vision::base64_decode(src->string_or("data", ""), cp.image, &err)) return false;
                        if (!vision::image_container_ok(cp.image.data(), cp.image.size(), &err)) return false;
                        cp.hash = vision::content_hash64(cp.image.data(), cp.image.size());
                        m.parts.push_back(std::move(cp));
                        saw_image = true;
                    }
                }
                if (!saw_image) m.parts.clear();
            }
        }
        m.reasoning = jm.string_or("reasoning_content", jm.string_or("reasoning", ""));
        if (const Json* jtc = jm.find("tool_calls"); jtc && jtc->is_array()) {
            for (size_t k = 0; k < jtc->size(); ++k) {
                const Json& tc = jtc->at(k);
                if (tc.is_object()) {
                    const Json* fn = tc.find("function");
                    if (fn && fn->is_object()) {
                        m.tool_calls.push_back({fn->string_or("name", ""), fn->string_or("arguments", "{}")});
                    }
                }
            }
        }
        out.push_back(std::move(m));
    }
    return true;
}

void merge_consecutive_user_messages(std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> merged;
    merged.reserve(msgs.size());
    for (auto& m : msgs) {
        if (!merged.empty() && merged.back().role == "user" && m.role == "user") {
            ChatMessage& prev = merged.back();
            if (!prev.parts.empty() || !m.parts.empty()) {
                if (prev.parts.empty() && !prev.content.empty()) {
                    ContentPart cp;
                    cp.kind = ContentPart::TEXT;
                    cp.text = prev.content;
                    prev.parts.push_back(std::move(cp));
                }
                if (!prev.parts.empty() && (!m.parts.empty() || !m.content.empty())) {
                    ContentPart sep;
                    sep.kind = ContentPart::TEXT;
                    sep.text = "\n\n";
                    prev.parts.push_back(std::move(sep));
                }
                if (!m.parts.empty()) {
                    for (auto& p : m.parts) prev.parts.push_back(std::move(p));
                } else if (!m.content.empty()) {
                    ContentPart cp;
                    cp.kind = ContentPart::TEXT;
                    cp.text = m.content;
                    prev.parts.push_back(std::move(cp));
                }
            }
            if (!prev.content.empty() && !m.content.empty()) prev.content += "\n\n";
            prev.content += m.content;
        } else {
            merged.push_back(std::move(m));
        }
    }
    msgs = std::move(merged);
}

} // namespace nc
