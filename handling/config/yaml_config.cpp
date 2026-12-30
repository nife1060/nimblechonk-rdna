// yaml_config.cpp — Zero-dependency nested YAML parser and serializer for NimbleChonk.
#include "config/yaml_config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <vector>

namespace nc {
namespace {

bool path_exists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Strip inline # comment outside single/double quotes.
std::string strip_comment(const std::string& line) {
    bool in_sq = false;
    bool in_dq = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_sq) {
            if (c == '\'') in_sq = false;
        } else if (in_dq) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_dq = false;
        } else {
            if (c == '\'') in_sq = true;
            else if (c == '"') in_dq = true;
            else if (c == '#') {
                // In YAML, '#' starts a comment at start-of-line or after whitespace
                if (i == 0 || line[i - 1] == ' ' || line[i - 1] == '\t') {
                    return line.substr(0, i);
                }
            }
        }
    }
    return line;
}

bool parse_scalar_string(const std::string& raw_in, std::string& out, bool& is_null, std::string& err) {
    std::string raw = trim(raw_in);
    is_null = false;
    if (raw.empty()) {
        out.clear();
        is_null = true;
        return true;
    }
    if (raw.front() == '"') {
        std::string s;
        bool closed = false;
        for (size_t i = 1; i < raw.size(); ++i) {
            char c = raw[i];
            if (c == '\\') {
                if (i + 1 >= raw.size()) {
                    err = "trailing backslash in double-quoted string";
                    return false;
                }
                char e = raw[++i];
                switch (e) {
                case '"': s.push_back('"'); break;
                case '\\': s.push_back('\\'); break;
                case 'n': s.push_back('\n'); break;
                case 'r': s.push_back('\r'); break;
                case 't': s.push_back('\t'); break;
                case '/': s.push_back('/'); break;
                default: s.push_back('\\'); s.push_back(e); break;
                }
            } else if (c == '"') {
                closed = true;
                if (!trim(raw.substr(i + 1)).empty()) {
                    err = "unexpected trailing characters after closing quote";
                    return false;
                }
                break;
            } else {
                s.push_back(c);
            }
        }
        if (!closed) {
            err = "unterminated double-quoted string";
            return false;
        }
        out = expand_yaml_string(s);
        return true;
    }
    if (raw.front() == '\'') {
        std::string s;
        bool closed = false;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (raw[i] == '\'') {
                if (i + 1 < raw.size() && raw[i + 1] == '\'') {
                    s.push_back('\'');
                    ++i;
                } else {
                    closed = true;
                    if (!trim(raw.substr(i + 1)).empty()) {
                        err = "unexpected trailing characters after closing single quote";
                        return false;
                    }
                    break;
                }
            } else {
                s.push_back(raw[i]);
            }
        }
        if (!closed) {
            err = "unterminated single-quoted string";
            return false;
        }
        out = expand_yaml_string(s);
        return true;
    }

    std::string lw = lower(raw);
    if (lw == "~" || lw == "null") {
        out.clear();
        is_null = true;
        return true;
    }
    out = expand_yaml_string(raw);
    return true;
}

bool parse_bool(const std::string& val, bool is_null, bool& out) {
    if (is_null) return false;
    std::string lw = lower(trim(val));
    if (lw == "true" || lw == "on" || lw == "yes" || lw == "1") { out = true; return true; }
    if (lw == "false" || lw == "off" || lw == "no" || lw == "0") { out = false; return true; }
    return false;
}

bool parse_int(const std::string& val, bool is_null, int& out) {
    if (is_null) return false;
    std::string s = trim(val);
    if (s.empty()) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    out = (int)v;
    return true;
}

bool parse_double(const std::string& val, bool is_null, double& out) {
    if (is_null) return false;
    std::string s = trim(val);
    if (s.empty()) return false;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::string yaml_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out.push_back(c); break;
        }
    }
    out.push_back('"');
    return out;
}

bool set_key(NimbleConfig& c, const std::string& key, const std::string& val, bool is_null, std::string& err) {
    auto need_str = [&](std::string& dst) {
        dst = is_null ? "" : val;
        return true;
    };
    auto need_bool = [&](bool& dst) {
        if (!parse_bool(val, is_null, dst)) { err = "expected boolean for '" + key + "', got '" + val + "'"; return false; }
        return true;
    };
    auto need_int = [&](int& dst) {
        if (!parse_int(val, is_null, dst)) { err = "expected integer for '" + key + "', got '" + val + "'"; return false; }
        return true;
    };
    auto need_dbl = [&](double& dst) {
        if (!parse_double(val, is_null, dst)) { err = "expected number for '" + key + "', got '" + val + "'"; return false; }
        return true;
    };

    // model.*
    if (key == "model.checkpoint") return need_str(c.model.checkpoint);
    if (key == "model.name") return need_str(c.model.name);
    if (key == "model.effort") {
        if (!need_str(c.model.effort)) return false;
        std::string e = lower(c.model.effort);
        if (e != "low" && e != "high" && e != "max") { err = "model.effort must be low|high|max"; return false; }
        c.model.effort = e;
        return true;
    }

    // memory.*
    if (key == "memory.ram_limit_gib") return need_dbl(c.memory.ram_limit_gib);
    if (key == "memory.ram_reserve_hard_gib") return need_dbl(c.memory.ram_reserve_hard_gib);
    if (key == "memory.ram_reserve_soft_gib") return need_dbl(c.memory.ram_reserve_soft_gib);
    if (key == "memory.ram_reserve_gib") {
        if (!need_dbl(c.memory.ram_reserve_hard_gib)) return false;
        if (c.memory.ram_reserve_soft_gib < c.memory.ram_reserve_hard_gib)
            c.memory.ram_reserve_soft_gib = c.memory.ram_reserve_hard_gib;
        return true;
    }
    if (key == "memory.vram_reserve_hard_mb") return need_dbl(c.memory.vram_reserve_hard_mb);
    if (key == "memory.vram_reserve_soft_mb") return need_dbl(c.memory.vram_reserve_soft_mb);
    if (key == "memory.vram_reserve_mb") return need_dbl(c.memory.vram_reserve_soft_mb);
    if (key == "memory.vram_gb") return need_dbl(c.memory.vram_gb);
    if (key == "memory.max_ctx") return need_int(c.memory.max_ctx);
    if (key == "memory.kv_window") return need_int(c.memory.kv_window);
    if (key == "memory.kv_sink") return need_int(c.memory.kv_sink);
    if (key == "memory.kv_fp8") return need_bool(c.memory.kv_fp8);
    if (key == "memory.kv_host_kv") return need_bool(c.memory.kv_host_kv);
    if (key == "memory.iq_fp8") return need_bool(c.memory.iq_fp8);
    if (key == "memory.kv_grow") return need_bool(c.memory.kv_grow);
    if (key == "memory.lock_memory") return need_bool(c.memory.lock_memory);

    // core.* (and cpu.* aliases)
    if (key == "core.pack12") return need_bool(c.core.pack12);
    if (key == "core.dense_fp8") return need_bool(c.core.dense_fp8);
    if (key == "core.gdp_nvfp4") return need_bool(c.core.gdp_nvfp4);
    if (key == "core.head_q6") return need_bool(c.core.head_q6);
    if (key == "core.head_fp8") return need_bool(c.core.head_fp8);
    if (key == "core.fuse_db") return need_bool(c.core.fuse_db);
    if (key == "core.head2") return need_bool(c.core.head2);
    if (key == "core.draft_head") return need_bool(c.core.draft_head);
    if (key == "core.ffn1") return need_bool(c.core.ffn1);
    if (key == "core.ffn_cols") return need_bool(c.core.ffn_cols);
    if (key == "core.graphs") return need_bool(c.core.graphs);
    if (key == "core.bell") return need_bool(c.core.bell);
    if (key == "core.bell_limit_us") return need_int(c.core.bell_limit_us);
    if (key == "core.threads" || key == "cpu.threads") return need_int(c.core.threads);
    if (key == "core.cpu_hard_cap_pct" || key == "cpu.cpu_hard_cap_pct" || key == "cpu.hard_cap_pct") {
        if (!need_int(c.core.cpu_hard_cap_pct)) return false;
        c.core.cpu_hard_cap_pct = std::clamp(c.core.cpu_hard_cap_pct, 10, 100);
        return true;
    }
    if (key == "core.cpu_soft_cap_pct" || key == "cpu.cpu_soft_cap_pct" || key == "cpu.soft_cap_pct") {
        if (!need_int(c.core.cpu_soft_cap_pct)) return false;
        c.core.cpu_soft_cap_pct = std::clamp(c.core.cpu_soft_cap_pct, 10, 100);
        return true;
    }
    if (key == "core.thread_placement" || key == "cpu.thread_placement") return need_bool(c.core.thread_placement);
    if (key == "core.emb_cache") return need_int(c.core.emb_cache);
    if (key == "core.mix0_cache") return need_int(c.core.mix0_cache);
    if (key == "core.ingest_min_tokens") return need_int(c.core.ingest_min_tokens);
    if (key == "core.ingest_keep_ram_gb") return need_dbl(c.core.ingest_keep_ram_gb);
    if (key == "core.gpu_sample") return need_bool(c.core.gpu_sample);
    if (key == "core.mtp_spec") return need_bool(c.core.mtp_spec);
    if (key == "core.mtp_experts") {
        if (!need_int(c.core.mtp_experts)) return false;
        c.core.mtp_experts = std::clamp(c.core.mtp_experts, 16, 512);
        return true;
    }
    if (key == "core.mtp_bits") {
        if (!need_int(c.core.mtp_bits)) return false;
        if (c.core.mtp_bits != 2 && c.core.mtp_bits != 4) { err = "core.mtp_bits must be 2 or 4"; return false; }
        return true;
    }
    if (key == "core.slab_chunk") return need_int(c.core.slab_chunk);
    if (key == "core.gpu_experts") return need_int(c.core.gpu_experts);
    if (key == "core.handover_mb") return need_dbl(c.core.handover_mb);
    if (key == "core.headroom_mb") return need_dbl(c.core.headroom_mb);
    if (key == "core.quiet") return need_bool(c.core.quiet);

    // platform.*
    if (key == "platform.rt_io_thread") return need_bool(c.platform.rt_io_thread);

    // tiering.*
    if (key == "tiering.half_life_tokens") return need_dbl(c.tiering.half_life_tokens);
    if (key == "tiering.lookahead") return need_int(c.tiering.lookahead);
    if (key == "tiering.lookahead_min_loads") return need_dbl(c.tiering.lookahead_min_loads);
    if (key == "tiering.rebalance_moves") return need_int(c.tiering.rebalance_moves);
    if (key == "tiering.rebalance_moves_starved") return need_int(c.tiering.rebalance_moves_starved);
    if (key == "tiering.rebalance_starved_loads") return need_dbl(c.tiering.rebalance_starved_loads);
    if (key == "tiering.promote_margin") return need_dbl(c.tiering.promote_margin);
    if (key == "tiering.demote") return need_str(c.tiering.demote);
    if (key == "tiering.place_by") return need_str(c.tiering.place_by);
    if (key == "tiering.evict_by") return need_str(c.tiering.evict_by);
    if (key == "tiering.ram_classes") return need_int(c.tiering.ram_classes);
    if (key == "tiering.miss_split") return need_int(c.tiering.miss_split);
    if (key == "tiering.warm") return need_bool(c.tiering.warm);
    if (key == "tiering.topics") return need_str(c.tiering.topics);
    if (key == "tiering.topics_any_ident") return need_bool(c.tiering.topics_any_ident);
    if (key == "tiering.route_map") return need_str(c.tiering.route_map);
    if (key == "tiering.expfile") return need_str(c.tiering.expfile);
    if (key == "tiering.expfile2") return need_str(c.tiering.expfile2);
    if (key == "tiering.usage_path") return need_str(c.tiering.usage_path);
    if (key == "tiering.kernel_cache") return need_str(c.tiering.kernel_cache);
    if (key == "tiering.warm_guess") return need_int(c.tiering.warm_guess);

    // dflash2.*
    if (key == "dflash2.enabled") return need_bool(c.dflash2.enabled);
    if (key == "dflash2.model_dir") return need_str(c.dflash2.model_dir);
    if (key == "dflash2.quant") return need_str(c.dflash2.quant);
    if (key == "dflash2.verify_k") return need_int(c.dflash2.verify_k);
    if (key == "dflash2.draft_block") return need_int(c.dflash2.draft_block);
    if (key == "dflash2.tap_mode") return need_int(c.dflash2.tap_mode);
    if (key == "dflash2.miss_gate") return need_dbl(c.dflash2.miss_gate);
    if (key == "dflash2.use_selector") return need_bool(c.dflash2.use_selector);
    if (key == "dflash2.selector_top_k") return need_int(c.dflash2.selector_top_k);

    // radix.*
    if (key == "radix.enabled") return need_bool(c.radix.enabled);
    if (key == "radix.msg_continue") return need_bool(c.radix.msg_continue);
    if (key == "radix.max_checkpoints") return need_int(c.radix.max_checkpoints);
    if (key == "radix.min_checkpoint_tokens") return need_int(c.radix.min_checkpoint_tokens);
    if (key == "radix.checkpoint_stride") return need_int(c.radix.checkpoint_stride);
    if (key == "radix.disk_spillover") return need_bool(c.radix.disk_spillover);
    if (key == "radix.disk_cache_dir") return need_str(c.radix.disk_cache_dir);
    if (key == "radix.disk_cache_max_gb") return need_dbl(c.radix.disk_cache_max_gb);
    if (key == "radix.disk_min_tokens") return need_int(c.radix.disk_min_tokens);

    // server.*
    if (key == "server.host") return need_str(c.server.host);
    if (key == "server.port") return need_int(c.server.port);
    if (key == "server.default_max_tokens") return need_int(c.server.default_max_tokens);
    if (key == "server.web_dir") return need_str(c.server.web_dir);
    if (key == "server.api_key") return need_str(c.server.api_key);

    // updates.*
    if (key == "updates.auto_update") return need_bool(c.updates.auto_update);
    if (key == "updates.check_on_startup") return need_bool(c.updates.check_on_startup);
    if (key == "updates.repo") return need_str(c.updates.repo);

    // telemetry.*
    if (key == "telemetry.offline") return need_bool(c.telemetry.offline);
    if (key == "telemetry.extended") return need_bool(c.telemetry.extended);
    if (key == "telemetry.endpoint") return need_str(c.telemetry.endpoint);
    if (key == "telemetry.id_path") return need_str(c.telemetry.id_path);
    if (key == "telemetry.spool_path") return need_str(c.telemetry.spool_path);

    err = "unknown config key '" + key + "'";
    return false;
}

} // namespace

std::string expand_yaml_string(const std::string& raw) {
    // ${VAR} expansion
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '$' && i + 1 < raw.size() && raw[i + 1] == '{') {
            size_t close = raw.find('}', i + 2);
            if (close != std::string::npos) {
                std::string var = raw.substr(i + 2, close - (i + 2));
                const char* ev = std::getenv(var.c_str());
                if (ev) out += ev;
                i = close;
                continue;
            }
        }
        out.push_back(raw[i]);
    }
    // Leading ~/ or ~ expansion
    if (out == "~" || (out.size() >= 2 && out[0] == '~' && (out[1] == '/' || out[1] == '\\'))) {
        const char* home = std::getenv("HOME");
#ifdef _WIN32
        if (!home || !*home) home = std::getenv("USERPROFILE");
#endif
        if (home && *home) {
            out = std::string(home) + out.substr(1);
        }
    }
    return out;
}

bool parse_yaml_config(const std::string& text, NimbleConfig& cfg, std::string* err_out) {
    std::istringstream iss(text);
    std::string line;
    int lineno = 0;
    std::vector<std::pair<int, std::string>> stack; // (indent, section_name)

    while (std::getline(iss, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        // Strip UTF-8 BOM on line 1
        if (lineno == 1 && line.size() >= 3 &&
            (unsigned char)line[0] == 0xEF &&
            (unsigned char)line[1] == 0xBB &&
            (unsigned char)line[2] == 0xBF) {
            line = line.substr(3);
        }
        std::string no_cmt = strip_comment(line);
        if (trim(no_cmt).empty()) continue;

        int indent = 0;
        while (indent < (int)no_cmt.size() && no_cmt[indent] == ' ') indent++;
        if (indent < (int)no_cmt.size() && no_cmt[indent] == '\t') {
            if (err_out) *err_out = "line " + std::to_string(lineno) + ": tabs are not allowed for YAML indentation";
            return false;
        }
        std::string content = trim(no_cmt.substr((size_t)indent));
        if (content == "---" || content == "...") continue;

        size_t colon = std::string::npos;
        {
            bool in_sq = false, in_dq = false, esc = false;
            for (size_t i = 0; i < content.size(); ++i) {
                char c = content[i];
                if (in_sq) {
                    if (c == '\'') in_sq = false;
                } else if (in_dq) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == '"') in_dq = false;
                } else {
                    if (c == '\'') in_sq = true;
                    else if (c == '"') in_dq = true;
                    else if (c == ':' && (i + 1 == content.size() || content[i + 1] == ' ' || content[i + 1] == '\t')) {
                        colon = i;
                        break;
                    }
                }
            }
        }
        if (colon == std::string::npos) {
            if (err_out) *err_out = "line " + std::to_string(lineno) + ": expected 'key: value'";
            return false;
        }

        std::string key = trim(content.substr(0, colon));
        std::string rest = trim(content.substr(colon + 1));
        if (key.empty()) {
            if (err_out) *err_out = "line " + std::to_string(lineno) + ": empty key";
            return false;
        }

        while (!stack.empty() && stack.back().first >= indent) {
            stack.pop_back();
        }

        std::string full_key;
        for (const auto& s : stack) {
            if (!full_key.empty()) full_key.push_back('.');
            full_key += s.second;
        }
        if (!full_key.empty()) full_key.push_back('.');
        full_key += key;

        if (rest.empty()) {
            // Section header
            stack.push_back({indent, key});
            continue;
        }

        std::string val;
        bool is_null = false;
        std::string err;
        if (!parse_scalar_string(rest, val, is_null, err)) {
            if (err_out) *err_out = "line " + std::to_string(lineno) + ": " + err;
            return false;
        }
        if (!set_key(cfg, full_key, val, is_null, err)) {
            if (err_out) *err_out = "line " + std::to_string(lineno) + ": " + err;
            return false;
        }
    }
    return true;
}

bool load_yaml_config(const std::string& path, NimbleConfig& cfg, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err_out) *err_out = "cannot open config file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_yaml_config(oss.str(), cfg, err_out);
}

std::string find_default_config(const std::string& root_dir) {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !*home) home = std::getenv("USERPROFILE");
#endif
    std::vector<std::string> cands;
    if (home && *home) {
        cands.push_back(std::string(home) + "/.config/nimblechonk/config.yaml");
    }
    cands.push_back(root_dir + "/nimblechonk.yaml");
    cands.push_back(root_dir + "/config/nimblechonk.yaml");
    cands.push_back(root_dir + "/config/nimblechonk.example.yaml");
    for (const auto& c : cands) {
        if (path_exists(c)) return c;
    }
    return "";
}

void apply_cli_overrides(NimbleConfig& cfg, const std::map<std::string, std::string>& kv) {
    auto has = [&](const char* k) { return kv.find(k) != kv.end(); };
    auto str = [&](const char* k) { return kv.find(k)->second; };
    auto as_bool = [&](const char* k) {
        std::string v = lower(trim(str(k)));
        return v.empty() || v == "1" || v == "on" || v == "true" || v == "yes";
    };
    auto as_int = [&](const char* k) { return std::stoi(str(k)); };
    auto as_dbl = [&](const char* k) { return std::stod(str(k)); };

    // model
    if (has("ckpt")) cfg.model.checkpoint = expand_yaml_string(str("ckpt"));
    if (has("checkpoint")) cfg.model.checkpoint = expand_yaml_string(str("checkpoint"));
    if (has("model-name")) cfg.model.name = str("model-name");
    if (has("effort")) cfg.model.effort = lower(str("effort"));

    // memory
    if (has("ram-gb")) cfg.memory.ram_limit_gib = as_dbl("ram-gb");
    if (has("ram-limit-gib")) cfg.memory.ram_limit_gib = as_dbl("ram-limit-gib");
    if (has("reserve-gb")) cfg.memory.ram_reserve_hard_gib = as_dbl("reserve-gb");
    if (has("ram-reserve-gib")) cfg.memory.ram_reserve_hard_gib = as_dbl("ram-reserve-gib");
    if (has("ram-reserve-hard-gib")) cfg.memory.ram_reserve_hard_gib = as_dbl("ram-reserve-hard-gib");
    if (has("ram-reserve-soft-gib")) cfg.memory.ram_reserve_soft_gib = as_dbl("ram-reserve-soft-gib");
    if (has("vram-reserve-mb")) cfg.memory.vram_reserve_soft_mb = as_dbl("vram-reserve-mb");
    if (has("vram-reserve-soft-mb")) cfg.memory.vram_reserve_soft_mb = as_dbl("vram-reserve-soft-mb");
    if (has("vram-reserve-hard-mb")) cfg.memory.vram_reserve_hard_mb = as_dbl("vram-reserve-hard-mb");
    if (has("vram-gb")) cfg.memory.vram_gb = as_dbl("vram-gb");
    if (has("ctx")) cfg.memory.max_ctx = as_int("ctx");
    if (has("max-ctx")) cfg.memory.max_ctx = as_int("max-ctx");
    if (has("kv-window")) cfg.memory.kv_window = as_int("kv-window");
    if (has("kv-sink")) cfg.memory.kv_sink = as_int("kv-sink");
    if (has("kv")) cfg.memory.kv_fp8 = (lower(str("kv")) == "fp8");
    if (has("iq")) cfg.memory.iq_fp8 = (lower(str("iq")) == "fp8");
    if (has("no-grow")) cfg.memory.kv_grow = false;
    if (has("no-lock")) cfg.memory.lock_memory = false;

    // core & platform
    if (has("pack12")) cfg.core.pack12 = as_bool("pack12");
    if (has("dense-fp8")) cfg.core.dense_fp8 = as_bool("dense-fp8");
    if (has("fuse-db")) cfg.core.fuse_db = as_bool("fuse-db");
    if (has("head2")) cfg.core.head2 = as_bool("head2");
    if (has("draft-head")) cfg.core.draft_head = as_bool("draft-head");
    if (has("ffn1")) cfg.core.ffn1 = as_bool("ffn1");
    if (has("ffn-cols")) cfg.core.ffn_cols = as_bool("ffn-cols");
    if (has("graphs")) cfg.core.graphs = as_bool("graphs");
    if (has("bell")) cfg.core.bell = as_bool("bell");
    if (has("bell-limit-us")) cfg.core.bell_limit_us = as_int("bell-limit-us");
    if (has("threads")) cfg.core.threads = as_int("threads");
    if (has("cpu-hard-cap-pct")) cfg.core.cpu_hard_cap_pct = std::clamp(as_int("cpu-hard-cap-pct"), 10, 100);
    if (has("cpu-soft-cap-pct")) cfg.core.cpu_soft_cap_pct = std::clamp(as_int("cpu-soft-cap-pct"), 10, 100);
    if (has("thread-placement")) cfg.core.thread_placement = as_bool("thread-placement");
    if (has("rt-io-thread")) cfg.platform.rt_io_thread = as_bool("rt-io-thread");
    if (has("emb-cache")) cfg.core.emb_cache = as_int("emb-cache");
    if (has("mix0-cache")) cfg.core.mix0_cache = as_int("mix0-cache");
    if (has("ingest-min")) cfg.core.ingest_min_tokens = as_int("ingest-min");
    if (has("ingest-keep-gb")) cfg.core.ingest_keep_ram_gb = as_dbl("ingest-keep-gb");
    if (has("gpu-sample")) cfg.core.gpu_sample = as_bool("gpu-sample");
    if (has("mtp-spec")) cfg.core.mtp_spec = as_bool("mtp-spec");
    if (has("slab-chunk")) cfg.core.slab_chunk = as_int("slab-chunk");
    if (has("gpu-experts")) cfg.core.gpu_experts = as_int("gpu-experts");
    if (has("handover-mb")) cfg.core.handover_mb = as_dbl("handover-mb");
    if (has("headroom-mb")) cfg.core.headroom_mb = as_dbl("headroom-mb");
    if (has("quiet")) cfg.core.quiet = as_bool("quiet");

    // tiering
    if (has("half-life")) cfg.tiering.half_life_tokens = as_dbl("half-life");
    if (has("lookahead")) cfg.tiering.lookahead = as_int("lookahead");
    if (has("lookahead-min-loads")) cfg.tiering.lookahead_min_loads = as_dbl("lookahead-min-loads");
    if (has("rebalance")) {
        cfg.tiering.rebalance_moves = as_int("rebalance");
        cfg.tiering.rebalance_moves_starved = 0;
    }
    if (has("rebalance-starved")) cfg.tiering.rebalance_moves_starved = as_int("rebalance-starved");
    if (has("rebalance-starved-loads")) cfg.tiering.rebalance_starved_loads = as_dbl("rebalance-starved-loads");
    if (has("promote-margin")) cfg.tiering.promote_margin = as_dbl("promote-margin");
    if (has("demote")) cfg.tiering.demote = str("demote");
    if (has("place-by")) cfg.tiering.place_by = str("place-by");
    if (has("evict-by")) cfg.tiering.evict_by = str("evict-by");
    if (has("ram-classes")) cfg.tiering.ram_classes = as_int("ram-classes");
    if (has("miss-split")) cfg.tiering.miss_split = as_int("miss-split");
    if (has("warm")) cfg.tiering.warm = as_bool("warm");
    if (has("warm-guess")) cfg.tiering.warm_guess = as_int("warm-guess");
    if (has("topics")) cfg.tiering.topics = expand_yaml_string(str("topics"));
    if (has("topics-strict-id")) cfg.tiering.topics_any_ident = false;
    if (has("route-map")) cfg.tiering.route_map = expand_yaml_string(str("route-map"));
    if (has("expfile")) cfg.tiering.expfile = expand_yaml_string(str("expfile"));
    if (has("expfile2")) cfg.tiering.expfile2 = expand_yaml_string(str("expfile2"));
    if (has("usage")) cfg.tiering.usage_path = expand_yaml_string(str("usage"));
    if (has("kernel-cache")) cfg.tiering.kernel_cache = expand_yaml_string(str("kernel-cache"));

    // dflash2
    if (has("dflash")) {
        std::string v = str("dflash");
        if (lower(v) == "off" || lower(v) == "false" || v == "0") {
            cfg.dflash2.enabled = false;
        } else {
            cfg.dflash2.enabled = true;
            cfg.dflash2.model_dir = expand_yaml_string(v);
        }
    }
    if (has("dflash-enabled")) cfg.dflash2.enabled = as_bool("dflash-enabled");
    if (has("dflash-quant")) cfg.dflash2.quant = lower(str("dflash-quant"));
    if (has("dflash-k")) cfg.dflash2.verify_k = as_int("dflash-k");
    if (has("dflash-block")) cfg.dflash2.draft_block = as_int("dflash-block");
    if (has("dflash-tap")) cfg.dflash2.tap_mode = as_int("dflash-tap");
    if (has("dflash-miss-gate")) cfg.dflash2.miss_gate = as_dbl("dflash-miss-gate");
    if (has("dflash-no-selector")) cfg.dflash2.use_selector = false;
    if (has("dflash-top-k")) cfg.dflash2.selector_top_k = as_int("dflash-top-k");

    // radix
    if (has("no-radix")) cfg.radix.enabled = false;
    if (has("radix")) cfg.radix.enabled = as_bool("radix");
    if (has("msg-continue")) cfg.radix.msg_continue = as_bool("msg-continue");
    if (has("max-checkpoints")) cfg.radix.max_checkpoints = as_int("max-checkpoints");
    if (has("disk-spillover")) cfg.radix.disk_spillover = as_bool("disk-spillover");
    if (has("no-disk-spillover")) cfg.radix.disk_spillover = false;
    if (has("disk-cache-dir")) cfg.radix.disk_cache_dir = expand_yaml_string(str("disk-cache-dir"));
    if (has("disk-cache-max-gb")) cfg.radix.disk_cache_max_gb = as_dbl("disk-cache-max-gb");
    if (has("disk-min-tokens")) cfg.radix.disk_min_tokens = as_int("disk-min-tokens");

    // server
    if (has("host")) cfg.server.host = str("host");
    if (has("port")) cfg.server.port = as_int("port");
    if (has("max-tokens")) cfg.server.default_max_tokens = as_int("max-tokens");
    if (has("web-dir")) cfg.server.web_dir = expand_yaml_string(str("web-dir"));
    if (has("api-key")) cfg.server.api_key = str("api-key");

    // updates & telemetry
    if (has("offline")) cfg.telemetry.offline = as_bool("offline");
    if (has("no-auto-update")) cfg.updates.auto_update = false;
    if (has("auto-update")) cfg.updates.auto_update = as_bool("auto-update");
    if (has("no-update-check")) cfg.updates.check_on_startup = false;
    if (has("extended-telemetry")) cfg.telemetry.extended = as_bool("extended-telemetry");
    if (has("stats-url")) cfg.telemetry.endpoint = str("stats-url");
}

std::string dump_yaml_config(const NimbleConfig& c, const std::string& source_note) {
    auto b = [](bool v) { return v ? "true" : "false"; };
    char buf[8192];
    snprintf(buf, sizeof(buf),
             "# NimbleChonk effective configuration%s\n"
             "model:\n"
             "  checkpoint: %s\n"
             "  name: %s\n"
             "  effort: %s\n"
             "\n"
             "memory:\n"
             "  ram_limit_gib: %.1f\n"
             "  ram_reserve_hard_gib: %.1f\n"
             "  ram_reserve_soft_gib: %.1f\n"
             "  vram_reserve_hard_mb: %.1f\n"
             "  vram_reserve_soft_mb: %.1f\n"
             "  vram_gb: %.1f\n"
             "  max_ctx: %d\n"
             "  kv_window: %d\n"
             "  kv_sink: %d\n"
             "  kv_fp8: %s\n"
             "  kv_host_kv: %s\n"
             "  iq_fp8: %s\n"
             "  kv_grow: %s\n"
             "  lock_memory: %s\n"
             "\n"
             "core:\n"
             "  pack12: %s\n"
             "  dense_fp8: %s\n"
             "  gdp_nvfp4: %s\n"
             "  head_q6: %s\n"
             "  head_fp8: %s\n"
             "  fuse_db: %s\n"
             "  head2: %s\n"
             "  draft_head: %s\n"
             "  mtp_spec: %s\n"
             "  mtp_experts: %d\n"
             "  mtp_bits: %d\n"
             "  ffn1: %s\n"
             "  ffn_cols: %s\n"
             "  graphs: %s\n"
             "  bell: %s\n"
             "  bell_limit_us: %d\n"
             "  threads: %d\n"
             "  cpu_hard_cap_pct: %d\n"
             "  cpu_soft_cap_pct: %d\n"
             "  thread_placement: %s\n"
             "  emb_cache: %d\n"
             "  mix0_cache: %d\n"
             "  ingest_min_tokens: %d\n"
             "  ingest_keep_ram_gb: %.1f\n"
             "\n"
             "platform:\n"
             "  rt_io_thread: %s\n"
             "\n"
             "tiering:\n"
             "  half_life_tokens: %.1f\n"
             "  lookahead: %d\n"
             "  lookahead_min_loads: %.1f\n"
             "  rebalance_moves: %d\n"
             "  rebalance_moves_starved: %d\n"
             "  rebalance_starved_loads: %.1f\n"
             "  promote_margin: %.1f\n"
             "  demote: %s\n"
             "  place_by: %s\n"
             "  evict_by: %s\n"
             "  ram_classes: %d\n"
             "  miss_split: %d\n"
             "  warm: %s\n"
             "  topics: %s\n"
             "  topics_any_ident: %s\n"
             "  route_map: %s\n"
             "  expfile: %s\n"
             "  expfile2: %s\n"
             "  usage_path: %s\n"
             "  kernel_cache: %s\n"
             "\n"
             "dflash2:\n"
             "  enabled: %s\n"
             "  model_dir: %s\n"
             "  quant: %s\n"
             "  verify_k: %d\n"
             "  draft_block: %d\n"
             "  tap_mode: %d\n"
             "  miss_gate: %.1f\n"
             "  use_selector: %s\n"
             "  selector_top_k: %d\n"
             "\n"
             "radix:\n"
             "  enabled: %s\n"
             "  msg_continue: %s\n"
             "  max_checkpoints: %d\n"
             "  min_checkpoint_tokens: %d\n"
             "  checkpoint_stride: %d\n"
             "  disk_spillover: %s\n"
             "  disk_cache_dir: %s\n"
             "  disk_cache_max_gb: %.1f\n"
             "  disk_min_tokens: %d\n"
             "\n"
             "server:\n"
             "  host: %s\n"
             "  port: %d\n"
             "  default_max_tokens: %d\n"
             "  web_dir: %s\n"
             "\n"
             "updates:\n"
             "  auto_update: %s\n"
             "  check_on_startup: %s\n"
             "  repo: %s\n"
             "\n"
             "telemetry:\n"
             "  offline: %s\n"
             "  extended: %s\n"
             "  endpoint: %s\n",
             source_note.empty() ? "" : (" (" + source_note + ")").c_str(),
             yaml_quote(c.model.checkpoint).c_str(),
             yaml_quote(c.model.name).c_str(),
             yaml_quote(c.model.effort).c_str(),
             c.memory.ram_limit_gib,
             c.memory.ram_reserve_hard_gib,
             c.memory.ram_reserve_soft_gib,
             c.memory.vram_reserve_hard_mb,
             c.memory.vram_reserve_soft_mb,
             c.memory.vram_gb,
             c.memory.max_ctx,
             c.memory.kv_window,
             c.memory.kv_sink,
             b(c.memory.kv_fp8),
             b(c.memory.kv_host_kv),
             b(c.memory.iq_fp8),
             b(c.memory.kv_grow),
             b(c.memory.lock_memory),
             b(c.core.pack12),
             b(c.core.dense_fp8),
             b(c.core.gdp_nvfp4),
             b(c.core.head_q6),
             b(c.core.head_fp8),
             b(c.core.fuse_db),
             b(c.core.head2),
             b(c.core.draft_head),
             b(c.core.mtp_spec),
             c.core.mtp_experts,
             c.core.mtp_bits,
             b(c.core.ffn1),
             b(c.core.ffn_cols),
             b(c.core.graphs),
             b(c.core.bell),
             c.core.bell_limit_us,
             c.core.threads,
             c.core.cpu_hard_cap_pct,
             c.core.cpu_soft_cap_pct,
             b(c.core.thread_placement),
             c.core.emb_cache,
             c.core.mix0_cache,
             c.core.ingest_min_tokens,
             c.core.ingest_keep_ram_gb,
             b(c.platform.rt_io_thread),
             c.tiering.half_life_tokens,
             c.tiering.lookahead,
             c.tiering.lookahead_min_loads,
             c.tiering.rebalance_moves,
             c.tiering.rebalance_moves_starved,
             c.tiering.rebalance_starved_loads,
             c.tiering.promote_margin,
             yaml_quote(c.tiering.demote).c_str(),
             yaml_quote(c.tiering.place_by).c_str(),
             yaml_quote(c.tiering.evict_by).c_str(),
             c.tiering.ram_classes,
             c.tiering.miss_split,
             b(c.tiering.warm),
             yaml_quote(c.tiering.topics).c_str(),
             b(c.tiering.topics_any_ident),
             yaml_quote(c.tiering.route_map).c_str(),
             yaml_quote(c.tiering.expfile).c_str(),
             yaml_quote(c.tiering.expfile2).c_str(),
             yaml_quote(c.tiering.usage_path).c_str(),
             yaml_quote(c.tiering.kernel_cache).c_str(),
             b(c.dflash2.enabled),
             yaml_quote(c.dflash2.model_dir).c_str(),
             yaml_quote(c.dflash2.quant).c_str(),
             c.dflash2.verify_k,
             c.dflash2.draft_block,
             c.dflash2.tap_mode,
             c.dflash2.miss_gate,
             b(c.dflash2.use_selector),
             c.dflash2.selector_top_k,
             b(c.radix.enabled),
             b(c.radix.msg_continue),
             c.radix.max_checkpoints,
             c.radix.min_checkpoint_tokens,
             c.radix.checkpoint_stride,
             b(c.radix.disk_spillover),
             yaml_quote(c.radix.disk_cache_dir).c_str(),
             c.radix.disk_cache_max_gb,
             c.radix.disk_min_tokens,
             yaml_quote(c.server.host).c_str(),
             c.server.port,
             c.server.default_max_tokens,
             yaml_quote(c.server.web_dir).c_str(),
             b(c.updates.auto_update),
             b(c.updates.check_on_startup),
             yaml_quote(c.updates.repo).c_str(),
             b(c.telemetry.offline),
             b(c.telemetry.extended),
             yaml_quote(c.telemetry.endpoint).c_str());
    return buf;
}

} // namespace nc
