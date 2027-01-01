#pragma once
// Self-contained RFC 8259 JSON + JSON-Schema token-level constraint engine.
// Zero external dependencies; loads Tekken vocab bytes lazily on first use.
//
// Supported JSON Schema keywords:
//   type (string or array of strings), properties, required, additionalProperties
//   (bool or schema), items, enum, const, anyOf, oneOf, $defs / definitions, local
//   $ref ("#/$defs/..." or "#/definitions/..."), minItems, maxItems, minLength,
//   maxLength, title, description, default, examples, $schema, $id, $comment.
//
// Thinking-aware: when initialized with in_think=true, all tokens are allowed
// freely until think_close_id (e.g. [/THINK]) is emitted; when initialized with
// think_open_id >= 0 (thinking enabled on a fresh turn), think_open_id is also
// allowed once on token 0 to open a free thinking block before [/THINK].
// Afterwards, only valid schema-conforming JSON bytes (with bounded consecutive
// structural whitespace) and eos_id are allowed.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nc {

// ---------------------------------------------------------------------------
// Minimal RFC 8259 JSON DOM parser (for loading schemas & tekken.json fields)
// ---------------------------------------------------------------------------
struct JVal {
    enum Kind { JNull, JBool, JNum, JStr, JArr, JObj };
    Kind kind = JNull;
    bool b = false;
    double n = 0.0;
    std::string raw_num;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(std::string_view key) const {
        if (kind != JObj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string dump_canonical() const {
        std::string out;
        dump_into(out);
        return out;
    }

private:
    static void append_escaped(std::string& out, const std::string& str) {
        out.push_back('"');
        for (unsigned char c : str) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_into(std::string& out) const {
        switch (kind) {
            case JNull: out += "null"; break;
            case JBool: out += (b ? "true" : "false"); break;
            case JNum:  out += raw_num.empty() ? std::to_string(n) : raw_num; break;
            case JStr:  append_escaped(out, s); break;
            case JArr:
                out.push_back('[');
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) out.push_back(',');
                    arr[i].dump_into(out);
                }
                out.push_back(']');
                break;
            case JObj:
                out.push_back('{');
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) out.push_back(',');
                    append_escaped(out, obj[i].first);
                    out.push_back(':');
                    obj[i].second.dump_into(out);
                }
                out.push_back('}');
                break;
        }
    }
};

class JParser {
    const char* p_ = nullptr;
    const char* end_ = nullptr;
    int depth_ = 0;

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    static bool hex_val(char c, uint32_t& v) {
        if (c >= '0' && c <= '9') { v = c - '0'; return true; }
        if (c >= 'a' && c <= 'f') { v = 10 + (c - 'a'); return true; }
        if (c >= 'A' && c <= 'F') { v = 10 + (c - 'A'); return true; }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (end_ - p_ < 4) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t d = 0;
            if (!hex_val(p_[i], d)) return false;
            out = (out << 4) | d;
        }
        p_ += 4;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_str(std::string& out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            unsigned char c = static_cast<unsigned char>(*p_++);
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u = 0;
                        if (!parse_hex4(u)) return false;
                        if (u >= 0xD800 && u <= 0xDBFF) {
                            if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return false;
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                            u = 0x10000 + (((u - 0xD800) << 10) | (lo - 0xDC00));
                        } else if (u >= 0xDC00 && u <= 0xDFFF) {
                            return false;
                        }
                        append_utf8(out, u);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return false;
    }

    bool parse_val(JVal& v) {
        if (++depth_ > 64) return false;
        ws();
        if (p_ >= end_) return false;
        bool ok = false;
        char c = *p_;
        if (c == '{') {
            ++p_;
            v.kind = JVal::JObj;
            ws();
            if (p_ < end_ && *p_ == '}') { ++p_; ok = true; }
            else {
                while (true) {
                    ws();
                    std::string key;
                    if (!parse_str(key)) break;
                    ws();
                    if (p_ >= end_ || *p_ != ':') break;
                    ++p_;
                    JVal child;
                    if (!parse_val(child)) break;
                    v.obj.emplace_back(std::move(key), std::move(child));
                    ws();
                    if (p_ >= end_) break;
                    if (*p_ == ',') { ++p_; continue; }
                    if (*p_ == '}') { ++p_; ok = true; break; }
                    break;
                }
            }
        } else if (c == '[') {
            ++p_;
            v.kind = JVal::JArr;
            ws();
            if (p_ < end_ && *p_ == ']') { ++p_; ok = true; }
            else {
                while (true) {
                    JVal child;
                    if (!parse_val(child)) break;
                    v.arr.push_back(std::move(child));
                    ws();
                    if (p_ >= end_) break;
                    if (*p_ == ',') { ++p_; continue; }
                    if (*p_ == ']') { ++p_; ok = true; break; }
                    break;
                }
            }
        } else if (c == '"') {
            v.kind = JVal::JStr;
            ok = parse_str(v.s);
        } else if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            v.kind = JVal::JBool; v.b = true; p_ += 4; ok = true;
        } else if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            v.kind = JVal::JBool; v.b = false; p_ += 5; ok = true;
        } else if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            v.kind = JVal::JNull; p_ += 4; ok = true;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p_;
            if (*p_ == '-') ++p_;
            if (p_ >= end_) return false;
            if (*p_ == '0') {
                ++p_;
            } else if (*p_ >= '1' && *p_ <= '9') {
                while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            } else {
                return false;
            }
            if (p_ < end_ && *p_ == '.') {
                ++p_;
                if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
                while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            }
            if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
                ++p_;
                if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
                if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
                while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            }
            v.kind = JVal::JNum;
            v.raw_num.assign(start, p_ - start);
            v.n = std::strtod(v.raw_num.c_str(), nullptr);
            ok = true;
        }
        --depth_;
        return ok;
    }

public:
    static bool parse(std::string_view input, JVal& out) {
        JParser jp;
        jp.p_ = input.data();
        jp.end_ = input.data() + input.size();
        if (!jp.parse_val(out)) return false;
        jp.ws();
        return jp.p_ == jp.end_;
    }
};

// ---------------------------------------------------------------------------
// Tekken vocabulary byte table (loaded lazily from tekken.json)
// ---------------------------------------------------------------------------
class JsonVocab {
    static inline int b64_val(unsigned char c) {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    }

    static std::string b64_decode(std::string_view in) {
        std::string out;
        out.reserve((in.size() * 3) / 4);
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            if (c == '=') break;
            int d = b64_val(c);
            if (d < 0) continue;
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back(static_cast<char>((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    static bool is_free_str_token(const std::string& b) {
        if (b.empty()) return false;
        int utf8_rem = 0;
        for (unsigned char c : b) {
            if (utf8_rem > 0) {
                if ((c & 0xC0) != 0x80) return false;
                --utf8_rem;
            } else if (c < 0x20 || c == '"' || c == '\\') {
                return false;
            } else if (c < 0x80) {
                continue;
            } else if ((c & 0xE0) == 0xC0) {
                if (c < 0xC2) return false;
                utf8_rem = 1;
            } else if ((c & 0xF0) == 0xE0) {
                utf8_rem = 2;
            } else if ((c & 0xF8) == 0xF0 && c <= 0xF4) {
                utf8_rem = 3;
            } else {
                return false;
            }
        }
        return utf8_rem == 0;
    }

public:
    int vocab_size = 0;
    int num_special = 1000;
    int eos_id = 2;
    std::vector<std::string> tok_bytes;
    std::vector<uint8_t> tok_is_free_str;
    std::vector<uint8_t> tok_has_special; // control token (< num_special)
    std::vector<int> free_str_ids;
    std::vector<int> mixed_str_ids;
    std::array<std::vector<int>, 256> by_first_byte;
    bool loaded = false;

    void finalize(int expected_vocab) {
        vocab_size = std::max(expected_vocab, static_cast<int>(tok_bytes.size()));
        tok_bytes.resize(vocab_size);
        tok_is_free_str.assign(vocab_size, 0);
        tok_has_special.assign(vocab_size, 0);
        free_str_ids.clear();
        mixed_str_ids.clear();
        for (auto& b : by_first_byte) b.clear();
        for (int id = 0; id < vocab_size; ++id) {
            if (id < num_special) {
                tok_has_special[id] = 1;
                continue;
            }
            const auto& s = tok_bytes[id];
            if (s.empty()) continue;
            by_first_byte[static_cast<unsigned char>(s[0])].push_back(id);
            if (is_free_str_token(s)) {
                tok_is_free_str[id] = 1;
                free_str_ids.push_back(id);
            } else if (static_cast<unsigned char>(s[0]) >= 0x20 && s[0] != '"' && s[0] != '\\') {
                mixed_str_ids.push_back(id);
            }
        }
        loaded = true;
    }

    // Fast streaming extractor for tekken.json (avoids building a 261K-entry JVal DOM!)
    bool load_tekken_json(const std::string& path, int expected_vocab = 262144) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (data.empty()) return false;

        num_special = 1000;
        size_t pos_ns = data.find("\"default_num_special_tokens\"");
        if (pos_ns != std::string::npos) {
            size_t colon = data.find(':', pos_ns);
            if (colon != std::string::npos) {
                int v = std::atoi(data.c_str() + colon + 1);
                if (v > 0 && v < 100000) num_special = v;
            }
        }
        eos_id = 2;
        tok_bytes.assign(std::max(expected_vocab, num_special), std::string{});

        // Locate "vocab": [ ... ]
        size_t vpos = data.find("\"vocab\"");
        if (vpos == std::string::npos) return false;
        size_t cur = data.find('[', vpos);
        if (cur == std::string::npos) return false;
        ++cur;

        // Properly skip JSON strings (handles '{', '}', ']', '\\"', '\\\\' inside token_str!)
        auto skip_str = [&](size_t q) -> size_t {
            size_t i = q + 1;
            while (i < data.size()) {
                if (data[i] == '\\') { i += 2; continue; }
                if (data[i] == '"') return i + 1;
                ++i;
            }
            return data.size();
        };

        int parsed = 0;
        while (cur < data.size()) {
            while (cur < data.size() && (data[cur] == ' ' || data[cur] == '\t' || data[cur] == '\n' || data[cur] == '\r' || data[cur] == ',')) ++cur;
            if (cur >= data.size() || data[cur] == ']') break;
            if (data[cur] != '{') break;
            const size_t ob = cur;
            // Walk matching '}' outside JSON strings
            int depth = 0;
            size_t oe = ob;
            while (oe < data.size()) {
                char c = data[oe];
                if (c == '"') { oe = skip_str(oe); continue; }
                if (c == '{') ++depth;
                else if (c == '}') { if (--depth == 0) break; }
                ++oe;
            }
            if (oe >= data.size()) break;
            std::string_view obj(data.data() + ob, oe - ob + 1);

            int rank = -1;
            size_t rp = obj.find("\"rank\"");
            if (rp != std::string_view::npos) {
                size_t col = obj.find(':', rp);
                if (col != std::string_view::npos) {
                    const char* np = obj.data() + col + 1;
                    while (np < obj.data() + obj.size() && (*np == ' ' || *np == '\t')) ++np;
                    rank = std::atoi(np);
                }
            }
            size_t bp = obj.find("\"token_bytes\"");
            if (rank >= 0 && bp != std::string_view::npos) {
                size_t col = obj.find(':', bp);
                if (col != std::string_view::npos) {
                    size_t q1 = obj.find('"', col + 1);
                    size_t q2 = (q1 != std::string_view::npos) ? obj.find('"', q1 + 1) : std::string_view::npos;
                    if (q1 != std::string_view::npos && q2 != std::string_view::npos) {
                        int id = rank + num_special;
                        if (id >= static_cast<int>(tok_bytes.size())) tok_bytes.resize(id + 1);
                        tok_bytes[id] = b64_decode(obj.substr(q1 + 1, q2 - q1 - 1));
                        ++parsed;
                    }
                }
            }
            cur = oe + 1;
        }
        if (parsed == 0) return false;
        finalize(expected_vocab);
        return true;
    }

    // Helper for unit tests with tiny synthetic vocabularies
    void init_synthetic(const std::vector<std::string>& pieces, int n_special = 3, int eos = 2) {
        num_special = n_special;
        eos_id = eos;
        tok_bytes.assign(n_special + pieces.size(), std::string{});
        for (size_t i = 0; i < pieces.size(); ++i) tok_bytes[n_special + i] = pieces[i];
        finalize(static_cast<int>(tok_bytes.size()));
    }
};

// ---------------------------------------------------------------------------
// Compiled Schema Node Graph
// ---------------------------------------------------------------------------
struct SchemaNode {
    enum Kind {
        ANY,        // any RFC 8259 value
        OBJ,        // object with properties / required / additionalProperties
        ARR,        // array with items / minItems / maxItems
        STR,        // string with optional minLength / maxLength
        INT,        // integer (no fraction, no negative exponent)
        NUM,        // number
        BOOL,       // true | false
        NUL,        // null
        LIT,        // exact canonical JSON literal (for enum/const)
        ALT,        // anyOf / oneOf / multi-type union
    };
    Kind kind = ANY;
    std::vector<int> alts;

    // OBJ
    std::vector<std::pair<std::string, int>> props;
    std::vector<uint8_t> req;
    bool additional_allowed = true;
    int additional_schema = -1; // -1 means ANY when additional_allowed==true

    // ARR
    int items_schema = -1; // -1 means ANY
    int min_items = 0;
    int max_items = -1; // -1 unlimited

    // STR
    int min_len = 0;
    int max_len = -1;

    // LIT (enum/const single JSON literal)
    std::string literal;
};

struct JsonSchemaCompiler {
    std::vector<SchemaNode> nodes;
    const JVal* root_doc = nullptr;
    std::unordered_map<std::string, int> ref_cache;
    std::set<std::string> ref_in_progress;

    int add_node(SchemaNode n) {
        nodes.push_back(std::move(n));
        return static_cast<int>(nodes.size()) - 1;
    }

    const JVal* resolve_ref(const std::string& ref) const {
        if (!root_doc) return nullptr;
        if (ref.rfind("#/$defs/", 0) == 0) {
            const JVal* defs = root_doc->get("$defs");
            return defs ? defs->get(ref.substr(8)) : nullptr;
        }
        if (ref.rfind("#/definitions/", 0) == 0) {
            const JVal* defs = root_doc->get("definitions");
            return defs ? defs->get(ref.substr(14)) : nullptr;
        }
        return nullptr;
    }

    int compile_type_node(const std::string& tname, const JVal& s) {
        if (tname == "object") {
            SchemaNode n;
            n.kind = SchemaNode::OBJ;
            std::set<std::string> req_set;
            if (const JVal* rq = s.get("required")) {
                if (rq->kind == JVal::JArr) {
                    for (const auto& it : rq->arr) {
                        if (it.kind == JVal::JStr) req_set.insert(it.s);
                    }
                }
            }
            if (const JVal* pr = s.get("properties")) {
                if (pr->kind == JVal::JObj) {
                    for (const auto& kv : pr->obj) {
                        int cid = compile(kv.second);
                        if (cid < 0) return -1;
                        n.props.emplace_back(kv.first, cid);
                        n.req.push_back(req_set.count(kv.first) ? 1 : 0);
                        req_set.erase(kv.first);
                    }
                }
            }
            // Any required key not in properties still must be present (if additional allowed)
            if (const JVal* ap = s.get("additionalProperties")) {
                if (ap->kind == JVal::JBool) {
                    n.additional_allowed = ap->b;
                    n.additional_schema = -1;
                } else if (ap->kind == JVal::JObj) {
                    n.additional_allowed = true;
                    n.additional_schema = compile(*ap);
                    if (n.additional_schema < 0) return -1;
                }
            }
            if (!req_set.empty()) {
                if (!n.additional_allowed) return -1; // unsatisfiable schema
                int base_add = (n.additional_schema >= 0) ? n.additional_schema : add_node(SchemaNode{});
                for (const auto& rk : req_set) {
                    n.props.emplace_back(rk, base_add);
                    n.req.push_back(1);
                }
            }
            return add_node(std::move(n));
        }
        if (tname == "array") {
            SchemaNode n;
            n.kind = SchemaNode::ARR;
            if (const JVal* it = s.get("items")) {
                if (it->kind == JVal::JObj || it->kind == JVal::JBool) {
                    n.items_schema = compile(*it);
                    if (n.items_schema < 0) return -1;
                } else {
                    return -1;
                }
            }
            if (const JVal* mi = s.get("minItems")) {
                if (mi->kind == JVal::JNum && mi->n >= 0) n.min_items = static_cast<int>(mi->n);
            }
            if (const JVal* ma = s.get("maxItems")) {
                if (ma->kind == JVal::JNum && ma->n >= 0) n.max_items = static_cast<int>(ma->n);
            }
            if (n.max_items >= 0 && n.min_items > n.max_items) return -1;
            return add_node(std::move(n));
        }
        if (tname == "string") {
            SchemaNode n;
            n.kind = SchemaNode::STR;
            if (const JVal* mi = s.get("minLength")) {
                if (mi->kind == JVal::JNum && mi->n >= 0) n.min_len = static_cast<int>(mi->n);
            }
            if (const JVal* ma = s.get("maxLength")) {
                if (ma->kind == JVal::JNum && ma->n >= 0) n.max_len = static_cast<int>(ma->n);
            }
            if (n.max_len >= 0 && n.min_len > n.max_len) return -1;
            return add_node(std::move(n));
        }
        if (tname == "integer") { SchemaNode n; n.kind = SchemaNode::INT; return add_node(std::move(n)); }
        if (tname == "number")  { SchemaNode n; n.kind = SchemaNode::NUM; return add_node(std::move(n)); }
        if (tname == "boolean") { SchemaNode n; n.kind = SchemaNode::BOOL; return add_node(std::move(n)); }
        if (tname == "null")    { SchemaNode n; n.kind = SchemaNode::NUL; return add_node(std::move(n)); }
        return -1;
    }

    int compile(const JVal& s) {
        if (s.kind == JVal::JBool) {
            if (!s.b) return -1; // `false` schema matches nothing
            return add_node(SchemaNode{});
        }
        if (s.kind != JVal::JObj) return -1;

        if (const JVal* rf = s.get("$ref")) {
            if (rf->kind != JVal::JStr) return -1;
            auto it = ref_cache.find(rf->s);
            if (it != ref_cache.end()) return it->second;
            const JVal* target = resolve_ref(rf->s);
            if (!target) return -1;
            if (ref_in_progress.count(rf->s)) return -1; // cyclic $ref not supported
            ref_in_progress.insert(rf->s);
            int id = compile(*target);
            ref_in_progress.erase(rf->s);
            if (id < 0) return -1;
            ref_cache[rf->s] = id;
            return id;
        }
        if (const JVal* cv = s.get("const")) {
            SchemaNode n;
            n.kind = SchemaNode::LIT;
            n.literal = cv->dump_canonical();
            return add_node(std::move(n));
        }
        if (const JVal* ev = s.get("enum")) {
            if (ev->kind != JVal::JArr || ev->arr.empty()) return -1;
            if (ev->arr.size() == 1) {
                SchemaNode n;
                n.kind = SchemaNode::LIT;
                n.literal = ev->arr[0].dump_canonical();
                return add_node(std::move(n));
            }
            SchemaNode n;
            n.kind = SchemaNode::ALT;
            for (const auto& item : ev->arr) {
                SchemaNode ln;
                ln.kind = SchemaNode::LIT;
                ln.literal = item.dump_canonical();
                n.alts.push_back(add_node(std::move(ln)));
            }
            return add_node(std::move(n));
        }
        for (const char* kw : {"anyOf", "oneOf"}) {
            if (const JVal* ao = s.get(kw)) {
                if (ao->kind != JVal::JArr || ao->arr.empty()) return -1;
                SchemaNode n;
                n.kind = SchemaNode::ALT;
                for (const auto& sub : ao->arr) {
                    int cid = compile(sub);
                    if (cid < 0) return -1;
                    n.alts.push_back(cid);
                }
                return add_node(std::move(n));
            }
        }
        if (const JVal* tp = s.get("type")) {
            if (tp->kind == JVal::JStr) {
                return compile_type_node(tp->s, s);
            }
            if (tp->kind == JVal::JArr) {
                if (tp->arr.empty()) return -1;
                SchemaNode n;
                n.kind = SchemaNode::ALT;
                for (const auto& el : tp->arr) {
                    if (el.kind != JVal::JStr) return -1;
                    int cid = compile_type_node(el.s, s);
                    if (cid < 0) return -1;
                    n.alts.push_back(cid);
                }
                return add_node(std::move(n));
            }
            return -1;
        }
        // Empty or annotation-only object schema -> any JSON value (or object if properties/required set)
        if (s.get("properties") || s.get("required") || s.get("additionalProperties")) {
            return compile_type_node("object", s);
        }
        if (s.get("items") || s.get("minItems") || s.get("maxItems")) {
            return compile_type_node("array", s);
        }
        return add_node(SchemaNode{});
    }
};

// ---------------------------------------------------------------------------
// Byte-level JSON + Schema PDA Constraint
// ---------------------------------------------------------------------------
class JsonConstraint {
public:
    enum FrameKind : uint8_t {
        F_VAL_START = 0, // expect start of value for node_id
        F_OBJ_FIRST,     // after '{' : '}' (if all req met) or '"'
        F_OBJ_NEXT,      // after member value : ',' or '}' (if all req met)
        F_OBJ_KEY_START, // after ',' in obj : '"'
        F_OBJ_KEY_BODY,  // inside key string
        F_OBJ_COLON,     // after key closing '"' : ':'
        F_ARR_FIRST,     // after '[' : ']' (if count>=min) or element
        F_ARR_NEXT,      // after element : ',' or ']' (if count>=min)
        F_STR_BODY,      // inside JSON string
        F_NUM,           // inside JSON number
        F_LIT,           // matching SchemaNode::literal bytes
    };

    struct Frame {
        FrameKind kind = F_VAL_START;
        uint8_t sub = 0;       // substate (num phase, esc phase, utf8 rem, etc.)
        uint8_t num_flags = 0; // bit0=neg, bit1=zero_lead, bit2=has_dot, bit3=has_exp
        uint8_t hex_rem = 0;   // \uXXXX remaining hex digits
        int32_t node = 0;      // SchemaNode index
        int32_t pos = 0;       // literal offset OR string length (chars) OR array count
        uint64_t seen_mask = 0; // bitset for properties[0..63]
        std::string key_buf;   // current object key (raw JSON unescaped for property match)
        std::vector<uint8_t> seen_hi; // overflow for >64 properties
        int32_t child_node = -1; // selected property value schema

        bool seen_get(int idx) const {
            if (idx < 64) return (seen_mask >> idx) & 1ULL;
            int bi = (idx - 64) >> 3;
            return bi < static_cast<int>(seen_hi.size()) && ((seen_hi[bi] >> ((idx - 64) & 7)) & 1);
        }
        void seen_set(int idx) {
            if (idx < 64) { seen_mask |= (1ULL << idx); return; }
            int bi = (idx - 64) >> 3;
            if (bi >= static_cast<int>(seen_hi.size())) seen_hi.resize(bi + 1, 0);
            seen_hi[bi] |= static_cast<uint8_t>(1 << ((idx - 64) & 7));
        }
        bool operator==(const Frame& o) const {
            return kind == o.kind && sub == o.sub && num_flags == o.num_flags &&
                   hex_rem == o.hex_rem && node == o.node && pos == o.pos &&
                   seen_mask == o.seen_mask && child_node == o.child_node &&
                   key_buf == o.key_buf && seen_hi == o.seen_hi;
        }
    };

    struct State {
        std::vector<Frame> st;
        uint8_t ws_run = 0; // consecutive structural whitespace bytes in the current gap
        bool operator==(const State& o) const { return ws_run == o.ws_run && st == o.st; }
    };

private:
    std::shared_ptr<const std::vector<SchemaNode>> nodes_;
    std::vector<State> states_;
    bool enabled_ = false;
    bool in_think_ = false;
    bool done_ = false;
    int think_close_id_ = -1;
    int think_open_id_ = -1; // >= 0 only on token 0 when the reply may still open [THINK]
    int tool_call_id_ = -1;  // >= 0 when response_format + tools (tool_choice="auto"): [TOOL_CALLS] allowed before JSON begins
    bool at_root_ = true;    // true until the first JSON byte is emitted
    int eos_id_ = 2;

    static constexpr int MAX_STATES = 96;
    static constexpr size_t MAX_STACK = 48;
    static constexpr uint8_t MAX_ROOT_WS = 4;  // leading/trailing ws bytes around root JSON value
    static constexpr uint8_t MAX_WS_RUN  = 32; // consecutive structural ws bytes between JSON tokens

    static bool is_ws(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }
    static bool is_hex(unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    const SchemaNode& nd(int id) const { return (*nodes_)[id]; }

    bool all_req_met(const Frame& f) const {
        const auto& n = nd(f.node);
        for (size_t i = 0; i < n.props.size(); ++i) {
            if (n.req[i] && !f.seen_get(static_cast<int>(i))) return false;
        }
        return true;
    }

    // Check if `prefix` can still match any unseen valid key in OBJ node
    bool key_prefix_ok(const Frame& f, const std::string& pfx) const {
        const auto& n = nd(f.node);
        if (n.additional_allowed) return true;
        for (size_t i = 0; i < n.props.size(); ++i) {
            if (f.seen_get(static_cast<int>(i))) continue;
            const auto& k = n.props[i].first;
            if (k.size() >= pfx.size() && k.compare(0, pfx.size(), pfx) == 0) return true;
        }
        return false;
    }

    int key_exact_schema(const Frame& f, const std::string& k) const {
        const auto& n = nd(f.node);
        for (size_t i = 0; i < n.props.size(); ++i) {
            if (n.props[i].first == k && !f.seen_get(static_cast<int>(i))) return static_cast<int>(i);
        }
        return -1;
    }

    void push_unique(std::vector<State>& out, State&& s) const {
        if (out.size() >= MAX_STATES) return;
        for (const auto& e : out) {
            if (e == s) return;
        }
        out.push_back(std::move(s));
    }

    void step_ws(const State& in, uint8_t limit, std::vector<State>& out) const {
        if (in.ws_run >= limit) return;
        State ns = in;
        ns.ws_run += 1;
        push_unique(out, std::move(ns));
    }

    void push_non_ws(std::vector<State>& out, State&& s) const {
        s.ws_run = 0;
        push_unique(out, std::move(s));
    }

    // Close a completed value on top of stack and update parent frame
    static void finish_value(State& s) {
        s.ws_run = 0;
        s.st.pop_back();
        if (s.st.empty()) return;
        Frame& p = s.st.back();
        if (p.kind == F_OBJ_COLON) {
            p.kind = F_OBJ_NEXT;
        } else if (p.kind == F_ARR_FIRST || p.kind == F_ARR_NEXT) {
            p.pos += 1;
            p.kind = F_ARR_NEXT;
        }
    }

    // Step a single byte for F_STR_BODY / F_OBJ_KEY_BODY (sub: 0=normal, 1=after '\', 2=in \uXXXX, 3..5=utf8 rem)
    static bool step_string_byte(Frame& f, unsigned char c, bool& closed, bool allow_len_check, const SchemaNode* sn) {
        closed = false;
        if (f.sub == 2) {
            if (!is_hex(c)) return false;
            if (--f.hex_rem == 0) { f.sub = 0; f.pos += 1; }
            return true;
        }
        if (f.sub == 1) {
            switch (c) {
                case '"': case '\\': case '/': case 'b': case 'f': case 'n': case 'r': case 't':
                    f.sub = 0; f.pos += 1;
                    return !allow_len_check || !sn || sn->max_len < 0 || f.pos <= sn->max_len;
                case 'u':
                    f.sub = 2; f.hex_rem = 4;
                    return !allow_len_check || !sn || sn->max_len < 0 || (f.pos + 1) <= sn->max_len;
                default:
                    return false;
            }
        }
        // Normal
        if (c == '"') {
            if (allow_len_check && sn && f.pos < sn->min_len) return false;
            closed = true;
            return true;
        }
        if (c == '\\') {
            f.sub = 1;
            return !allow_len_check || !sn || sn->max_len < 0 || (f.pos + 1) <= sn->max_len;
        }
        if (c < 0x20) return false;
        if (c < 0x80) {
            f.pos += 1;
            return !allow_len_check || !sn || sn->max_len < 0 || f.pos <= sn->max_len;
        }
        if ((c & 0xE0) == 0xC0) { if (c < 0xC2) return false; f.sub = 10; }
        else if ((c & 0xF0) == 0xE0) { f.sub = 11; }
        else if ((c & 0xF8) == 0xF0 && c <= 0xF4) { f.sub = 12; }
        else return false;
        return !allow_len_check || !sn || sn->max_len < 0 || (f.pos + 1) <= sn->max_len;
    }

    // Feed UTF-8 continuation cleanly using sub=10(1 left), 11(2 left), 12(3 left)
    static bool step_str_char(Frame& f, unsigned char c, bool& closed, bool check_len, const SchemaNode* sn) {
        closed = false;
        if (f.sub >= 10) {
            if ((c & 0xC0) != 0x80) return false;
            if (f.sub == 10) { f.sub = 0; f.pos += 1; }
            else f.sub -= 1;
            return true;
        }
        return step_string_byte(f, c, closed, check_len, sn);
    }

    // JSON number sub-states:
    //   0 = expect '-' or digit
    //   1 = after '-', expect digit
    //   2 = after '0' (cannot take more int digits; may take '.', 'e'/'E', or terminate)
    //   3 = in [1-9][0-9]* digits (may take digit, '.', 'e'/'E', or terminate)
    //   4 = after '.', MUST take digit
    //   5 = in fraction digits (may take digit, 'e'/'E', or terminate)
    //   6 = after 'e'/'E' (may take '+'/'-' or digit)
    //   7 = after exp sign (MUST take digit)
    //   8 = in exp digits (may take digit or terminate)
    static bool num_can_end(uint8_t sub) {
        return sub == 2 || sub == 3 || sub == 5 || sub == 8;
    }

    static bool step_num_byte(Frame& f, unsigned char c, bool is_int) {
        const bool dig = (c >= '0' && c <= '9');
        switch (f.sub) {
            case 0:
                if (c == '-') { f.sub = 1; return true; }
                if (c == '0') { f.sub = 2; return true; }
                if (dig) { f.sub = 3; return true; }
                return false;
            case 1:
                if (c == '0') { f.sub = 2; return true; }
                if (dig) { f.sub = 3; return true; }
                return false;
            case 2:
                if (!is_int && c == '.') { f.sub = 4; return true; }
                if (!is_int && (c == 'e' || c == 'E')) { f.sub = 6; return true; }
                return false;
            case 3:
                if (dig) return true;
                if (!is_int && c == '.') { f.sub = 4; return true; }
                if (!is_int && (c == 'e' || c == 'E')) { f.sub = 6; return true; }
                return false;
            case 4:
                if (dig) { f.sub = 5; return true; }
                return false;
            case 5:
                if (dig) return true;
                if (c == 'e' || c == 'E') { f.sub = 6; return true; }
                return false;
            case 6:
                if (c == '+' || c == '-') { f.sub = 7; return true; }
                if (dig) { f.sub = 8; return true; }
                return false;
            case 7:
                if (dig) { f.sub = 8; return true; }
                return false;
            case 8:
                return dig;
            default:
                return false;
        }
    }

    void step_one_state(const State& in, unsigned char c, std::vector<State>& out, int depth = 0) const {
        if (depth > 24 || out.size() >= MAX_STATES) return;
        if (in.st.empty()) {
            // Root value completed: only bounded trailing whitespace allowed within the closing token
            if (is_ws(c)) step_ws(in, MAX_ROOT_WS, out);
            return;
        }
        const Frame& top = in.st.back();
        if (top.kind == F_VAL_START) {
            if (is_ws(c)) {
                step_ws(in, in.st.size() == 1 ? MAX_ROOT_WS : MAX_WS_RUN, out);
                return;
            }
            const SchemaNode& n = nd(top.node);
            if (n.kind == SchemaNode::ALT) {
                for (int alt : n.alts) {
                    State ns = in;
                    ns.ws_run = 0;
                    ns.st.back().node = alt;
                    step_one_state(ns, c, out, depth + 1);
                }
                return;
            }
            if (n.kind == SchemaNode::ANY) {
                if (c == '{') {
                    if (in.st.size() >= MAX_STACK) return;
                    State ns = in;
                    ns.st.back().kind = F_OBJ_FIRST;
                    push_non_ws(out, std::move(ns));
                } else if (c == '[') {
                    if (in.st.size() >= MAX_STACK) return;
                    State ns = in;
                    ns.st.back().kind = F_ARR_FIRST;
                    ns.st.back().pos = 0;
                    push_non_ws(out, std::move(ns));
                } else if (c == '"') {
                    State ns = in;
                    ns.st.back().kind = F_STR_BODY;
                    ns.st.back().sub = 0;
                    ns.st.back().pos = 0;
                    push_non_ws(out, std::move(ns));
                } else if (c == 't' || c == 'f' || c == 'n') {
                    State ns = in;
                    ns.st.back().kind = F_LIT;
                    ns.st.back().pos = 1;
                    ns.st.back().sub = (c == 't') ? 1 : ((c == 'f') ? 2 : 3); // builtin literal code
                    push_non_ws(out, std::move(ns));
                } else if (c == '-' || (c >= '0' && c <= '9')) {
                    State ns = in;
                    ns.st.back().kind = F_NUM;
                    ns.st.back().sub = 0;
                    ns.st.back().num_flags = 0; // any number
                    if (step_num_byte(ns.st.back(), c, false)) push_non_ws(out, std::move(ns));
                }
                return;
            }
            if (n.kind == SchemaNode::OBJ && c == '{') {
                if (in.st.size() >= MAX_STACK) return;
                State ns = in;
                ns.st.back().kind = F_OBJ_FIRST;
                push_non_ws(out, std::move(ns));
            } else if (n.kind == SchemaNode::ARR && c == '[') {
                if (in.st.size() >= MAX_STACK) return;
                State ns = in;
                ns.st.back().kind = F_ARR_FIRST;
                ns.st.back().pos = 0;
                push_non_ws(out, std::move(ns));
            } else if (n.kind == SchemaNode::STR && c == '"') {
                State ns = in;
                ns.st.back().kind = F_STR_BODY;
                ns.st.back().sub = 0;
                ns.st.back().pos = 0;
                push_non_ws(out, std::move(ns));
            } else if ((n.kind == SchemaNode::INT || n.kind == SchemaNode::NUM) &&
                       (c == '-' || (c >= '0' && c <= '9'))) {
                State ns = in;
                ns.st.back().kind = F_NUM;
                ns.st.back().sub = 0;
                ns.st.back().num_flags = (n.kind == SchemaNode::INT) ? 1 : 0;
                if (step_num_byte(ns.st.back(), c, n.kind == SchemaNode::INT)) push_non_ws(out, std::move(ns));
            } else if (n.kind == SchemaNode::BOOL && (c == 't' || c == 'f')) {
                State ns = in;
                ns.st.back().kind = F_LIT;
                ns.st.back().pos = 1;
                ns.st.back().sub = (c == 't') ? 1 : 2;
                push_non_ws(out, std::move(ns));
            } else if (n.kind == SchemaNode::NUL && c == 'n') {
                State ns = in;
                ns.st.back().kind = F_LIT;
                ns.st.back().pos = 1;
                ns.st.back().sub = 3;
                push_non_ws(out, std::move(ns));
            } else if (n.kind == SchemaNode::LIT) {
                if (!n.literal.empty() && static_cast<unsigned char>(n.literal[0]) == c) {
                    State ns = in;
                    ns.st.back().kind = F_LIT;
                    ns.st.back().sub = 0;
                    ns.st.back().pos = 1;
                    if (n.literal.size() == 1) finish_value(ns);
                    push_non_ws(out, std::move(ns));
                }
            }
            return;
        }
        if (top.kind == F_LIT) {
            const char* lit = nullptr;
            size_t llen = 0;
            if (top.sub == 1) { lit = "true"; llen = 4; }
            else if (top.sub == 2) { lit = "false"; llen = 5; }
            else if (top.sub == 3) { lit = "null"; llen = 4; }
            else { lit = nd(top.node).literal.c_str(); llen = nd(top.node).literal.size(); }
            if (top.pos < static_cast<int>(llen) && static_cast<unsigned char>(lit[top.pos]) == c) {
                State ns = in;
                ns.st.back().pos += 1;
                if (ns.st.back().pos == static_cast<int>(llen)) finish_value(ns);
                push_non_ws(out, std::move(ns));
            }
            return;
        }
        if (top.kind == F_STR_BODY) {
            State ns = in;
            bool closed = false;
            const SchemaNode* sn = (nd(top.node).kind == SchemaNode::STR) ? &nd(top.node) : nullptr;
            if (!step_str_char(ns.st.back(), c, closed, sn != nullptr, sn)) return;
            if (closed) finish_value(ns);
            push_non_ws(out, std::move(ns));
            return;
        }
        if (top.kind == F_NUM) {
            const bool is_int = (top.num_flags & 1) != 0;
            State ns = in;
            if (step_num_byte(ns.st.back(), c, is_int)) {
                push_non_ws(out, std::move(ns));
                return;
            }
            if (num_can_end(top.sub)) {
                State fin = in;
                finish_value(fin);
                step_one_state(fin, c, out, depth + 1);
            }
            return;
        }
        if (top.kind == F_OBJ_FIRST) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            if (c == '}' && all_req_met(top)) {
                State ns = in;
                finish_value(ns);
                push_non_ws(out, std::move(ns));
            } else if (c == '"') {
                const auto& n = nd(top.node);
                bool has_unseen_prop = false;
                for (size_t i = 0; i < n.props.size(); ++i) {
                    if (!top.seen_get(static_cast<int>(i))) { has_unseen_prop = true; break; }
                }
                if (has_unseen_prop || n.additional_allowed) {
                    State ns = in;
                    ns.st.back().kind = F_OBJ_KEY_BODY;
                    ns.st.back().sub = 0;
                    ns.st.back().pos = 0;
                    ns.st.back().key_buf.clear();
                    push_non_ws(out, std::move(ns));
                }
            }
            return;
        }
        if (top.kind == F_OBJ_KEY_START) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            if (c == '"') {
                State ns = in;
                ns.st.back().kind = F_OBJ_KEY_BODY;
                ns.st.back().sub = 0;
                ns.st.back().pos = 0;
                ns.st.back().key_buf.clear();
                push_non_ws(out, std::move(ns));
            }
            return;
        }
        if (top.kind == F_OBJ_KEY_BODY) {
            State ns = in;
            bool closed = false;
            if (!step_str_char(ns.st.back(), c, closed, false, nullptr)) return;
            if (closed) {
                int pi = key_exact_schema(top, top.key_buf);
                if (pi >= 0) {
                    ns.st.back().seen_set(pi);
                    ns.st.back().child_node = nd(top.node).props[pi].second;
                    ns.st.back().kind = F_OBJ_COLON;
                    ns.st.back().key_buf.clear();
                    push_non_ws(out, std::move(ns));
                } else {
                    const auto& n = nd(top.node);
                    bool already_prop = false;
                    for (size_t i = 0; i < n.props.size(); ++i) {
                        if (n.props[i].first == top.key_buf) { already_prop = true; break; }
                    }
                    if (!already_prop && n.additional_allowed) {
                        ns.st.back().child_node = (n.additional_schema >= 0) ? n.additional_schema : -1;
                        ns.st.back().kind = F_OBJ_COLON;
                        ns.st.back().key_buf.clear();
                        push_non_ws(out, std::move(ns));
                    }
                }
            } else {
                // Always track unescaped key bytes (incl. escaped chars) so bogus \n / \" never bypass prefix pruning!
                if (top.sub == 0 && c != '\\') {
                    ns.st.back().key_buf.push_back(static_cast<char>(c));
                    if (!key_prefix_ok(ns.st.back(), ns.st.back().key_buf)) return;
                } else if (top.sub == 1 && ns.st.back().sub == 0) {
                    char dec = c;
                    switch (c) {
                        case 'n': dec = '\n'; break;
                        case 'r': dec = '\r'; break;
                        case 't': dec = '\t'; break;
                        case 'b': dec = '\b'; break;
                        case 'f': dec = '\f'; break;
                        default:  dec = static_cast<char>(c); break;
                    }
                    ns.st.back().key_buf.push_back(dec);
                    if (!key_prefix_ok(ns.st.back(), ns.st.back().key_buf)) return;
                } else if (c == '\\' && !nd(top.node).additional_allowed) {
                    // Reject backslash in strict keys unless some remaining property actually needs that escape/control char
                    bool need_esc = false;
                    const auto& n = nd(top.node);
                    for (size_t i = 0; i < n.props.size(); ++i) {
                        if (top.seen_get(static_cast<int>(i))) continue;
                        const auto& k = n.props[i].first;
                        if (k.size() > top.key_buf.size() && k.compare(0, top.key_buf.size(), top.key_buf) == 0) {
                            unsigned char nc = static_cast<unsigned char>(k[top.key_buf.size()]);
                            if (nc < 0x20 || nc == '"' || nc == '\\') { need_esc = true; break; }
                        }
                    }
                    if (!need_esc) return;
                }
                push_non_ws(out, std::move(ns));
            }
            return;
        }
        if (top.kind == F_OBJ_COLON) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            if (c == ':') {
                State ns = in;
                int vnode = top.child_node;
                if (vnode < 0) {
                    // Find ANY node (we lazily map -1 -> node 0 only if ANY, else scan)
                    for (size_t i = 0; i < nodes_->size(); ++i) {
                        if ((*nodes_)[i].kind == SchemaNode::ANY) { vnode = static_cast<int>(i); break; }
                    }
                    if (vnode < 0) return;
                }
                Frame vf;
                vf.kind = F_VAL_START;
                vf.node = vnode;
                ns.st.push_back(std::move(vf));
                push_non_ws(out, std::move(ns));
            }
            return;
        }
        if (top.kind == F_OBJ_NEXT) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            if (c == '}' && all_req_met(top)) {
                State ns = in;
                finish_value(ns);
                push_non_ws(out, std::move(ns));
            } else if (c == ',') {
                const auto& n = nd(top.node);
                bool more = n.additional_allowed;
                if (!more) {
                    for (size_t i = 0; i < n.props.size(); ++i) {
                        if (!top.seen_get(static_cast<int>(i))) { more = true; break; }
                    }
                }
                if (more) {
                    State ns = in;
                    ns.st.back().kind = F_OBJ_KEY_START;
                    push_non_ws(out, std::move(ns));
                }
            }
            return;
        }
        if (top.kind == F_ARR_FIRST) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            const auto& n = nd(top.node);
            if (c == ']' && n.min_items <= 0) {
                State ns = in;
                finish_value(ns);
                push_non_ws(out, std::move(ns));
                return;
            }
            if (n.max_items < 0 || top.pos < n.max_items) {
                int enode = n.items_schema;
                if (enode < 0) {
                    for (size_t i = 0; i < nodes_->size(); ++i) {
                        if ((*nodes_)[i].kind == SchemaNode::ANY) { enode = static_cast<int>(i); break; }
                    }
                }
                if (enode >= 0 && in.st.size() < MAX_STACK) {
                    State ns = in;
                    ns.ws_run = 0;
                    Frame ef;
                    ef.kind = F_VAL_START;
                    ef.node = enode;
                    ns.st.push_back(std::move(ef));
                    step_one_state(ns, c, out, depth + 1);
                }
            }
            return;
        }
        if (top.kind == F_ARR_NEXT) {
            if (is_ws(c)) { step_ws(in, MAX_WS_RUN, out); return; }
            const auto& n = nd(top.node);
            if (c == ']' && top.pos >= n.min_items) {
                State ns = in;
                finish_value(ns);
                push_non_ws(out, std::move(ns));
            } else if (c == ',' && (n.max_items < 0 || top.pos < n.max_items)) {
                int enode = n.items_schema;
                if (enode < 0) {
                    for (size_t i = 0; i < nodes_->size(); ++i) {
                        if ((*nodes_)[i].kind == SchemaNode::ANY) { enode = static_cast<int>(i); break; }
                    }
                }
                if (enode >= 0 && in.st.size() < MAX_STACK) {
                    State ns = in;
                    Frame ef;
                    ef.kind = F_VAL_START;
                    ef.node = enode;
                    ns.st.push_back(std::move(ef));
                    push_non_ws(out, std::move(ns));
                }
            }
            return;
        }
    }

    std::vector<State> feed_bytes(const std::vector<State>& cur, const std::string& bytes) const {
        std::vector<State> a = cur, b;
        for (unsigned char c : bytes) {
            b.clear();
            for (const auto& s : a) step_one_state(s, c, b);
            if (b.empty()) return {};
            a.swap(b);
        }
        return a;
    }

    bool can_eos(const std::vector<State>& sts) const {
        for (const auto& s : sts) {
            if (s.st.empty()) return true;
            if (s.st.size() == 1 && s.st[0].kind == F_NUM && num_can_end(s.st[0].sub)) return true;
        }
        return false;
    }

    bool all_states_empty() const {
        if (states_.empty()) return false;
        for (const auto& s : states_) {
            if (!s.st.empty()) return false;
        }
        return true;
    }

    bool all_free_string_unbounded() const {
        if (states_.empty()) return false;
        for (const auto& s : states_) {
            if (s.st.empty()) return false;
            const auto& f = s.st.back();
            if (f.kind != F_STR_BODY || f.sub != 0) return false;
            const SchemaNode& n = nd(f.node);
            if (n.kind == SchemaNode::STR && n.max_len >= 0) return false;
        }
        return true;
    }

public:
    bool init(std::string_view schema_json, bool in_think, int think_close_id, int eos_id = 2,
              int think_open_id = -1, int tool_call_id = -1) {
        JVal doc;
        if (!JParser::parse(schema_json, doc)) return false;
        JsonSchemaCompiler comp;
        comp.root_doc = &doc;
        int root = comp.compile(doc);
        if (root < 0) return false;
        // Guarantee an ANY node exists for untyped additionalProperties/items
        bool has_any = false;
        for (const auto& n : comp.nodes) if (n.kind == SchemaNode::ANY) { has_any = true; break; }
        if (!has_any) comp.add_node(SchemaNode{});

        nodes_ = std::make_shared<std::vector<SchemaNode>>(std::move(comp.nodes));
        states_.clear();
        State s0;
        Frame f0;
        f0.kind = F_VAL_START;
        f0.node = root;
        s0.st.push_back(std::move(f0));
        states_.push_back(std::move(s0));
        enabled_ = true;
        in_think_ = in_think && think_close_id >= 0;
        done_ = false;
        think_close_id_ = think_close_id;
        think_open_id_ = (!in_think_ && think_close_id >= 0 && think_open_id >= 0 &&
                          think_open_id != think_close_id)
                             ? think_open_id
                             : -1;
        tool_call_id_ = tool_call_id;
        at_root_ = true;
        eos_id_ = eos_id;
        return true;
    }

    bool enabled() const { return enabled_; }
    bool constraining() const { return enabled_ && !in_think_ && !done_; }
    bool is_complete() const { return enabled_ && !in_think_ && can_eos(states_); }

    // Fill packed uint32_t bitset of size ceil(vocab.vocab_size / 32)
    void fill_allowed_bitset(const JsonVocab& vocab, std::vector<uint32_t>& bits) const {
        const size_t words = (static_cast<size_t>(vocab.vocab_size) + 31) / 32;
        bits.assign(words, 0u);
        auto set_bit = [&](int id) {
            if (id >= 0 && id < vocab.vocab_size) bits[id >> 5] |= (1u << (id & 31));
        };
        if (!constraining()) {
            std::fill(bits.begin(), bits.end(), 0xFFFFFFFFu);
            return;
        }
        // Once the root JSON value is strictly closed (every state finished), stop immediately on eos_id
        // rather than allowing arbitrary trailing whitespace that can loop at high temperature.
        if (all_states_empty()) {
            set_bit(eos_id_);
            return;
        }
        bool any_set = false;
        if (think_open_id_ >= 0 && think_open_id_ < vocab.vocab_size) {
            set_bit(think_open_id_);
            any_set = true;
        }
        if (at_root_ && tool_call_id_ >= 0 && tool_call_id_ < vocab.vocab_size) {
            set_bit(tool_call_id_);
            any_set = true;
        }
        if (can_eos(states_)) {
            set_bit(eos_id_);
            any_set = true;
        }
        // Fast path: unbounded free JSON string body (no maxLength)
        if (all_free_string_unbounded()) {
            for (int id : vocab.free_str_ids) { set_bit(id); any_set = true; }
            for (int c : {'"', '\\'}) {
                for (int id : vocab.by_first_byte[static_cast<unsigned char>(c)]) {
                    if (!feed_bytes(states_, vocab.tok_bytes[id]).empty()) {
                        set_bit(id); any_set = true;
                    }
                }
            }
            for (int id : vocab.mixed_str_ids) {
                if (!feed_bytes(states_, vocab.tok_bytes[id]).empty()) {
                    set_bit(id); any_set = true;
                }
            }
            if (!any_set) set_bit(eos_id_);
            return;
        }
        // Probe which first bytes have at least one valid transition
        for (int b = 0; b < 256; ++b) {
            if (vocab.by_first_byte[b].empty()) continue;
            std::vector<State> next1;
            for (const auto& s : states_) step_one_state(s, static_cast<unsigned char>(b), next1);
            if (next1.empty()) continue;
            for (int id : vocab.by_first_byte[b]) {
                const auto& tok = vocab.tok_bytes[id];
                if (tok.size() == 1) {
                    set_bit(id); any_set = true;
                } else {
                    std::vector<State> a = next1, tmp;
                    bool ok = true;
                    for (size_t i = 1; i < tok.size(); ++i) {
                        tmp.clear();
                        for (const auto& s : a) step_one_state(s, static_cast<unsigned char>(tok[i]), tmp);
                        if (tmp.empty()) { ok = false; break; }
                        a.swap(tmp);
                    }
                    if (ok) { set_bit(id); any_set = true; }
                }
            }
        }
        if (!any_set) set_bit(eos_id_);
    }

    bool advance(const JsonVocab& vocab, int tok) {
        if (!enabled_ || done_) return true;
        if (in_think_) {
            if (tok == think_close_id_) in_think_ = false;
            return true;
        }
        const int may_open = think_open_id_;
        think_open_id_ = -1;
        if (may_open >= 0 && tok == may_open) {
            in_think_ = true;
            return true;
        }
        if (at_root_ && tool_call_id_ >= 0 && tok == tool_call_id_) {
            done_ = true;
            return true;
        }
        if (tok == eos_id_) {
            done_ = true;
            return true;
        }
        if (tok < 0 || tok >= vocab.vocab_size || vocab.tok_has_special[tok]) return false;
        const std::string& bytes = vocab.tok_bytes[tok];
        auto next = feed_bytes(states_, bytes);
        if (next.empty()) return false;
        if (at_root_) {
            for (unsigned char c : bytes) {
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    at_root_ = false;
                    break;
                }
            }
        }
        states_ = std::move(next);
        return true;
    }
};

// Return the optional first-token [THINK] id for a structured-output request.
// When thinking is enabled on a fresh turn, Tekken v15 prompts end at [/INST] and the model
// emits [THINK] itself; when thinking is disabled or closed, the prompt already ends with [/THINK].
inline int json_constraint_think_open_id(const std::vector<int>& prompt_ids,
                                         const std::vector<int>& think_ids,
                                         bool in_think_req) {
    if (in_think_req || think_ids.size() != 2 || prompt_ids.empty()) return -1;
    const int open_id = think_ids[0];
    const int close_id = think_ids[1];
    if (open_id < 0 || close_id < 0 || open_id == close_id) return -1;
    return (prompt_ids.back() != close_id) ? open_id : -1;
}

} // namespace nc
