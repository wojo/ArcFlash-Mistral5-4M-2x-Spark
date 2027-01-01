#include "nc_json_constraint.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static bool bit_is_set(const std::vector<uint32_t>& bits, int id) {
    return ((bits[id >> 5] >> (id & 31)) & 1u) != 0u;
}

static void check_sequence(nc::JsonConstraint& jc, const nc::JsonVocab& v, const std::vector<int>& seq, bool expect_complete = true) {
    std::vector<uint32_t> bits;
    for (int tok : seq) {
        jc.fill_allowed_bitset(v, bits);
        if (!bit_is_set(bits, tok)) {
            std::fprintf(stderr, "Token %d (%s) unexpectedly disallowed!\n",
                         tok, tok < v.vocab_size ? v.tok_bytes[tok].c_str() : "?");
            std::abort();
        }
        assert(jc.advance(v, tok));
    }
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, v.eos_id) == expect_complete);
}

static void test_json_object_synthetic() {
    nc::JsonVocab v;
    v.init_synthetic({"{", "}", "[", "]", ":", ",", "\"", "a", "b", "1", "0", " ", "true", "null", "hello", "\\n"}, 4, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    nc::JsonConstraint jc;
    assert(jc.init(R"({"type":"object"})", false, 3, 2));
    // Must not allow EOS or non-'{' at start
    std::vector<uint32_t> bits;
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, 2));
    assert(bit_is_set(bits, tok("{")));
    assert(!bit_is_set(bits, tok("[")));
    assert(!bit_is_set(bits, tok("hello")));
    // Valid nested object
    check_sequence(jc, v, {
        tok("{"), tok("\""), tok("a"), tok("\""), tok(":"), tok("1"), tok("0"),
        tok(","), tok("\""), tok("b"), tok("\""), tok(":"), tok("["),
        tok("true"), tok(","), tok("null"), tok(","), tok("\""), tok("hello"), tok("\\n"), tok("\""),
        tok("]"), tok("}"),
    }, true);
}

static void test_json_schema_synthetic() {
    nc::JsonVocab v;
    v.init_synthetic({"{", "}", "[", "]", ":", ",", "\"", "name", "age", "ok", "cat", "dog", "1", "2", " ", "true", "null", "bad", "x"}, 4, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };

    const char* schema = R"({
      "type": "object",
      "$defs": { "pet": { "enum": ["cat", "dog"] } },
      "properties": {
        "name": { "type": "string", "minLength": 1 },
        "age":  { "type": "integer" },
        "ok":   { "type": ["boolean", "null"] },
        "pet":  { "$ref": "#/$defs/pet" }
      },
      "required": ["name", "age"],
      "additionalProperties": false
    })";
    nc::JsonConstraint jc;
    assert(jc.init(schema, true, 3, 2)); // starts in_think=true!

    // While in_think, all tokens allowed
    std::vector<uint32_t> bits;
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("bad")));
    assert(jc.advance(v, tok("bad")));
    assert(jc.constraining() == false);
    assert(jc.advance(v, 3)); // [/THINK]
    assert(jc.constraining() == true);

    // Must open object and cannot close early before required keys
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("{")));
    assert(!bit_is_set(bits, tok("bad")));
    assert(jc.advance(v, tok("{")));
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, tok("}")));

    check_sequence(jc, v, {
        tok("\""), tok("name"), tok("\""), tok(":"), tok("\""), tok("x"), tok("\""),
        tok(","), tok("\""), tok("age"), tok("\""), tok(":"), tok("1"), tok("2"),
        tok("}")
    }, true);

    // Once root JSON is closed, ONLY EOS is allowed (no trailing whitespace loops at T=1.0)
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, v.eos_id));
    assert(!bit_is_set(bits, tok(" ")));

    // Strict key must reject bogus '\n' escape when no property contains '\n'
    {
        nc::JsonVocab ve;
        ve.init_synthetic({"{", "}", ":", ",", "\"", "note", "n", "\\n", "\\\"", "null"}, 4, 2);
        auto te = [&](const std::string& p) {
            for (int i = ve.num_special; i < ve.vocab_size; ++i)
                if (ve.tok_bytes[i] == p) return i;
            std::abort();
        };
        nc::JsonConstraint je;
        assert(je.init(R"({"type":"object","properties":{"note":{"type":["string","null"]}},"required":["note"],"additionalProperties":false})", false, 3, 2));
        assert(je.advance(ve, te("{")));
        assert(je.advance(ve, te("\"")));
        assert(je.advance(ve, te("n")));
        std::vector<uint32_t> eb;
        je.fill_allowed_bitset(ve, eb);
        assert(!bit_is_set(eb, te("\\n")));
        assert(!bit_is_set(eb, te("\\\"")));
    }

    // Unsatisfiable / invalid schemas rejected
    nc::JsonConstraint bad;
    assert(!bad.init(R"({"type":"string","enum":[]})", false, 3, 2));
    assert(!bad.init(R"({"type":"bogus"})", false, 3, 2));
    assert(!bad.init(R"({"type":"object","required":["missing"],"additionalProperties":false})", false, 3, 2));
    assert(!bad.init("not json", false, 3, 2));
}

static void test_real_tekken_if_present() {
    const char* path = "/home/zurih/models/hf/NemoChonk-Nano-95B-A7B-Preview-Derisked/tekken.json";
    std::ifstream chk(path);
    if (!chk) {
        std::printf("SKIP real tekken.json test (not found)\n");
        return;
    }
    nc::JsonVocab v;
    auto t0 = std::chrono::steady_clock::now();
    assert(v.load_tekken_json(path, 262144));
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    nc::JsonConstraint jc;
    const char* schema = R"({"type":"object","properties":{"answer":{"type":"integer"},"note":{"type":"string"}},"required":["answer"],"additionalProperties":false})";
    assert(jc.init(schema, false, 3, 2));
    std::vector<uint32_t> bits;
    auto s0 = std::chrono::steady_clock::now();
    jc.fill_allowed_bitset(v, bits);
    auto s1 = std::chrono::steady_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    assert(!bit_is_set(bits, 2)); // cannot stop before JSON
    int allowed = 0;
    for (uint32_t w : bits) allowed += __builtin_popcount(w);
    assert(allowed > 0 && allowed < 200000);
    auto find_tok = [&](const std::string& w) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == w) return i;
        return -1;
    };
    int nonempty = 0;
    for (int i = v.num_special; i < v.vocab_size; ++i)
        if (!v.tok_bytes[i].empty()) ++nonempty;
    assert(nonempty == 261144);
    for (const char* w : {"France", "Paris", " Tokyo", "priority", "city", "tags", "note", "}", "{"}) {
        assert(find_tok(w) >= v.num_special);
    }
    // Verify free-string step speed & that normal word tokens ("France", "Paris") are allowed
    assert(jc.advance(v, find_tok("{")));
    assert(jc.advance(v, find_tok("\"")));
    assert(jc.advance(v, find_tok("note")));
    assert(jc.advance(v, find_tok("\"")));
    assert(jc.advance(v, find_tok(":")));
    assert(jc.advance(v, find_tok("\"")));
    auto f0 = std::chrono::steady_clock::now();
    jc.fill_allowed_bitset(v, bits);
    auto f1 = std::chrono::steady_clock::now();
    double free_ms = std::chrono::duration<double, std::milli>(f1 - f0).count();
    assert(bit_is_set(bits, find_tok("France")));
    assert(bit_is_set(bits, find_tok("Paris")));
    std::printf("test_json_constraint: real tekken loaded %d/%d tokens in %.1f ms, start=%.2f ms (allowed=%d), free_str=%.2f ms\n",
                nonempty, 261144, load_ms, step_ms, allowed, free_ms);
}

static void test_think_open_once() {
    constexpr int EOS = 2, THINK = 4, END_THINK = 5;
    nc::JsonVocab v;
    v.init_synthetic(
        {"{", "}", "[", "]", ":", ",", "\"", "ticket", "answer", "1", "2", "x", " ", "\n", "bad"},
        6, EOS);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    const char* schema = R"({
      "type": "object",
      "properties": {
        "ticket": { "type": "string" },
        "answer": { "type": "array", "items": { "type": "integer" } }
      },
      "required": ["ticket", "answer"],
      "additionalProperties": false
    })";

    // Thinking ON: [THINK] is allowed on token 0, thinking runs unconstrained until [/THINK],
    // and [THINK] cannot be reopened afterward.
    {
        nc::JsonConstraint jc;
        assert(jc.init(schema, false, END_THINK, EOS, THINK));
        std::vector<uint32_t> bits;
        jc.fill_allowed_bitset(v, bits);
        assert(bit_is_set(bits, THINK));
        assert(bit_is_set(bits, tok("{")));
        assert(!bit_is_set(bits, tok("bad")));
        assert(!bit_is_set(bits, EOS));

        assert(jc.advance(v, THINK));
        assert(!jc.constraining());
        jc.fill_allowed_bitset(v, bits);
        assert(bit_is_set(bits, tok("bad")));
        assert(jc.advance(v, tok("bad")));
        for (int i = 0; i < 6; ++i) assert(jc.advance(v, tok("\n"))); // whitespace inside [THINK] is unconstrained
        assert(jc.advance(v, END_THINK));
        assert(jc.constraining());

        jc.fill_allowed_bitset(v, bits);
        assert(!bit_is_set(bits, THINK));
        assert(bit_is_set(bits, tok("{")));
        assert(bit_is_set(bits, tok("\n")));
        assert(!bit_is_set(bits, tok("bad")));

        // Leading whitespace after [/THINK] is still bounded (4 bytes max, then '{' forced).
        for (int i = 0; i < 4; ++i) assert(jc.advance(v, tok("\n")));
        jc.fill_allowed_bitset(v, bits);
        assert(!bit_is_set(bits, tok("\n")));
        assert(!bit_is_set(bits, tok(" ")));
        assert(bit_is_set(bits, tok("{")));

        check_sequence(jc, v, {
            tok("{"),
            tok("\""), tok("ticket"), tok("\""), tok(":"), tok("\""), tok("x"), tok("\""), tok(","),
            tok("\""), tok("answer"), tok("\""), tok(":"), tok("["), tok("1"), tok(","), tok("2"), tok("]"),
            tok("}")
        }, true);
    }

    // Thinking ON, but the model starts JSON directly on token 0: [THINK] cannot open mid-JSON.
    {
        nc::JsonConstraint jc;
        assert(jc.init(schema, false, END_THINK, EOS, THINK));
        assert(jc.advance(v, tok("{")));
        std::vector<uint32_t> bits;
        jc.fill_allowed_bitset(v, bits);
        assert(!bit_is_set(bits, THINK));
        assert(bit_is_set(bits, tok("\"")));
    }

    // Thinking OFF (think_open_id=-1): [THINK] is forbidden even on token 0.
    {
        nc::JsonConstraint jc;
        assert(jc.init(schema, false, END_THINK, EOS, -1));
        std::vector<uint32_t> bits;
        jc.fill_allowed_bitset(v, bits);
        assert(!bit_is_set(bits, THINK));
        assert(bit_is_set(bits, tok("{")));
    }

    // Continued reply inside an open think block: unconstrained until [/THINK], then [THINK] forbidden.
    {
        nc::JsonConstraint jc;
        assert(jc.init(schema, true, END_THINK, EOS, THINK));
        assert(!jc.constraining());
        assert(jc.advance(v, tok("bad")));
        assert(jc.advance(v, END_THINK));
        assert(jc.constraining());
        std::vector<uint32_t> bits;
        jc.fill_allowed_bitset(v, bits);
        assert(!bit_is_set(bits, THINK));
        assert(bit_is_set(bits, tok("{")));
    }

    // Daemon helper: allow [THINK] on token 0 only when thinking is enabled and not already closed.
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4}, {34, 35}, false) == 34);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4, 34, 35}, {34, 35}, false) == -1);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4, 34, 100}, {34, 35}, true) == -1);
    assert(nc::json_constraint_think_open_id({}, {34, 35}, false) == -1);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4}, {}, false) == -1);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4}, {34}, false) == -1);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4}, {-1, 35}, false) == -1);
    assert(nc::json_constraint_think_open_id({1, 3, 42, 4}, {34, 34}, false) == -1);
}

static void test_whitespace_cap() {
    nc::JsonVocab v;
    v.init_synthetic(
        {"{", "}", ":", ",", "\"", "a", "b", "1", " ", "\n", "\r", "\r\n", "        ", "}\n", "}\n\n\n\n\n"},
        4, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    const char* schema = R"({
      "type": "object",
      "properties": { "a": { "type": "integer" }, "b": { "type": "string" } },
      "required": ["a", "b"],
      "additionalProperties": false
    })";

    nc::JsonConstraint jc;
    assert(jc.init(schema, false, 3, 2));
    std::vector<uint32_t> bits;

    // Leading whitespace before root '{' is capped at 4 bytes (multi-space token >4 bytes rejected immediately).
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok(" ")));
    assert(bit_is_set(bits, tok("\r\n")));
    assert(!bit_is_set(bits, tok("        ")));
    assert(jc.advance(v, tok(" ")));
    assert(jc.advance(v, tok("\r")));
    assert(jc.advance(v, tok("\n")));
    assert(jc.advance(v, tok(" ")));
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, tok(" ")));
    assert(!bit_is_set(bits, tok("\n")));
    assert(!bit_is_set(bits, tok("\r")));
    assert(!bit_is_set(bits, tok("\r\n")));
    assert(bit_is_set(bits, tok("{")));

    // Inter-token structural whitespace inside JSON is capped at 32 bytes (enough for pretty indentation).
    assert(jc.advance(v, tok("{")));
    for (int i = 0; i < 4; ++i) {
        jc.fill_allowed_bitset(v, bits);
        assert(bit_is_set(bits, tok("        ")));
        assert(jc.advance(v, tok("        ")));
    }
    jc.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, tok(" ")));
    assert(!bit_is_set(bits, tok("\n")));
    assert(!bit_is_set(bits, tok("        ")));
    assert(bit_is_set(bits, tok("\"")));

    // Non-whitespace structural tokens reset the whitespace counter.
    check_sequence(jc, v, {tok("\""), tok("a"), tok("\""), tok(":")}, false);
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok(" ")));
    assert(bit_is_set(bits, tok("        ")));

    // Whitespace inside JSON string values remains unbounded (>32 bytes allowed).
    check_sequence(jc, v, {tok(" "), tok("1"), tok(","), tok("\""), tok("b"), tok("\""), tok(":"), tok("\"")}, false);
    for (int i = 0; i < 6; ++i) {
        jc.fill_allowed_bitset(v, bits);
        assert(bit_is_set(bits, tok("        ")));
        assert(jc.advance(v, tok("        ")));
    }
    assert(jc.advance(v, tok("\"")));

    // Closing token with short trailing whitespace is allowed; excessive trailing whitespace is rejected.
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("}\n")));
    assert(!bit_is_set(bits, tok("}\n\n\n\n\n")));
    assert(jc.advance(v, tok("}\n")));
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, v.eos_id));
    assert(!bit_is_set(bits, tok(" ")));
    assert(!bit_is_set(bits, tok("\n")));
}

static void test_tool_call_escape() {
    constexpr int THINK_OPEN = 4;
    constexpr int THINK_CLOSE = 3;
    constexpr int TOOL_CALLS = 5;
    nc::JsonVocab v;
    v.init_synthetic({"{", "}", "\"", ":", "a", "1", "foo", "bar", "\n"}, 6, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    std::vector<uint32_t> bits;

    // 1. At root (no thinking): [TOOL_CALLS] is allowed and cleanly ends JSON constraint so tool call proceeds.
    nc::JsonConstraint jc1;
    assert(jc1.init(R"({"type":"object"})", false, THINK_CLOSE, 2, THINK_OPEN, TOOL_CALLS));
    jc1.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, TOOL_CALLS));
    assert(bit_is_set(bits, THINK_OPEN));
    assert(bit_is_set(bits, tok("{")));
    assert(jc1.advance(v, TOOL_CALLS));
    assert(!jc1.constraining());

    // 2. After [THINK] ... [/THINK]: [TOOL_CALLS] is still allowed before JSON starts.
    nc::JsonConstraint jc2;
    assert(jc2.init(R"({"type":"object"})", false, THINK_CLOSE, 2, THINK_OPEN, TOOL_CALLS));
    assert(jc2.advance(v, THINK_OPEN));
    assert(!jc2.constraining());
    assert(jc2.advance(v, tok("foo")));
    assert(jc2.advance(v, THINK_CLOSE));
    assert(jc2.constraining());
    jc2.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, TOOL_CALLS));
    assert(bit_is_set(bits, tok("{")));
    assert(jc2.advance(v, TOOL_CALLS));
    assert(!jc2.constraining());

    // 3. Leading whitespace after [/THINK] still keeps [TOOL_CALLS] allowed until a non-ws JSON byte arrives.
    nc::JsonConstraint jc_ws;
    assert(jc_ws.init(R"({"type":"object"})", false, THINK_CLOSE, 2, THINK_OPEN, TOOL_CALLS));
    assert(jc_ws.advance(v, THINK_OPEN));
    assert(jc_ws.advance(v, THINK_CLOSE));
    assert(jc_ws.advance(v, tok("\n")));
    jc_ws.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, TOOL_CALLS));
    assert(jc_ws.advance(v, TOOL_CALLS));
    assert(!jc_ws.constraining());

    // 4. Once JSON begins with '{', [TOOL_CALLS] is disallowed.
    nc::JsonConstraint jc3;
    assert(jc3.init(R"({"type":"object"})", false, THINK_CLOSE, 2, THINK_OPEN, TOOL_CALLS));
    assert(jc3.advance(v, tok("{")));
    jc3.fill_allowed_bitset(v, bits);
    assert(!bit_is_set(bits, TOOL_CALLS));
    assert(!jc3.advance(v, TOOL_CALLS));
}

static void test_mixed_str_endings() {
    // Merged tokens like `."`, `!"`, `)"`, `."\n` must stay legal inside unbounded JSON strings,
    // while tokens embedding raw control bytes inside a string must remain blocked.
    nc::JsonVocab v;
    v.init_synthetic(
        {"{", "}", ":", "\"", "note", "ok", ".\"", "!\"", ")\"", ".\"\n", "a\nb", "a\"x"},
        6, 2);
    auto tok = [&](const std::string& p) {
        for (int i = v.num_special; i < v.vocab_size; ++i)
            if (v.tok_bytes[i] == p) return i;
        std::abort();
    };
    const char* schema = R"({"type":"object","properties":{"note":{"type":"string"}},"required":["note"],"additionalProperties":false})";
    nc::JsonConstraint jc;
    assert(jc.init(schema, false, -1, 2));
    for (const char* t : {"{", "\"", "note", "\"", ":", "\""}) assert(jc.advance(v, tok(t)));
    std::vector<uint32_t> bits;
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, tok("ok")));
    assert(bit_is_set(bits, tok(".\"")));
    assert(bit_is_set(bits, tok("!\"")));
    assert(bit_is_set(bits, tok(")\"")));
    assert(bit_is_set(bits, tok(".\"\n")));
    assert(!bit_is_set(bits, tok("a\nb")));
    assert(!bit_is_set(bits, tok("a\"x")));
    assert(jc.advance(v, tok(".\"")));
    assert(jc.advance(v, tok("}")));
    jc.fill_allowed_bitset(v, bits);
    assert(bit_is_set(bits, 2)); // EOS
}

int main() {
    test_json_object_synthetic();
    test_json_schema_synthetic();
    test_think_open_once();
    test_whitespace_cap();
    test_tool_call_escape();
    test_mixed_str_endings();
    test_real_tekken_if_present();
    std::printf("test_json_constraint: ALL PASSED\n");
    return 0;
}
