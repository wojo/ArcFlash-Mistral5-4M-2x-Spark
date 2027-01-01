"""Chat histories and replies that clients send, through the HTTP handler with the real Tekken v15 tokenizer.

The tokenizer reads tekken.json from $MODEL_DIR (default: scripts/config.sh's DEFAULT_MODEL_DIR). Without it these
tests are skipped. A fake engine replays fixed token ids, so no GPU, engine or listening socket is used.
"""

import base64
import contextlib
import io
import json
import os
import re
import socket
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import make_handler
from tekken_tokenizer import TekkenTokenizer


MODEL_DIR = Path(os.environ.get("MODEL_DIR") or Path.home() / "models/hf/NemoChonk-Nano-95B-A7B-Preview")
SPECIALS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]", "</s>")
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}
USER = {"role": "user", "content": "weather?"}
CALL = {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Athens"}'}}
CALLED = {"role": "assistant", "content": None, "tool_calls": [CALL]}


class FakeEngine:
    def __init__(self, out_ids, end="done"):
        self.out_ids, self.end, self.requests = out_ids, end, []

    def health(self):
        return {"max_seq_len": 524288, "max_slots": 8}

    def stream_tokens(self, req, keepalive_s=0.0):
        self.requests.append(req)
        if self.end == "error":  # the engine refuses a request before its first token (src/main.cpp)
            yield {"error": "image 0 could not be read from shared memory or its file"}
            return
        for tok in self.out_ids:
            yield {"token": tok}
        if self.end == "reset":
            raise ConnectionResetError("engine went away")
        if self.end == "done":
            yield {"done": True, "prompt_tokens": len(req["prompt_ids"]), "cached_tokens": 0,
                   "generated_tokens": len(self.out_ids)}


@unittest.skipUnless((MODEL_DIR / "tekken.json").is_file(), f"no tekken.json in {MODEL_DIR} (set MODEL_DIR)")
class ConversationsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.tok = TekkenTokenizer(str(MODEL_DIR))
        cls.ok = cls.ids("ok</s>")

    @classmethod
    def ids(cls, text):
        """Reply ids, with the control tokens in `text` encoded as control tokens."""
        special = cls.tok._mc_tok.instruct_tokenizer.tokenizer.get_special_token
        out, i = [], 0
        while i < len(text):
            hit = next((s for s in SPECIALS if text.startswith(s, i)), None)
            if hit:
                out.append(special(hit))
                i += len(hit)
                continue
            j = min([text.find(s, i) for s in SPECIALS if text.find(s, i) >= 0] or [len(text)])
            out.extend(cls.tok.encode_text(text[i:j]))
            i = j
        return out

    def post(self, out_ids, end="done", tokenizer=None, **body):
        """(status, payload, raw reply) for one chat request through the real handler."""
        self.engine = FakeEngine(out_ids, end)
        data = json.dumps({"model": "test", **body}).encode()
        request = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data)
        )
        reply = io.BytesIO()
        # A real socket pair as the connection: the handler asks it whether the client has left.
        client, server = socket.socketpair()
        sock = Mock(wraps=server)
        sock.setsockopt = Mock()  # TCP_NODELAY does not apply to a Unix socket pair
        sock.makefile.return_value = io.BytesIO(request + data)
        sock.sendall.side_effect = reply.write
        handler = make_handler(self.engine, tokenizer or self.tok, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "1048576"}
        try:
            with patch.dict(os.environ, env), patch.object(handler, "log_message"), \
                    contextlib.redirect_stderr(io.StringIO()):
                handler(sock, ("127.0.0.1", 1), None)
        finally:
            client.close()
            server.close()
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            return response.status, response.read().decode(), reply.getvalue().decode("utf-8", "replace")

    def prompt(self):
        return self.tok.decode_ids(self.engine.requests[-1]["prompt_ids"])

    @staticmethod
    def events(payload):
        return [line[6:] for line in payload.split("\n") if line.startswith("data: ")]

    def streamed(self, payload):
        """(content, reasoning, {index: arguments}, finish_reason) of an SSE body."""
        content, reasoning, args, finish = "", "", {}, None
        for event in self.events(payload):
            if event == "[DONE]":
                continue
            chunk = json.loads(event)
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0]["delta"]
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
            for tc in delta.get("tool_calls") or []:
                args[tc["index"]] = args.get(tc["index"], "") + tc["function"].get("arguments", "")
            finish = chunk["choices"][0].get("finish_reason") or finish
        return content, reasoning, args, finish

    def test_late_system_message_becomes_a_marked_user_turn(self):
        messages = [{"role": "system", "content": "S1"}, USER, {"role": "assistant", "content": "a"},
                    {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "q2"}]
        status, payload, _ = self.post(self.ok, messages=messages)
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT]", self.prompt())
        self.assertIn("[System instruction]\nAnswer in French.", self.prompt())
        messages = [USER, CALLED, {"role": "tool", "tool_call_id": "call_abc", "content": "sun"},
                    {"role": "system", "content": "be brief"}]
        self.assertEqual(self.post(self.ok, messages=messages, tools=[WEATHER])[0], 200)

    def test_empty_assistant_turn_is_left_out(self):
        for empty in ({"role": "assistant", "content": ""},
                      {"role": "assistant", "content": "", "reasoning_content": "hmm"},
                      {"role": "assistant", "content": None, "tool_calls": []}):
            with self.subTest(empty=empty):
                status, payload, _ = self.post(self.ok, messages=[USER, empty, {"role": "user", "content": "again"}])
                self.assertEqual(status, 200, payload[:200])
                self.assertIn("again", self.prompt())

    def test_tool_result_parts_reach_the_model_as_text_and_images(self):
        messages = [USER, CALLED, {"role": "tool", "tool_call_id": "call_abc",
                                   "content": [{"type": "text", "text": "sunny 20C"}]}]
        status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("[TOOL_RESULTS]sunny 20C[/TOOL_RESULTS]", self.prompt())
        try:
            import cv2  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("the image part needs opencv and Pillow")
        png = io.BytesIO()
        Image.new("RGB", (56, 56), (200, 30, 30)).save(png, "PNG")
        url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        messages[-1] = {"role": "tool", "tool_call_id": "call_abc", "content": [
            {"type": "text", "text": "shot:"}, {"type": "image_url", "image_url": {"url": url}}]}
        status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertEqual(len(self.engine.requests[-1].get("images", [])), 1)
        self.assertNotIn("base64", self.prompt())

    def test_unanswered_tool_call_gets_a_placeholder_result(self):
        messages = [USER, CALLED, {"role": "user", "content": "never mind"}, {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "hi"}]
        self.assertEqual(self.post(self.ok, messages=messages, tools=[WEATHER])[0], 200)
        self.assertIn("(no result: the call was not answered)", self.prompt())
        status, _, _ = self.post(self.ok, messages=[USER, CALLED, {"role": "tool", "content": "sunny"}],
                                 tools=[WEATHER])
        self.assertEqual(status, 200)
        self.assertIn("[TOOL_RESULTS]sunny[/TOOL_RESULTS]", self.prompt())

    def test_tool_without_parameters(self):
        status, payload, _ = self.post(self.ok, messages=[USER],
                                       tools=[{"type": "function", "function": {"name": "now"}}])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("now", self.prompt())

    def test_tool_with_fields_mistral_common_does_not_define(self):
        tool = {"type": "function", "function": {"name": "now", "description": "the time",
                                                 "response": {"type": "string"},
                                                 "parameters": {"type": "object", "properties": {}}}}
        status, payload, _ = self.post(self.ok, messages=[USER], tools=[tool])
        self.assertEqual(status, 200, payload[:200])
        self.assertIn("now", self.prompt())
        self.assertNotIn("response", self.prompt())

    def test_reasoning_effort_spellings(self):
        for body in ({"chat_template_kwargs": {"reasoning_effort": "max"}}, {"reasoning": {"effort": "max"}}):
            with self.subTest(body=body):
                self.post(self.ok, messages=[USER], **body)
                self.assertIn('"reasoning_effort": "max"', self.prompt())
        self.post(self.ok, messages=[USER], reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "max"})
        self.assertIn('"reasoning_effort": "low"', self.prompt())

    def test_response_format_in_model_settings(self):
        schema = {
            "type": "object",
            "properties": {
                "ticket": {"type": "string"},
                "answer": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["ticket", "answer"],
            "additionalProperties": False,
        }
        status, payload, _ = self.post(
            self.ids('[THINK]plan[/THINK]{"ticket":"T1","answer":[1,2]}</s>'),
            messages=[USER],
            response_format={"type": "json_schema", "json_schema": {"name": "ticket_reply", "strict": True, "schema": schema}},
        )
        self.assertEqual(status, 200, payload[:200])
        self.assertIn('"json_schema"', self.prompt())
        self.assertIn('"ticket"', self.prompt())
        self.assertIn('"reasoning_effort": "high"', self.prompt())
        self.assertEqual(json.loads(self.engine.requests[-1]["json_schema"]), schema)
        msg = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(msg["reasoning"], "plan")
        self.assertEqual(json.loads(msg["content"]), {"ticket": "T1", "answer": [1, 2]})

        status, _, _ = self.post(self.ids('{"ok":true}</s>'), messages=[USER], response_format={"type": "json_object"})
        self.assertEqual(status, 200)
        self.assertIn('"json_schema"', self.prompt())

        status, _, _ = self.post(self.ok, messages=[USER], response_format={"type": "text"})
        self.assertEqual(status, 200)
        self.assertNotIn('"json_schema"', self.prompt())

    def test_tool_call_cut_off_by_max_tokens_reports_length(self):
        cut = self.ids('[THINK]x[/THINK][TOOL_CALLS]write[ARGS]{"path": "a.py", "body": "print(')
        whole = self.ids('[THINK]x[/THINK][TOOL_CALLS]f[ARGS]{"a": 1}</s>')
        for out, finish in ((cut, "length"), (whole, "tool_calls")):
            with self.subTest(finish=finish):
                self.assertEqual(self.streamed(self.post(out, messages=[USER], stream=True)[1])[3], finish)
                reply = json.loads(self.post(out, messages=[USER])[1])
                self.assertEqual(reply["choices"][0]["finish_reason"], finish)

    def test_call_token_inside_the_reasoning_stays_reasoning(self):
        out = self.ids('[THINK]I could call [TOOL_CALLS]f[ARGS]{"a": 1} maybe[/THINK]Answer: 4</s>')
        content, _, args, finish = self.streamed(self.post(out, messages=[USER], stream=True)[1])
        self.assertEqual((content, args, finish), ("Answer: 4", {}, "stop"))
        msg = json.loads(self.post(out, messages=[USER])[1])["choices"][0]["message"]
        self.assertEqual(msg["content"], "Answer: 4")
        self.assertFalse(msg.get("tool_calls"))

    def test_call_markup_spelled_in_text_stays_text(self):
        text = 'Mistral calls look like [TOOL_CALLS]name[ARGS]{"a": 1} in raw output.'
        out = self.ids("[THINK]x[/THINK]") + self.tok.encode_text(text) + self.ids("</s>")
        choice = json.loads(self.post(out, messages=[USER])[1])["choices"][0]
        self.assertEqual(choice["message"]["content"], text)
        self.assertFalse(choice["message"].get("tool_calls"))
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(self.streamed(self.post(out, messages=[USER], stream=True)[1])[0], text)

    def assert_reply(self, out, want, **body):
        """The reply to `out` is `want`, (content, call arguments, finish_reason), whole and streamed."""
        for stream in (False, True):
            with self.subTest(want=want, stream=stream, **body):
                payload = self.post(out, messages=[USER], stream=stream, **body)[1]
                if stream:
                    content, _, args, finish = self.streamed(payload)
                    calls = list(args.values())
                    self.assertEqual(list(args), list(range(len(args))))
                else:
                    choice = json.loads(payload)["choices"][0]
                    content, finish = choice["message"]["content"] or "", choice["finish_reason"]
                    calls = [c["function"]["arguments"] for c in choice["message"].get("tool_calls") or []]
                self.assertEqual((content, calls, finish), want)

    def test_markers_spelled_in_the_arguments_stay_in_them(self):
        args = '{"body": "<s>old</s> [TOOL_CALLS] [ARGS] [THINK]"}'
        legacy = '[{"name": "write", "arguments": %s}]' % args
        for call in (self.ids("[TOOL_CALLS]write[ARGS]") + self.tok.encode_text(args),
                     self.ids("[TOOL_CALLS]") + self.tok.encode_text(legacy)):
            self.assert_reply(call + self.ids("</s>"), ("", [args], "tool_calls"))

    def test_args_spelled_after_a_call_token_start_no_call(self):
        text = 'get_weather[ARGS]{"city": "Paris"}'
        self.assert_reply(self.ids("[TOOL_CALLS]") + self.tok.encode_text(text) + self.ids("</s>"), (text, [], "stop"))

    def test_json_without_name_after_call_token_stays_content(self):
        for text in ('{"a": 1}', '[{"x": "y"}]', '[{"name": ""}]'):
            self.assert_reply(self.ids("[TOOL_CALLS]") + self.tok.encode_text(text) + self.ids("</s>"),
                              (text, [], "stop"))

    def test_control_tokens_that_mark_nothing_are_not_written_out(self):
        inst, call_id = (self.tok.special_id(s) for s in ("[INST]", "[CALL_ID]"))
        self.assert_reply([*self.ids("a"), inst, *self.ids(" b"), call_id, *self.ids("[ARGS] c[/THINK]</s>")],
                          ("a b c", [], "stop"))
        self.assert_reply([*self.ids('[TOOL_CALLS]f[ARGS]{"a": "x'), inst, *self.ids('[/THINK]"}</s>')],
                          ("", ['{"a": "x"}'], "tool_calls"))

    def test_text_after_a_call_token_without_a_call_is_kept(self):
        self.assert_reply(self.ids("Here is a story.[TOOL_CALLS] story}\nOnce there stood an orchard.</s>"),
                          ("Here is a story. story}\nOnce there stood an orchard.", [], "stop"))
        # cut off by max_tokens: a call without its [ARGS] can't be told from text
        self.assert_reply(self.ids("Here is a story.[TOOL_CALLS] Once there"),
                          ("Here is a story. Once there", [], "length"))

    def test_several_call_tokens_without_a_call_lose_no_text(self):
        for body in ({}, {"parallel_tool_calls": False}):
            self.assert_reply(self.ids("one[TOOL_CALLS] two[TOOL_CALLS][TOOL_CALLS] three</s>"),
                              ("one two three", [], "stop"), **body)
            self.assert_reply(self.ids("one[TOOL_CALLS] two[THINK] three[/THINK] four</s>"),
                              ("one two three four", [], "stop"), **body)
            self.assert_reply(self.ids("one[TOOL_CALLS] two[THINK] three[TOOL_CALLS] four</s>"),
                              ("one two three four", [], "stop"), **body)
            self.assert_reply(self.ids('one[TOOL_CALLS][ARGS] two</s>'), ("one two", [], "stop"), **body)

    def test_a_call_after_a_call_token_without_a_call_is_still_a_call(self):
        legacy = '[TOOL_CALLS][{"name": "f", "arguments": {"a": 1}}]'
        for body in ({}, {"parallel_tool_calls": False}):
            for reply in ('[TOOL_CALLS][TOOL_CALLS]f[ARGS]{"a": 1}</s>', legacy + "</s>",
                          "[TOOL_CALLS]" + legacy + "</s>", legacy + "[TOOL_CALLS]</s>"):
                self.assert_reply(self.ids(reply), ("", ['{"a": 1}'], "tool_calls"), **body)

    def test_a_legacy_call_before_another_call_is_the_first_call(self):
        athens, rome = '{"city": "Athens"}', '{"city": "Rome"}'
        legacy = '[TOOL_CALLS][{"name": "w", "arguments": ' + athens + "}]"
        modern = "[TOOL_CALLS]w[ARGS]" + rome
        for reply in (legacy + modern, "[TOOL_CALLS]" + legacy + modern, legacy + "[TOOL_CALLS]" + modern):
            self.assert_reply(self.ids(reply + "</s>"), ("", [athens], "tool_calls"), parallel_tool_calls=False)
            self.assert_reply(self.ids(reply + "</s>"), ("", [athens, rome], "tool_calls"))
        two = '[TOOL_CALLS][{"name": "w", "arguments": %s}, {"name": "w", "arguments": {}}]' % athens
        for reply in (two, "[TOOL_CALLS]" + two, two + modern):
            self.assert_reply(self.ids(reply + "</s>"), ("", [athens], "tool_calls"), parallel_tool_calls=False)
        self.assert_reply(self.ids(two + "</s>"), ("", [athens, "{}"], "tool_calls"))
        # JSON without a name is no call, so it does not displace the one that follows
        for body in ({}, {"parallel_tool_calls": False}):
            self.assert_reply(self.ids('[TOOL_CALLS]{"foo": "bar"}' + modern + "</s>"), ("", [rome], "tool_calls"), **body)
            for reply in ('[TOOL_CALLS]{"foo": "bar"}' + legacy, '[TOOL_CALLS]{"foo": "bar"}' + legacy + "[TOOL_CALLS]"):
                self.assert_reply(self.ids(reply + "</s>"), ("", [athens], "tool_calls"), **body)
            mixed = '[TOOL_CALLS][{"foo": "bar"}, {"name": "w", "arguments": %s}]' % athens
            self.assert_reply(self.ids(mixed + modern + "</s>"), ("", [athens] if body else [athens, rome], "tool_calls"), **body)

    def test_json_without_a_name_is_text(self):
        for body in ({}, {"parallel_tool_calls": False}, {"response_format": {"type": "json_object"}}):
            for text in ('{"foo": "bar"}', '[{"foo": "bar"}, {"arguments": {"a": 1}}]', '{"name": "", "arguments": {"a": 1}}',
                         '{"name": " "}', '{"name": 5}', '{"name": null}', '[{"name": {"a": 1}}]'):
                self.assert_reply(self.ids("[TOOL_CALLS]" + text + "</s>"), (text, [], "stop"), **body)
                self.assert_reply(self.ids("one[TOOL_CALLS]" + text + "[TOOL_CALLS] two</s>"),
                                  ("one" + text + " two", [], "stop"), **body)
        # a list keeps the entries that have a name
        self.assert_reply(self.ids('[TOOL_CALLS][{"foo": "bar"}, {"name": 5}, {"name": "w", "arguments": {"a": 1}}]</s>'),
                          ("", ['{"a": 1}'], "tool_calls"))

    def test_reasoning_or_a_call_id_after_a_legacy_call_does_not_hide_it(self):
        athens, rome = '{"city": "Athens"}', '{"city": "Rome"}'
        for legacy in ('{"name": "w", "arguments": %s}' % athens, '[{"name": "w", "arguments": %s}]' % athens):
            for extra in ("[THINK]hm[/THINK]", "[CALL_ID]c1"):
                reply = "[TOOL_CALLS]" + legacy + extra
                self.assert_reply(self.ids(reply + "</s>"), ("", [athens], "tool_calls"))
                reply += "[TOOL_CALLS]w[ARGS]" + rome + "</s>"
                self.assert_reply(self.ids(reply), ("", [athens, rome], "tool_calls"))
                self.assert_reply(self.ids(reply), ("", [athens], "tool_calls"), parallel_tool_calls=False)
        # reasoning is not a call, and without one no text is lost
        self.assert_reply(self.ids('one[TOOL_CALLS] two[THINK] {"name": "w"}[/THINK]</s>'), ('one two {"name": "w"}', [], "stop"))

    def test_stop_sequence_in_the_text_after_a_call_token(self):
        for end in ("</s>", ""):
            self.assert_reply(self.ids("one[TOOL_CALLS] two, three" + end), ("one two,", [], "stop"), stop=[" three"])

    def test_failed_stream_ends_with_an_error_event_and_done(self):
        for end in ("reset", "eof"):
            with self.subTest(end=end):
                _, payload, raw = self.post(self.ids("[THINK]x[/THINK]Hel"), end=end, messages=[USER], stream=True)
                events = self.events(payload)
                self.assertEqual(raw.count("HTTP/1.1 "), 1)
                self.assertEqual(events[-1], "[DONE]")
                self.assertIn("error", json.loads(events[-2]))
        status, payload, _ = self.post(self.ids("Hel"), end="eof", messages=[USER])
        self.assertEqual(status, 500)
        self.assertIn("error", json.loads(payload))

    def test_engine_error_event_is_an_http_error(self):
        status, payload, _ = self.post([], end="error", messages=[USER])
        self.assertEqual(status, 500)
        self.assertIn("could not be read", json.loads(payload)["error"]["message"])
        status, payload, raw = self.post([], end="error", messages=[USER], stream=True)
        events = self.events(payload)
        self.assertEqual((status, raw.count("HTTP/1.1 "), events[-1]), (200, 1, "[DONE]"))
        self.assertIn("could not be read", json.loads(events[-2])["error"]["message"])

    def test_tool_reply_has_null_content(self):
        msg = json.loads(self.post(self.ids('[TOOL_CALLS]f[ARGS]{"a": 1}</s>'), messages=[USER])[1])
        msg = msg["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertTrue(msg["tool_calls"])

    def test_small_request_fixes(self):
        self.post(self.ok, messages=[{"role": "user", "content": [{"type": "input_text", "text": "hello there"}]}])
        self.assertIn("[INST]hello there[/INST]", self.prompt())
        self.assertEqual(self.post(self.ok, messages=[{"role": "user", "content": None}])[0], 200)
        self.assertNotIn("None", self.prompt())
        self.post(self.ok, messages=[USER], seed=-1)
        self.assertTrue(0 <= self.engine.requests[-1]["seed"] < 2 ** 32)

    def test_fallback_tokenizer_refuses_tools(self):
        fallback = TekkenTokenizer.__new__(TekkenTokenizer)
        fallback.__dict__.update(self.tok.__dict__)
        fallback._mc_tok = None
        fallback.special_by_str, fallback.special_by_id, fallback.id_to_bytes, fallback.bytes_to_id = {}, {}, {}, {}
        fallback._load_raw_tekken(fallback.tekken_path)
        with self.assertRaises(ValueError):
            fallback.encode_chat([USER, CALLED, {"role": "tool", "tool_call_id": "call_abc", "content": "sun"}],
                                 tools=[WEATHER])

    def test_tool_call_ids_differ_between_replies(self):
        call = self.ids('[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}</s>')
        for stream in (False, True):
            seen = []
            for _ in range(2):
                status, payload, _ = self.post(call, messages=[USER], tools=[WEATHER], stream=stream)
                self.assertEqual(status, 200, payload[:200])
                if stream:
                    ids = [tc["id"] for e in self.events(payload) if e != "[DONE]"
                           for c in json.loads(e).get("choices", []) for tc in c["delta"].get("tool_calls") or []
                           if tc.get("id")]
                else:
                    ids = [tc["id"] for tc in json.loads(payload)["choices"][0]["message"]["tool_calls"]]
                self.assertEqual(len(ids), 1, payload[:300])
                seen += ids
            self.assertNotEqual(seen[0], seen[1], f"stream={stream}")
            self.assertTrue(all(i.startswith("call_") and len(i) == 29 for i in seen), seen)

    def test_tool_choice_none_keeps_the_tools_and_ends_at_a_call(self):
        out = self.ids('Here you go.[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}</s>')
        stop = self.tok.special_id("[TOOL_CALLS]")
        for stream in (False, True):
            # the fake engine replays every id; the real one stops at the stop id, so cut the replay there
            status, payload, _ = self.post(out[:out.index(stop) + 1], messages=[USER], tools=[WEATHER],
                                           tool_choice="none", stream=stream)
            self.assertEqual(status, 200, payload[:200])
            self.assertIn("[AVAILABLE_TOOLS]", self.prompt())
            self.assertIn(stop, self.engine.requests[-1]["stop_ids"])
            if stream:
                content, _, args, finish = self.streamed(payload)
            else:
                choice = json.loads(payload)["choices"][0]
                content, finish = choice["message"]["content"], choice["finish_reason"]
                args = choice["message"].get("tool_calls") or {}
            self.assertEqual((content, args, finish), ("Here you go.", {}, "stop"), f"stream={stream}")

    def test_continue_a_reply_with_closed_reasoning(self):
        # the gateway's thinking guard sends this shape (mini-llm-gateway turn.go closeWith)
        partial = {"role": "assistant", "content": "<think>\nIt is sunny.\nI will answer now.\n</think>\n\n"}
        for flag in ({"continue_final_message": True, "add_generation_prompt": False}, {"add_generation_prompt": False}):
            for stream in (False, True):
                status, payload, _ = self.post(self.ids("Sunny.</s>"), messages=[USER, partial], stream=stream, **flag)
                self.assertEqual(status, 200, payload[:200])
                self.assertTrue(self.prompt().endswith("[THINK]It is sunny.\nI will answer now.[/THINK]"),
                                repr(self.prompt()[-80:]))
                if stream:
                    content, reasoning, _, finish = self.streamed(payload)
                else:
                    msg = json.loads(payload)["choices"][0]["message"]
                    content, reasoning, finish = msg["content"], msg.get("reasoning_content") or msg.get("reasoning") or "", "stop"
                self.assertEqual((content, reasoning, finish), ("Sunny.", "", "stop"), f"{flag} stream={stream}")

    def test_continue_a_reply_inside_its_reasoning(self):
        partial = {"role": "assistant", "content": "<think>\nLet me check"}
        out = self.ids(" the sky.[/THINK]Sunny.</s>")
        for stream in (False, True):
            status, payload, _ = self.post(out, messages=[USER, partial], continue_final_message=True, stream=stream,
                                           thinking_budget=1000)
            self.assertEqual(status, 200, payload[:200])
            self.assertTrue(self.prompt().endswith("[THINK]Let me check"), repr(self.prompt()[-60:]))
            if stream:
                content, reasoning, _, _ = self.streamed(payload)
                usage = json.loads([e for e in self.events(payload) if e != "[DONE]"][-1])["usage"]
            else:
                d = json.loads(payload)
                content, reasoning, usage = d["choices"][0]["message"]["content"], d["choices"][0]["message"]["reasoning_content"], d["usage"]
            self.assertEqual((content, reasoning.strip()), ("Sunny.", "the sky."), f"stream={stream}")
            self.assertGreater(usage["completion_tokens_details"]["reasoning_tokens"], 0)

    def test_without_the_flag_a_final_assistant_message_is_history(self):
        status, _, _ = self.post(self.ok, messages=[USER, {"role": "assistant", "content": "Earlier."},
                                                    {"role": "user", "content": "And now?"}])
        self.assertEqual(status, 200)
        self.assertIn("Earlier.</s>", self.prompt())

    def test_null_sampling_fields_take_their_defaults(self):
        status, payload, _ = self.post(self.ok, messages=[USER], temperature=None, top_p=None, min_p=None)
        self.assertEqual(status, 200, payload[:200])
        req = self.engine.requests[-1]
        self.assertEqual((req["temperature"], req["top_p"], req["min_p"]), (1.0, 1.0, 0.005))

    def test_unseeded_requests_get_different_seeds(self):
        seeds = []
        with patch("time.time", return_value=1798000000.0):  # two requests in the same millisecond
            for _ in range(2):
                self.post(self.ok, messages=[USER])
                seeds.append(self.engine.requests[-1]["seed"])
        self.assertNotEqual(seeds[0], seeds[1])
        self.post(self.ok, messages=[USER], seed=-1)
        self.assertEqual(self.engine.requests[-1]["seed"], 0xFFFFFFFF)

    def test_parallel_tool_calls_false_keeps_the_first_call(self):
        two = self.ids('[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>')
        for stream in (False, True):
            for flag, want in ((False, 1), (True, 2), (None, 2)):
                body = {} if flag is None else {"parallel_tool_calls": flag}
                status, payload, _ = self.post(two, messages=[USER], tools=[WEATHER], stream=stream, **body)
                self.assertEqual(status, 200, payload[:200])
                if stream:
                    _, _, args, finish = self.streamed(payload)
                    calls = list(args.values())
                else:
                    choice = json.loads(payload)["choices"][0]
                    calls = [c["function"]["arguments"] for c in choice["message"]["tool_calls"]]
                    finish = choice["finish_reason"]
                self.assertEqual((len(calls), finish), (want, "tool_calls"), f"stream={stream} flag={flag}")
                self.assertIn("Athens", calls[0])

    def test_a_tool_loop_keeps_its_reasoning(self):
        result = {"role": "tool", "tool_call_id": "call_abc", "content": "sun"}
        for key in ("reasoning_content", "reasoning"):
            called = {**CALLED, key: "CODEWORD-PELICAN"}
            for tail in ([result], [result, {"role": "user", "content": "<system-reminder>be brief</system-reminder>"}]):
                status, payload, _ = self.post(self.ok, messages=[USER, called, *tail], tools=[WEATHER])
                self.assertEqual(status, 200, payload[:200])
                self.assertIn("[THINK]CODEWORD-PELICAN[/THINK][TOOL_CALLS]get_weather", self.prompt(), f"{key} {len(tail)}")

    def test_reasoning_across_user_turns_preserves_exact_token_prefix(self):
        # Issue #36: keeping client-supplied reasoning across user turns keeps earlier prompts as exact token
        # prefixes of follow-up turns so hybrid GDP+KV prefix caching hits even after long tool loops.
        call1 = {**CALLED, "reasoning_content": "TOOL-THOUGHT-1"}
        tool1 = {"role": "tool", "tool_call_id": "call_abc", "content": "sunny 25C"}
        reply1 = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "OLD-THOUGHT"}
        user2 = {"role": "user", "content": "And tomorrow?"}
        call2 = {**CALLED, "reasoning": "NEW-THOUGHT"}
        tool2 = {"role": "tool", "tool_call_id": "call_abc", "content": "rain"}

        history_steps = [
            [USER],
            [USER, call1, tool1],
            [USER, call1, tool1, reply1, user2],
            [USER, call1, tool1, reply1, user2, call2, tool2],
        ]
        prompts = []
        for msgs in history_steps:
            status, payload, _ = self.post(self.ok, messages=msgs, tools=[WEATHER])
            self.assertEqual(status, 200, payload[:200])
            prompts.append(list(self.engine.requests[-1]["prompt_ids"]))

        for prev, nxt in zip(prompts, prompts[1:]):
            self.assertEqual(nxt[:len(prev)], prev)
        self.assertIn("[THINK]TOOL-THOUGHT-1[/THINK]", self.prompt())
        self.assertIn("[THINK]OLD-THOUGHT[/THINK]", self.prompt())
        self.assertIn("[THINK]NEW-THOUGHT[/THINK]", self.prompt())

    def test_reasoning_before_the_last_user_turn_is_dropped_when_opted_in(self):
        old = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "OLD-THOUGHT"}
        new = {**CALLED, "reasoning_content": "NEW-THOUGHT"}
        messages = [USER, old, {"role": "user", "content": "And tomorrow?"}, new,
                    {"role": "tool", "tool_call_id": "call_abc", "content": "rain"}]
        with patch.dict(os.environ, {"NC_DROP_OLD_REASONING": "1"}):
            status, payload, _ = self.post(self.ok, messages=messages, tools=[WEATHER])
        self.assertEqual(status, 200, payload[:200])
        self.assertNotIn("OLD-THOUGHT", self.prompt())
        self.assertIn("It is sunny.", self.prompt())
        self.assertIn("[THINK]NEW-THOUGHT[/THINK]", self.prompt())


class UnknownPathTest(unittest.TestCase):
    def test_post_to_an_unknown_path_is_404_without_reading_the_body(self):
        # swap layers probe POST /internal/persist with an empty body and treat 404 as "nothing to persist"
        engine = Mock()
        for body in (b"", b"not json"):
            request = (b"POST /internal/persist HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n"
                       % len(body)) + body
            sock = Mock()
            sock.makefile.return_value = io.BytesIO(request)
            reply = io.BytesIO()
            sock.sendall.side_effect = reply.write
            handler = make_handler(engine, Mock(), "test")
            with patch.dict(os.environ, {"API_KEY": "", "NC_API_KEY": ""}), patch.object(handler, "log_message"):
                handler(sock, ("127.0.0.1", 1), None)
            sock.makefile.return_value = io.BytesIO(reply.getvalue())
            with HTTPResponse(sock) as response:
                response.begin()
                self.assertEqual(response.status, 404, body)
            engine.stream_tokens.assert_not_called()


class RefusedKeyTest(unittest.TestCase):
    def test_body_of_a_refused_request_is_not_the_next_request(self):
        body = b'{"messages": [{"role": "user", "content": "private words"}]}'
        request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\n"
                   b"Content-Length: %d\r\n\r\n" % len(body)) + body
        request += b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer right\r\n\r\n"
        engine = Mock()
        engine.health.return_value = {"max_seq_len": 4096}
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request)
        reply = io.BytesIO()
        sock.sendall.side_effect = reply.write
        handler = make_handler(engine, Mock(), "test")
        with patch.dict(os.environ, {"API_KEY": "right"}), patch.object(handler, "log_message") as log:
            handler(sock, ("127.0.0.1", 1), None)
        statuses = re.findall(rb"HTTP/1\.1 (\d{3}) ", reply.getvalue())
        self.assertEqual(statuses, [b"401", b"200"])
        self.assertNotIn("private words", str(log.call_args_list))
        engine.stream_tokens.assert_not_called()


class PeerResetTest(unittest.TestCase):
    def test_connection_reset_on_idle_keepalive_closes_quietly(self):
        class ResettingReader:
            def readline(self, _limit=-1):
                raise ConnectionResetError(104, "Connection reset by peer")

            def close(self):
                pass

        engine = Mock()
        sock = Mock()
        sock.makefile.side_effect = [ResettingReader(), io.BytesIO()]
        handler = make_handler(engine, Mock(), "test")
        # Must not raise ConnectionResetError out of BaseHTTPRequestHandler.handle()
        handler(sock, ("127.0.0.1", 1), None)


if __name__ == "__main__":
    unittest.main()
