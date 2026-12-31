#!/usr/bin/env python3
"""Offline unit tests for server/tool_arg_order.py and parallel Tekken split helpers."""

import json
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from tool_arg_order import ToolArgOrderCache  # noqa: E402
from tekken_tokenizer import split_for_parallel_encode  # noqa: E402


class TestToolArgOrderCache(unittest.TestCase):
    def test_restores_reordered_flat_and_nested_keys(self) -> None:
        cache = ToolArgOrderCache()
        caller = cache.caller_hash("secret-token-A")
        emitted = [{
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": '{"path":"a.py","meta":{"z":1,"a":true},"items":[{"b":2,"a":3}]}',
            },
        }]
        self.assertEqual(cache.record(caller, emitted), 1)

        # Client re-serializes with sorted keys and spaces
        client_msgs = [{
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps(
                        {"items": [{"a": 3, "b": 2}], "meta": {"a": True, "z": 1}, "path": "a.py"},
                        sort_keys=True,
                    ),
                },
            }],
        }]
        restored = cache.restore_messages(caller, client_msgs)
        self.assertEqual(
            restored[0]["tool_calls"][0]["function"]["arguments"],
            emitted[0]["function"]["arguments"],
        )

    def test_keeps_client_edits_and_type_changes_untouched(self) -> None:
        cache = ToolArgOrderCache()
        caller = cache.caller_hash("tok")
        emitted = [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "fn", "arguments": '{"b":true,"a":1}'},
        }]
        cache.record(caller, emitted)

        # Changed bool true -> int 1 must NOT match
        msgs_type_diff = [{
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "fn", "arguments": '{"a": 1, "b": 1}'}}],
        }]
        self.assertIs(cache.restore_messages(caller, msgs_type_diff), msgs_type_diff)

        # Edited value must NOT match
        msgs_val_diff = [{
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "function": {"name": "fn", "arguments": '{"a": 2, "b": true}'}}],
        }]
        self.assertIs(cache.restore_messages(caller, msgs_val_diff), msgs_val_diff)

    def test_security_domain_isolation_and_no_raw_values_retained(self) -> None:
        cache = ToolArgOrderCache()
        caller_a = cache.caller_hash("tenant-A")
        caller_b = cache.caller_hash("tenant-B")
        secret_val = "TOP_SECRET_VALUE_991188"
        emitted = [{
            "id": "call_sec",
            "type": "function",
            "function": {"name": "run", "arguments": f'{{"z":"{secret_val}","a":1}}'},
        }]
        cache.record(caller_a, emitted)

        # Ensure raw value is NOT retained anywhere in cache entry repr
        self.assertNotIn(secret_val, repr(cache._entries))

        # Tenant B must NOT match Tenant A's record
        msgs_b = [{
            "role": "assistant",
            "tool_calls": [{"id": "call_sec", "function": {"name": "run", "arguments": f'{{"a":1,"z":"{secret_val}"}}'}}],
        }]
        self.assertIs(cache.restore_messages(caller_b, msgs_b), msgs_b)

    def test_lru_and_ttl_bounds(self) -> None:
        cache = ToolArgOrderCache(max_entries=2, ttl_s=0.05)
        caller = cache.caller_hash("")
        for i in range(3):
            cache.record(caller, [{"id": f"c{i}", "function": {"name": "f", "arguments": f'{{"b":{i},"a":0}}'}}])
        self.assertEqual(len(cache._entries), 2)
        time.sleep(0.06)
        msgs = [{"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "f", "arguments": '{"a":0,"b":2}'}}]}]
        self.assertIs(cache.restore_messages(caller, msgs), msgs)

    def test_parallel_split_preserves_exact_text_and_boundaries(self) -> None:
        blocks = [f"Section {i}\n" + ("alpha beta gamma delta 12345\n" * 40) for i in range(80)]
        text = "\n\n".join(blocks)
        chunks = split_for_parallel_encode(text, min_chunk=16384)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        for ch in chunks[:-1]:
            self.assertTrue(ch.endswith("\n\n"))
        for ch in chunks[1:]:
            self.assertTrue(ch[0].isalnum())


if __name__ == "__main__":
    unittest.main()
