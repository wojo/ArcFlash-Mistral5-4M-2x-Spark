#!/usr/bin/env python3
"""Bounded, value-free tool-argument JSON key-order preservation for multi-turn KV prefix reuse.

Records only a salted SHA-256 digest of the typed JSON value alongside the emitted key-order tree
(keys only, zero raw values retained). On subsequent turns from the same security domain, if a
client re-serializes a prior assistant tool call with reordered keys (e.g. sort_keys=True) while
preserving the exact call ID, function name, and typed value, this cache restores the model's
original key order so the Tekken prompt stays an exact token prefix.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")
        out[k] = v
    return out


def _typed_canonical(val: Any) -> Any:
    """Tag primitives by exact Python type so True != 1 and 1 != 1.0."""
    if val is None:
        return ["null"]
    if isinstance(val, bool):
        return ["bool", val]
    if isinstance(val, int):
        return ["int", val]
    if isinstance(val, float):
        return ["float", repr(val)]
    if isinstance(val, str):
        return ["str", val]
    if isinstance(val, list):
        return ["list", [_typed_canonical(x) for x in val]]
    if isinstance(val, dict):
        return ["dict", [[k, _typed_canonical(val[k])] for k in sorted(val.keys())]]
    raise TypeError(f"unsupported JSON type: {type(val).__name__}")


def _extract_key_tree(val: Any) -> Any:
    """Return a structure containing ONLY dict key ordering (never raw values)."""
    if isinstance(val, dict):
        return ("d", tuple((k, _extract_key_tree(v)) for k, v in val.items()))
    if isinstance(val, list):
        return ("l", tuple(_extract_key_tree(x) for x in val))
    return None


def _apply_key_tree(val: Any, tree: Any) -> Any:
    """Reorder dict keys in `val` according to `tree` (assumes exact typed equality)."""
    if isinstance(val, dict) and isinstance(tree, tuple) and len(tree) == 2 and tree[0] == "d":
        entries = tree[1]
        if len(entries) != len(val):
            return val
        out: dict[str, Any] = {}
        for k, subtree in entries:
            if k not in val:
                return val
            out[k] = _apply_key_tree(val[k], subtree)
        return out
    if isinstance(val, list) and isinstance(tree, tuple) and len(tree) == 2 and tree[0] == "l":
        entries = tree[1]
        if len(entries) != len(val):
            return val
        return [_apply_key_tree(x, st) for x, st in zip(val, entries)]
    return val


def _typed_digest(salt: bytes, caller_hash: str, call_id: str, fn_name: str, obj: Any) -> bytes:
    payload = json.dumps(_typed_canonical(obj), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h = hashlib.sha256()
    h.update(salt)
    h.update(b"\x00")
    h.update(caller_hash.encode("utf-8"))
    h.update(b"\x00")
    h.update(call_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(fn_name.encode("utf-8"))
    h.update(b"\x00")
    h.update(payload)
    return h.digest()


class ToolArgOrderCache:
    """Thread-safe bounded LRU+TTL cache of emitted tool-call argument key orders."""

    def __init__(self, max_entries: int = 2048, ttl_s: float = 3600.0) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl_s = float(ttl_s)
        self._salt = os.urandom(16)
        self._lock = threading.Lock()
        # key: (caller_hash, call_id, fn_name) -> (expires_at, digest, key_tree, compact_sep)
        self._entries: OrderedDict[tuple[str, str, str], tuple[float, bytes, Any, bool]] = OrderedDict()

    def caller_hash(self, auth_token: str | None) -> str:
        raw = (auth_token or "").encode("utf-8")
        return hashlib.sha256(self._salt + b"\x1f" + raw).hexdigest()

    def _evict_expired(self, now: float) -> None:
        while self._entries:
            _, (exp, _, _, _) = next(iter(self._entries.items()))
            if exp > now:
                break
            self._entries.popitem(last=False)

    def record(self, caller_hash: str, tool_calls: list[dict[str, Any]] | None) -> int:
        if not tool_calls:
            return 0
        now = time.monotonic()
        exp = now + self._ttl_s
        stored = 0
        with self._lock:
            self._evict_expired(now)
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                call_id = tc.get("id")
                fn = tc.get("function")
                if not isinstance(call_id, str) or not call_id or not isinstance(fn, dict):
                    continue
                fn_name = fn.get("name")
                raw_args = fn.get("arguments")
                if not isinstance(fn_name, str) or not fn_name or not isinstance(raw_args, str):
                    continue
                try:
                    parsed = json.loads(raw_args, object_pairs_hook=_unique_object_pairs)
                except Exception:
                    continue
                if not isinstance(parsed, dict) or not parsed:
                    continue
                compact_sep = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False) == raw_args
                digest = _typed_digest(self._salt, caller_hash, call_id, fn_name, parsed)
                tree = _extract_key_tree(parsed)
                key = (caller_hash, call_id, fn_name)
                self._entries[key] = (exp, digest, tree, compact_sep)
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
                stored += 1
        return stored

    def restore_messages(self, caller_hash: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not messages:
            return messages
        now = time.monotonic()
        out: list[dict[str, Any]] | None = None
        for mi, m in enumerate(messages):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                if out is not None:
                    out.append(m)
                continue
            raw_tcs = m.get("tool_calls")
            if not isinstance(raw_tcs, list) or not raw_tcs:
                if out is not None:
                    out.append(m)
                continue
            new_tcs: list[Any] | None = None
            for ti, tc in enumerate(raw_tcs):
                restored_tc = self._maybe_restore_call(caller_hash, tc, now)
                if restored_tc is not tc:
                    if new_tcs is None:
                        new_tcs = list(raw_tcs[:ti])
                    new_tcs.append(restored_tc)
                elif new_tcs is not None:
                    new_tcs.append(tc)
            if new_tcs is not None:
                if out is None:
                    out = list(messages[:mi])
                out.append({**m, "tool_calls": new_tcs})
            elif out is not None:
                out.append(m)
        return out if out is not None else messages

    def _maybe_restore_call(self, caller_hash: str, tc: Any, now: float) -> Any:
        if not isinstance(tc, dict):
            return tc
        call_id = tc.get("id")
        fn = tc.get("function")
        if not isinstance(call_id, str) or not call_id or not isinstance(fn, dict):
            return tc
        fn_name = fn.get("name")
        raw_args = fn.get("arguments")
        if not isinstance(fn_name, str) or not fn_name:
            return tc
        key = (caller_hash, call_id, fn_name)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return tc
            exp, digest, tree, compact_sep = entry
            if exp <= now:
                self._entries.pop(key, None)
                return tc
            self._entries.move_to_end(key)

        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args, object_pairs_hook=_unique_object_pairs)
            except Exception:
                return tc
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            return tc

        if not isinstance(parsed, dict) or not parsed:
            return tc
        if _typed_digest(self._salt, caller_hash, call_id, fn_name, parsed) != digest:
            return tc
        if isinstance(raw_args, str) and _extract_key_tree(parsed) == tree:
            return tc
        reordered = _apply_key_tree(parsed, tree)
        if compact_sep:
            restored_str = json.dumps(reordered, separators=(",", ":"), ensure_ascii=False)
        else:
            restored_str = json.dumps(reordered, ensure_ascii=False)
        if isinstance(raw_args, str) and restored_str == raw_args:
            return tc
        return {**tc, "function": {**fn, "arguments": restored_str}}
