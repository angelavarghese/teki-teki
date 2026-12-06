"""Answer cache for the chat: replays a recorded run of the same conversation instantly.

Why it is safe: the data is a fixed engine output, so the same question over the same data gets
the same tool results. The key includes a fingerprint of that data, so re-running the engine
invalidates old entries. Only clean runs are stored (an answer, no error, nothing unverified).

Replayed answers are labelled: the answer event's model reads "cache (groq:...)", so nobody is
misled about what produced it. Disable with WIDEANGLE_CHAT_CACHE=0.

Warm it before a demo:  python -m backend.prewarm
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

REPLAY_DELAY = 0.12  # seconds between replayed events, so the UI still shows the steps


def fingerprint(data) -> str:
    """Changes whenever the engine output, the chat prompt or the tool set changes."""
    from .chat import SYSTEM_PROMPT, VOICE_ADDENDUM
    from .tools import TOOLS
    setup = hashlib.sha1((SYSTEM_PROMPT + VOICE_ADDENDUM + json.dumps(TOOLS, sort_keys=True))
                         .encode()).hexdigest()[:10]
    return (f"{len(data.deals)}:{len(data.flags)}:{setup}:"
            f"{'|'.join(map(str, data.flags['flag_id'][:50]))}")


def _norm(text: str) -> str:
    return " ".join(text.lower().split()).rstrip("?.! ")


class ChatCache:
    def __init__(self, path: Path | str, fingerprint: str):
        self.path, self.fingerprint = Path(path), fingerprint
        self.enabled = os.environ.get("WIDEANGLE_CHAT_CACHE", "1") != "0"
        self._lock = threading.Lock()
        try:
            self._store: dict = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._store = {}

    def key(self, messages: list[dict], channel: str) -> str:
        convo = [[m["role"], _norm(str(m.get("content", "")))] for m in messages]
        raw = json.dumps([self.fingerprint, channel, convo])
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def get(self, key: str) -> list[dict] | None:
        return self._store.get(key, {}).get("events") if self.enabled else None

    def put(self, key: str, question: str, events: list[dict]) -> bool:
        types = {e["type"] for e in events}
        grounding = next((e for e in events if e["type"] == "grounding"), {})
        if not self.enabled or "answer" not in types or "error" in types \
                or grounding.get("unverified"):
            return False
        with self._lock:
            self._store[key] = {"question": question, "saved": time.strftime("%Y-%m-%d %H:%M"),
                                "events": events}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._store, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        return True

    def __len__(self) -> int:
        return len(self._store)


def cached_chat(cache: ChatCache | None, run, messages: list[dict], channel: str,
                delay: float = REPLAY_DELAY) -> Iterator[dict]:
    """Yield events from the cache if present, else from run() (and record them)."""
    if cache is None:
        yield from run()
        return
    key = cache.key(messages, channel)
    hit = cache.get(key)
    if hit:
        for e in hit:
            if e["type"] == "answer":
                e = {**e, "model": f"cache ({e['model']})", "cached": True}
            if delay and e["type"] in ("tool_result", "answer"):
                time.sleep(delay)
            yield e
        return
    events = []
    for e in run():
        events.append(e)
        yield e
    question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    cache.put(key, question, events)
