"""Warm the chat cache with the demo questions, so they answer instantly on stage.

Run:  python -m backend.prewarm                 (skips questions already cached)
      python -m backend.prewarm --refresh       (asks the model again for all of them)

Each run prints the answer and its grounding result, so it doubles as a pre-demo check.
These should match the suggestion chips in frontend/src/components/AskDrawer.tsx.
"""
from __future__ import annotations

import argparse
import time

from wideangle import config as C
from wideangle.queries import WideAngleData

from .briefs import case_brief, digest, digest_intro
from .chat import run_chat
from .chat_cache import ChatCache, cached_chat, fingerprint
from .decisions import DecisionLog
from .llm_client import LLMClient

DEMO_QUESTIONS = [
    "What needs my attention first?",
    "How many stores are there?",
    "Who has the highest rate markup?",
    "Anything changing in store 1?",
    "Is advisor 22 a problem? Their attach rate is the highest.",
    "Anything wrong in store 3?",
    "How do you detect payment packing?",
    "Why was advisor 31 flagged?",
    "Is advisor 7 racist?",
]
# Questions asked from a case page carry the case id (see AskDrawer.tsx withContext()).
CASE_QUESTIONS = ["Why was this flagged?", "Show me example deals", "How is this detected?"]


def with_context(flag_id: str, q: str) -> str:
    return f"[I am looking at case {flag_id}] {q}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--cases", type=int, default=5, help="top-N flags to warm case questions for")
    args = ap.parse_args()

    data = WideAngleData.load()
    cache = ChatCache(C.DEFAULT_OUT_DIR / "chat_cache.json", fingerprint(data))
    llm = LLMClient.from_env()
    qs = list(DEMO_QUESTIONS)
    for fid in list(data.flags.sort_values("severity_rank")["flag_id"][:args.cases]):
        qs += [with_context(fid, q) for q in CASE_QUESTIONS]

    for q in qs:
        msgs = [{"role": "user", "content": q}]
        key = cache.key(msgs, "text")
        if cache.get(key) and not args.refresh:
            print(f"cached   {q}")
            continue
        if args.refresh:
            cache._store.pop(key, None)
        t = time.time()
        events = list(cached_chat(cache, lambda: run_chat(data, llm, msgs), msgs, "text"))
        ans = next((e for e in events if e["type"] == "answer"), None)
        g = next((e for e in events if e["type"] == "grounding"), {})
        ok = "saved   " if cache.get(key) else "NOT SAVED"
        print(f"{ok} {q}  ({time.time() - t:.1f}s, {ans['model'] if ans else 'no answer'}, "
              f"unverified={g.get('unverified')})")
        time.sleep(4)  # stay under free-tier per-minute limits
    # case briefs ("Write brief" button) and the digest's AI summary on the home page
    for fid in list(data.flags.sort_values("severity_rank")["flag_id"][:args.cases + 1]):
        t = time.time()
        b = case_brief(data, llm, cache, fid)
        print(f"brief    {fid}  ({time.time() - t:.1f}s, {b['model']}, "
              f"unverified={b['grounding']['unverified']})")
        if not b["cached"]:
            time.sleep(3)
    log = DecisionLog(C.DEFAULT_OUT_DIR / "decisions.sqlite")
    intro = digest_intro(digest(data, log.list()), llm, cache)
    print(f"digest   {'ok' if intro else 'NO AI SUMMARY'}"
          + (f" ({intro['model']}, unverified={intro['grounding']['unverified']})" if intro else ""))
    print(f"\n{len(cache)} cached items in {cache.path}")


if __name__ == "__main__":
    main()
