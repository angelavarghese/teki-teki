"""One chat-completion call over a chain of free-tier providers (OpenAI-compatible endpoints).

Default chain (override with WIDEANGLE_LLM_CHAIN, e.g. "groq:openai/gpt-oss-120b,gemini:gemini-2.5-flash"):
    1. Groq   openai/gpt-oss-120b   - fast, strong tool calling
    2. Gemini (GEMINI_MODEL, default gemini-2.5-flash) - only if GEMINI_API_KEY is valid
    3. Groq   qwen/qwen3.8-27b      - separate per-model rate limit on Groq
    4. Groq   openai/gpt-oss-20b    - last resort, also its own rate limit

On a rate limit, timeout, connection problem or server error, the same request moves to the next
link at once (no SDK retry/backoff: a fallback model answers faster than waiting out a limit). A link whose key is rejected is disabled for the rest of the process.
Keys are read from .env and never logged.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=True)  # project .env beats stale OS-level vars
log = logging.getLogger("wideangle.llm")

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}
KEY_VARS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
DEFAULT_CHAIN = (f"groq:{os.environ.get('GROQ_MODEL', 'openai/gpt-oss-120b')},"
                 f"gemini:{os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')},"
                 f"groq:{os.environ.get('GROQ_FALLBACK_MODEL', 'qwen/qwen3.8-27b')},"
                 "groq:openai/gpt-oss-20b")
# Ask each model to think briefly: measured 2x faster for gpt-oss, same answer quality here.
# (gpt-oss rejects "none"; qwen thinks more on "low" than by default.)
REASONING_EFFORT = {"openai/gpt-oss": "low", "gemini": "low", "qwen/": "none"}


def _effort(model: str) -> str | None:
    if os.environ.get("WIDEANGLE_REASONING", "fast") != "fast":
        return None
    return next((v for k, v in REASONING_EFFORT.items() if model.startswith(k)), None)


RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
             openai.InternalServerError)


GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"  # documented value for foreign history


def _sign_for_gemini(messages: list[dict]) -> list[dict]:
    """Gemini rejects tool calls without a thought_signature. Calls made by another model (a Groq
    link earlier in the same conversation, after a fallback) get Google's documented placeholder."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if m.get("role") == "assistant" and calls and any("extra_content" not in c for c in calls):
            m = {**m, "tool_calls": [
                c if "extra_content" in c else
                {**c, "extra_content": {"google": {"thought_signature": GEMINI_SKIP_SIGNATURE}}}
                for c in calls]}
        out.append(m)
    return out


# Vocabulary hint so Whisper spells domain words the way the tools expect.
STT_HINT = ("Wide Angle, F&I, advisor 7, advisor 22, store 3, GAP, VSC, attach rate, rate markup, "
            "payment packing, compliance, escalate, coach, monitor, dismiss.")


class LLMUnavailable(RuntimeError):
    """Every provider in the chain failed. Message is safe to show to users."""


@dataclass
class Link:
    provider: str
    model: str
    client: OpenAI
    disabled_reason: str | None = None


@dataclass
class LLMClient:
    links: list[Link] = field(default_factory=list)

    @classmethod
    def from_env(cls, chain: str | None = None, timeout: float = 30.0) -> "LLMClient":
        links = []
        for item in (chain or os.environ.get("WIDEANGLE_LLM_CHAIN") or DEFAULT_CHAIN).split(","):
            provider, _, model = item.strip().partition(":")
            key = os.environ.get(KEY_VARS.get(provider, ""), "").strip()
            if provider not in BASE_URLS or not key or not model:
                continue
            links.append(Link(provider, model, OpenAI(api_key=key, base_url=BASE_URLS[provider],
                                                      timeout=timeout, max_retries=0)))
        return cls(links)

    @property
    def available(self) -> list[str]:
        return [f"{l.provider}:{l.model}" for l in self.links if not l.disabled_reason]

    def status(self) -> dict:
        return {"configured": bool(self.available),
                "chain": [{"provider": l.provider, "model": l.model,
                           "status": l.disabled_reason or "ready"} for l in self.links]}

    def transcribe(self, audio: bytes, filename: str = "question.webm") -> str:
        """Speech to text with Groq Whisper (free tier). Raises LLMUnavailable without Groq."""
        link = next((l for l in self.links if l.provider == "groq"
                     and l.disabled_reason != "key rejected"), None)
        if link is None:
            raise LLMUnavailable("Voice input needs a Groq key in .env.")
        try:
            r = link.client.audio.transcriptions.create(
                model=os.environ.get("WIDEANGLE_STT_MODEL", "whisper-large-v3-turbo"),
                file=(filename, audio), language="en", temperature=0.0, prompt=STT_HINT)
        except openai.APIError as e:
            log.warning("transcription failed: %s", type(e).__name__)
            raise LLMUnavailable("Couldn't transcribe the recording. Try again or type it.") from None
        return (r.text or "").strip()

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 temperature: float = 0.2, max_tokens: int = 1500):
        """Return (message, used_link_name). `message` is the OpenAI-style assistant message."""
        errors = []
        for link in self.links:
            if link.disabled_reason:
                continue
            msgs = _sign_for_gemini(messages) if link.provider == "gemini" else messages
            kwargs = dict(model=link.model, messages=msgs, temperature=temperature,
                          max_tokens=max_tokens)
            if tools:
                kwargs.update(tools=tools, tool_choice="auto")
            if effort := _effort(link.model):
                kwargs["reasoning_effort"] = effort
            try:
                resp = link.client.chat.completions.create(**kwargs)
                return resp.choices[0].message, f"{link.provider}:{link.model}"
            except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                link.disabled_reason = "key rejected"
                errors.append(f"{link.provider}: key rejected")
                log.warning("%s disabled: %s", link.provider, type(e).__name__)
            except openai.BadRequestError as e:
                # Gemini reports a bad key as 400; treat that as a disabled link too.
                if "api key" in (str(e) + str(getattr(e, "body", ""))).lower():
                    link.disabled_reason = "key rejected"
                    errors.append(f"{link.provider}: key rejected")
                else:
                    errors.append(f"{link.provider}:{link.model}: bad request")
                    log.warning("bad request on %s: %s", link.model, str(getattr(e, "body", e))[:300])
            except openai.NotFoundError:
                link.disabled_reason = "model not found"
                errors.append(f"{link.provider}:{link.model}: model not found")
            except RETRYABLE as e:
                errors.append(f"{link.provider}:{link.model}: {type(e).__name__}")
                log.warning("falling back from %s: %s", link.model, type(e).__name__)
        raise LLMUnavailable("The AI service is unavailable right now ("
                             + "; ".join(errors or ["no provider configured"]) + ").")
