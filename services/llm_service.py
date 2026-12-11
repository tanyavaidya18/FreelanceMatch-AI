"""
LLM access for the chatbot (Phase 17) and writing assistant (Phase 19).

    result = generate(prompt, system=None, max_tokens=600)   -> LLMResult(text, provider, used_fallback, error_kind)

* Config.AI_PROVIDER selects none | gemini | openai. API keys come from the environment ONLY (Config), are never
  logged, stored or returned. With provider "none" (or a missing key) no network call is made.
* Any failure (timeout, HTTP error, quota/429, bad payload) returns used_fallback=True with an error_kind, so callers
  switch to their rule-based / template path automatically. This module never raises.
* PRIVACY: prompts are scrubbed (e-mail addresses, phone numbers, password-like strings) before leaving the process.
  Callers must additionally never put private data in prompts; chatbot/assistant prompts only carry public listing
  facts and the signed-in user's own skills/profile text.
"""

import logging
import re
from dataclasses import dataclass

import requests

from config import Config

logger = logging.getLogger(__name__)

PROVIDERS = ("gemini", "openai")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
_SECRET = re.compile(r"(?i)\b(password|passwd|pwd|api[_ -]?key|secret|token)\s*[:=]\s*\S+")


@dataclass
class LLMResult:
    text: str
    provider: str            # provider that answered, or the one attempted; "none" when not configured
    used_fallback: bool      # True: no usable LLM text, the caller must use its rule-based path
    error_kind: str = None   # no_provider | no_key | quota | timeout | http | bad_response | empty


def scrub(text):
    """Remove e-mail addresses, phone numbers and password/key assignments from outgoing text."""
    text = _EMAIL.sub("[email removed]", text or "")
    text = _SECRET.sub("[secret removed]", text)
    return _PHONE.sub("[phone removed]", text)


def configured_provider():
    """The provider that would really be used: gemini/openai only when selected AND a key exists, else 'none'."""
    provider = (Config.AI_PROVIDER or "none").strip().lower()
    if provider == "gemini" and Config.GEMINI_API_KEY:
        return "gemini"
    if provider == "openai" and Config.OPENAI_API_KEY:
        return "openai"
    return "none"


def status():
    """Safe description for the UI (never includes a key)."""
    provider = configured_provider()
    return {"provider": provider, "label": {"gemini": "Gemini", "openai": "OpenAI"}.get(provider, "Local rules")}


def _gemini(prompt, system, max_tokens):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{Config.GEMINI_MODEL}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.4}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    response = requests.post(url, json=body, headers={"x-goog-api-key": Config.GEMINI_API_KEY},
                             timeout=Config.AI_TIMEOUT_SECONDS)
    return response, lambda data: data["candidates"][0]["content"]["parts"][0]["text"]


def _openai(prompt, system, max_tokens):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    response = requests.post("https://api.openai.com/v1/chat/completions",
                             json={"model": Config.OPENAI_MODEL, "messages": messages, "max_tokens": max_tokens,
                                   "temperature": 0.4},
                             headers={"Authorization": f"Bearer {Config.OPENAI_API_KEY}"},
                             timeout=Config.AI_TIMEOUT_SECONDS)
    return response, lambda data: data["choices"][0]["message"]["content"]


def generate(prompt, system=None, max_tokens=600):
    requested = (Config.AI_PROVIDER or "none").strip().lower()
    provider = configured_provider()
    if provider == "none":
        kind = "no_key" if requested in PROVIDERS else "no_provider"
        return LLMResult("", "none", True, kind)
    prompt, system = scrub(prompt)[:12000], scrub(system) if system else None
    try:
        response, extract = (_gemini if provider == "gemini" else _openai)(prompt, system, int(max_tokens))
    except requests.Timeout:
        return LLMResult("", provider, True, "timeout")
    except requests.RequestException:
        logger.warning("LLM request failed (%s)", provider)
        return LLMResult("", provider, True, "http")
    if response.status_code == 429:
        return LLMResult("", provider, True, "quota")
    if response.status_code >= 400:
        logger.warning("LLM %s returned HTTP %s", provider, response.status_code)
        return LLMResult("", provider, True, "http")
    try:
        text = str(extract(response.json()) or "").strip()
    except Exception:
        return LLMResult("", provider, True, "bad_response")
    if not text:
        return LLMResult("", provider, True, "empty")
    return LLMResult(text, provider, False, None)
