"""Thin OpenAI-compatible chat client (Groq by default; also works with OpenAI or a local
Ollama server via base_url). Adds: on-disk response cache (reproducible evaluation and
no repeated API cost), retries with exponential back-off (free-tier rate limits), and
latency / token accounting for experiment G."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path


class LLMQuotaExceeded(RuntimeError):
    """Daily token/request quota exhausted: retrying is pointless until the quota resets."""


class LLM:
    # provider prefixes: "ollama:qwen2.5:3b" (local, free, no limits), "cerebras:gpt-oss-120b";
    # no prefix = the provider configured in config.yaml (Groq)
    PROVIDERS = {"ollama": ("http://localhost:11434/v1", None), "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY")}

    def __init__(self, cfg: dict, model: str | None = None):
        c = cfg["llm"]
        self.model = model or c["model"]
        self.base_url, self.temperature, self.max_tokens = c["base_url"], c["temperature"], c["max_tokens"]
        self.cache = Path(c["cache_dir"])
        self.cache.mkdir(parents=True, exist_ok=True)
        self.provider, self.api_model, key_env = "groq", self.model, c["api_key_env"]
        prefix = self.model.split(":", 1)[0]
        if prefix in self.PROVIDERS:
            self.provider, self.api_model = prefix, self.model.split(":", 1)[1]
            self.base_url, key_env = self.PROVIDERS[prefix]
        key = os.environ.get(key_env, "") if key_env else "ollama"
        if not key:
            raise RuntimeError(f"Environment variable {key_env} not set")
        from openai import OpenAI

        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=600)

    def chat(self, messages: list[dict], max_tokens: int | None = None, use_cache: bool = True) -> dict:
        payload = {"model": self.api_model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": max_tokens or self.max_tokens}
        cache_key = {**payload, "provider": self.provider}
        h = hashlib.sha256(json.dumps(cache_key if self.provider != "groq" else payload, sort_keys=True).encode()).hexdigest()[:24]
        f = self.cache / f"{h}.json"
        if use_cache and f.exists():
            out = json.loads(f.read_text())
            out["cached"] = True
            return out
        extra = {"reasoning_effort": "low"} if "gpt-oss" in self.api_model and self.provider != "ollama" else {}
        for attempt in range(6):
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(**payload, extra_body=extra or None)
                out = {"text": r.choices[0].message.content or "", "latency_s": round(time.perf_counter() - t0, 3),
                       "prompt_tokens": getattr(r.usage, "prompt_tokens", None),
                       "completion_tokens": getattr(r.usage, "completion_tokens", None), "model": self.model,
                       "cached": False}
                f.write_text(json.dumps(out))
                return out
            except Exception as e:  # rate limit / transient
                msg = str(e)
                if re.search(r"per day|\bTPD\b|\bRPD\b", msg):
                    raise LLMQuotaExceeded(msg[:300]) from e
                hint = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
                wait = (int(hint.group(1) or 0) * 60 + float(hint.group(2)) + 1) if hint else min(60, 2 ** attempt * 2)
                print(f"LLM error ({type(e).__name__}: {msg[:160]}), retrying in {wait:.0f}s")
                time.sleep(wait)
        raise RuntimeError("LLM call failed after retries")


def maybe_llm(cfg: dict, model: str | None = None):
    if not cfg["llm"].get("enabled", True):
        return None
    try:
        return LLM(cfg, model)
    except Exception as e:
        print("LLM disabled:", e)
        return None
