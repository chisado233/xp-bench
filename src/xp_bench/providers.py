"""Standard open-source LLM provider hub for XP-Bench.

Supports any OpenAI-compatible Chat Completions endpoint (`provider: openai_compat`)
and Anthropic Messages API (`provider: anthropic`) via environment variables.
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


def _resolve_api_key(model_cfg: dict[str, Any], default_env: str) -> str:
    env_name = model_cfg.get("api_key_env") or default_env
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise RuntimeError(
            f"Missing API key for model '{model_cfg.get('id')}': "
            f"please set environment variable `{env_name}`."
        )
    return key


class OpenAICompatClient:
    """Thread-safe OpenAI-compatible `/chat/completions` client with retries."""

    def __init__(self, timeout: float = 180.0, max_retries: int = 5) -> None:
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        *,
        base_url: str,
        api_key: str,
        model_id: str,
        messages: list[dict[str, str]],
        system: str | None = None,
        temperature: float | None = 0.8,
        max_tokens: int = 4096,
        sem: threading.Semaphore | None = None,
    ) -> dict[str, Any]:
        full_msgs: list[dict[str, str]] = []
        if system:
            full_msgs.append({"role": "system", "content": system})
        full_msgs.extend(messages)

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": full_msgs,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                if sem is not None:
                    sem.acquire()
                try:
                    with httpx.Client(timeout=self.timeout) as client:
                        resp = client.post(url, headers=headers, json=payload)
                finally:
                    if sem is not None:
                        sem.release()

                dt = time.time() - t0
                if resp.status_code == 400 and "temperature" in payload and "temperature" in resp.text.lower():
                    payload.pop("temperature", None)
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in response: {str(data)[:300]}")
                msg = choices[0].get("message") or {}
                content = msg.get("content", "")
                if isinstance(content, list):
                    text = "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") in ("text", "output_text")
                    ).strip()
                else:
                    text = str(content or "").strip()
                if not text:
                    raise RuntimeError(f"Empty assistant content for {model_id}")

                return {
                    "text": text,
                    "latency_s": round(dt, 2),
                    "usage": data.get("usage", {}),
                }
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    is_rate = any(code in str(e) for code in ("429", "529", "503", "overloaded"))
                    wait = (2.5 * (1.8 ** (attempt - 1))) if is_rate else (2.0 * attempt)
                    time.sleep(min(wait + random.uniform(0.2, 1.2), 30.0))
        raise RuntimeError(f"OpenAI-compatible call failed for {model_id}: {last_err}")


class AnthropicClient:
    """Thread-safe Anthropic Messages API (`/v1/messages`) client with retries."""

    def __init__(self, timeout: float = 180.0, max_retries: int = 5) -> None:
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        *,
        base_url: str,
        api_key: str,
        model_id: str,
        messages: list[dict[str, str]],
        system: str | None = None,
        temperature: float | None = 0.8,
        max_tokens: int = 4096,
        sem: threading.Semaphore | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature

        url = base_url.rstrip("/")
        if not url.endswith("/messages"):
            url = f"{url}/v1/messages" if not url.endswith("/v1") else f"{url}/messages"

        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                if sem is not None:
                    sem.acquire()
                try:
                    with httpx.Client(timeout=self.timeout) as client:
                        resp = client.post(url, headers=headers, json=payload)
                finally:
                    if sem is not None:
                        sem.release()

                dt = time.time() - t0
                if resp.status_code == 400 and "temperature" in payload and "temperature" in resp.text.lower():
                    payload.pop("temperature", None)
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

                data = resp.json()
                blocks = data.get("content") or []
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                if not text:
                    raise RuntimeError(f"Empty Anthropic text blocks for {model_id}")
                return {
                    "text": text,
                    "latency_s": round(dt, 2),
                    "usage": data.get("usage", {}),
                }
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    is_rate = any(code in str(e) for code in ("429", "529", "503", "overloaded"))
                    wait = (2.5 * (1.8 ** (attempt - 1))) if is_rate else (2.0 * attempt)
                    time.sleep(min(wait + random.uniform(0.2, 1.2), 30.0))
        raise RuntimeError(f"Anthropic call failed for {model_id}: {last_err}")


class ProviderHub:
    """Shared HTTP client & per-model concurrency limiter registry."""

    def __init__(self, workdir: Path, provider_limits: dict[str, Any] | None = None) -> None:
        self.workdir = workdir
        self.limits = provider_limits or {}
        self.openai = OpenAICompatClient()
        self.anthropic = AnthropicClient()
        self._sems: dict[str, threading.Semaphore] = {}
        self._lock = threading.Lock()

    def get_semaphore(self, model_cfg: dict[str, Any]) -> threading.Semaphore:
        mid = str(model_cfg.get("api_model") or model_cfg.get("id") or "default")
        with self._lock:
            if mid not in self._sems:
                per_model = (self.limits.get("per_model_concurrency") or {}).get(mid)
                limit = int(per_model or model_cfg.get("concurrency") or 4)
                self._sems[mid] = threading.Semaphore(max(1, limit))
            return self._sems[mid]

    def call_chat(
        self,
        model_cfg: dict[str, Any],
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> dict[str, Any]:
        provider = (model_cfg.get("provider") or "openai_compat").strip().lower()
        api_model = str(model_cfg.get("api_model") or model_cfg["id"])
        temperature = model_cfg.get("temperature", 0.8)
        max_tokens = int(model_cfg.get("max_tokens", 4096))
        sem = self.get_semaphore(model_cfg)

        if provider in ("openai", "openai_compat"):
            base_url = (
                model_cfg.get("base_url")
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            )
            api_key = _resolve_api_key(model_cfg, "OPENAI_API_KEY")
            return self.openai.chat(
                base_url=base_url,
                api_key=api_key,
                model_id=api_model,
                messages=messages,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                sem=sem,
            )

        if provider == "anthropic":
            base_url = (
                model_cfg.get("base_url")
                or os.environ.get("ANTHROPIC_BASE_URL")
                or "https://api.anthropic.com"
            )
            api_key = _resolve_api_key(model_cfg, "ANTHROPIC_API_KEY")
            return self.anthropic.chat(
                base_url=base_url,
                api_key=api_key,
                model_id=api_model,
                messages=messages,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                sem=sem,
            )

        raise ValueError(
            f"Unsupported provider '{provider}' for model '{model_cfg.get('id')}'. "
            "Use 'openai_compat' or 'anthropic'."
        )


@dataclass
class ChatSession:
    """Stateful multi-turn conversation wrapper over ProviderHub."""

    model_cfg: dict[str, Any]
    system_prompt: str
    hub: ProviderHub
    is_multi_turn: bool = False
    history: list[dict[str, str]] = field(default_factory=list)
    total_latency_s: float = 0.0
    used_fallback: bool = False
    actual_provider: str = ""

    def send(self, user_message: str) -> str:
        self.actual_provider = str(self.model_cfg.get("provider") or "openai_compat")
        msgs = [*self.history, {"role": "user", "content": user_message}]
        res = self.hub.call_chat(
            model_cfg=self.model_cfg,
            messages=msgs,
            system=self.system_prompt,
        )
        reply = res["text"]
        self.total_latency_s += float(res.get("latency_s", 0.0))
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": reply})
        return reply


def one_shot_call(
    model_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    hub: ProviderHub,
    extra_cli_hint: str | None = None,
) -> dict[str, Any]:
    """Stateless single-turn call used by the anchored user simulator and blind judge panel."""
    del extra_cli_hint  # Unused for HTTP API providers
    return hub.call_chat(
        model_cfg=model_cfg,
        messages=[{"role": "user", "content": user_prompt}],
        system=system_prompt,
    )
