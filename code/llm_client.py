"""Lightweight LLM client (httpx-based) with token/cost tracking and multimodal support."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from config import MODEL_PRICING_PER_1M


@dataclass
class UsageRecord:
    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_p, out_p = MODEL_PRICING_PER_1M.get(self.model, (0.15, 0.60))
        return (self.input_tokens / 1_000_000.0) * in_p + (
            self.output_tokens / 1_000_000.0
        ) * out_p


@dataclass
class UsageTracker:
    records: dict[tuple[str, str], UsageRecord] = field(default_factory=dict)

    def add(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> None:
        key = (provider, model)
        if key not in self.records:
            self.records[key] = UsageRecord(provider=provider, model=model)
        rec = self.records[key]
        rec.calls += 1
        rec.input_tokens += int(input_tokens)
        rec.output_tokens += int(output_tokens)

    def render_markdown(self, num_requests: int) -> str:
        total_calls = sum(r.calls for r in self.records.values())
        total_in = sum(r.input_tokens for r in self.records.values())
        total_out = sum(r.output_tokens for r in self.records.values())
        total_tok = total_in + total_out
        total_cost = sum(r.estimated_cost_usd for r in self.records.values())
        denom = max(num_requests, 1)

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Requests processed:** {num_requests}",
            f"- **Total model calls:** {total_calls}",
            f"- **Total input tokens:** {total_in:,}",
            f"- **Total output tokens:** {total_out:,}",
            f"- **Total tokens:** {total_tok:,}",
            f"- **Average tokens per request:** {total_tok / denom:,.2f}",
            f"- **Estimated total cost (USD):** ${total_cost:.6f}",
            f"- **Estimated cost per request (USD):** ${total_cost / denom:.6f}",
            "",
            "## Breakdown by Provider and Model",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        if not self.records:
            lines.append("| none (deterministic mode) | n/a | 0 | 0 | 0 | 0 | $0.000000 |")
        else:
            for r in sorted(self.records.values(), key=lambda x: (x.provider, x.model)):
                lines.append(
                    f"| {r.provider} | {r.model} | {r.calls} | {r.input_tokens:,} | "
                    f"{r.output_tokens:,} | {r.total_tokens:,} | ${r.estimated_cost_usd:.6f} |"
                )
        lines.append("")
        return "\n".join(lines)


class LLMClient:
    """Unified Gemini / OpenAI REST client using httpx."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        self.tracker = tracker or UsageTracker()
        self.gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.openai_key = os.environ.get("OPENAI_API_KEY")

        if provider:
            self.provider = provider
        elif self.gemini_key:
            self.provider = "google"
        elif self.openai_key:
            self.provider = "openai"
        else:
            self.provider = "none"

        if model:
            self.model = model
        elif self.provider == "google":
            self.model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        elif self.provider == "openai":
            self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        else:
            self.model = "none"

        self._http = httpx.Client(timeout=90.0)

    @property
    def is_available(self) -> bool:
        return self.provider in ("google", "openai")

    def close(self) -> None:
        self._http.close()

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        media_paths: list[str] | None = None,
        max_retries: int = 4,
    ) -> dict[str, Any] | None:
        if not self.is_available:
            return None

        for attempt in range(max_retries):
            try:
                if self.provider == "google":
                    return self._call_gemini(system_prompt, user_prompt, media_paths)
                if self.provider == "openai":
                    return self._call_openai(system_prompt, user_prompt, media_paths)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if attempt == max_retries - 1:
                    print(f"[LLMClient] HTTP {status} after {max_retries} attempts")
                    return None
                wait_s = 2.5 * (attempt + 1) if status in (429, 500, 502, 503, 504) else 1.5
                time.sleep(wait_s)
            except Exception as exc:
                if attempt == max_retries - 1:
                    print(f"[LLMClient] Call failed after {max_retries} attempts: {type(exc).__name__}")
                    return None
                time.sleep(1.5 * (attempt + 1))
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        media_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.gemini_key}"
        )
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for mp in media_paths or []:
            p = Path(mp)
            if p.is_file() and p.stat().st_size <= 8 * 1024 * 1024:
                mime, _ = mimetypes.guess_type(str(p))
                if mime and (mime.startswith("image/") or mime == "video/mp4"):
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        resp = self._http.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usageMetadata", {})
        self.tracker.add(
            "google",
            self.model,
            usage.get("promptTokenCount", 0),
            usage.get("candidatesTokenCount", 0),
        )
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        media_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        url = "https://api.openai.com/v1/chat/completions"
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for mp in media_paths or []:
            p = Path(mp)
            if p.is_file() and p.stat().st_size <= 4 * 1024 * 1024:
                mime, _ = mimetypes.guess_type(str(p))
                if mime and mime.startswith("image/"):
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    content.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    )

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        resp = self._http.post(
            url,
            headers={"Authorization": f"Bearer {self.openai_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        self.tracker.add(
            "openai",
            self.model,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )
        text = data["choices"][0]["message"]["content"]
        return json.loads(text)
