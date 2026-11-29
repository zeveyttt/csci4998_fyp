from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

_IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class LLMError(RuntimeError):
    pass


class LLMClient:
    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class OpenAICompatClient(LLMClient):
    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.0, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def _chat(self, messages: list, json_mode: bool = False) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        attempts = [payload]
        if json_mode:
            attempts.append({k: v for k, v in payload.items()
                             if k != "response_format"})

        for attempt in attempts:
            req = urllib.request.Request(
                url,
                data=json.dumps(attempt).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                if json_mode and "response_format" in attempt and exc.code in (400, 422):
                    continue
                raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"LLM network error: {exc.reason}") from exc

            try:
                return data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMError(f"Unexpected LLM response shape: {data!r}") from exc

        raise LLMError("LLM request failed after retries")

    def complete(self, system: str, user: str) -> str:
        return self._chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])

    def complete_with_images(self, system: str, user_text: str,
                             image_paths: list, detail: str = "low",
                             json_mode: bool = False) -> str:
        content = [{"type": "text", "text": user_text}]
        for path in image_paths:
            p = Path(path)
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            mime = _IMAGE_MIME.get(p.suffix.lower(), "image/jpeg")
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64,{b64}",
                    "detail": detail,
                },
            })
        return self._chat([
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ], json_mode=json_mode)


class MockLLMClient(LLMClient):
    """Offline test client: returns empty so callers use the deterministic path."""

    def complete(self, system: str, user: str) -> str:
        return ""


def build_llm(settings) -> Optional[LLMClient]:
    """Build an LLM client from the app settings, or None if no LLM is wanted."""
    provider = (getattr(settings, "LLM_PROVIDER", "none") or "none").lower()
    if provider in ("none", ""):
        return None
    if provider == "mock":
        return MockLLMClient()
    return OpenAICompatClient(
        base_url=getattr(settings, "LLM_BASE_URL", "https://api.openai.com/v1"),
        api_key=getattr(settings, "LLM_API_KEY", ""),
        model=getattr(settings, "LLM_MODEL", "gpt-4o-mini"),
    )


SYSTEM_PROMPT = (
    "You are the reporting assistant of BAIFCNE, a before-and-after meal "
    "calorie and nutrition estimation system. You receive a JSON context that "
    "contains the measured food intake and nutrition facts retrieved from the "
    "USDA database.\n"
    "Rules:\n"
    "1. Use ONLY the numbers present in the context. Never recall, estimate or "
    "invent nutritional values from your own knowledge.\n"
    "2. Do not perform your own arithmetic; present the provided values verbatim.\n"
    "3. General health guidance is allowed, but keep it brief and clearly generic.\n"
    "4. Output ONLY valid JSON with the schema "
    '{"report": "<natural-language report>", "caveats": ["<string>..."]}. '
    "The report should present the provided numbers in natural language. "
    "Do not add any fields."
)


def build_user_prompt(context: dict, question: Optional[str] = None) -> str:
    text = "Context (source of truth):\n" + json.dumps(
        context, ensure_ascii=False, indent=2
    )
    if question:
        text += f"\n\nUser question: {question}"
    else:
        text += "\n\nGenerate a concise dietary report from this context."
    text += "\n\nReturn only JSON."
    return text


def _strip_fences(t: str) -> str:
    import re

    m = re.search(r"```(?:json)?\s*\n(.*?)\n?\s*```", t, re.DOTALL)
    return m.group(1).strip() if m else t


def _sanitize_json(t: str) -> str:
    import re

    t = re.sub(r"//[^\n]*", "", t)
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.DOTALL)
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    return t


def _try_loads(t: str) -> Optional[dict]:
    try:
        obj = json.loads(t)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def extract_json(text: str) -> Optional[dict]:
    """Extract a JSON object from model output, tolerating fences and small errors."""
    if not text:
        return None
    t = _strip_fences(text.strip())

    obj = _try_loads(t)
    if obj is not None:
        return obj

    t = _sanitize_json(t)
    obj = _try_loads(t)
    if obj is not None:
        return obj

    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return _try_loads(t[start:i + 1])
    return None
