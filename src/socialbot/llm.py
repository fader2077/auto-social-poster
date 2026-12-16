"""LLM clients with one `chat()` interface: local Ollama (default) or OpenAI (optional, for testing)."""
import json
import os
import re
from typing import List, Optional

import requests

# Project rule: 7B-class models only (qwen2.5:7b reports 7.6B parameters).
MAX_PARAMS_B = 8.0


class Ollama:
    def __init__(self, base_url: str, model: str, timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, system: str, user: str, schema: Optional[dict] = None, temperature: float = 0.4):
        """Return text, or a dict when `schema` (JSON Schema) is given (Ollama structured output)."""
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if schema:
            body["format"] = schema
        r = requests.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        text = r.json()["message"]["content"]
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return json.loads(text) if schema else text

    def check(self) -> List[str]:
        """Return problems with the configured model (missing, or larger than the 7B class)."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            return [f"Ollama not reachable at {self.base_url}: {e}"]
        installed = {m["name"]: m.get("details", {}) for m in r.json().get("models", [])}
        tag = self.model if ":" in self.model else f"{self.model}:latest"
        if tag not in installed:
            return [f"model not pulled: {self.model} (run `ollama pull {self.model}`)"]
        size = parse_params(installed[tag].get("parameter_size", ""))
        if size and size > MAX_PARAMS_B:
            return [f"{self.model} has {size}B parameters; this project allows up to 7B-class models"]
        return []


class OpenAI:
    """OpenAI Chat Completions with structured outputs. The key comes from OPENAI_API_KEY only,
    so it never lands in config.json or the repo. The 7B rule does not apply to this backend."""

    URL = "https://api.openai.com/v1"

    def __init__(self, model: str, timeout: int = 120):
        self.model = model
        self.timeout = timeout

    @property
    def headers(self) -> dict:
        return {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}

    def chat(self, system: str, user: str, schema: Optional[dict] = None, temperature: float = 0.4):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
        }
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "strict": True, "schema": schema}}
        r = requests.post(f"{self.URL}/chat/completions", headers=self.headers, json=body, timeout=self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text[:300]}")
        text = r.json()["choices"][0]["message"]["content"]
        return json.loads(text) if schema else text.strip()

    def check(self) -> List[str]:
        if not os.environ.get("OPENAI_API_KEY"):
            return ["OPENAI_API_KEY is not set"]
        r = requests.get(f"{self.URL}/models/{self.model}", headers=self.headers, timeout=15)
        return [] if r.status_code == 200 else [f"OpenAI model {self.model}: HTTP {r.status_code}"]


def make_llm(cfg: dict):
    if cfg.get("provider") == "openai":
        return OpenAI(cfg["openai"]["model"])
    o = cfg["ollama"]
    return Ollama(o["base_url"], o["model"])


def parse_params(text: str) -> Optional[float]:
    """'7.6B' -> 7.6, '494M' -> 0.494."""
    m = re.fullmatch(r"([\d.]+)\s*([BM])", text.strip(), flags=re.IGNORECASE)
    if not m:
        return None
    value = float(m.group(1))
    return value if m.group(2).upper() == "B" else value / 1000
