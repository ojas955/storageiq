"""Client for a language model running on this machine. Loopback only.

Ollama on 127.0.0.1. No API key, no account, no hosted service, and nothing
about the user's filesystem leaves the machine - which for a tool whose input is
a list of every file you own is not a nice-to-have. Only paths, sizes and
timestamps are ever put in a prompt; file *contents* are never read for this
purpose.

Every call is wrapped so that failure is a return value, never an exception.
Ollama not installed, daemon not running, model not pulled, request timed out,
response not valid JSON - each returns None and the caller falls back to the
deterministic path. A scan cannot be broken by an optional component.

The health check deliberately distinguishes 'daemon absent' from 'model absent',
because the fix differs and both are one command.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b"


# Small instruction-tuned models, in the order we would choose them. The job is
# rewriting one sentence under a schema, so parameter count buys very little
# here while download size and RAM cost a great deal on a laptop.
PREFERRED = ("qwen2.5", "llama3.2", "phi3", "gemma2", "mistral", "llama3.1")


def _pick_substitute(names: list[str]) -> str:
    for family in PREFERRED:
        for name in names:
            if name.split(":")[0].startswith(family):
                return name
    return names[0] if names else ""


@dataclass
class LLMStatus:
    available: bool
    reason: str
    model: str = ""
    fix: str = ""

    def as_dict(self) -> dict:
        return {"available": self.available, "reason": self.reason,
                "model": self.model, "fix": self.fix}


class LocalLLM:
    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL,
                 timeout: float = 90.0, enabled: bool = True) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.enabled = enabled
        self._status: LLMStatus | None = None

    def status(self, refresh: bool = False) -> LLMStatus:
        if self._status is not None and not refresh:
            return self._status
        if not self.enabled:
            self._status = LLMStatus(False, "disabled by configuration")
            return self._status
        try:
            import httpx
        except ImportError:
            self._status = LLMStatus(False, "httpx not installed", fix="pip install httpx")
            return self._status
        try:
            response = httpx.get(f"{self.url}/api/tags", timeout=3.0)
            response.raise_for_status()
            names = [m.get("name", "") for m in response.json().get("models", [])]
        except Exception:
            self._status = LLMStatus(
                False, "no local model server on 127.0.0.1:11434",
                fix="install Ollama, then: ollama serve",
            )
            return self._status

        # Ollama reports "qwen2.5:3b"; a user may have configured "qwen2.5",
        # which is the same model at its default tag.
        if any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names):
            self._status = LLMStatus(True, "ready", model=self.model)
            return self._status

        # The configured model is not installed, but another one is. Use it
        # rather than refusing: this layer only rewrites sentences, so any small
        # instruction-tuned model does the job, and telling a user who already
        # has llama3.2 pulled to download a second 2 GB model - on a machine
        # they came here to free space on - would be a poor joke.
        substitute = _pick_substitute(names)
        if substitute:
            self.model = substitute
            self._status = LLMStatus(
                True, f"configured model unavailable; using installed {substitute}",
                model=substitute,
            )
            return self._status

        self._status = LLMStatus(
            False, f"model {self.model} is not pulled",
            model=self.model, fix=f"ollama pull {self.model}",
        )
        return self._status

    @property
    def available(self) -> bool:
        return self.status().available

    def generate_json(self, prompt: str, schema: dict[str, Any],
                      *, system: str = "", temperature: float = 0.1) -> dict | None:
        """Ask for one JSON object matching `schema`. Returns None on any failure.

        The schema is passed to Ollama's `format` parameter, which constrains
        decoding so the response parses without a retry loop. Worth being clear
        about what that does and does not buy: it guarantees the response is
        *well-formed*, not that it is *correct*. Every quality problem the
        advisor guards against downstream arrived as perfectly valid JSON.
        """
        if not self.available:
            return None
        try:
            import httpx
        except ImportError:
            return None

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "options": {"temperature": temperature, "num_predict": 512},
        }
        if system:
            payload["system"] = system

        try:
            response = httpx.post(f"{self.url}/api/generate", json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json().get("response", "")
            return json.loads(body)
        except Exception as exc:
            log.debug("local model call failed: %s", exc)
            return None
