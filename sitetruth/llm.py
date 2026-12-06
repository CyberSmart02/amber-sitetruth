"""Model access with a record/replay cache.

Live mode calls the model. Every response can be recorded to data/llm_cache/, so
the demo can be replayed later without an API key (replay mode). Replayed answers
are the model's own recorded outputs for the exact same inputs; nothing is
hand-written.

Environment:
  OPENAI_API_KEY            key for live mode
  SITETRUTH_TEXT_MODEL      default gpt-4.1-mini
  SITETRUTH_VISION_MODEL    default gpt-4.1-mini
  SITETRUTH_ASR_MODEL       default whisper-1
  SITETRUTH_LLM_MODE        auto | live | record | replay   (default auto)
  SITETRUTH_CACHE_DIR       default data/llm_cache
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

DEFAULT_TEXT_MODEL = "gpt-4.1-mini"
DEFAULT_VISION_MODEL = "gpt-4.1-mini"
DEFAULT_ASR_MODEL = "whisper-1"


class CacheMiss(RuntimeError):
    pass


class JSONModel(Protocol):
    def complete_json(
        self, system: str, user: str, images: list[bytes] | None = None, model: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def text_model() -> str:
    return os.getenv("SITETRUTH_TEXT_MODEL", DEFAULT_TEXT_MODEL)


def vision_model() -> str:
    return os.getenv("SITETRUTH_VISION_MODEL", DEFAULT_VISION_MODEL)


def asr_model() -> str:
    return os.getenv("SITETRUTH_ASR_MODEL", DEFAULT_ASR_MODEL)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class OpenAIModel:
    """Chat Completions with JSON output; images are sent as data URLs."""

    def __init__(self) -> None:
        from openai import OpenAI  # imported lazily so offline mode needs no openai package

        self.client = OpenAI()

    def complete_json(self, system, user, images=None, model=None):
        model = model or text_model()
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for img in images or []:
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}})
        kwargs: dict[str, Any] = dict(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
        if os.getenv("SITETRUTH_TEMPERATURE", "0").lower() != "none":
            kwargs["temperature"] = float(os.getenv("SITETRUTH_TEMPERATURE", "0"))
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # some models reject temperature; retry once without it
            if "temperature" in str(exc).lower() and "temperature" in kwargs:
                kwargs.pop("temperature")
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise
        latency = time.perf_counter() - t0
        text = resp.choices[0].message.content or "{}"
        usage = {
            "model": model,
            "input_tokens": _get(resp.usage, "prompt_tokens", 0),
            "output_tokens": _get(resp.usage, "completion_tokens", 0),
            "latency_s": round(latency, 3),
        }
        return json.loads(text), usage

    def transcribe(self, audio_path: Path, model: str | None = None) -> tuple[list[dict], dict]:
        model = model or asr_model()
        t0 = time.perf_counter()
        with open(audio_path, "rb") as f:
            r = self.client.audio.transcriptions.create(
                model=model, file=f, response_format="verbose_json", timestamp_granularities=["segment"]
            )
        latency = time.perf_counter() - t0
        segs = []
        for i, s in enumerate(_get(r, "segments", []) or []):
            segs.append({"index": i, "start": float(_get(s, "start")), "end": float(_get(s, "end")),
                         "text": str(_get(s, "text", "")).strip()})
        usage = {"model": model, "audio_seconds": round(float(_get(r, "duration", 0) or 0), 2),
                 "latency_s": round(latency, 3)}
        return segs, usage


class CachedModel:
    """Wraps a live model with a JSON-file cache keyed by the exact inputs."""

    def __init__(self, inner: OpenAIModel | None, cache_dir: str | Path, mode: str = "auto"):
        self.inner = inner
        self.dir = Path(cache_dir)
        self.mode = mode
        if mode in ("live", "record") and inner is None:
            raise RuntimeError(f"LLM mode '{mode}' needs OPENAI_API_KEY")

    def _path(self, key: str) -> Path:
        return self.dir / f"{key[:2]}" / f"{key}.json"

    def _lookup(self, key: str) -> dict | None:
        p = self._path(key)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _save(self, key: str, purpose: str, response: Any, usage: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"key": key, "purpose": purpose, "recorded_at": datetime.now(timezone.utc).isoformat(),
                        "usage": usage, "response": response}, indent=2),
            encoding="utf-8",
        )

    def _run(self, key: str, purpose: str, call):
        if self.mode in ("auto", "replay"):
            hit = self._lookup(key)
            if hit is not None:
                usage = dict(hit["usage"])
                usage["replayed"] = True
                return hit["response"], usage
            if self.mode == "replay" or self.inner is None:
                raise CacheMiss(
                    f"No recorded model response for this input ({purpose}). This step needs one live run with "
                    "OPENAI_API_KEY set; its responses are then recorded in data/llm_cache/ for offline replay."
                )
        response, usage = call()
        if self.mode in ("auto", "record"):
            self._save(key, purpose, response, usage)
        return response, usage

    def complete_json(self, system, user, images=None, model=None):
        model = model or text_model()
        key = sha256_bytes(
            json.dumps({"m": model, "s": system, "u": user, "i": [sha256_bytes(i) for i in images or []]},
                       sort_keys=True).encode()
        )
        return self._run(key, "complete_json", lambda: self.inner.complete_json(system, user, images, model))

    def transcribe(self, audio_path: Path, model: str | None = None):
        model = model or asr_model()
        key = sha256_bytes(json.dumps({"m": model, "audio": sha256_bytes(Path(audio_path).read_bytes())}).encode())
        return self._run(key, "transcribe", lambda: self.inner.transcribe(audio_path, model))


def build_model(cache_dir: str | Path | None = None, mode: str | None = None) -> CachedModel:
    mode = (mode or os.getenv("SITETRUTH_LLM_MODE", "auto")).lower()
    cache_dir = cache_dir or os.getenv("SITETRUTH_CACHE_DIR", "data/llm_cache")
    inner = None
    if mode != "replay" and os.getenv("OPENAI_API_KEY"):
        inner = OpenAIModel()
    return CachedModel(inner, cache_dir, mode)
