"""Model access: any OpenAI-compatible endpoint, local speech-to-text, and a record/replay cache.

Providers (all through the OpenAI Python SDK, set in .env):
  OpenAI          OPENAI_API_KEY=...                                  (no base URL)
  Gemini          SITETRUTH_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
                  SITETRUTH_LLM_API_KEY=<AI Studio key>
  Groq (default)  SITETRUTH_LLM_BASE_URL=https://api.groq.com/openai/v1   SITETRUTH_LLM_API_KEY=<Groq key>
  Ollama (local)  SITETRUTH_LLM_BASE_URL=http://localhost:11434/v1   SITETRUTH_LLM_API_KEY=ollama

Speech-to-text: OpenAI's API when talking to OpenAI directly, otherwise faster-whisper running
locally (pip install -e ".[local]"). No audio leaves the machine in local mode.

Cache: every model answer is recorded in data/llm_cache/. `--offline` replays them, so the demo
runs with no key and no network. Replayed answers are the model's own recorded outputs for exactly
the same inputs; nothing is hand-written. Each entry records which model produced it.

Environment:
  SITETRUTH_TEXT_MODEL / SITETRUTH_VISION_MODEL   model names (default gpt-4.1-mini)
  SITETRUTH_ASR             auto | openai | local      SITETRUTH_WHISPER_MODEL  default base.en
  SITETRUTH_LLM_MODE        auto | live | record | replay   (default auto)
  SITETRUTH_MIN_INTERVAL_S  seconds between calls, for free-tier rate limits (default 0)
  SITETRUTH_MAX_RETRIES     retries on rate-limit / server errors (default 5)
  SITETRUTH_CACHE_DIR       default data/llm_cache
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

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


def llm_base_url() -> str | None:
    return os.getenv("SITETRUTH_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None


def llm_api_key() -> str | None:
    return os.getenv("SITETRUTH_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or None


def llm_configured() -> bool:
    """True when some model endpoint is configured (a key, or a local gateway URL)."""
    return bool(llm_api_key() or llm_base_url())


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def parse_json_text(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating code fences or text around it."""
    t = _FENCE.sub("", (text or "").strip())
    try:
        out = json.loads(t)
        if isinstance(out, dict):
            return out
    except json.JSONDecodeError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        return json.loads(t[start : end + 1])
    raise ValueError(f"model reply is not JSON: {t[:200]!r}")


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return int(code) if code else None


def _retryable(exc: Exception) -> bool:
    code = _status(exc)
    msg = str(exc).lower()
    return code in (408, 409, 429, 500, 502, 503, 504) or "rate limit" in msg or "resource_exhausted" in msg \
        or "overloaded" in msg or "timeout" in msg


class _Throttle:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last = 0.0

    def wait(self) -> None:
        gap = float(os.getenv("SITETRUTH_MIN_INTERVAL_S", "0") or 0)
        if gap <= 0:
            return
        with self.lock:
            delay = self.last + gap - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


class OpenAIModel:
    """Chat Completions against any OpenAI-compatible endpoint, returning parsed JSON."""

    def __init__(self, client=None, sleep: Callable[[float], None] = time.sleep) -> None:
        if client is None:
            from openai import OpenAI  # imported lazily so offline mode needs no openai package

            client = OpenAI(api_key=llm_api_key() or "not-needed", base_url=llm_base_url())
        self.client = client
        self.sleep = sleep
        self.throttle = _Throttle()
        self.json_mode = os.getenv("SITETRUTH_JSON_MODE", "1") != "0"

    def _create(self, kwargs: dict):
        retries = int(os.getenv("SITETRUTH_MAX_RETRIES", "5"))
        for attempt in range(retries + 1):
            self.throttle.wait()
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                if "temperature" in msg and "temperature" in kwargs:
                    kwargs.pop("temperature")
                    continue
                if "response_format" in msg and "response_format" in kwargs:
                    kwargs.pop("response_format")  # endpoint has no JSON mode; we parse the text instead
                    self.json_mode = False
                    continue
                if _retryable(exc) and attempt < retries:
                    self.sleep(min(60.0, 5.0 * (2 ** attempt)))
                    continue
                raise

    def complete_json(self, system, user, images=None, model=None):
        model = model or text_model()
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for img in images or []:
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=[{"role": "system", "content": system + "\nReply with one JSON object only."},
                      {"role": "user", "content": content}],
        )
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if os.getenv("SITETRUTH_TEMPERATURE", "0").lower() != "none":
            kwargs["temperature"] = float(os.getenv("SITETRUTH_TEMPERATURE", "0"))
        t0 = time.perf_counter()
        resp = self._create(kwargs)
        latency = time.perf_counter() - t0
        text = resp.choices[0].message.content or "{}"
        usage = {
            "model": _get(resp, "model", None) or model,  # the model that actually answered (gateways may route)
            "requested_model": model,
            "endpoint": llm_base_url() or "api.openai.com",
            "input_tokens": _get(resp.usage, "prompt_tokens", 0) if resp.usage else 0,
            "output_tokens": _get(resp.usage, "completion_tokens", 0) if resp.usage else 0,
            "latency_s": round(latency, 3),
        }
        return parse_json_text(text), usage

    def transcribe(self, audio_path: Path, model: str | None = None, hint: str | None = None):
        model = model or asr_model()
        t0 = time.perf_counter()
        with open(audio_path, "rb") as f:
            kw: dict[str, Any] = dict(model=model, file=f, response_format="verbose_json",
                                      timestamp_granularities=["segment", "word"])
            if hint:
                kw["prompt"] = hint
            r = self.client.audio.transcriptions.create(**kw)
        latency = time.perf_counter() - t0
        words = [{"start": round(float(_get(w, "start")), 2), "end": round(float(_get(w, "end")), 2),
                  "word": " " + str(_get(w, "word", "")).strip()} for w in (_get(r, "words", []) or [])]
        segs = []
        for i, s in enumerate(_get(r, "segments", []) or []):
            start, end = float(_get(s, "start")), float(_get(s, "end"))
            segs.append({"index": i, "start": start, "end": end, "text": str(_get(s, "text", "")).strip(),
                         "words": [w for w in words if start <= w["start"] < end]})
        usage = {"model": model, "audio_seconds": round(float(_get(r, "duration", 0) or 0), 2),
                 "latency_s": round(latency, 3)}
        return segs, usage


class LocalWhisper:
    """Speech-to-text on this machine with faster-whisper (CPU, int8). No audio leaves the machine."""

    def __init__(self, size: str | None = None) -> None:
        self.size = size or os.getenv("SITETRUTH_WHISPER_MODEL", "base.en")
        self._model = None

    @staticmethod
    def available() -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return True

    def transcribe(self, audio_path: Path, model: str | None = None, hint: str | None = None):
        from faster_whisper import WhisperModel

        if self._model is None:
            self._model = WhisperModel(self.size, device="cpu", compute_type="int8")
        t0 = time.perf_counter()
        # word timestamps let the transcriber cut sentence-level segments, so every decision cites the
        # exact span where it was said rather than a whole Whisper segment (which can be the whole clip)
        segments, info = self._model.transcribe(str(audio_path), beam_size=5, language="en", initial_prompt=hint,
                                                word_timestamps=True)
        segs = [{"index": i, "start": round(float(s.start), 2), "end": round(float(s.end), 2),
                 "text": str(s.text).strip(),
                 "words": [{"start": round(float(w.start), 2), "end": round(float(w.end), 2), "word": w.word}
                           for w in (s.words or [])]}
                for i, s in enumerate(segments)]
        usage = {"model": f"faster-whisper {self.size} (local)", "audio_seconds": round(float(info.duration), 2),
                 "latency_s": round(time.perf_counter() - t0, 3), "cost_usd": 0.0}
        return segs, usage


def asr_backend():
    """Which speech-to-text to use: OpenAI's API (only when talking to OpenAI directly) or local faster-whisper."""
    pref = os.getenv("SITETRUTH_ASR", "auto").lower()
    if pref in ("auto", "openai") and os.getenv("OPENAI_API_KEY") and not llm_base_url():
        return "openai"
    if pref in ("auto", "local") and LocalWhisper.available():
        return "local"
    return None


class CachedModel:
    """Wraps the live model and speech-to-text with a JSON-file cache keyed by the exact inputs.

    The key does not include the model name, so recorded answers replay on any machine. In live/auto
    mode an entry recorded with a different model than the one now requested is treated as a miss.
    """

    def __init__(self, inner: OpenAIModel | None, cache_dir: str | Path, mode: str = "auto", asr=None):
        self.inner = inner
        self.asr = asr
        self.dir = Path(cache_dir)
        self.mode = mode
        if mode in ("live", "record") and inner is None:
            raise RuntimeError(f"LLM mode '{mode}' needs a model endpoint (see .env.example)")

    @property
    def can_call(self) -> bool:
        return self.inner is not None

    def _path(self, key: str) -> Path:
        return self.dir / f"{key[:2]}" / f"{key}.json"

    def _lookup(self, key: str) -> dict | None:
        p = self._path(key)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _save(self, key: str, purpose: str, response: Any, usage: dict, requested: str) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps({"key": key, "purpose": purpose, "requested_model": requested,
                        "recorded_at": datetime.now(timezone.utc).isoformat(), "usage": usage,
                        "response": response}, indent=2),
            encoding="utf-8",
        )

    def _run(self, key: str, purpose: str, requested: str, call, available: bool):
        if self.mode in ("auto", "replay"):
            hit = self._lookup(key)
            if hit is not None and (self.mode == "replay" or hit.get("requested_model") == requested
                                    or not available):
                usage = dict(hit["usage"])
                usage["replayed"] = True
                return hit["response"], usage
            if self.mode == "replay" or not available:
                raise CacheMiss(
                    f"No recorded model response for this input ({purpose}). This step needs one live run with a "
                    "model endpoint configured (.env); its responses are then recorded in data/llm_cache/ for "
                    "offline replay."
                )
        response, usage = call()
        if self.mode in ("auto", "record"):
            self._save(key, purpose, response, usage, requested)
        return response, usage

    def complete_json(self, system, user, images=None, model=None):
        model = model or text_model()
        key = sha256_bytes(
            json.dumps({"p": "json", "s": system, "u": user, "i": [sha256_bytes(i) for i in images or []]},
                       sort_keys=True).encode()
        )
        return self._run(key, "complete_json", model,
                         lambda: self.inner.complete_json(system, user, images, model), self.inner is not None)

    def transcribe(self, audio_path: Path, model: str | None = None, hint: str | None = None):
        audio = sha256_bytes(Path(audio_path).read_bytes())
        # "g": responses carry word timestamps (older whole-segment recordings are not reused)
        key = sha256_bytes(json.dumps({"p": "asr", "audio": audio, "hint": hint or "", "g": "words"}).encode())
        backend = self.asr
        requested = getattr(backend, "size", None) and f"faster-whisper {backend.size}" or (model or asr_model())
        return self._run(key, "transcribe", requested,
                         lambda: backend.transcribe(Path(audio_path), model, hint), backend is not None)


def build_model(cache_dir: str | Path | None = None, mode: str | None = None) -> CachedModel:
    mode = (mode or os.getenv("SITETRUTH_LLM_MODE", "auto")).lower()
    cache_dir = cache_dir or os.getenv("SITETRUTH_CACHE_DIR", "data/llm_cache")
    inner = asr = None
    if mode != "replay":
        if llm_configured():
            inner = OpenAIModel()
        backend = asr_backend()
        if backend == "openai":
            asr = inner
        elif backend == "local":
            asr = LocalWhisper()
    return CachedModel(inner, cache_dir, mode, asr=asr)
