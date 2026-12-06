"""Provider-agnostic model access: JSON parsing, retries, gateways without JSON mode, cache replay, local ASR."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from sitetruth import llm
from sitetruth.llm import CacheMiss, CachedModel, LocalWhisper, OpenAIModel, parse_json_text


def test_parse_json_text_variants():
    assert parse_json_text('{"a": 1}') == {"a": 1}
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text('Sure! Here it is: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json_text("no json here")


class APIError(Exception):
    def __init__(self, msg, status):
        super().__init__(msg)
        self.status_code = status


def fake_client(script):
    """script: list of exceptions or reply strings, consumed in order."""
    calls = []

    def create(**kw):
        calls.append(kw)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(model="gemini-x-flash-001", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=item))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


def test_retries_on_rate_limit_and_records_actual_model(monkeypatch):
    client, calls = fake_client([APIError("429 RESOURCE_EXHAUSTED", 429), '{"ok": true}'])
    sleeps = []
    m = OpenAIModel(client=client, sleep=sleeps.append)
    out, usage = m.complete_json("sys", "user", model="pinned-model")
    assert out == {"ok": True} and len(calls) == 2 and sleeps == [5.0]
    assert usage["model"] == "gemini-x-flash-001" and usage["requested_model"] == "pinned-model"


def test_gateway_without_json_mode_falls_back_to_text(monkeypatch):
    client, calls = fake_client([APIError("response_format json_object is not supported", 400),
                                 'Here you go:\n```json\n{"decisions": []}\n```'])
    m = OpenAIModel(client=client, sleep=lambda s: None)
    out, _ = m.complete_json("sys", "user", images=[b"\xff\xd8jpeg"])
    assert out == {"decisions": []}
    assert "response_format" in calls[0] and "response_format" not in calls[1]
    assert calls[1]["messages"][1]["content"][1]["type"] == "image_url"


def test_non_retryable_error_is_raised():
    client, _ = fake_client([APIError("invalid api key", 401)])
    with pytest.raises(APIError):
        OpenAIModel(client=client, sleep=lambda s: None).complete_json("s", "u")


class CountingInner:
    def __init__(self):
        self.n = 0

    def complete_json(self, system, user, images=None, model=None):
        self.n += 1
        return {"n": self.n}, {"model": model}


def test_cache_records_then_replays_without_any_endpoint(tmp_path):
    live = CachedModel(CountingInner(), tmp_path, "auto")
    assert live.complete_json("s", "u", model="gemini-a")[0] == {"n": 1}
    assert live.complete_json("s", "u", model="gemini-a")[0] == {"n": 1}  # replayed
    # a judge's machine: no endpoint, default model name differs - still replays
    offline = CachedModel(None, tmp_path, "replay")
    out, usage = offline.complete_json("s", "u", model="gpt-4.1-mini")
    assert out == {"n": 1} and usage["replayed"]
    with pytest.raises(CacheMiss):
        offline.complete_json("s", "other input")


def test_cache_refreshes_when_requested_model_changes(tmp_path):
    inner = CountingInner()
    c = CachedModel(inner, tmp_path, "auto")
    c.complete_json("s", "u", model="model-a")
    out, _ = c.complete_json("s", "u", model="model-b")
    assert out == {"n": 2}


def test_local_whisper_with_fake_backend(monkeypatch, tmp_path):
    seen = {}

    class WhisperModel:
        def __init__(self, size, device, compute_type):
            seen["init"] = (size, device, compute_type)

        def transcribe(self, path, beam_size, language, initial_prompt, word_timestamps=False):
            seen["prompt"], seen["words"] = initial_prompt, word_timestamps
            words = [SimpleNamespace(start=0.0, end=1.0, word=" Chiller"), SimpleNamespace(start=1.0, end=2.5,
                                                                                         word=" CH-2.")]
            segs = [SimpleNamespace(start=0.0, end=2.5, text=" Chiller CH-2 goes to level four. ", words=words)]
            return iter(segs), SimpleNamespace(duration=2.5)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"fake audio")
    lw = LocalWhisper("base.en")
    cached = CachedModel(None, tmp_path / "cache", "auto", asr=lw)
    segs, usage = cached.transcribe(audio, hint="Equipment tags: CH-2")
    assert segs == [{"index": 0, "start": 0.0, "end": 2.5, "text": "Chiller CH-2 goes to level four.",
                     "words": [{"start": 0.0, "end": 1.0, "word": " Chiller"},
                               {"start": 1.0, "end": 2.5, "word": " CH-2."}]}]
    assert seen["prompt"] == "Equipment tags: CH-2" and seen["words"] and "local" in usage["model"]
    # replays offline with no backend
    segs2, u2 = CachedModel(None, tmp_path / "cache", "replay").transcribe(audio, hint="Equipment tags: CH-2")
    assert segs2 == segs and u2["replayed"]


def test_backend_selection(monkeypatch):
    for k in ("OPENAI_API_KEY", "SITETRUTH_LLM_API_KEY", "SITETRUTH_LLM_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(LocalWhisper, "available", staticmethod(lambda: True))
    assert not llm.llm_configured() and llm.asr_backend() == "local"
    monkeypatch.setenv("SITETRUTH_LLM_BASE_URL", "http://localhost:20128/v1")
    assert llm.llm_configured() and llm.asr_backend() == "local"  # gateways: speech-to-text stays local
    monkeypatch.delenv("SITETRUTH_LLM_BASE_URL")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert llm.asr_backend() == "openai"
