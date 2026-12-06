"""MCP tool layer, demo and eval runs - offline."""

import asyncio
from datetime import datetime, timezone

import pytest

from sitetruth import mcp_server
from sitetruth.demo import run_demo
from sitetruth.evaluate import run_eval
from sitetruth.pipeline import SiteTruth
from sitetruth.vision import tesseract_available

from .conftest import SAMPLE
from .fakes import FakeExtractorModel

pytestmark = pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
NOW = datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.chdir(SAMPLE.parents[1])
    mcp_server._agent = SiteTruth(SAMPLE, model=FakeExtractorModel(), vision="ocr", transcriber="script",
                                  clock=lambda: NOW)
    yield mcp_server.server
    mcp_server._agent = None


def call(server, name, args):
    r = asyncio.run(server.call_tool(name, args))
    assert not r.is_error, r.content
    return r.structured_content


def test_tools_are_listed(server):
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"check_here", "ingest_recording", "what_was_decided", "ask_site_memory", "read_photo",
            "project_vocabulary"} <= names


def test_mcp_flow(server):
    rep = call(server, "ingest_recording", {"audio_path": "recordings/walk_03_l4.mp3",
                                            "started_at": "2026-11-28T14:30:00+05:30",
                                            "known_at": "2026-12-03T10:00:00+05:30"})
    assert {d["value"] for d in rep["decisions_stored"]} == {"L4-PR"}
    res = call(server, "check_here", {"photo_path": "photos/ch2_l3.jpg",
                                      "observed_at": "2026-12-04T09:20:00+05:30"})
    assert res["verdict"] == "HOLD"
    assert any(s["kind"] == "recording" for s in res["sources"])
    dec = call(server, "what_was_decided", {"item": "CH-2"})
    assert dec["current"]["install_location"][0]["value"] == "L4-PR"
    mem = call(server, "ask_site_memory", {"question": "why was CH-2 moved?"})
    assert mem["available"] is False
    vocab = call(server, "project_vocabulary", {})
    assert any(r["tag"] == "L4-PR" for r in vocab["rooms"])


def test_path_outside_allowed_folders_is_refused(server):
    with pytest.raises(Exception):
        asyncio.run(server.call_tool("check_here", {"photo_path": "/etc/hostname"}))


def test_demo_runs_offline(tmp_path):
    out = run_demo(SAMPLE, out_dir=tmp_path, model=FakeExtractorModel())
    assert out["check_ch2_l3"]["verdict"] == "HOLD"
    assert out["check_ch2_l3_known_dec2"]["verdict"] == "OK"
    assert out["check_ch2_l4"]["verdict"] == "OK"
    assert (tmp_path / "demo_output.json").exists()


def test_eval_all_cases_pass_offline(tmp_path):
    res = run_eval(SAMPLE, out_dir=tmp_path, model=FakeExtractorModel())
    s = res["summary"]
    assert s["cases_passed"] == "13/13", [c for c in res["cases"] if not c["pass"]]
    assert s["negation_trap_avoided"] and s["false_alarms"] == 0
    assert (tmp_path / "results.md").exists()
