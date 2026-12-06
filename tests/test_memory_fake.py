"""GraphitiMemory wiring, tested against a stand-in graphiti_core (the real one needs Neo4j + an API key)."""

import sys
import time
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from sitetruth.schemas import Attribute, Decision, Sighting, SourceRef, TranscriptSegment

UTC = timezone.utc


@pytest.fixture
def fake_graphiti(monkeypatch):
    calls = {"episodes": [], "cleared": None}

    class Graphiti:
        def __init__(self, uri, user, password):
            self.driver = object()

        async def build_indices_and_constraints(self):
            return None

        async def add_episode(self, **kw):
            calls["episodes"].append(kw)

        async def search(self, query, group_ids=None, num_results=10):
            calls["search_groups"] = group_ids
            return [
                SimpleNamespace(fact="CH-2 is to be installed in L3-PR", episodes=["e1"],
                                valid_at=datetime(2026, 11, 21, tzinfo=UTC), invalid_at=datetime(2026, 11, 28, tzinfo=UTC)),
                SimpleNamespace(fact="CH-2 is to be installed in L4-PR", episodes=["e2"],
                                valid_at=datetime(2026, 11, 28, tzinfo=UTC), invalid_at=None),
            ]

        async def close(self):
            return None

    class EpisodicNode:
        @staticmethod
        async def get_by_uuids(driver, uuids):
            return [SimpleNamespace(uuid=u, name=f"ep-{u}", source_description=f"src-{u}") for u in uuids]

    async def clear_data(driver, group_ids=None):
        calls["cleared"] = group_ids

    root = types.ModuleType("graphiti_core")
    root.Graphiti = Graphiti
    nodes = types.ModuleType("graphiti_core.nodes")
    nodes.EpisodeType = SimpleNamespace(text="text", json="json")
    nodes.EpisodicNode = EpisodicNode
    utils = types.ModuleType("graphiti_core.utils")
    maint = types.ModuleType("graphiti_core.utils.maintenance")
    gdo = types.ModuleType("graphiti_core.utils.maintenance.graph_data_operations")
    gdo.clear_data = clear_data
    for name, mod in {"graphiti_core": root, "graphiti_core.nodes": nodes, "graphiti_core.utils": utils,
                      "graphiti_core.utils.maintenance": maint,
                      "graphiti_core.utils.maintenance.graph_data_operations": gdo}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_memory_groups_and_queries(fake_graphiti):
    from sitetruth.memory import GraphitiMemory

    m = GraphitiMemory("bolt://x", "u", "p", project="alpha")
    started = datetime(2026, 11, 28, 9, tzinfo=UTC)
    seg = [TranscriptSegment(index=0, start=0.0, end=3.0, text="CH-2 goes to the level four plant room")]
    d = Decision(item_tag="CH-2", attribute=Attribute.install_location, value="L4-PR",
                 valid_from=started + timedelta(seconds=1), speaker_role="site manager", confidence=0.9,
                 source=SourceRef(kind="recording", ref="w.mp3", locator="00:00.0-00:03.0", quote=seg[0].text))
    m.add_recording("w.mp3", seg, started, [d])
    groups = [e["group_id"] for e in fake_graphiti["episodes"]]
    assert groups == ["alpha-conversations", "alpha-decisions"]
    assert fake_graphiti["episodes"][1]["reference_time"] == d.valid_from

    s = Sighting(photo=SourceRef(kind="photo", ref="p.jpg"), observed_at=started, device_id="CAM-01",
                 legible=True, item_tag="CH-2", room_tag="L3-PR", confidence=0.9)
    m.add_sighting(s)
    for _ in range(50):
        if len(fake_graphiti["episodes"]) == 3:
            break
        time.sleep(0.01)
    assert fake_graphiti["episodes"][2]["group_id"] == "alpha-sightings"

    facts = m.ask("where does CH-2 go?", valid_at=datetime(2026, 11, 25, tzinfo=UTC))
    assert fake_graphiti["search_groups"] == ["alpha-decisions", "alpha-conversations"]  # sightings excluded
    assert [f["held_at_requested_time"] for f in facts] == [True, False]
    assert facts[0]["sources"] == [{"episode": "ep-e1", "source": "src-e1"}]

    m.reset()
    assert set(fake_graphiti["cleared"]) == {"alpha-decisions", "alpha-conversations", "alpha-sightings"}
    m.close()


def test_memory_from_env_survives_connection_failure(monkeypatch, fake_graphiti, capsys):
    import sitetruth.memory as mem

    def boom(*a, **k):
        raise ConnectionError("neo4j down")

    monkeypatch.setenv("NEO4J_URI", "bolt://nowhere:7687")
    monkeypatch.setenv("SITETRUTH_GRAPHITI", "1")
    monkeypatch.setattr(mem, "GraphitiMemory", boom)
    assert mem.memory_from_env() is None
    assert "Graphiti memory disabled" in capsys.readouterr().err


def test_memory_stays_off_on_free_tier_gateways(monkeypatch, fake_graphiti, capsys):
    import sitetruth.memory as mem

    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.delenv("SITETRUTH_GRAPHITI", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SITETRUTH_LLM_BASE_URL", "http://localhost:20128/v1")
    assert mem.memory_from_env() is None
    assert "Graphiti memory off" in capsys.readouterr().err
