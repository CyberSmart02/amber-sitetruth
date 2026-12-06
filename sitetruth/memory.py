"""Graphiti (Zep's open-source temporal knowledge graph) as SiteTruth's long-term memory.

What goes in, in three separate groups so they never overwrite each other:
  <project>-decisions      grounded decisions only (already checked against the transcript)
  <project>-conversations  full transcripts, for open questions ("why was CH-2 moved?")
  <project>-sightings      what photos showed. Kept apart on purpose: a photo of CH-2 in
                           the wrong room must never end the decision that says where it goes.

The deterministic checks use the SQLite bitemporal store (sitetruth/store.py), because a
site hold must give the same answer every time. Graphiti adds open-ended recall across
recordings, with its own valid_at / invalid_at on every fact and links back to episodes.

Enabled when NEO4J_URI is set and graphiti-core is installed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from typing import Any

from .schemas import Decision, Sighting, TranscriptSegment

log = logging.getLogger("sitetruth.memory")


def _dt(v: Any) -> datetime | None:
    if v is None:
        return None
    if hasattr(v, "to_native"):
        v = v.to_native()
    if isinstance(v, str):
        v = datetime.fromisoformat(v.replace("Z", "+00:00"))
    if v.tzinfo is None:
        v = v.replace(tzinfo=timezone.utc)
    return v


class GraphitiMemory:
    def __init__(self, uri: str, user: str, password: str, project: str = "project-alpha") -> None:
        self.groups = {
            "decisions": f"{project}-decisions",
            "conversations": f"{project}-conversations",
            "sightings": f"{project}-sightings",
        }
        # Graphiti is async; run it on its own event loop thread so it works from sync code and from the
        # MCP server's event loop alike.
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

        async def _init():
            from graphiti_core import Graphiti

            g = Graphiti(uri, user, password)
            await g.build_indices_and_constraints()
            return g

        self.g = self._call(_init())

    def _call(self, coro, timeout: float = 180.0):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _submit(self, coro) -> None:
        """Fire and forget: used for sightings so a photo check never waits on graph writes."""
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        fut.add_done_callback(lambda f: f.exception() and log.warning("graphiti write failed: %s", f.exception()))

    def reset(self) -> None:
        """Delete this project's episodes and facts (used by the demo so re-runs start clean)."""
        groups = list(self.groups.values())
        try:
            from graphiti_core.utils.maintenance.graph_data_operations import clear_data

            self._call(clear_data(self.g.driver, group_ids=groups))
        except Exception:
            self._call(self.g.driver.execute_query("MATCH (n) WHERE n.group_id IN $g DETACH DELETE n", g=groups))

    def close(self) -> None:
        try:
            self._call(self.g.close(), timeout=10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # ---------- writes ----------
    def add_recording(self, name: str, segments: list[TranscriptSegment], started: datetime,
                      decisions: list[Decision]) -> None:
        from graphiti_core.nodes import EpisodeType

        transcript = "\n".join(f"[{s.start:.1f}s] {s.text}" for s in segments)
        self._call(self.g.add_episode(
            name=name, episode_body=transcript, source=EpisodeType.text,
            source_description=f"site recording {name} (synthetic voice)", reference_time=started,
            group_id=self.groups["conversations"],
        ))
        for d in decisions:
            what = "is to be installed in" if d.attribute.value == "install_location" else "model accepted is"
            body = (f"Decision: equipment {d.item_tag} {what} {d.value}. "
                    f"Said by the {d.speaker_role}: \"{d.source.quote}\"")
            self._call(self.g.add_episode(
                name=f"{name}@{d.source.locator}", episode_body=body, source=EpisodeType.text,
                source_description=f"grounded decision from {name} at {d.source.locator}",
                reference_time=d.valid_from, group_id=self.groups["decisions"],
            ))

    def add_sighting(self, s: Sighting) -> None:
        from graphiti_core.nodes import EpisodeType

        body = json.dumps({"photo": s.photo.ref, "device": s.device_id, "equipment_tag": s.item_tag,
                           "label_model": s.model_raw, "room": s.room_tag, "issues": s.issues})
        self._submit(self.g.add_episode(
            name=s.photo.ref, episode_body=body, source=EpisodeType.json,
            source_description=f"site photo {s.photo.ref} ({s.device_id})", reference_time=s.observed_at,
            group_id=self.groups["sightings"],
        ))

    # ---------- reads ----------
    def ask(self, question: str, valid_at: datetime | None = None, include_sightings: bool = False,
            limit: int = 10) -> list[dict]:
        groups = [self.groups["decisions"], self.groups["conversations"]]
        if include_sightings:
            groups.append(self.groups["sightings"])
        edges = self._call(self.g.search(question, group_ids=groups, num_results=limit))
        uuids = sorted({u for e in edges for u in (getattr(e, "episodes", None) or [])})
        episodes = {}
        if uuids:
            try:
                from graphiti_core.nodes import EpisodicNode

                for ep in self._call(EpisodicNode.get_by_uuids(self.g.driver, uuids)):
                    episodes[ep.uuid] = {"episode": ep.name, "source": ep.source_description}
            except Exception:
                pass
        t = valid_at or datetime.now(timezone.utc)
        out = []
        for e in edges:
            va, ia = _dt(getattr(e, "valid_at", None)), _dt(getattr(e, "invalid_at", None))
            out.append({
                "fact": e.fact,
                "valid_at": va.isoformat() if va else None,
                "invalid_at": ia.isoformat() if ia else None,
                "held_at_requested_time": bool(va and va <= t and (ia is None or ia > t)),
                "sources": [episodes.get(u, {"episode": u}) for u in (getattr(e, "episodes", None) or [])],
            })
        return out


def memory_from_env(project: str = "project-alpha"):
    uri = os.getenv("NEO4J_URI")
    if not uri or os.getenv("SITETRUTH_GRAPHITI", "1") == "0":
        return None
    try:
        import graphiti_core  # noqa: F401
    except ImportError:
        return None
    from .llm import llm_base_url

    if os.getenv("SITETRUTH_GRAPHITI") != "1" and (not os.getenv("OPENAI_API_KEY") or llm_base_url()):
        # Graphiti makes several model calls per episode (OpenAI by default); on free tiers that would
        # use up the daily quota, so it only turns on by itself with a direct OpenAI key.
        print("[sitetruth] Graphiti memory off: it needs OPENAI_API_KEY (or set SITETRUTH_GRAPHITI=1).",
              file=sys.stderr)
        return None
    try:
        return GraphitiMemory(uri, os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password123"),
                              project)
    except Exception as exc:  # Neo4j not running, wrong password, ...: run without long-term memory
        print(f"[sitetruth] Graphiti memory disabled ({type(exc).__name__}: {str(exc)[:160]}). "
              "Start it with `docker compose up -d neo4j` or unset NEO4J_URI.", file=sys.stderr)
        return None
