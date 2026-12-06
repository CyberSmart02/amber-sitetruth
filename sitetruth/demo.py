"""The chiller story, end to end (what the demo video shows).

  21 Nov  site walk: CH-1, CH-2 and P-7 stay in the L3 plant room
  28 Nov  site walk: the L3 slab can't take a second chiller -> CH-2 goes to L4
          ...but the recording is only uploaded on 3 Dec, and the schedule is never updated
   1 Dec  call: EF-45 approved instead of EF-40 for exhaust fan EF-4
          SiteTruth drafts the record updates the day each decision arrives (3 Dec for CH-2)
   4 Dec  a crew is about to install CH-2 in the L3 plant room. They take a photo: HOLD.
          The project engineer approves the drafted updates; the crew moves CH-2 to L4: OK.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from .pipeline import SiteTruth, parse_time


def _hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def _show_check(r, label: str) -> None:
    print(f"\n[{label}] verdict: {r.verdict.value}   confidence: {r.confidence}   needs_human: {r.needs_human}")
    print(f"  item {r.item_tag}  seen in {r.room_seen}  expected {r.room_expected} (from {r.room_expected_from})"
          f"  model seen {r.model_seen} / expected {r.model_expected}")
    for f in r.findings:
        print(f"  - {f.code} [{f.severity}]: {f.message}")
        for s in f.sources:
            loc = f" @ {s.locator}" if s.locator else ""
            q = f' "{s.quote}"' if s.quote else ""
            print(f"      source: {s.kind} {s.ref}{loc}{q}")
    for a in r.actions:
        print(f"  > {a.type}: {a.target} - {a.summary}")


def _fmt(dt) -> str:
    from .checker import fmt

    return fmt(dt) if dt else "-"


def run_demo(project: str | Path = "data/sample_project", out_dir: str | Path = "runs/demo",
             db: str | Path = ":memory:", memory=None, model=None) -> dict:
    project = Path(project)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock = {"now": parse_time("2026-12-04T09:25:00+05:30")}
    st = SiteTruth(project, db_path=db, model=model, memory=memory, clock=lambda: clock["now"])
    spec = yaml.safe_load((project / "recordings" / "scripts.yaml").read_text(encoding="utf-8"))
    recs = {r["id"]: r for r in spec["recordings"]}
    photos = {p["file"]: p for p in
              yaml.safe_load((project / "photos" / "manifest.yaml").read_text(encoding="utf-8"))["photos"]}
    saved: dict = {"reader": st.reader.name, "transcriber": st.transcriber.name}
    if memory is not None:
        memory.reset()

    _hr("What the systems say about CH-2 (before anything is heard on site)")
    row = st.records.schedule["CH-2"]
    print(f"  equipment schedule {row.rev}: CH-2 -> {row.room_tag}; drawings: "
          + ", ".join(f"{d.sheet} rev {d.rev}" for d in st.records.drawings_for("CH-2")))

    _hr("Recordings arrive (synthetic voices)")
    for rid in ("walk_01_l3", "call_05_fans", "walk_03_l4"):
        r = recs[rid]
        rep = st.ingest_recording(project / "recordings" / r["file"], r["started_at"], r["ingest_at"], r["device_id"])
        saved[f"ingest_{rid}"] = rep.model_dump(mode="json")
        print(f"\n  {r['file']}  recorded {r['started_at']}  uploaded {r['ingest_at']}")
        for d in rep.decisions_stored:
            print(f"    stored: {d.item_tag} {d.attribute.value} = {d.value}  ({d.speaker_role}, {d.source.locator})")
        for f in rep.flagged:
            print(f"    flagged: {f.reason} {json.dumps(f.detail)[:110]}")
        new = [u for u in rep.record_updates if u.proposed_at == rep.known_at]
        for u in new:
            print(f"    drafted for approval: #{u.id} {u.target}: {u.summary}")

    _hr("4 Dec, 09:20 - crew is about to install CH-2 in the L3 plant room")
    p = photos["ch2_l3.jpg"]
    r = st.check_here(project / "photos" / "ch2_l3.jpg", p["observed_at"], p["device_id"])
    _show_check(r, "ch2_l3.jpg")
    saved["check_ch2_l3"] = r.model_dump(mode="json")

    loc = st.where_is("CH-2")
    print(f"\n  where is CH-2? [{loc.status}] {loc.summary}")
    saved["where_ch2_0920"] = loc.model_dump(mode="json")

    _hr("Audit: what did we know on 2 Dec? (walk_03 was not uploaded until 3 Dec)")
    then = st.check_here(project / "photos" / "ch2_l3.jpg", p["observed_at"], p["device_id"],
                         valid_at="2026-12-02T09:00:00+05:30", knowledge_as_of="2026-12-02T18:00:00+05:30")
    _show_check(then, "as known on 2 Dec")
    saved["check_ch2_l3_known_dec2"] = then.model_dump(mode="json")

    _hr("09:40 - the project engineer reviews the drafted record updates")
    clock["now"] = parse_time("2026-12-04T09:40:00+05:30")
    queue = st.record_updates("pending")
    for u in queue:
        print(f"  #{u.id} [{u.status}] {u.target}: {u.summary}  (drafted {_fmt(u.proposed_at)}, "
              f"because {u.because.ref} {u.because.locator})")
    approved = [st.decide_record_update(u.id, True, "project engineer", "Agreed on the 28 Nov walk.")
                for u in queue if u.item_tag == "CH-2"]
    print(f"  approved by the project engineer: " + ", ".join(f"#{u.id}" for u in approved))
    saved["record_updates"] = [u.model_dump(mode="json") for u in st.record_updates(None)]

    _hr("Crew moves CH-2 to L4")
    p2 = photos["ch2_l4.jpg"]
    clock["now"] = parse_time("2026-12-04T11:10:00+05:30")
    r2 = st.check_here(project / "photos" / "ch2_l4.jpg", p2["observed_at"], p2["device_id"])
    _show_check(r2, "ch2_l4.jpg")
    saved["check_ch2_l4"] = r2.model_dump(mode="json")

    _hr("11:15 - the crew lead photographs the L4 plant room sign: what belongs here?")
    clock["now"] = parse_time("2026-12-04T11:15:00+05:30")
    view = st.whats_planned(photo_path=project / "photos" / "ch2_l4.jpg")
    print(f"  {view.summary}")
    for i in view.items:
        print(f"  - [{i.status}] {i.message}")
    saved["room_l4"] = view.model_dump(mode="json")

    _hr("What was decided about CH-2?")
    now = st.what_was_decided("CH-2")
    print("  now:   ", now["summary"])
    before = st.what_was_decided("CH-2", knowledge_as_of="2026-12-02T18:00:00+05:30")
    print("  2 Dec: ", before["summary"])
    saved["decided_now"], saved["decided_dec2"] = now, before

    if st.memory is not None:
        _hr("Graphiti memory: why was CH-2 moved?")
        try:
            facts = st.memory.ask("Why was chiller CH-2 moved to level four?")
        except Exception as exc:
            print(f"  (memory query failed: {exc})")
            facts = []
        for f in facts[:5]:
            print(f"  - {f['fact']}  [valid {f['valid_at']} -> {f['invalid_at']}]  from {f['sources']}")
        saved["memory_why_moved"] = facts

    (out / "demo_output.json").write_text(json.dumps(saved, indent=2, default=str), encoding="utf-8")
    print(f"\nFull JSON written to {out / 'demo_output.json'}")
    return saved
