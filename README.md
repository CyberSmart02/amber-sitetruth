# SiteTruth: Amber's eyes and ears on site

**Kaya AI Grand Challenge, Edition 2 · Track 02: Contextual Intelligence**

> What would Amber know if it could see the site the way the people on it do?
> **It would know when its own records are out of date.**

Decisions made on site walks and calls take days to reach the project's systems, so crews act on records
that are already wrong. SiteTruth keeps a time-aware memory of three sources:

1. **What the systems say**: purchase orders, the equipment schedule, drawings.
2. **What was decided out loud**: site walks, calls, meetings (transcribed, grounded, timestamped).
3. **What the site shows**: phone photos of equipment labels and room tags.

Before work happens at a spot, it checks that the three agree. If they don't, it says **HOLD**, cites the
order line, the drawing and the exact moment in the recording, and drafts the record updates for a person
to approve. It can also answer **"what did we know on date X?"**, because its memory is bitemporal.

It covers three of the track's directions in one flow: *Is this the right thing, in the right place?*
*What was decided?* *What should happen next?*

## The demo story

| When | What happens |
|---|---|
| 21 Nov | Site walk: chillers CH-1, CH-2 and pump P-7 stay in the L3 plant room. |
| 28 Nov | Site walk: the L3 slab can't take a second chiller, so **CH-2 goes to L4**. Nobody updates the schedule, and the recording is only uploaded on 3 Dec. |
| 1 Dec | Call: EF-45 approved instead of EF-40 for exhaust fan EF-4. |
| 4 Dec | A crew is about to bolt CH-2 into the L3 plant room. They take one photo. |

SiteTruth answers **HOLD**: *"CH-2 is in L3-PR, but it should go to L4-PR: decided on site (site manager,
28 Nov 2026 14:30, walk_03_l4.mp3 at 00:16.6-00:22.1)."* It drafts updates to schedule row 3 and drawings
M-301 and M-401. Asked "what did we know on 2 Dec?", it shows the crew would have been following the
records, because the decision had not reached the system yet.

## Quick start

```bash
git clone <this repo> && cd amber-sitetruth
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,local]"        # local = faster-whisper speech-to-text
# Tesseract OCR:  Ubuntu: sudo apt install tesseract-ocr   macOS: brew install tesseract
cp .env.example .env                 # pick a model endpoint (see below)
```

**No key at all:** `python -m sitetruth --offline demo` replays the model answers recorded in
`data/llm_cache/` from our live run: speech-to-text, label reading and decision extraction. No network.

| Run | Command |
|---|---|
| The chiller story | `python -m sitetruth demo` |
| Evaluation on 13 planted cases | `python -m sitetruth eval` → `runs/eval/results.md` |
| Same, no key, no network | `python -m sitetruth --offline demo` / `--offline eval` |
| MCP server for Amber | `python -m sitetruth serve` (stdio) or `serve --http` |
| Graphiti memory | `docker compose up -d neo4j` + `OPENAI_API_KEY`, then any of the above |
| Tests | `pytest` (85 tests, no key, no network) |

Single checks from the command line:

```bash
python -m sitetruth ingest data/sample_project/recordings/walk_03_l4.mp3 --started-at 2026-11-28T14:30:00+05:30
python -m sitetruth check data/sample_project/photos/ch2_l3.jpg --observed-at 2026-12-04T09:20:00+05:30
python -m sitetruth decided CH-2 --knowledge-as-of 2026-12-02T18:00:00+05:30
```

### Model endpoints

SiteTruth talks to models through the OpenAI-compatible API, so the endpoint is a setting in `.env`:

| Endpoint | Setting | Notes |
|---|---|---|
| OmniRoute (local gateway) | `SITETRUTH_LLM_BASE_URL=http://localhost:20128/api/v1` | What we used: OmniRoute's `auto/best-chat` route for decision extraction, photos read by local OCR. The model that actually answered is logged with every call (see the table below). Pin one model with `SITETRUTH_TEXT_MODEL` for repeatable runs. |
| Google Gemini | `SITETRUTH_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` | `SITETRUTH_MIN_INTERVAL_S` spaces calls out for free-tier limits. |
| Ollama (fully local) | `SITETRUTH_LLM_BASE_URL=http://localhost:11434/v1` | No data leaves the machine; photos read by OCR. |
| OpenAI | `OPENAI_API_KEY=...` | Also enables the Whisper API and Graphiti memory. |

Speech-to-text runs **locally** with faster-whisper (`SITETRUTH_WHISPER_MODEL`, default `base.en`), primed
with the project's equipment tags and room names so "C. H. two" comes out as "CH-2". Rate-limit and server
errors are retried with backoff; endpoints without JSON mode fall back to parsing the reply.

## Use it from Amber (MCP)

SiteTruth runs as an MCP server. Example client config (Claude Desktop or any MCP client):

```json
{
  "mcpServers": {
    "sitetruth": {
      "command": "/abs/path/amber-sitetruth/.venv/bin/sitetruth",
      "args": ["--project", "/abs/path/amber-sitetruth/data/sample_project",
               "--db", "/abs/path/amber-sitetruth/runs/sitetruth.db", "serve"],
      "env": {"SITETRUTH_LLM_BASE_URL": "...", "SITETRUTH_LLM_API_KEY": "..."}
    }
  }
}
```

| Tool | Input | Output |
|---|---|---|
| `check_here` | photo path, observed_at, device_id, optional `valid_at` / `knowledge_as_of` | `CheckResult`: verdict `OK` / `HOLD` / `UNMATCHED`, findings with sources, drafted actions, confidence, `needs_human` |
| `ingest_recording` | audio path, started_at, known_at, device_id | `IngestReport`: decisions stored (with timestamps and quotes), flags for anything not grounded |
| `what_was_decided` | equipment tag, optional `valid_at` / `knowledge_as_of` | current decisions, the records' view, the full timeline |
| `ask_site_memory` | question, optional `valid_at` | Graphiti facts with `valid_at` / `invalid_at` and the recordings they came from |
| `read_photo` | photo path | `Sighting` (tag, model, room, OCR confirmation, issues) |
| `project_vocabulary` | none | rooms (with spoken aliases) and equipment tags |

All tools return structured JSON (`sitetruth/schemas.py`); one tool's output feeds the next. Example (trimmed):

```json
{
  "verdict": "HOLD", "item_tag": "CH-2", "room_seen": "L3-PR", "room_expected": "L4-PR",
  "room_expected_from": "decision", "confidence": 0.9, "needs_human": true,
  "findings": [{"code": "WRONG_LOCATION", "severity": "blocking",
    "message": "CH-2 is in L3-PR, but it should go to L4-PR: decided on site (site manager, 28 Nov 2026 14:30, walk_03_l4.mp3 at 00:16.6-00:22.1).",
    "sources": [{"kind": "photo", "ref": "ch2_l3.jpg", "locator": "sha256:5878daa5c906, device CAM-01"},
                {"kind": "recording", "ref": "walk_03_l4.mp3", "locator": "00:16.6-00:22.1",
                 "quote": "Chiller C. H. two goes to the level four plant room instead."}]}],
  "actions": [{"type": "hold_work", "target": "CH-2", "summary": "Hold: do not install CH-2 in L3-PR."},
              {"type": "update_record", "target": "equipment_schedule.csv row 3",
               "summary": "Change CH-2 room from L3-PR to L4-PR.", "payload": {"requires_approval": true}}]
}
```

## How it meets the rules

**Track 02 rules**

| Rule | How |
|---|---|
| No tracking or recording of real people | All voices are synthetic (flite). Speakers are roles, never names. Devices have synthetic IDs (`CAM-01`, `REC-02`). EXIF metadata, GPS included, is stripped before any photo is stored. The vision step refuses photos with a person in frame (`PERSON_IN_FRAME`). Locations come from printed room tags, never GPS. |
| Show where every answer came from | Every finding carries `sources`: photo (content hash), recording (file, `mm:ss` span, exact quote), order line, schedule row, drawing sheet and revision, room register row. |
| Flag instead of guessing | Unreadable label → `UNREADABLE`. Tag in no record → `NOT_IN_RECORDS`. No room tag → `ROOM_UNKNOWN`. Item on no order → `NOT_ON_ORDER`. Two decisions disagree → `DECISION_CONFLICT`. All give verdict `UNMATCHED` and `needs_human: true`. Decisions that fail grounding are returned as flags and never stored. |

**What every entry must do**

| Requirement | How |
|---|---|
| Structured output | Pydantic models in `sitetruth/schemas.py`, the same models across all tools |
| Callable by another agent | MCP server (`sitetruth serve`), 6 tools, structured output |
| Sources for every answer | See above |
| Confidence and hand-off | `confidence` on every result; `needs_human` when the verdict isn't OK or confidence is under 0.7 (`SITETRUTH_CONFIDENCE_THRESHOLD`) |
| Never make things up | The model's decisions must quote the transcript word for word, mention the item and value, and not be negated. Item and room must exist in the records. Photo reads are cross-checked against independent OCR. |
| Easy to run | `pip install -e ".[all,local]"`, one command per run mode, offline replay with no key, 85 tests |
| Models, cost, time | See below |

## How it works

```
 recording ──► transcribe (local Whisper)        ──► extract decisions (LLM) ──► GROUNDING ──► bitemporal store
                                                                                  │  quote must be in transcript
                                                                                  │  item + value must be said
                                                                                  │  not negated ("will NOT go in L3")
                                                                                  │  item + room must exist in records
                                                                                  └─► flags (never stored)
 photo ──► strip EXIF/GPS ──► read label + room tag (vision LLM) ──► cross-check with OCR ──► sighting
                                                                                                │
 records (orders, schedule, drawings) ─────────────────────────────────────────────────────────┤
                                                                                                ▼
                                    CHECK: latest decision (as known at time T) > records > photo
                                    → OK / HOLD / UNMATCHED + sources + drafted record updates
```

**Two memories, on purpose.**
- **SQLite, bitemporal** (`sitetruth/store.py`): every decision has *valid time* (when it was said on site)
  and *system time* (when SiteTruth learned it). A later decision closes the earlier one as a new version,
  so every past state of memory can be replayed. Re-ingesting a recording is a no-op. A recording that
  arrives late slots into the right place. A site hold must give the same answer every time, so the check
  reads only from here.
- **Graphiti** (Zep's open-source temporal knowledge graph, `sitetruth/memory.py`): open questions across
  everything heard on site ("why was CH-2 moved?"), each fact with `valid_at` / `invalid_at` and links to
  its recording.

**Sightings never overwrite decisions.** A photo of CH-2 in the wrong room is evidence to check, not a new
plan. Photos are stored apart from decisions in both memories, so a mistake on site can never "teach" the
memory that the mistake is the plan.

**Linking records across systems.** Speech says "chiller C. H. two", the label says "CH-02", the schedule
says "CH-2". Deterministic normalisation (number words to digits, separators and leading zeros removed,
spoken room aliases) links all three without asking a model to guess.

## Models, cost and response time

| Step | Model | Where it runs |
|---|---|---|
| Speech-to-text | faster-whisper `base.en` | locally, CPU, free |
| Decision extraction | requested `auto/best-chat`; answered by `allam-2-7b` (walk_01, walk_03) and `openai/gpt-oss-120b` (call_05), per `runs/eval/results.json` | free providers via the local OmniRoute gateway |
| Photo reading | Tesseract OCR (a vision model is optional: `SITETRUTH_VISION_MODEL`) | locally, free |
| Memory (optional) | Graphiti + Neo4j | self-hosted |

Measured on the sample project with `python -m sitetruth eval` (fills `runs/eval/results.md`):

| Measure | Value |
|---|---|
| Photo check (one photo) | 0.95 s median (0.49-1.06 s) / $0 |
| Ingest one ~25 s recording | 6.3 s median (3.2-15.1 s): speech-to-text 2.3-3.1 s, extraction 0.8-12.1 s / $0 |
| Full eval (3 recordings + 13 checks) | 2,376 tokens in / 1,601 out, $0 (free providers) |
| Result | 13/13 photo cases, 4/4 holds, 4/4 unmatched flagged, 0 false alarms, 5/6 decisions extracted, negation trap avoided |

Every model is a setting: `SITETRUTH_TEXT_MODEL`, `SITETRUTH_VISION_MODEL`, `SITETRUTH_WHISPER_MODEL`.

## Data

All data is synthetic and built by our team. See [DATA.md](DATA.md) for how each file was made.

## Limitations

- In offline OCR mode the people-in-frame check is not available (flagged as `PEOPLE_CHECK_UNAVAILABLE`).
- The flite voices are robotic; real site audio with noise will need a stronger speech model.
- One sample project, two attributes (install location, model). Quantities and delivery checks would
  reuse the same store and grounding.

## Repo map

```
sitetruth/   schemas, records, text normalisation, store (bitemporal), decisions (grounding), vision,
             checker, pipeline, memory (Graphiti), mcp_server, cli, demo, evaluate
data/sample_project/  CSV records, recordings (+ scripts), photos (+ manifest), labels, cases.yaml
scripts/     make_recordings.py, make_photos.py
tests/       85 tests (store, grounding, vision, end-to-end planted cases, MCP tools)
```
