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

It covers all four of the track's directions in one flow:

| Direction | SiteTruth |
|---|---|
| *Is this the right thing, in the right place?* | `check_here`: photo vs. order line, schedule, drawings and decisions → OK / HOLD / UNMATCHED |
| *What was decided?* | `ingest_recording`, `what_was_decided`: grounded decisions cited to the sentence, "what did we know on date X" |
| *Where is it, and what is around it?* | `where_is`: last seen where, should be where, staged at its delivery point. `whats_planned`: photograph a room sign → what belongs here, what is in place, missing, or should not be here |
| *What should happen next?* | holds, retake requests, record updates drafted the day a decision arrives and applied when a person approves |

## The demo story

| When | What happens |
|---|---|
| 21 Nov | Site walk: chillers CH-1, CH-2 and pump P-7 stay in the L3 plant room. |
| 28 Nov | Site walk: the L3 slab can't take a second chiller, so **CH-2 goes to L4**. Nobody updates the schedule, and the recording is only uploaded on 3 Dec. |
| 1 Dec | Call: EF-45 approved instead of EF-40 for exhaust fan EF-4. |
| 3 Dec | The recording arrives. SiteTruth stores the decision and **drafts the record updates the same day**: schedule row 3, drawings M-301 and M-401, queued for approval. |
| 4 Dec 09:20 | A crew is about to bolt CH-2 into the L3 plant room. They take one photo. |
| 4 Dec 09:40 | The project engineer approves the drafted updates. The crew moves CH-2; the next photo is OK. |
| 4 Dec 11:15 | The crew lead photographs the L4 plant room sign: 3 items belong here, CH-2 in place, AHU-3 and EF-4 not seen yet (both delivered to the loading dock). |

SiteTruth answers **HOLD** (live run): *"CH-2 is in L3-PR, but it should go to L4-PR: decided on site
(speaker not identified, 28 Nov 2026 14:30, walk_03_l4.mp3 at 00:16.3-00:20.3)."* The span is the exact
sentence: "Chiller CH-2 goes to the Level 4 Plant Room instead." The sentence before it ("Chiller CH-2 will
not go in the Level 3 Plant Room") is the negation trap, and is not stored as a decision. The speaker is "not identified" because the site manager does not re-introduce themselves
on that turn, and SiteTruth does not guess. Asked "what did we know on 2 Dec?", it shows the crew would have
been following the records, because the decision had not reached the system yet.

## Quick start

### With Docker (recommended: nothing else to install)

```bash
git clone <this repo> && cd amber-sitetruth
docker compose run --rm sitetruth                  # offline demo: no key, no network
cp .env.example .env                               # then put a free Groq key (console.groq.com) in .env
docker compose run --rm sitetruth demo             # the chiller story, live
docker compose run --rm sitetruth eval             # 13 planted cases -> ./runs/eval/results.md
docker compose run --rm sitetruth --offline eval   # the same, replayed, no key
docker compose up mcp                              # MCP server for Amber at http://localhost:8000/mcp
```

The image holds Tesseract, the faster-whisper speech model, the sample project and every recorded model
answer. Your `.env` is read at run time and never copied into the image. Any command below works the same
way: `docker compose run --rm sitetruth where CH-2`.

### Without Docker

```bash
git clone <this repo> && cd amber-sitetruth
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[llm,ocr,local,dev]"   # local = faster-whisper speech-to-text
# Tesseract OCR:  Ubuntu: sudo apt install tesseract-ocr   macOS: brew install tesseract
cp .env.example .env                 # add a free Groq key (console.groq.com), or pick another endpoint below
```

**No key at all:** `python -m sitetruth --offline demo` replays the model answers recorded in
`data/llm_cache/` from our live run: speech-to-text, label reading and decision extraction. No network.

| Run | Command |
|---|---|
| The chiller story | `python -m sitetruth demo` |
| Evaluation on 13 planted cases | `python -m sitetruth eval` → `runs/eval/results.md` |
| Same, no key, no network | `python -m sitetruth --offline demo` / `--offline eval` |
| MCP server for Amber | `python -m sitetruth serve` (stdio) or `serve --http` |
| Graphiti memory (optional) | `pip install -e ".[graphiti]"`, `docker compose --profile graphiti up -d neo4j` + `OPENAI_API_KEY`, then any of the above |
| Where is it / what belongs here | `python -m sitetruth where CH-2` / `room "level 4 plant room"` or `room --photo photos/ch2_l4.jpg` |
| Approval queue | `python -m sitetruth updates` / `approve <id> --by "project engineer"` / `reject <id> --by ...` |
| Tests | `pytest` (119 tests, no key, no network) |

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
| Groq (default) | `SITETRUTH_LLM_BASE_URL=https://api.groq.com/openai/v1` | What we used: `SITETRUTH_TEXT_MODEL=openai/gpt-oss-120b` for decision extraction and `SITETRUTH_VISION_MODEL=qwen/qwen3.8-27b` for photos, cross-checked by local OCR. One free key covers both. The model that actually answered is logged with every call. |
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
| `where_is` | equipment tag, optional `valid_at` / `knowledge_as_of` | `ItemLocation`: last seen (room, time, photo) vs. planned room, status `in_place` / `wrong_place` / `at_delivery_point` / `not_seen` / `room_unknown` / `no_plan` / `decision_conflict`, order line and delivery point |
| `whats_planned` | room tag or name, or photo of the room sign | `RoomView`: items that belong here and their status (in place, not seen, seen elsewhere), items that should not be here, labels that match no record |
| `record_updates` | optional status, item | `RecordUpdate`s drafted from decisions: record row, old and new value, the decision (recording, span, quote) behind it, status |
| `approve_record_update` / `reject_record_update` | update id, the approver's **role**, note | the decided `RecordUpdate`; refused if it is no longer pending or its decision was superseded |
| `read_photo` | photo path | `Sighting` (tag, model, room, OCR confirmation, issues) |
| `project_vocabulary` | none | rooms (with spoken aliases) and equipment tags |

All tools return structured JSON (`sitetruth/schemas.py`); one tool's output feeds the next. Example (trimmed):

```json
{
  "verdict": "HOLD", "item_tag": "CH-2", "room_seen": "L3-PR", "room_expected": "L4-PR",
  "room_expected_from": "decision", "confidence": 0.864, "needs_human": true,
  "findings": [{"code": "WRONG_LOCATION", "severity": "blocking",
    "message": "CH-2 is in L3-PR, but it should go to L4-PR: decided on site (speaker not identified, 28 Nov 2026 14:30, walk_03_l4.mp3 at 00:16.3-00:20.3).",
    "sources": [{"kind": "photo", "ref": "ch2_l3.jpg", "locator": "sha256:5878daa5c906, device CAM-01"},
                {"kind": "recording", "ref": "walk_03_l4.mp3", "locator": "00:16.3-00:20.3",
                 "quote": "Chiller CH-2 goes to the Level 4 Plant Room instead."}]}],
  "actions": [{"type": "hold_work", "target": "CH-2", "summary": "Hold: do not install CH-2 in L3-PR."},
              {"type": "update_record", "target": "equipment_schedule.csv row 3",
               "summary": "Change CH-2 room from L3-PR to L4-PR.",
               "payload": {"requires_approval": true, "update_id": 2, "status": "pending"}}]
}
```

## How it meets the rules

**Track 02 rules**

| Rule | How |
|---|---|
| No tracking or recording of real people | All voices are synthetic (flite). Speakers are roles, never names. Devices have synthetic IDs (`CAM-01`, `REC-02`). EXIF metadata, GPS included, is stripped before any photo is stored. The vision step refuses photos with a person in frame (`PERSON_IN_FRAME`). Locations come from printed room tags, never GPS. |
| Show where every answer came from | Every finding carries `sources`: photo (content hash), recording (file, `mm:ss` span, exact quote), order line, schedule row, drawing sheet and revision, room register row. |
| Flag instead of guessing | Unreadable label → `UNREADABLE`. Tag in no record → `NOT_IN_RECORDS`. No room tag → `ROOM_UNKNOWN`. Item on no order → `NOT_ON_ORDER`. Two decisions disagree → `DECISION_CONFLICT`. All give verdict `UNMATCHED` and `needs_human: true`. Decisions that fail grounding are returned as flags and never stored. A speaker role nobody introduced is "speaker not identified", not a guess. Records change only when a person approves. |

**What every entry must do**

| Requirement | How |
|---|---|
| Structured output | Pydantic models in `sitetruth/schemas.py`, the same models across all tools |
| Callable by another agent | MCP server (`sitetruth serve`), 11 tools, structured output |
| Sources for every answer | See above |
| Confidence and hand-off | `confidence` on every result; `needs_human` when the verdict isn't OK or confidence is under 0.7 (`SITETRUTH_CONFIDENCE_THRESHOLD`) |
| Never make things up | The model's decisions must quote the transcript word for word (within one or a few consecutive sentences), mention the item and value in those sentences, and not be negated. Item and room must exist in the records. The speaker role must have been introduced before the quote. Photo reads are cross-checked against independent OCR. |
| Easy to run | `pip install -e ".[all,local]"`, one command per run mode, offline replay with no key, 119 tests |
| Models, cost, time | See below |

## How it works

```
 recording ──► local Whisper (word timestamps) ──► one segment per sentence ──► extract decisions (LLM)
                                                                                  │
                                                                         GROUNDING (deterministic)
                                                                                  │  quote word for word in the sentences
                                                                                  │  item + value said in those sentences
                                                                                  │  not negated ("will NOT go in L3")
                                                                                  │  item + room exist in the records
                                                                                  │  speaker role introduced before the quote
                                                                                  ├─► flags (never stored)
                                                                                  ▼
                                                                          bitemporal store
                                                                                  │
                                                       RECONCILE (same day) ──────┤ decision ≠ schedule / order / drawing
                                                                                  ▼
                                                        approval queue: drafted record updates
                                                        (pending → approved / rejected / withdrawn)
                                                                                  │ approved by a role
                                                                                  ▼
 records (CSV, never rewritten) ──► + approved updates, by approval time = records as known at time T
                                                                                  │
 photo ──► strip EXIF/GPS ──► read label + room tag ──► cross-check with OCR ──► sighting
                                                                                  ▼
                                    CHECK: latest decision (as known at T) > records (as known at T) > photo
                                    → OK / HOLD / UNMATCHED + sources + links to the queued updates
```

**From catching mistakes to fixing records.** Every ingest is followed by a reconcile: each current decision
is compared with the schedule, order lines and drawings, and every disagreement becomes a drafted update in
the approval queue, the day the recording arrives (3 Dec for CH-2, a day before the crew's photo). Updates
are queued once however many photos show the problem, withdrawn automatically if the decision behind them is
superseded or in conflict, and applied only when a person approves them by role. Approved updates are layered
over the CSV records with their approval time, so checks cite "amended by SiteTruth update #2 (approved 04 Dec
2026 09:40 by project engineer)", while "what did we know on 2 Dec" still sees the records as they were then.

**Sentence-level evidence.** Whisper's own segments can cover a whole recording. SiteTruth asks for word
timestamps and cuts one segment per sentence (or speaker pause), so a citation points at the sentences where
the decision was said, the decision's valid time is the moment it was said, and grounding only accepts an
item and value said in the quoted sentences.

**Two memories, on purpose.**
- **SQLite, bitemporal** (`sitetruth/store.py`): every decision has *valid time* (when it was said on site)
  and *system time* (when SiteTruth learned it). A later decision closes the earlier one as a new version,
  so every past state of memory can be replayed. Re-ingesting a recording is a no-op. A recording that
  arrives late slots into the right place. A site hold must give the same answer every time, so the check
  reads only from here.
- **Graphiti** (Zep's open-source temporal knowledge graph, `sitetruth/memory.py`), optional: open questions
  across everything heard on site ("why was CH-2 moved?"), each fact with `valid_at` / `invalid_at` and links
  to its recording. Graphiti makes its own model calls per episode, so it turns on only with a direct
  `OPENAI_API_KEY` (or `SITETRUTH_GRAPHITI=1`); our Groq run did not use it. Its answers are recall, not
  verified findings: checks never read from it.

**Where is it.** Every checked photo leaves a sighting (item, room, time, device ID, never a person). `where_is`
compares the latest one with where the item should be; an item last seen at its order's delivery point is
*staged*, not misplaced. `whats_planned` turns a photo of a room sign into the room's list: what belongs here,
what is in place, what is missing (with its order status and delivery point), what should not be here, and any
label that matches no record. Both answer "as of" any earlier time, like the checks.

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
| Decision extraction | OpenAI's open-weight `gpt-oss-120b` (Groq production model), requested and answered as `openai/gpt-oss-120b` on all three recordings, per `runs/eval/results.json` | Groq API |
| Photo reading | Hybrid: Qwen 3.8-27B (`qwen/qwen3.8-27b`, a Groq preview model; answered on all 13 photos) reads the label, room sign and whether a person is in frame; Tesseract OCR independently confirms the tag and room, lowering confidence when they disagree, and reads alone if the model is unreachable | Groq API; OCR locally |
| Memory (optional) | Graphiti + Neo4j | self-hosted |

Measured on the sample project with `python -m sitetruth eval` against the Groq API (fills `runs/eval/results.md`):

| Measure | Value |
|---|---|
| Photo check (one photo), hybrid | ~2.5 s when not rate-limited (vision call 1.7-2.1 s). In the eval, 13 checks back to back, the median was 20.5 s: Groq's free-tier token-per-minute limit admits about 3 photos a minute. $0 on the free tier, about $0.002 a photo at paid rates |
| Photo check (one photo), OCR only (`SITETRUTH_VISION=ocr`) | 0.88 s median (0.45-0.93 s), all local / $0 |
| Ingest one ~25 s recording | speech-to-text 2.5-7.1 s (local) + extraction 1.9-3.4 s on Groq / $0 on the free tier |
| Full eval (3 recordings + 13 checks), hybrid | 29,238 tokens in / 3,654 out, $0 on Groq's free tier; $0.03 at paid rates (gpt-oss-120b $0.33/$0.71, Qwen 3.8-27B $0.80/$4.00 per million tokens in/out) |
| Result | 13/13 photo cases, 4/4 holds, 4/4 unmatched flagged, 0 false alarms, 6/6 decisions extracted, negation trap avoided (the same with OCR only) |

Every model is a setting: `SITETRUTH_TEXT_MODEL`, `SITETRUTH_VISION_MODEL`, `SITETRUTH_WHISPER_MODEL`.

## Data

All data is synthetic and built by our team. See [DATA.md](DATA.md) for how each file was made.

## Limitations

- With OCR only (or when the vision model is unreachable) the people-in-frame check is not available
  (flagged as `PEOPLE_CHECK_UNAVAILABLE`).
- The flite voices are robotic; real site audio with noise will need a stronger speech model.
- Speakers are identified only when they introduce themselves; a turn without an introduction is "speaker not
  identified". Reliable attribution needs speaker diarization.
- Model choice matters: an early run on a small model (`allam-2-7b`) missed the P-7 decision (grounding flagged
  it rather than storing a wrong one); `gpt-oss-120b` got 6/6. Pin model names rather than auto-routing.
- Why hybrid: on our clean sample photos OCR alone also scores 13/13, so the sample does not show the vision
  model reading better. We use it because real phone photos (angles, glare, dirt) are where OCR fails, and
  because it adds the people-in-frame check. OCR stays as the cross-check: the model once shortened
  "PO-1042 LINE 2" to "1042", which we now catch. The model's own confidence is near 1.0 on every legible
  photo, so confidence is lowered whenever OCR does not confirm the tag or room.
- Speed: a hybrid check takes ~2.5 s, against under 1 s with OCR alone, and on Groq's free tier only about 3
  photos a minute get through. A busy site needs a paid tier.
- Qwen 3.8-27B is a preview model on Groq and may be withdrawn at short notice. If it is, photos are read by
  local OCR alone (no people-in-frame check) and nothing else changes; any vision model is one setting.
- Speaker grounding accepts a role introduced earlier in the recording. When a speech-to-text slip hides an
  introduction ("Mechanical Add" for "Mechanical lead"), the earlier speaker can be credited: P-7 is credited
  to the site manager, though the mechanical lead said it.
- One sample project, two attributes (install location, model). Quantities and delivery checks would
  reuse the same store and grounding.

## Repo map

```
sitetruth/   schemas, records, text normalisation, store (bitemporal), decisions (grounding), vision,
             checker, updates (reconcile, approval queue), locate (where is it, what belongs here), pipeline, memory (Graphiti), mcp_server, cli,
             demo, evaluate
data/sample_project/  CSV records, recordings (+ scripts), photos (+ manifest), labels, cases.yaml
scripts/     make_recordings.py, make_photos.py
tests/       119 tests (store, grounding, sentence segments, vision, record updates, locations, planted cases, MCP)
```
