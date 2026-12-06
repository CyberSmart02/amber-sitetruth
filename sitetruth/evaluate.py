"""Run the planted cases and report accuracy, latency and model usage.

Writes runs/eval/results.md and runs/eval/results.json.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import yaml

from .pipeline import SiteTruth, parse_time


def _price(name: str) -> float | None:
    v = os.getenv(name)
    return float(v) if v else None


def run_eval(project: str | Path = "data/sample_project", out_dir: str | Path = "runs/eval", model=None,
             vision: str = "auto", transcriber: str = "auto") -> dict:
    project = Path(project)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases_spec = yaml.safe_load((project / "cases.yaml").read_text(encoding="utf-8"))
    rec_spec = yaml.safe_load((project / "recordings" / "scripts.yaml").read_text(encoding="utf-8"))
    photos = {p["file"]: p for p in
              yaml.safe_load((project / "photos" / "manifest.yaml").read_text(encoding="utf-8"))["photos"]}
    clock = parse_time("2026-12-05T09:00:00+05:30")
    st = SiteTruth(project, model=model, vision=vision, transcriber=transcriber, clock=lambda: clock)

    usage_rows: list[dict] = []
    extraction = []
    for rec in sorted(rec_spec["recordings"], key=lambda r: parse_time(r["ingest_at"])):
        t0 = time.perf_counter()
        rep = st.ingest_recording(project / "recordings" / rec["file"], rec["started_at"], rec["ingest_at"],
                                  rec["device_id"])
        elapsed = time.perf_counter() - t0
        exp = cases_spec["recordings_expected"].get(rec["id"], {})
        got = {(d.item_tag, d.attribute.value, d.value) for d in rep.decisions_stored}
        want = {(e["item"], e["attribute"], e["value"]) for e in exp.get("store", [])}
        bad = {(e["item"], e["attribute"], e["value"]) for e in exp.get("must_not_store", [])}
        flagged_items = {str(f.detail.get("item_tag") or f.detail.get("mention") or "") for f in rep.flagged}
        must_flag = exp.get("must_flag", [])
        extraction.append({
            "recording": rec["id"], "expected": len(want), "stored": len(got), "correct": len(got & want),
            "missed": sorted(map(list, want - got)), "extra": sorted(map(list, got - want)),
            "trap_avoided": not (got & bad), "flags": [f.reason for f in rep.flagged],
            "must_flag_ok": all(any(m.lower() in fi.lower() for fi in flagged_items) for m in must_flag),
            "seconds": round(elapsed, 2),
        })
        usage_rows.append({"step": f"ingest {rec['id']}", **rep.usage.get("extraction", {}),
                           "asr": rep.usage.get("transcription", {}), "seconds": round(elapsed, 2)})

    results = []
    for case in cases_spec["cases"]:
        meta = photos[case["photo"]]
        t0 = time.perf_counter()
        r = st.check_here(project / "photos" / case["photo"], meta["observed_at"], meta["device_id"],
                          valid_at=case.get("valid_at"), knowledge_as_of=case.get("knowledge_as_of"))
        elapsed = time.perf_counter() - t0
        codes = sorted({f.code for f in r.findings})
        exp_codes = set(case["expect"].get("codes", []))
        absent = set(case["expect"].get("absent", []))
        ok = r.verdict.value == case["expect"]["verdict"] and exp_codes <= set(codes) and not (absent & set(codes))
        results.append({"case": case["id"], "photo": case["photo"], "expected": case["expect"]["verdict"],
                        "expected_codes": sorted(exp_codes), "got": r.verdict.value, "codes": codes,
                        "confidence": r.confidence, "needs_human": r.needs_human, "pass": ok,
                        "seconds": round(elapsed, 2)})
        usage_rows.append({"step": f"check {case['id']}", **r.usage, "seconds": round(elapsed, 2)})

    passed = sum(r["pass"] for r in results)
    holds_expected = [r for r in results if r["expected"] == "HOLD"]
    unmatched_expected = [r for r in results if r["expected"] == "UNMATCHED"]
    ok_expected = [r for r in results if r["expected"] == "OK"]
    check_secs = [r["seconds"] for r in results]
    tokens_in = sum(int(u.get("input_tokens", 0) or 0) for u in usage_rows)
    tokens_out = sum(int(u.get("output_tokens", 0) or 0) for u in usage_rows)
    p_in, p_out = _price("SITETRUTH_PRICE_IN_PER_M"), _price("SITETRUTH_PRICE_OUT_PER_M")
    cost = round(tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out, 4) if p_in is not None and p_out is not None else None
    summary = {
        "reader": st.reader.name, "transcriber": st.transcriber.name,
        "models": sorted({u.get("model") for u in usage_rows if u.get("model")}),
        "cases_passed": f"{passed}/{len(results)}",
        "holds_caught": f"{sum(r['got'] == 'HOLD' for r in holds_expected)}/{len(holds_expected)}",
        "unmatched_flagged": f"{sum(r['got'] == 'UNMATCHED' for r in unmatched_expected)}/{len(unmatched_expected)}",
        "false_alarms": sum(r["got"] != "OK" for r in ok_expected),
        "extraction_correct": f"{sum(e['correct'] for e in extraction)}/{sum(e['expected'] for e in extraction)}",
        "extraction_extra": sum(len(e["extra"]) for e in extraction),
        "negation_trap_avoided": all(e["trap_avoided"] for e in extraction),
        "check_seconds_median": round(statistics.median(check_secs), 2) if check_secs else None,
        "tokens_in": tokens_in, "tokens_out": tokens_out, "estimated_cost_usd": cost,
    }
    payload = {"summary": summary, "extraction": extraction, "cases": results, "usage": usage_rows}
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    md = ["# SiteTruth evaluation", "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary.items()]
    md += ["", "## Decisions extracted from recordings", "",
           "| recording | expected | correct | extra | negation trap avoided | flags | seconds |", "|---|---|---|---|---|---|---|"]
    md += [f"| {e['recording']} | {e['expected']} | {e['correct']} | {len(e['extra'])} | {e['trap_avoided']} | "
           f"{', '.join(e['flags']) or '-'} | {e['seconds']} |" for e in extraction]
    md += ["", "## Photo checks", "", "| case | expected | got | codes | confidence | pass | seconds |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {r['case']} | {r['expected']} {r['expected_codes'] or ''} | {r['got']} | {', '.join(r['codes'])} | "
           f"{r['confidence']} | {'yes' if r['pass'] else 'NO'} | {r['seconds']} |" for r in results]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return payload
