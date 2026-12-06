"""Command line: sitetruth <command> ...   (or python -m sitetruth <command>)"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _load_env() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))  # the .env in the folder you run from
    except ImportError:
        pass


def _agent(args):
    from .memory import memory_from_env
    from .pipeline import SiteTruth

    from pathlib import Path

    return SiteTruth(args.project, db_path=args.db, memory=memory_from_env(Path(args.project).name))


def main(argv: list[str] | None = None) -> int:
    _load_env()
    ap = argparse.ArgumentParser(prog="sitetruth", description=__doc__)
    ap.add_argument("--project", default=os.getenv("SITETRUTH_PROJECT", "data/sample_project"))
    ap.add_argument("--db", default=os.getenv("SITETRUTH_DB", "runs/sitetruth.db"))
    ap.add_argument("--offline", action="store_true",
                    help="no network, no key: replay the model answers recorded in data/llm_cache/")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the MCP server (stdio by default)")
    s.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")

    i = sub.add_parser("ingest", help="ingest a recording")
    i.add_argument("audio")
    i.add_argument("--started-at", required=True)
    i.add_argument("--known-at")
    i.add_argument("--device", default="REC-00")

    c = sub.add_parser("check", help="check a site photo")
    c.add_argument("photo")
    c.add_argument("--observed-at")
    c.add_argument("--device", default="CAM-00")
    c.add_argument("--valid-at")
    c.add_argument("--knowledge-as-of")

    d = sub.add_parser("decided", help="what was decided about an item")
    d.add_argument("item")
    d.add_argument("--valid-at")
    d.add_argument("--knowledge-as-of")

    w = sub.add_parser("where", help="where an item was last seen against where it should be")
    w.add_argument("item")
    w.add_argument("--valid-at")
    w.add_argument("--knowledge-as-of")
    r = sub.add_parser("room", help="what belongs in a room, what is there, what is missing")
    r.add_argument("room", nargs="?", help="room tag or name (or use --photo)")
    r.add_argument("--photo", help="photo of the room sign")
    r.add_argument("--valid-at")
    r.add_argument("--knowledge-as-of")

    u = sub.add_parser("updates", help="record updates drafted from site decisions (approval queue)")
    u.add_argument("--status", default="pending", help="pending (default), approved, rejected, withdrawn, all")
    u.add_argument("--item")
    for name, verb in (("approve", "approve"), ("reject", "reject")):
        a = sub.add_parser(name, help=f"{verb} a pending record update")
        a.add_argument("update_id", type=int)
        a.add_argument("--by", required=True, help="the approver's role, e.g. 'project engineer' (never a name)")
        a.add_argument("--note")

    q = sub.add_parser("ask", help="open question over site memory (Graphiti)")
    q.add_argument("question")

    sub.add_parser("demo", help="run the chiller story end to end")
    sub.add_parser("eval", help="run the planted cases and write runs/eval/results.md")

    args = ap.parse_args(argv)
    if args.offline:
        # replay every recorded model answer (speech-to-text, label reading, decision extraction)
        os.environ["SITETRUTH_LLM_MODE"] = "replay"
        os.environ.setdefault("SITETRUTH_VISION", "llm")  # replays recorded vision answers, else local OCR
        os.environ["SITETRUTH_TRANSCRIBER"] = "asr"
        os.environ["SITETRUTH_GRAPHITI"] = "0"

    if args.cmd == "serve":
        os.environ["SITETRUTH_PROJECT"] = args.project
        os.environ["SITETRUTH_DB"] = args.db
        from .mcp_server import main as serve

        serve(http=args.http)
        return 0
    if args.cmd == "demo":
        from .demo import run_demo
        from .memory import memory_from_env

        run_demo(args.project, memory=memory_from_env("demo-" + os.path.basename(args.project)))
        return 0
    if args.cmd == "eval":
        from .evaluate import run_eval

        res = run_eval(args.project)
        return 0 if res["summary"]["cases_passed"].split("/")[0] == res["summary"]["cases_passed"].split("/")[1] else 1

    agent = _agent(args)
    if args.cmd == "ingest":
        out = agent.ingest_recording(args.audio, args.started_at, args.known_at, args.device).model_dump(mode="json")
    elif args.cmd == "check":
        out = agent.check_here(args.photo, args.observed_at, args.device, args.valid_at,
                               args.knowledge_as_of).model_dump(mode="json")
    elif args.cmd == "decided":
        out = agent.what_was_decided(args.item, args.valid_at, args.knowledge_as_of)
    elif args.cmd == "where":
        out = agent.where_is(args.item, args.valid_at, args.knowledge_as_of).model_dump(mode="json")
    elif args.cmd == "room":
        if not args.room and not args.photo:
            raise ValueError("Give a room tag or name, or --photo of the room sign.")
        out = agent.whats_planned(args.room, args.photo, args.valid_at, args.knowledge_as_of).model_dump(mode="json")
    elif args.cmd == "updates":
        ups = agent.record_updates(None if args.status == "all" else args.status, args.item)
        out = {"count": len(ups), "updates": [x.model_dump(mode="json") for x in ups]}
    elif args.cmd in ("approve", "reject"):
        out = agent.decide_record_update(args.update_id, args.cmd == "approve", args.by,
                                         args.note).model_dump(mode="json")
    elif args.cmd == "ask":
        if agent.memory is None:
            out = {"available": False, "reason": "Set NEO4J_URI and install graphiti-core to use site memory."}
        else:
            out = {"available": True, "facts": agent.memory.ask(args.question)}
    json.dump(out, sys.stdout, indent=2, default=str)
    print()
    return 0


def run() -> int:
    from .llm import CacheMiss

    try:
        return main()
    except (CacheMiss, ValueError) as exc:
        print(f"[sitetruth] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run())
