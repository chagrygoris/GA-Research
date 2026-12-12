"""Command-line interface: ``python -m ga_lit <command>`` (run from ``literature/``).

Commands
--------
update   fetch new candidates from all sources since the last run (or ``--since``), triage them into the
         inbox, save the database, record the run in ``state.yaml`` and re-render the views. The raw
         candidates are cached in ``.cache/candidates.json``; ``update --from-cache`` re-triages them
         without touching the network (useful when tuning ``config.py``).
render   re-render ``site/index.html`` and ``catalog.md`` from the database.
inbox    list inbox items (``--markdown`` prints a checklist suitable for a pull-request body).
accept   ``accept ID --relevance core --topics hep,theory [--summary "..."]`` moves an item to accepted.
reject   ``reject ID [--note "..."]`` moves an item to rejected (kept so it is never re-proposed).
decide   ``decide FILE`` applies a JSON list of accept / reject decisions in one go (``-`` reads stdin). It is
         what the Inbox tab of the web page sends through ``.github/workflows/literature-triage.yml``; see
         ``apply_decisions`` for the format.
issues   ``issues FILE --owner LOGIN --report OUT`` applies the decisions in open "Literature triage" GitHub
         issues (the JSON list the issues API returns, ``-`` reads stdin). The Inbox tab of the web page opens
         such an issue; the daily ``.github/workflows/literature-triage.yml`` run applies them. Only issues
         opened by ``--owner`` count. Each issue is checked on its own, so one bad issue does not hold back the
         others. ``OUT`` gets a JSON report: issue number -> {"applied": bool, "lines": [...]}.
stats    print counts by status, relevance and topic.
validate check the database for schema problems and duplicate keys.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date, timedelta

import json

from .db import LIT_DIR, RELEVANCES, PaperDB, load_state, save_state
from .fetch import SOURCES, fetch_all
from .render import render_all
from .triage import triage

OVERLAP_DAYS = 7  # re-scan this many days before the last run so late-indexed papers are not missed


def cmd_update(args: argparse.Namespace) -> int:
    db = PaperDB.load()
    state = load_state()
    until = date.fromisoformat(args.until) if args.until else date.today()
    if args.since:
        since = date.fromisoformat(args.since)
    elif state.get("last_run"):
        since = date.fromisoformat(state["last_run"]) - timedelta(days=OVERLAP_DAYS)
    else:
        since = date(2026, 1, 1)
    sources = args.sources.split(",") if args.sources else list(SOURCES)
    cache = LIT_DIR / ".cache" / "candidates.json"
    if args.from_cache:
        cached = json.loads(cache.read_text())
        since, until = date.fromisoformat(cached["since"]), date.fromisoformat(cached["until"])
        candidates = cached["candidates"]
    else:
        candidates = fetch_all(since, until, sources)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps({"since": since.isoformat(), "until": until.isoformat(), "candidates": candidates}))
    counts = triage(db, candidates, min_score=args.min_score)
    db.save()
    # A backfill (window ending before the last run) must not move the daily sweep's start point back.
    state["last_run"] = max(until.isoformat(), state.get("last_run") or "")
    state.setdefault("runs", []).append({"date": date.today().isoformat(), "window": [since.isoformat(), until.isoformat()],
                                         "sources": sources, **counts})
    state["runs"] = state["runs"][-50:]
    save_state(state)
    render_all(db)
    print(f"update done: window {since}..{until}, {counts['inbox_new']} new inbox items, "
          f"{len(db.by_status('inbox'))} in inbox total")
    return 0


def cmd_render(_: argparse.Namespace) -> int:
    db = PaperDB.load()
    problems = db.validate()
    for p in problems:
        print("WARNING", p, file=sys.stderr)
    for path in render_all(db):
        print("wrote", path)
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    db = PaperDB.load()
    items = sorted(db.by_status("inbox"), key=lambda r: -(r.get("triage") or {}).get("score", 0))
    if args.markdown:
        print(f"### Literature inbox ({len(items)} items)\n")
        for r in items:
            link = next(iter((r.get("links") or {}).values()), "")
            score = (r.get("triage") or {}).get("score", "?")
            print(f"- [ ] `{r['id']}` (score {score}) **{r['title']}** — {r.get('venue', '')}, {r.get('date', '')}. {link}")
    else:
        for r in items:
            score = (r.get("triage") or {}).get("score", "?")
            print(f"{score:>3}  {r['id']:<36} {str(r.get('date', '')):<10} {r['title'][:90]}")
        print(f"{len(items)} inbox items")
    return 0


def _accept(rec: dict, relevance: str, topics: list[str] | None, summary: str | None) -> None:
    rec["status"] = "accepted"
    rec["relevance"] = relevance
    if topics:
        rec["topics"] = topics
    if summary:
        rec["summary"] = summary
    rec.pop("triage", None)


def _reject(rec: dict, note: str | None) -> None:
    rec["status"] = "rejected"
    if note:
        rec["notes"] = note
    rec.pop("triage", None)


def cmd_accept(args: argparse.Namespace) -> int:
    db = PaperDB.load()
    rec = db.get(args.id)
    if rec is None:
        print("no such record", args.id, file=sys.stderr)
        return 1
    _accept(rec, args.relevance, args.topics.split(",") if args.topics else None, args.summary)
    problems = [p for p in db.validate() if p.startswith(rec["id"])]
    for p in problems:
        print("ERROR", p, file=sys.stderr)
    if problems:
        return 1
    db.save()
    render_all(db)
    print("accepted", rec["id"])
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    db = PaperDB.load()
    rec = db.get(args.id)
    if rec is None:
        print("no such record", args.id, file=sys.stderr)
        return 1
    _reject(rec, args.note)
    db.save()
    render_all(db)
    print("rejected", rec["id"])
    return 0


MAX_DECISIONS = 200   # one batch from the web page; GitHub caps a workflow_dispatch payload at 65,535 characters
MAX_TEXT = 1000       # longest summary or note accepted from the web page


def apply_decisions(db: PaperDB, decisions: object) -> tuple[list[str], list[str]]:
    """Apply a batch of triage decisions to ``db`` in memory; return ``(done, errors)``.

    ``decisions`` is a JSON list of objects, one per inbox item::

        {"id": "arxiv:2611.05463", "action": "accept", "relevance": "core",
         "topics": ["hep", "architecture"], "summary": "One line."}
        {"id": "arxiv:2611.38757", "action": "reject", "note": "Pure mathematics."}

    The whole batch is checked before anything changes: if any decision is malformed (unknown id, bad
    relevance, unknown topic, text too long) nothing is applied and every problem is returned. A decision
    for an item that is no longer in the inbox (already decided, for example a batch sent twice) is
    skipped and reported in ``done``, so sending the same batch again is harmless.
    """
    if not isinstance(decisions, list) or not decisions:
        return [], ["decisions must be a non-empty JSON list"]
    if len(decisions) > MAX_DECISIONS:
        return [], [f"at most {MAX_DECISIONS} decisions per batch, got {len(decisions)}"]
    errors: list[str] = []
    plan: list[tuple[dict, dict]] = []
    seen: set[str] = set()
    for i, d in enumerate(decisions):
        where = f"decision {i + 1}"
        if not isinstance(d, dict):
            errors.append(f"{where}: must be an object")
            continue
        rid, action = d.get("id"), d.get("action")
        if not isinstance(rid, str) or db.get(rid) is None:
            errors.append(f"{where}: no such record {rid!r}")
            continue
        where = f"{where} ({rid})"
        if rid in seen:
            errors.append(f"{where}: appears twice in the batch")
            continue
        seen.add(rid)
        if action not in ("accept", "reject"):
            errors.append(f"{where}: action must be 'accept' or 'reject'")
            continue
        for field in ("summary", "note"):
            v = d.get(field)
            if v is not None and (not isinstance(v, str) or len(v) > MAX_TEXT):
                errors.append(f"{where}: {field} must be text of at most {MAX_TEXT} characters")
        if action == "accept":
            if d.get("relevance") not in RELEVANCES:
                errors.append(f"{where}: relevance must be one of {', '.join(RELEVANCES)}")
            topics = d.get("topics")
            if not isinstance(topics, list) or not topics or not all(isinstance(t, str) for t in topics):
                errors.append(f"{where}: an accepted paper needs a non-empty list of topics")
            else:
                errors += [f"{where}: unknown topic {t!r}" for t in topics if t not in db.topics]
        plan.append((db.get(rid), d))
    if errors:
        return [], errors
    done: list[str] = []
    for rec, d in plan:
        if rec.get("status") != "inbox":
            done.append(f"skipped {rec['id']}: already {rec.get('status')}")
        elif d["action"] == "accept":
            _accept(rec, d["relevance"], d["topics"], (d.get("summary") or "").strip() or None)
            done.append(f"accepted {rec['id']} ({d['relevance']})")
        else:
            _reject(rec, (d.get("note") or "").strip() or None)
            done.append(f"rejected {rec['id']}")
    return done, db.validate()


def cmd_decide(args: argparse.Namespace) -> int:
    raw = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    try:
        decisions = json.loads(raw)
    except json.JSONDecodeError as e:
        print("ERROR decisions are not valid JSON:", e, file=sys.stderr)
        return 1
    db = PaperDB.load()
    done, errors = apply_decisions(db, decisions)
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    if errors:
        print("nothing was changed", file=sys.stderr)
        return 1
    for line in done:
        print(line)
    db.save()
    render_all(db)
    return 0


ISSUE_TITLE = "Literature triage"
_JSON_BLOCK = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n```", re.S)


def decisions_from_issue(body: str | None) -> object:
    """Return the decisions in the first ```json block of an issue body (raises ValueError if there is none)."""
    m = _JSON_BLOCK.search(body or "")
    if not m:
        raise ValueError("no ```json block with decisions in the issue")
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError as e:
        raise ValueError(f"the decisions are not valid JSON: {e}") from None


def apply_issues(db: PaperDB, issues: object, owner: str) -> dict[int, dict]:
    """Apply the decisions of each triage issue opened by ``owner``, oldest first; return a report per issue.

    Issues opened by anyone else, pull requests and issues whose title does not start with ``ISSUE_TITLE``
    are ignored and left untouched. An issue whose decisions fail the checks of ``apply_decisions`` changes
    nothing and is reported with ``applied: False`` and its errors.
    """
    report: dict[int, dict] = {}
    if not isinstance(issues, list):
        return report
    mine = [i for i in issues
            if isinstance(i, dict) and "pull_request" not in i
            and str((i.get("user") or {}).get("login", "")).lower() == owner.lower()
            and str(i.get("title", "")).startswith(ISSUE_TITLE)
            and isinstance(i.get("number"), int)]
    for issue in sorted(mine, key=lambda i: i["number"]):
        try:
            decisions = decisions_from_issue(issue.get("body"))
        except ValueError as e:
            report[issue["number"]] = {"applied": False, "lines": [str(e)]}
            continue
        done, errors = apply_decisions(db, decisions)
        if errors and done:
            # The batch passed its checks and was applied, but the database no longer validates: stop the run.
            raise RuntimeError(f"issue #{issue['number']} left the database invalid: " + "; ".join(errors))
        if errors:
            report[issue["number"]] = {"applied": False, "lines": errors}
        else:
            report[issue["number"]] = {"applied": True, "lines": done}
    return report


def cmd_issues(args: argparse.Namespace) -> int:
    raw = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    db = PaperDB.load()
    report = apply_issues(db, json.loads(raw), args.owner)
    for number, r in report.items():
        print(f"#{number}: {'applied' if r['applied'] else 'NOT applied'}")
        for line in r["lines"]:
            print("   ", line)
    if not report:
        print("no open triage issues")
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    if any(r["applied"] for r in report.values()):
        problems = db.validate()
        if problems:
            for p in problems:
                print("ERROR", p, file=sys.stderr)
            return 1
        db.save()
        render_all(db)
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    db = PaperDB.load()
    from collections import Counter

    print("status   ", dict(Counter(r.get("status") for r in db.records)))
    print("relevance", dict(Counter(r.get("relevance") for r in db.records if r.get("status") == "accepted")))
    topics = Counter(t for r in db.records if r.get("status") == "accepted" for t in r.get("topics") or [])
    for t, n in topics.most_common():
        print(f"  {n:3d}  {db.topics.get(t, {}).get('name', t)}")
    return 0


def cmd_validate(_: argparse.Namespace) -> int:
    db = PaperDB.load()
    problems = db.validate()
    for p in problems:
        print(p)
    print(f"{len(problems)} problems, {len(db.records)} records")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ga_lit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("update")
    p.add_argument("--since", help="YYYY-MM-DD; default: last run minus 7 days (or 2026-01-01)")
    p.add_argument("--until", help="YYYY-MM-DD; default: today")
    p.add_argument("--sources", help=f"comma-separated subset of {','.join(SOURCES)}")
    p.add_argument("--min-score", type=int, default=3)
    p.add_argument("--from-cache", action="store_true", help="re-triage the candidates of the previous fetch")
    p.set_defaults(func=cmd_update)

    sub.add_parser("render").set_defaults(func=cmd_render)

    p = sub.add_parser("inbox")
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(func=cmd_inbox)

    p = sub.add_parser("accept")
    p.add_argument("id")
    p.add_argument("--relevance", choices=RELEVANCES, default="core")
    p.add_argument("--topics", help="comma-separated topic ids from topics.yaml")
    p.add_argument("--summary")
    p.set_defaults(func=cmd_accept)

    p = sub.add_parser("reject")
    p.add_argument("id")
    p.add_argument("--note")
    p.set_defaults(func=cmd_reject)

    p = sub.add_parser("decide")
    p.add_argument("file", help="JSON file with a list of decisions, or - for stdin")
    p.set_defaults(func=cmd_decide)

    p = sub.add_parser("issues")
    p.add_argument("file", help="JSON list of issues from the GitHub issues API, or - for stdin")
    p.add_argument("--owner", required=True, help="only issues opened by this GitHub login count")
    p.add_argument("--report", required=True, help="where to write the JSON report per issue")
    p.set_defaults(func=cmd_issues)

    sub.add_parser("stats").set_defaults(func=cmd_stats)
    sub.add_parser("validate").set_defaults(func=cmd_validate)

    args = ap.parse_args(argv)
    return args.func(args)
