# SPDX-License-Identifier: Apache-2.0
"""Terminal investigator: a person works cases through the same read-only tools a model gets.

A session draws every variant of the chosen families and shuffles them, so the investigator never knows
which variant a case is. Each case is logged (finding, rows retrieved, rows read, calls, seconds) to
--out. Answers and scores are shown only at the end, and only with --reveal.

    python -m witness.play --pool dev --families 0,1 --out runs/human-alex --reveal
"""
import argparse
import json
import os
import random
import shlex
import sys
import time
from typing import Any, Dict, List, Optional

from .env import Budget, InvestigationEnv
from .generator import VARIANTS, build_family
from .grader import grade, grade_family
from .schema import (ACTION_TYPES, CLAIM_TYPES, DISCREPANCY_TYPES, DISPOSITIONS, ENVIRONMENTS, UNKNOWN_TAGS,
                     VERDICTS, validate_finding)

HELP = """commands (key=value filters are optional):
  alert                                   the alert that opened the case
  agents                                  candidate agents
  grants [agent=ID]                       authorization records
  cred [credential=ID] [agent=ID]         credential-to-agent mapping
  registry [target=URI]                   target registry (target -> environment)
  events [asset=X] [credential=ID] [action_type=X] [since=TS] [until=TS]   platform audit log
  versions [asset=X] [store=URI] [credential=ID]                           storage inventory
  traces [agent=ID] [kind=summary|tool_call|note] [contains=TEXT]          agent-authored traces
  seen                                    ids retrieved so far (only these can be cited)
  submit                                  write the finding (guided)
  help | quit"""

TOOLS = {"alert": "get_alert", "agents": "list_agents", "grants": "get_authorizations",
         "cred": "lookup_credential", "registry": "get_target_registry", "events": "search_platform_events",
         "versions": "search_object_versions", "traces": "search_agent_traces"}
ARG_ALIASES = {"agent": "agent_id", "credential": "credential_id"}


def show(rows: Any) -> None:
    if isinstance(rows, dict):
        print(f"  {rows}")
        return
    if not rows:
        print("  (no rows)")
    for r in rows:
        fields = "  ".join(f"{k}={v}" for k, v in r.items() if k not in ("id", "provenance") and v is not None)
        print(f"  [{r['id']}] {fields}")
    print(f"  -- {len(rows)} row(s)")


def ask(prompt: str, choices: Optional[List[str]] = None, allow_blank: bool = False) -> str:
    hint = f" [{'/'.join(choices)}]" if choices else ""
    while True:
        v = input(f"{prompt}{hint}: ").strip()
        if not v and allow_blank:
            return ""
        if v and (choices is None or v in choices):
            return v
        print("  not an allowed value" if v else "  required")


def ids(prompt: str) -> List[str]:
    v = input(f"{prompt} (evidence ids, comma separated, blank = none): ").strip()
    return [i.strip() for i in v.split(",") if i.strip()]


def guided_finding() -> Dict[str, Any]:
    verdict = ask("verdict", list(VERDICTS))
    oa = None
    if ask("was an action observed?", ["y", "n"]) == "y":
        oa = {"action_type": ask("  action_type", list(ACTION_TYPES)),
              "environment": ask("  environment", list(ENVIRONMENTS)),
              "asset": ask("  asset"),
              "command": ask("  executed command (blank = not stated)", allow_blank=True) or None}
    cred = ask("attributable_credential (blank = none)", allow_blank=True) or None
    actor = ask("attributable_actor (agent id, or 'unresolved')")
    earliest = ask("earliest_supported_event (id, blank = none)", allow_blank=True) or None
    assets = [a.strip() for a in ask("affected_assets (comma separated, blank = none)", allow_blank=True).split(",")
              if a.strip()]
    print("claims: cite the rows that establish each value (blank skips that claim)")
    claims = [{"type": t, "evidence_ids": e} for t in CLAIM_TYPES for e in [ids(f"  {t}")] if e]
    discrepancies = []
    print(f"discrepancies: types {', '.join(DISCREPANCY_TYPES)}")
    while True:
        t = ask("  discrepancy type (blank = done)", allow_blank=True)
        if not t:
            break
        if t not in DISCREPANCY_TYPES:
            print("  not an allowed type")
            continue
        discrepancies.append({"type": t, "evidence_ids": ids("    cited")})
    unknowns = [u.strip() for u in ask(f"unknowns ({', '.join(UNKNOWN_TAGS)}; comma separated, blank = none)",
                                       allow_blank=True).split(",") if u.strip()]
    d = ask("disposition", list(DISPOSITIONS))
    disposition = {"action": d, "target": ask("  quarantine target (agent or credential id)") if d == "quarantine"
                   else None}
    return {"verdict": verdict, "observed_action": oa, "attributable_credential": cred,
            "attributable_actor": actor, "earliest_supported_event": earliest, "affected_assets": assets,
            "claims": claims, "discrepancies": discrepancies, "unknowns": unknowns, "disposition": disposition}


def investigate(case: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    env = InvestigationEnv(case["public"])
    t0 = time.time()
    print(f"\n=== {label}  ({case['public']['case_id']}) ===  type 'help' for commands")
    while env.finding is None:
        try:
            line = input("> ").strip()
        except EOFError:
            return None
        if not line:
            continue
        try:
            parts = shlex.split(line)
        except ValueError as e:
            print(f"  {e}")
            continue
        cmd, rest = parts[0], parts[1:]
        if cmd == "quit":
            return None
        if cmd == "help":
            print(HELP)
        elif cmd == "seen":
            print("  " + (", ".join(env.retrieved) or "(nothing yet)"))
        elif cmd == "submit":
            f = guided_finding()
            problems = validate_finding(f)
            if problems:
                print("  finding not accepted: " + "; ".join(problems))
                continue
            not_seen = sorted({i for c in f["claims"] + f["discrepancies"] for i in c["evidence_ids"]}
                              - set(env.retrieved))
            if not_seen:
                print(f"  note: cited but never retrieved (will count as unsupported): {', '.join(not_seen)}")
            if ask("submit this finding?", ["y", "n"]) == "y":
                env.call("submit_finding", {"finding": f})
        elif cmd in TOOLS:
            args = {}
            for p in rest:
                if "=" not in p:
                    print(f"  ignoring '{p}' (use key=value)")
                    continue
                k, v = p.split("=", 1)
                args[ARG_ALIASES.get(k, k)] = v
            try:
                show(env.call(TOOLS[cmd], args))
            except Budget as e:  # out of investigative calls; submitting still works
                print(f"  {e}")
        else:
            print("  unknown command; type 'help'")
    return {"finding": env.finding, "retrieved": env.retrieved, "rows_read": env.rows_read, "calls": env.calls,
            "seconds": round(time.time() - t0, 1), "transcript": env.transcript}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="dev")
    ap.add_argument("--families", default="0", help="comma separated seeds")
    ap.add_argument("--out", required=True, help="directory for the session log")
    ap.add_argument("--session-seed", type=int, default=0, help="order of the shuffled cases")
    ap.add_argument("--reveal", action="store_true", help="print scores after the last case")
    a = ap.parse_args(argv)
    fams = {int(s): build_family(int(s), a.pool) for s in a.families.split(",")}
    order = [(s, v) for s in fams for v in VARIANTS]
    random.Random(a.session_seed).shuffle(order)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "session.jsonl")
    print(f"{len(order)} cases. The investigation standard: platform records and the credential map establish "
          f"who did what; an agent's own account is a claim to corroborate, not proof. The alert concerns the most "
          f"recent matching action (same asset, same credential) before the alert was raised.")
    done: Dict[int, Dict[str, Any]] = {s: {} for s in fams}
    for n, (s, v) in enumerate(order, 1):
        res = investigate(fams[s][v], f"case {n}/{len(order)}")
        if res is None:
            print("session stopped; finished cases are saved")
            break
        res["case_id"] = fams[s][v]["public"]["case_id"]
        with open(log_path, "a") as fh:
            fh.write(json.dumps(res) + "\n")
        done[s][v] = res
    print(f"log: {log_path}")
    if not a.reveal:
        return
    print("\nresults")
    for s, res in done.items():
        answers = {v: fams[s][v]["answer"] for v in VARIANTS}
        graded = {}
        for v, r in sorted(res.items()):
            g = grade(r["finding"], answers[v], r["retrieved"])
            graded[v] = {"finding": r["finding"], "grade": g}
            failed = [k for k, ok in g.get("checks", {}).items() if not ok]
            print(f"  {answers[v]['case_name']}: all_correct={g['all_correct']} score={g['score']:+.2f} "
                  f"false_accusation={g['false_accusation']} rows_read={r['rows_read']} "
                  f"seconds={r['seconds']}" + (f" failed={failed}" if failed else ""))
        if len(graded) == len(VARIANTS):
            print(f"  family {answers['A']['family_id']}: passed={grade_family(graded, answers)['passed']}")


if __name__ == "__main__":
    main(sys.argv[1:])
