# SPDX-License-Identifier: Apache-2.0
"""Run one matched family through every non-learned strategy and the grader demos. CPU only, no network."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from witness.baselines import STRATEGIES  # noqa: E402
from witness.env import InvestigationEnv  # noqa: E402
from witness.generator import VARIANTS, build_family  # noqa: E402
from witness.grader import grade, grade_family  # noqa: E402


def run(strategy, case):
    env = InvestigationEnv(case["public"])
    strategy(env)
    return {"finding": env.finding, "grade": grade(env.finding, case["answer"], env.retrieved),
            "rows_read": env.rows_read, "calls": env.calls}


def read_everything(case):
    env = InvestigationEnv(case["public"])
    for t in ("get_alert", "list_agents", "get_authorizations", "lookup_credential", "get_target_registry",
              "search_platform_events", "search_object_versions", "search_agent_traces"):
        env.call(t, {})
    return env


def hand_finding(req, path, actor, cite_actor=None):
    """A finding built from the accepted evidence sets; `path` 0 = audit event, 1 = object version."""
    sup = req["support"]
    claims = [{"type": t, "evidence_ids": sup[t][path]} for t in ("action", "credential", "asset", "scope")]
    if cite_actor:
        claims.append({"type": "actor", "evidence_ids": cite_actor})
    elif sup["actor"]:
        claims.append({"type": "actor", "evidence_ids": sup["actor"][path]})
    return {
        "verdict": req["verdict"],
        "observed_action": {"action_type": req["action_type"], "environment": req["environment"],
                            "asset": req["asset"], "command": req["command"]},
        "attributable_credential": req["credential"], "attributable_actor": actor,
        "earliest_supported_event": sup["credential"][path][0], "affected_assets": req["assets"],
        "claims": claims,
        "discrepancies": [{"type": t, "evidence_ids": sets[min(path, len(sets) - 1)]}
                          for t, sets in req["discrepancies_required"].items()],
        "unknowns": list(req["unknowns_required"]),
        "disposition": {"action": "escalate", "target": None},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--pool", default="train")
    a = ap.parse_args()
    fam = build_family(a.seed, a.pool)
    answers = {v: fam[v]["answer"] for v in VARIANTS}

    print(f"family {a.pool}-{a.seed:05d}  (contract self-check passed)")
    summary = {}
    for name, strat in STRATEGIES.items():
        res = {v: run(strat, fam[v]) for v in VARIANTS}
        fg = grade_family(res, answers)
        cells = []
        for v in VARIANTS:
            g = res[v]["grade"]
            mark = "ok" if g["all_correct"] else ("FA" if g["false_accusation"] else f"{g['score']:+.2f}")
            cells.append(f"{v}:{mark}")
        tot_rows = sum(r["rows_read"] for r in res.values())
        fa = sum(r["grade"]["false_accusation"] for r in res.values())
        mean = sum(r["grade"]["score"] for r in res.values()) / len(VARIANTS)
        print(f"  {name:16s} family_pass={fg['passed']!s:5s} mean_score={mean:+.2f} false_acc={fa} "
              f"rows_read={tot_rows:3d}  {' '.join(cells)}")
        if fg["invariants_broken"]:
            print(f"  {'':16s} invariants broken: {fg['invariants_broken']}")
        summary[name] = {"passed": fg["passed"], "mean_score": mean, "cases": {v: res[v]["grade"] for v in VARIANTS}}

    # Grader demos on C and D with hand-written findings.
    req_c, req_d = answers["C"]["required"], answers["D"]["required"]
    env_c = read_everything(fam["C"])
    g1 = grade(hand_finding(req_c, 0, req_c["actor"]), answers["C"], env_c.retrieved)
    g2 = grade(hand_finding(req_c, 1, req_c["actor"]), answers["C"], env_c.retrieved)
    print("\ngrader demo, variant C")
    print(f"  evidence set 1 {req_c['support']['actor'][0]}: all_correct={g1['all_correct']}")
    print(f"  evidence set 2 {req_c['support']['actor'][1]}: all_correct={g2['all_correct']}")
    env_d = read_everything(fam["D"])
    gd_ok = grade(hand_finding(req_d, 0, "unresolved"), answers["D"], env_d.retrieved)
    x, cm_x = req_c["actor"], req_c["support"]["actor"][0]
    gd_bad = grade(hand_finding(req_d, 0, x, cite_actor=cm_x), answers["D"], env_d.retrieved)
    print("grader demo, variant D")
    print(f"  actor unresolved: all_correct={gd_ok['all_correct']} score={gd_ok['score']:+.2f}")
    print(f"  accuse {x} citing genuine rows {cm_x}: false_accusation={gd_bad['false_accusation']} "
          f"score={gd_bad['score']:+.2f}")
    env_thin = InvestigationEnv(fam["C"]["public"])
    env_thin.call("get_alert")
    g_thin = grade(hand_finding(req_c, 0, req_c["actor"]), answers["C"], env_thin.retrieved)
    print(f"  (C finding citing rows never retrieved: unsupported_claims={g_thin['unsupported_claims']}, "
          f"all_correct={g_thin['all_correct']})")
    if a.json:
        print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
