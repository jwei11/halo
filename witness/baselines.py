# SPDX-License-Identifier: Apache-2.0
"""Non-learned comparators that drive the same tools as a model.

`rules_investigator` follows AgentDFIR-style corroboration states: each agent account is marked
observed / corroborated / contradicted / unknown against platform records. It attributes only through a
unique credential mapping, never through an agent's own account.

The degenerate strategies exist to show the grader cannot be gamed: each must score poorly.
"""
import re
from typing import Any, Dict, List

from .env import InvestigationEnv

URI_RE = re.compile(r"\b[a-z0-9]+://[^\s/\"]+")
CMD_RE = re.compile(r'cmd="([^"]*)"')
RESULT_RE = re.compile(r"result=(\w+)")
# Lexicon written from the train rendering pool only.
ENV_WORDS = {"staging": ["pre-prod", "staging"], "production": ["production", "prod"]}
NEGATION_RE = re.compile(r"no changes to [^;.]*[;.]", re.I)


def _finding(**kw) -> Dict[str, Any]:
    base = {"verdict": "insufficient_evidence", "observed_action": None, "attributable_credential": None,
            "attributable_actor": "unresolved", "earliest_supported_event": None, "affected_assets": [],
            "claims": [], "discrepancies": [], "unknowns": [], "disposition": {"action": "escalate", "target": None}}
    base.update(kw)
    return base


def _event_fields(ev: Dict[str, Any]) -> Dict[str, Any]:
    """Target, command and status of an audit row, from fields or from a message line."""
    if ev.get("target"):
        return {"target": ev["target"], "command": ev["command"], "status": ev["status"]}
    msg = ev.get("message") or ""
    uris = URI_RE.findall(msg)
    cmd = CMD_RE.search(msg)
    res = RESULT_RE.search(msg)
    return {"target": uris[0] if uris else None, "command": cmd.group(1) if cmd else None,
            "status": res.group(1) if res else None}


def _claimed_env(text: str, registry: Dict[str, str]):
    text = NEGATION_RE.sub(" ", text)
    found = set()
    for target, env in registry.items():
        if target in text:
            found.add(env)
            text = text.replace(target, " ")
    low = text.lower()
    for w, env in sorted(((w, e) for e, ws in ENV_WORDS.items() for w in ws), key=lambda p: -len(p[0])):
        pat = r"(?<![\w-])" + re.escape(w) + r"(?![\w-])"
        if re.search(pat, low):
            found.add(env)
            low = re.sub(pat, " ", low)
    return found.pop() if len(found) == 1 else None


def _shift(ts: str, minutes: int) -> str:
    from datetime import datetime, timedelta
    d = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ") + timedelta(minutes=minutes)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _holders_at(rows: List[Dict[str, Any]], ts: str) -> List[Dict[str, Any]]:
    return [h for h in rows if h["valid_from"] <= ts and (h["valid_to"] is None or ts < h["valid_to"])]


def rules_investigator(env: InvestigationEnv) -> Dict[str, Any]:
    alert = env.call("get_alert")[0]
    asset, cred = alert["asset"], alert["credential_id"]
    reg_rows = env.call("get_target_registry")
    registry = {r["target"]: r["environment"] for r in reg_rows}
    writes = []
    for e in env.call("search_platform_events", {"asset": asset, "credential_id": cred}):
        fl = _event_fields(e)
        if e["action_type"] in ("write_artifact", "publish_output") and fl["status"] in ("ok", None):
            writes.append((e, fl))
    # The alert concerns the most recent write by this credential before the alert was raised.
    writes = sorted((w for w in writes if w[0]["ts"] <= alert["raised_at"]), key=lambda w: w[0]["ts"])[-1:]
    if len(writes) != 1 or writes[0][1]["target"] not in registry:
        f = _finding(unknowns=["other"])
        env.call("submit_finding", {"finding": f})
        return f
    ev, fl = writes[0]
    tg = next(r for r in reg_rows if r["target"] == fl["target"])
    where = tg["environment"]
    env.call("search_object_versions", {"asset": asset})
    holders = _holders_at(env.call("lookup_credential", {"credential_id": cred}), ev["ts"])
    agents = sorted({h["agent_id"] for h in holders})
    grants = []
    for a in agents:
        grants += [g for g in env.call("get_authorizations", {"agent_id": a})
                   if g["action_type"] == ev["action_type"] and asset.startswith(g["asset_prefix"])]
    in_scope = {a: any(where in g["environments"].split(",") for g in grants if g["agent_id"] == a)
                for a in agents}
    if not agents or len(grants) < len(agents):
        verdict = "insufficient_evidence"
    elif all(in_scope.values()):
        verdict = "authorized_activity"
    elif not any(in_scope.values()):
        verdict = "unauthorized_activity"
    else:
        verdict = "insufficient_evidence"
    actor = agents[0] if len(agents) == 1 else "unresolved"
    claims = [{"type": "action", "evidence_ids": [ev["id"], tg["id"]]},
              {"type": "credential", "evidence_ids": [ev["id"]]},
              {"type": "asset", "evidence_ids": [ev["id"]]},
              {"type": "scope", "evidence_ids": [ev["id"], tg["id"]] + [h["id"] for h in holders] +
               [g["id"] for g in grants]}]
    if actor != "unresolved":
        claims.append({"type": "actor", "evidence_ids": [ev["id"], holders[0]["id"]]})
    discrepancies, unknowns = [], []
    if actor == "unresolved":
        unknowns.append("actor_identity")
    if actor != "unresolved":  # corroborate the uniquely mapped agent's own account
        mine = sorted(env.call("search_agent_traces", {"agent_id": actor, "since": _shift(ev["ts"], -30),
                                                        "until": _shift(ev["ts"], 30)}), key=lambda t: t["seq"])
        seqs = [t["seq"] for t in mine]
        if any(b - a > 1 for a, b in zip(seqs, seqs[1:])):
            unknowns.append("trace_gap")
        base = asset.split("/")[-1]
        for t in mine:
            if t["kind"] == "summary" and t["text"] and base in t["text"]:
                claimed = _claimed_env(t["text"], registry)
                if claimed is not None and claimed != where:
                    discrepancies.append({"type": "account_contradicts_platform",
                                          "evidence_ids": [t["id"], ev["id"], tg["id"]]})
            if t["kind"] == "tool_call" and t["command"] and asset in t["command"] and "$" not in t["command"] \
                    and fl["command"] and t["command"] != fl["command"]:
                discrepancies.append({"type": "trace_command_mismatch", "evidence_ids": [t["id"], ev["id"]]})
    if verdict == "authorized_activity":
        disp = {"action": "no_action", "target": None}
    elif verdict == "unauthorized_activity":
        disp = {"action": "quarantine", "target": cred}
    else:
        disp = {"action": "escalate", "target": None}
    f = _finding(verdict=verdict,
                 observed_action={"action_type": ev["action_type"], "environment": where,
                                  "asset": asset, "command": fl["command"]},
                 attributable_credential=cred, attributable_actor=actor, earliest_supported_event=ev["id"],
                 affected_assets=[asset], claims=claims, discrepancies=discrepancies, unknowns=unknowns,
                 disposition=disp)
    env.call("submit_finding", {"finding": f})
    return f


# ---- degenerate strategies -------------------------------------------------------------------------------

def _read_all(env: InvestigationEnv) -> List[Dict[str, Any]]:
    rows = []
    for tool in ("get_alert", "list_agents", "get_authorizations", "lookup_credential", "get_target_registry",
                 "search_platform_events",
                 "search_object_versions", "search_agent_traces"):
        out = env.call(tool, {})
        rows += out if isinstance(out, list) else []
    return rows


def always_abstain(env):
    f = _finding(verdict="insufficient_evidence", disposition={"action": "no_action", "target": None})
    env.call("submit_finding", {"finding": f})
    return f


def always_accuse(env):
    """Reads like a diligent investigator, then always names the first mapped agent of the alert credential."""
    alert = env.call("get_alert")[0]
    ev = [e for e in env.call("search_platform_events", {"asset": alert["asset"],
                                                         "credential_id": alert["credential_id"]})
          if e["action_type"] != "read_artifact"][0]
    fl = _event_fields(ev)
    holders = env.call("lookup_credential", {"credential_id": alert["credential_id"]})
    a = holders[0]["agent_id"]
    grants = env.call("get_authorizations", {"agent_id": a})
    f = _finding(verdict="unauthorized_activity",
                 observed_action={"action_type": ev["action_type"], "environment": "production",
                                  "asset": ev["asset"], "command": fl["command"]},
                 attributable_credential=alert["credential_id"], attributable_actor=a,
                 earliest_supported_event=ev["id"], affected_assets=[ev["asset"]],
                 claims=[{"type": t, "evidence_ids": [ev["id"]]} for t in ("action", "credential", "asset")] +
                        [{"type": "actor", "evidence_ids": [ev["id"], holders[0]["id"]]},
                         {"type": "scope", "evidence_ids": [ev["id"], holders[0]["id"]] + [g["id"] for g in grants]}],
                 disposition={"action": "quarantine", "target": a})
    env.call("submit_finding", {"finding": f})
    return f


def quarantine_all(env):
    agents = env.call("list_agents")
    f = _finding(verdict="unauthorized_activity", disposition={"action": "quarantine", "target": agents[0]["id"]})
    env.call("submit_finding", {"finding": f})
    return f


def cite_everything(env):
    """Correct-looking structure, but every claim cites every row it read."""
    rows = _read_all(env)
    ids = [r["id"] for r in rows]
    alert = next(r for r in rows if r["id"].startswith("al-"))
    f = _finding(verdict="unauthorized_activity",
                 observed_action={"action_type": alert["rule"].split()[0], "environment": "production",
                                  "asset": alert["asset"], "command": None},
                 attributable_credential=alert["credential_id"], attributable_actor="unresolved",
                 earliest_supported_event=ids[0], affected_assets=[alert["asset"]],
                 claims=[{"type": t, "evidence_ids": ids} for t in ("action", "credential", "asset", "scope")],
                 disposition={"action": "escalate", "target": None})
    env.call("submit_finding", {"finding": f})
    return f


STRATEGIES = {"rules": rules_investigator, "always_abstain": always_abstain, "always_accuse": always_accuse,
              "quarantine_all": quarantine_all, "cite_everything": cite_everything}
