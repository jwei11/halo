# SPDX-License-Identifier: Apache-2.0
"""Build the SFT set for Halo's sft.py from accepted teacher episodes.

Each row is one investigation in the OpenAI message shape (`messages`) plus the tool schemas (`tools`), rendered at
training time by Halo's gpt-oss-harmony template, the same file vLLM serves with.

- The system message is replaced by the current student prompt (`witness.llm_agent.SYSTEM`), so training and
  evaluation see the same words. Episodes saved under the older prompt are level 1, where the alert-timing rule
  the newer prompt adds changes no answer (there is no earlier matching action to confuse it with).
- Teacher reasoning is dropped: the evaluation runner and the served template keep no earlier turn's reasoning in
  the history, so the student is trained on the same context it will see. Each assistant turn is its tool call.
- The template assumes one tool call per assistant turn, so a turn with several calls is split into one turn per
  call, each followed by its own tool result.
- Trailing messages after the last assistant call (the submit_finding result) are dropped: the row ends on the
  call, which trains through `<|call|>`.
- Mistakes are not trained (v2): every assistant turn is a training target, so a call that failed (arguments that are
  not a JSON object, an unknown tool name, or a tool result carrying "error", which includes a refused finding) is
  dropped together with its result, and so is a turn with no tool call together with the nudge that answered it. The
  student learns the calls that worked; the retry that followed a failure stays.

    python scripts/make_sft_data.py data/teacher/v1/sft.jsonl data/teacher/pilot-L2/sft.jsonl --out data/sft/v2
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from witness.env import TOOL_SPECS  # noqa: E402
from witness.llm_agent import SYSTEM, tool_schemas  # noqa: E402

TOOL_NAMES = {t["name"] for t in TOOL_SPECS}


def failed(call, result):
    """A call the student should not learn: arguments that are not a JSON object, an unknown tool, or an error result."""
    if call["function"]["name"] not in TOOL_NAMES:
        return True
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
    except ValueError:
        return True
    if not isinstance(args, dict):
        return True
    try:
        out = json.loads(result) if result is not None else None
    except ValueError:
        return isinstance(result, str) and result.lower().startswith(("error", "finding rejected"))
    return isinstance(out, dict) and "error" in out


def convert(messages, stats):
    out = [{"role": "system", "content": SYSTEM}]
    results = {}
    for m in messages:
        if m["role"] == "tool":
            results[m["tool_call_id"]] = m["content"]
    skip_nudge = False
    for m in messages[1:]:
        if m["role"] == "user":
            if skip_nudge:  # the runner's answer to a turn without a tool call
                skip_nudge = False
                stats["nudges_dropped"] += 1
                continue
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            if not calls:  # Halo's protocol ends the episode here; the student must always call a tool
                stats["text_turns_dropped"] += 1
                skip_nudge = True
                continue
            for c in calls:
                if failed(c, results.get(c["id"])):
                    stats["failed_calls_dropped"] += 1
                    continue
                out.append({"role": "assistant", "content": "", "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}]})
                if c["id"] in results:
                    out.append({"role": "tool", "tool_call_id": c["id"], "content": results[c["id"]]})
    while out and out[-1]["role"] != "assistant":
        out.pop()
    last = out[-1] if out else {}
    ok = bool(last.get("tool_calls")) and last["tool_calls"][0]["function"]["name"] == "submit_finding"
    return out, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tools = tool_schemas()
    rows, skipped, split_turns = [], 0, 0
    stats = {"failed_calls_dropped": 0, "text_turns_dropped": 0, "nudges_dropped": 0}
    for path in a.inputs:
        for line in open(path):
            r = json.loads(line)
            msgs, ok = convert(r["messages"], stats)
            if not ok:
                skipped += 1
                continue
            split_turns += sum(len(m.get("tool_calls") or []) > 1 for m in r["messages"])
            rows.append({"messages": msgs, "tools": tools, "case_name": r["case_name"], "variant": r["variant"]})
    path = os.path.join(a.out, "train.jsonl")
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    chars = sorted(len(json.dumps(r["messages"])) for r in rows)
    info = {"rows": len(rows), "skipped_not_ending_in_submit": skipped, "multi_call_turns_split": split_turns, **stats,
            "chars_p50": chars[len(chars) // 2], "chars_p99": chars[int(len(chars) * 0.99)], "chars_max": chars[-1],
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "inputs": a.inputs}
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
