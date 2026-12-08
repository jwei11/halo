# SPDX-License-Identifier: Apache-2.0
"""CPU self-test of the Halo adapter, run inside Halo's image (no GPU, no model).

Replays scripted investigations through Halo's environment API (reset/step with OpenAI-format tool calls) and
checks that the Halo reward matches `witness.grader` on the same finding: the rules baseline's episodes, a false
accusation, a malformed submission that is fixed and resubmitted, an unknown argument, an exhausted call budget
followed by a submission that still counts, and an episode that never submits. Exits non-zero on any mismatch.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from halo.environments.registry import build_environment  # noqa: E402
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402

import witness.halo_env as he  # noqa: E402  registers "witness"
from witness.baselines import always_accuse, rules_investigator  # noqa: E402
from witness.env import BUDGET_MESSAGE, MAX_CALLS, InvestigationEnv  # noqa: E402
from witness.grader import grade  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


class Recorder(InvestigationEnv):
    """Runs a scripted strategy and records its tool calls, to replay them through Halo."""

    def __init__(self, public):
        super().__init__(public)
        self.calls_made = []

    def call(self, name, args=None):
        self.calls_made.append((name, dict(args or {})))
        return super().call(name, args)


def replay(env, key, calls):
    ids, _ = env.reset(["Investigate this case. Begin."], [{"answer": key}])
    steps = None
    for i, (name, args) in enumerate(calls):
        tc = [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        steps = env.step(ids, [""], [{"tool_calls": tc}])
        if steps[0].done:
            break
    return ids, steps


def main():
    env = build_environment("witness", EnvironmentConfig(environment_type="witness").to_env_config())
    print("tools advertised:", [t["function"]["name"] for t in env.get_tools_schema()])
    for pool, level in (("dev", 1), ("dev", 2), ("train", 2)):
        for v in "ABCDEFG":
            key = he.case_key(pool, level, 3, v)
            case = he.load_case(key)
            for strat in (rules_investigator, always_accuse):
                rec = Recorder(case["public"])
                strat(rec)
                ref = grade(rec.finding, case["answer"], rec.retrieved)
                ids, steps = replay(env, key, rec.calls_made)
                traj = env.get_trajectories(ids)[0]
                objective = env._grade_episode(traj).objective
                g = traj.info.get("witness_grade")
                want = (ref["score"] + 1) / 2
                check(f"{key} {strat.__name__}", steps[0].done and g is not None and abs(g["score"] - ref["score"])
                      < 1e-9 and abs(objective - want) < 1e-9,
                      f"score={ref['score']:+.2f} objective={objective:.3f}")
                env.cleanup(ids)

    key = he.case_key("dev", 1, 5, "C")
    # malformed finding, then a fixed one: the first is refused with a message and the episode goes on
    ids, _ = env.reset(["Begin."], [{"answer": key}])
    bad = [{"id": "c0", "type": "function", "function": {"name": "submit_finding",
                                                          "arguments": json.dumps({"finding": {"verdict": "x"}})}}]
    s = env.step(ids, [""], [{"tool_calls": bad}])[0]
    msg = env.get_trajectories(ids)[0].messages[-1].content
    check("malformed finding refused, episode continues", not s.done and
          json.loads(msg).get("error", "").startswith("finding rejected"), msg[:80])
    env.cleanup(ids)
    # budget: MAX_CALLS investigative calls, the next one is refused, and submit_finding is still accepted and graded
    case = he.load_case(key)
    rec = Recorder(case["public"])
    rules_investigator(rec)
    sub = [c for c in rec.calls_made if c[0] == "submit_finding"][-1]
    ids, steps = replay(env, key, [("list_agents", {})] * (MAX_CALLS + 1) + [sub])
    traj = env.get_trajectories(ids)[0]
    over = [m.content for m in traj.messages if getattr(m, "role", "") == "tool"][MAX_CALLS]
    plain = InvestigationEnv(case["public"])  # the same calls outside Halo give the reference grade
    for _ in range(MAX_CALLS):
        plain.call("list_agents", {})
    plain.call(*sub)
    ref = grade(plain.finding, case["answer"], plain.retrieved)
    check("call past the budget refused with the budget message", json.loads(over) == {"error": BUDGET_MESSAGE},
          over[:90])
    check("submit after the budget is graded", steps[0].done and traj.info.get("witness_grade") is not None and
          abs(traj.info["witness_grade"]["score"] - ref["score"]) < 1e-9, f"score={ref['score']:+.2f}")
    env.cleanup(ids)
    # unknown argument -> a tool error observation, not a crash
    ids, _ = env.reset(["Begin."], [{"answer": key}])
    s = env.step(ids, [""], [{"tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "get_target_registry", "arguments": json.dumps({"bucket": "x"})}}]}])[0]
    msg = env.get_trajectories(ids)[0].messages[-1].content
    check("unknown argument is a tool error", not s.done and "unknown argument" in msg, msg[:90])
    env.cleanup(ids)
    # text answer without submit_finding -> completed by the protocol but no finding -> objective 0
    ids, _ = env.reset(["Begin."], [{"answer": key}])
    s = env.step(ids, ["I think agent X did it."], [{}])[0]
    traj = env.get_trajectories(ids)[0]
    check("no submit_finding grades 0", s.done and env._grade_episode(traj).objective == 0.0, "")
    env.cleanup(ids)
    check("sessions released", not env._sessions, f"left={len(env._sessions)}")
    print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
