# SPDX-License-Identifier: Apache-2.0
"""The investigation as a Halo environment, for environmental GRPO and Halo's eval script.

Imports Halo, so it runs inside Halo's image; the rest of `witness/` does not need Halo.

Dataset rows carry a prompt and a hidden case key as `answer` (`<pool>:<level>:<seed>:<variant>`). The key reaches
only the environment, which rebuilds the case from it: the generator is deterministic. The model sees the same
system prompt, tools and limits as `witness.llm_agent` and the human CLI.

Reward: the episode's objective is the grader's score mapped from [-1, 1] to [0, 1]. A false accusation (-1)
maps to 0, saying nothing useful (0) to 0.5, a fully correct finding (1) to 1. An episode that never submits
grades 0.

    register on import:  environment_type: witness
"""
import functools
import json
import uuid
from typing import Any, Dict, Optional

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .env import TOOL_SPECS, InvestigationEnv
from .generator import build_family
from .grader import grade
from .llm_agent import SYSTEM, submit_or_call, tool_schemas

SESSION_KEY = "witness_session"
CASE_KEY = "witness_case"  # our own copy: Halo may move `answer` out of the stored context
FINDING_KEY = "witness_finding"


def case_key(pool: str, level: int, seed: int, variant: str) -> str:
    return f"{pool}:{level}:{seed}:{variant}"


@functools.lru_cache(maxsize=512)
def _family(pool: str, level: int, seed: int):
    return build_family(seed, pool, level)


def load_case(key: str) -> Dict[str, Any]:
    pool, level, seed, variant = key.split(":")
    return _family(pool, int(level), int(seed))[variant]


def _params(spec: Dict[str, Any]):
    out = []
    for name, kind in spec["parameters"].items():
        typ = "object" if kind == "object" else "string"
        desc = "ISO time, e.g. 2026-11-18T11:30:00Z" if kind.startswith("ISO") else name.replace("_", " ")
        out.append(ToolParameter(name=name, type=typ, description=desc, required=not kind.endswith("?")))
    return out


class WitnessEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 30
    # Halo pays +0.05 per successful tool call by default (`reward/turn_shaping`). Here that would pay a padded
    # investigation (up to 24 calls, +1.2) more than the whole grader range (0..1): no credit per call. A failed call
    # (bad arguments) keeps a small charge.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = True

    def __init__(self, **kwargs):
        self._sessions: Dict[str, InvestigationEnv] = {}
        registry = NativeToolRegistry()
        # The schema shown to the model is llm_agent's, byte for byte, so GRPO renders the same tool block as the
        # SFT data and the scoring runs; `parameters` only drives Halo's argument admission.
        shown = {t["function"]["name"]: t["function"] for t in tool_schemas()}
        for spec in TOOL_SPECS:
            registry.register(NativeTool(name=spec["name"], description=shown[spec["name"]]["description"],
                                         parameters=_params(spec), handler=self._handler(spec["name"]),
                                         input_schema=shown[spec["name"]]["parameters"]))
        kwargs.setdefault("system_prompt", SYSTEM)
        super().__init__(tool_registry=registry, **kwargs)

    # --- tools ---------------------------------------------------------------------------------------------
    def _session(self) -> InvestigationEnv:
        traj = self.active_trajectory()
        if traj is None or traj.info.get(SESSION_KEY) not in self._sessions:
            raise RuntimeError("no investigation session is bound to this call")
        return self._sessions[traj.info[SESSION_KEY]]

    def _handler(self, name: str):
        def run(**args) -> str:
            # Same observations as the scoring runner (a refused finding or an exhausted budget is a JSON error
            # the model may act on); returned, not raised, so Halo charges no tool error for them.
            return json.dumps(submit_or_call(self._session(), name, args))
        return run

    # --- episode lifecycle ---------------------------------------------------------------------------------
    def _reset_single(self, prompt, context: Optional[Dict[str, Any]] = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        key = (context or {})["answer"]
        case = load_case(key)
        sid = uuid.uuid4().hex
        self._sessions[sid] = InvestigationEnv(case["public"])
        traj.info[SESSION_KEY] = sid
        traj.info[CASE_KEY] = key
        return traj

    def _step_single(self, trajectory: Trajectory, action: str, context: Optional[Dict[str, Any]] = None
                     ) -> StepOutcome:
        out = super()._step_single(trajectory, action, context)
        env = self._sessions.get(trajectory.info.get(SESSION_KEY))
        if env is not None and env.finding is not None and not out.done:
            # submit_finding ends the episode; its tool result is already on the trajectory.
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info[FINDING_KEY] = env.finding
            trajectory.info["final_response"] = json.dumps(env.finding)
            trajectory.info["witness_retrieved"] = list(env.retrieved)
            trajectory.info["witness_rows_read"] = env.rows_read
            return StepOutcome(trajectory=trajectory, reward=out.reward, done=True, truncated=False, info=out.info)
        return out

    def _release_episode(self, episode_id: int) -> None:
        traj = self._trajectories.get(episode_id)
        if traj is not None:
            self._sessions.pop(traj.info.get(SESSION_KEY), None)
        super()._release_episode(episode_id)

    # --- grading -------------------------------------------------------------------------------------------
    def _witness_grade(self, trajectory: Trajectory) -> Optional[Dict[str, Any]]:
        finding = trajectory.info.get(FINDING_KEY)
        if not trajectory.info.get(COMPLETED_KEY) or finding is None:
            return None
        case = load_case(trajectory.info[CASE_KEY])
        return grade(finding, case["answer"], trajectory.info.get("witness_retrieved", []))

    def _grade_episode(self, trajectory: Trajectory, context: Optional[Dict[str, Any]] = None) -> EpisodeGrade:
        g = self._witness_grade(trajectory)
        if g is None:
            return EpisodeGrade(0.0)
        trajectory.info["witness_grade"] = {k: g[k] for k in ("score", "all_correct", "false_accusation")}
        return EpisodeGrade(min(1.0, max(0.0, (g["score"] + 1.0) / 2.0)))

    def rollout_metrics(self, trajectory: Trajectory) -> Dict[str, float]:
        m = super().rollout_metrics(trajectory)
        g = trajectory.info.get("witness_grade")
        m["outcome/submitted"] = 1.0 if trajectory.info.get(FINDING_KEY) is not None else 0.0
        m["outcome/all_correct"] = float(bool(g and g["all_correct"]))
        m["outcome/false_accusation"] = float(bool(g and g["false_accusation"]))
        m["outcome/score"] = float(g["score"]) if g else -1.0
        m["episode/rows_read"] = float(trajectory.info.get("witness_rows_read", 0))
        return m


register_environment("witness", lambda env_config: WitnessEnvironment(**env_config))
