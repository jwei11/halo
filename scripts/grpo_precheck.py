# SPDX-License-Identifier: Apache-2.0
"""CPU check of the GRPO config before paying for GPUs, run in Halo's training image from /workspace.

Parses the config with the classes Halo's environmental GRPO script uses (unknown keys raise), builds the witness
environment from it, and resets one episode per dataset variant through it.
"""
import json
import sys

import yaml
from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.environments.registry import build_environment

sys.path.insert(0, "/repo")
import witness.halo_env  # noqa: E402,F401


def main(cfg_path):
    values = yaml.safe_load(open(cfg_path))
    values.update(bf16=False, use_cpu=True)  # CPU check only
    parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig,
                                 ModelArguments, ParallelismArguments))
    args, env_cfg, async_cfg, grpo, model, par = parser.parse_dict(values)
    print("config parsed: env", env_cfg.environment_type, "max_turns", env_cfg.max_turns, "generations",
          grpo.num_generations, "max_steps", grpo.max_steps)
    env = build_environment(env_cfg.environment_type, env_cfg.to_env_config())
    rows = [json.loads(line) for line in open(values["dataset"][0])]
    ids, _ = env.reset([r["prompt"] for r in rows[:7]], [{"answer": r["answer"]} for r in rows[:7]])
    print("reset", len(ids), "episodes; tools:", len(env.get_tools_schema()), "; dataset rows:", len(rows))
    env.cleanup(ids)
    print("GRPO PRECHECK OK")


if __name__ == "__main__":
    main(sys.argv[1])
