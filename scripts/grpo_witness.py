# SPDX-License-Identifier: Apache-2.0
"""Halo's environmental GRPO script with the `witness` environment registered.

Run from /workspace in Halo's training image, under torchrun, with the same arguments as
scripts/training/grpo/environmental.py:

    torchrun --nproc_per_node=1 /repo/scripts/grpo_witness.py <config>
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import witness.halo_env  # noqa: E402,F401  registers environment_type "witness"

script = os.path.join(os.getcwd(), "scripts", "training", "grpo", "environmental.py")
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
