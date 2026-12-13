# SPDX-License-Identifier: Apache-2.0
"""Run scripts/witness_eval.py the way the judges will: inside Halo's public vLLM image, from a checkout at its root,
with no tokens and no secrets. Only the files a clean checkout has are copied in (witness/, scripts/witness_eval.py,
jinja-templates/). Reserved against the Modal cap (witness/modal_budget.py) as 1 H100 for the timeout.

    modal run scripts/modal_eval_check.py --model unsloth/gpt-oss-20b-BF16 --args "--seeds 0 --levels 1 --families 0-1"
"""
import os
import shlex
import subprocess
import sys
import time

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TIMEOUT_S = 45 * 60
app = modal.App("witness-eval-check")
image = (modal.Image.from_registry(VLLM_IMAGE, setup_dockerfile_commands=[
    "RUN ln -sf $(command -v python3) /usr/local/bin/python"]).entrypoint([])
    # The image's PYTHONPATH (vLLM patches) hides Modal's own runtime; witness_eval.py adds the patches back for vLLM.
    .env({"PYTHONPATH": ""})
    .add_local_dir("witness", "/repo/witness", ignore=["__pycache__"])
    .add_local_dir("jinja-templates", "/repo/jinja-templates")
    .add_local_file("scripts/witness_eval.py", "/repo/scripts/witness_eval.py"))
ckpt_vol = modal.Volume.from_name("witness-ckpt")


@app.function(image=image, gpu="H100", timeout=TIMEOUT_S, memory=64 * 1024, volumes={"/ckpt": ckpt_vol})
def check(model: str, args: str) -> dict:
    t0 = time.time()
    cmd = ["python", "scripts/witness_eval.py", "--model", model, "--out", "/tmp/eval", *shlex.split(args)]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/repo")
    res = open("/tmp/eval/results.json").read() if os.path.exists("/tmp/eval/results.json") else ""
    if r.returncode and os.path.exists("/tmp/eval/vllm.log"):
        print("--- vllm.log (tail) ---\n" + open("/tmp/eval/vllm.log").read()[-6000:], flush=True)
    return {"rc": r.returncode, "results": res, "seconds": time.time() - t0}


@app.local_entrypoint()
def main(model: str = "unsloth/gpt-oss-20b-BF16", args: str = "--seeds 0 --levels 1 --families 0-1",
         tag: str = "evalcheck"):
    # Local side only: the container imports this file too, and has no spend ledger
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from witness import modal_budget
    label = f"{tag}-{int(time.time())}"
    w = modal_budget.reserve(label, "H100", 1, TIMEOUT_S)
    print(f"reserved worst case ${w:.2f} for {label}", flush=True)
    t0 = time.time()
    out = {}
    try:
        out = check.remote(model, args)
    finally:
        # wall clock since launch when the remote call failed: over-counts (it includes the image build), never under
        secs = out.get("seconds", time.time() - t0)
        print(f"settled ${modal_budget.settle(label, secs):.2f} for {label}", flush=True)
    os.makedirs("runs", exist_ok=True)
    path = os.path.join("runs", f"{label}.json")
    open(path, "w").write(out.get("results") or "{}")
    print("rc", out.get("rc"), "saved", path)
