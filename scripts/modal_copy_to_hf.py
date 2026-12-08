# SPDX-License-Identifier: Apache-2.0
"""Copy a checkpoint from the Modal `witness-ckpt` volume to the private HF bucket, so HF Jobs can train from it.

A separate app from scripts/modal_smoke.py on purpose: only this job receives the HF token, as a secret that lives
for this run only (not a stored Modal secret). Reserved against the Modal cap as one CPU container; Modal also
bills network egress ($0.04/GiB, Dec 6), which `modal billing summary` shows and the ledger is reconciled to.

    modal run scripts/modal_copy_to_hf.py --src sft-v2/checkpoint-101
    modal run scripts/modal_copy_to_hf.py --src grpo-hf-main/checkpoint-80 --direction from-hf
"""
import os
import subprocess
import sys
import time

import modal

BUCKET = "jjweii/witness-runs"
TIMEOUT_S = 60 * 60
app = modal.App("witness-copy-to-hf")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=2.6")
ckpt_vol = modal.Volume.from_name("witness-ckpt")
token = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(image=image, cpu=4, memory=8192, timeout=TIMEOUT_S, volumes={"/ckpt": ckpt_vol}, secrets=[token])
def copy(src: str) -> dict:
    t0 = time.time()
    path = os.path.join("/ckpt", src)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    print(f"{path}: {size / 2**30:.1f} GiB", flush=True)
    r = subprocess.run(["hf", "buckets", "sync", path, f"hf://buckets/{BUCKET}/{src}"])
    return {"rc": r.returncode, "gib": size / 2**30, "seconds": time.time() - t0}


@app.function(image=image, cpu=4, memory=8192, timeout=TIMEOUT_S, volumes={"/ckpt": ckpt_vol}, secrets=[token])
def pull(src: str) -> dict:
    """The other direction: bucket -> volume (GRPO checkpoints trained on HF Jobs, scored on Modal)."""
    t0 = time.time()
    path = os.path.join("/ckpt", src)
    os.makedirs(path, exist_ok=True)
    r = subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{BUCKET}/{src}", path])
    ckpt_vol.commit()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    print(f"{path}: {size / 2**30:.1f} GiB", flush=True)
    return {"rc": r.returncode, "gib": size / 2**30, "seconds": time.time() - t0}


@app.local_entrypoint()
def main(src: str, direction: str = "to-hf"):
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set: load .env first")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from witness import modal_budget
    label = f"copy-hf-{int(time.time())}"
    print(f"reserved worst case ${modal_budget.reserve(label, 'CPU', 1, TIMEOUT_S):.2f} for {label}", flush=True)
    t0, seconds = time.time(), None
    try:
        if direction not in ("to-hf", "from-hf"):
            raise SystemExit("--direction is to-hf or from-hf")
        out = (copy if direction == "to-hf" else pull).remote(src)
        seconds = out["seconds"] + 60
        note = (f"egress about ${out['gib'] * 0.04:.2f} (not in the ledger until reconciled)" if direction == "to-hf"
                else "inbound transfer; check `modal billing summary`")
        print(f"{direction} exit code {out['rc']}, {out['gib']:.1f} GiB; {note}", flush=True)
    finally:
        cost = modal_budget.settle(label, seconds if seconds is not None else time.time() - t0)
        print(f"settled ${cost:.2f} compute for {label}", flush=True)
