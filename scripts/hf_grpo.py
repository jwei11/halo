# SPDX-License-Identifier: Apache-2.0
"""Environmental GRPO on Hugging Face Jobs, as Halo documents it (human-docs/huggingface-jobs.md, "Online GRPO in a
network group"): the vLLM rollout server and the trainer are two `h200` jobs in one network group, and both mount the
private bucket at /outputs (the SFT checkpoint in, GRPO checkpoints out).

  1. The code this run needs (witness/, scripts/, config/, data/grpo/) is synced into the private bucket under
     code/<run>/: never into an automatic bucket, which could be public.
  2. Both jobs' worst case (2 x h200 x timeout) is reserved against the HF cap (witness/hf_budget.py) before anything
     is submitted.
  3. Server job (Halo's vLLM image): waits for the chat template, then serves the config's model with the flags the
     trainer needs (the same flags as the Modal run).
  4. Trainer job (Halo's training image): copies the template from its own /workspace into the bucket (one source for
     both sides), fills in the server's network address and runs scripts/grpo_witness.py under torchrun.
  5. When the trainer ends, the server is cancelled and the reservation is settled on the wall-clock time since
     submission, which can only over-count; reconcile with HF's billing page afterwards.

    python scripts/hf_grpo.py --config config/grpo-gptoss20b-witness-hf-smoke.yaml --timeout-min 45 --dry-run
    python scripts/hf_grpo.py --config config/grpo-gptoss20b-witness-hf-smoke.yaml --timeout-min 45
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from witness import hf_budget  # noqa: E402

BUCKET = "jjweii/witness-runs"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # same digest as vllm-0.32.0, used on Modal
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
SHARED_TEMPLATE = "/outputs/templates/gpt-oss-harmony.jinja"
HF = os.path.join(ROOT, ".venv", "bin", "hf")
STAGED = ["witness", "scripts", "config", "data/grpo"]


def hf(*args, capture=True):
    r = subprocess.run([HF, *args], capture_output=capture, text=True)
    if r.returncode != 0:
        raise SystemExit(f"hf {' '.join(args[:3])} failed:\n{(r.stdout or '') + (r.stderr or '')}")
    return (r.stdout or "").strip()


def stage_code(run: str, dry: bool) -> str:
    """Copy the files the trainer needs into a temp dir and sync it to the private bucket; returns the mount path."""
    tmp = tempfile.mkdtemp(prefix="hfgrpo-")
    for d in STAGED:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(tmp, d), ignore=shutil.ignore_patterns("__pycache__"))
    dest = f"hf://buckets/{BUCKET}/code/{run}"
    if dry:
        print(f"[dry-run] would sync {tmp} ({', '.join(STAGED)}) to {dest}")
    else:
        hf("buckets", "sync", tmp, dest)
        print(f"code synced to {dest}")
    return f"/outputs/code/{run}"


def server_cmd(model: str) -> str:
    flags = ["--host", "0.0.0.0", "--port", "8000", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
             "--weight-transfer-config", "'{\"backend\": \"nccl\"}'", "--moe-backend", "triton",
             "--enable-return-routed-experts", "--return-tokens-as-token-ids",
             "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
             "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
             "--tool-call-parser", "gpt_oss_text", "--chat-template", SHARED_TEMPLATE,
             "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
             "--reasoning-parser", "openai_gptoss", "--max-model-len", "65536"]
    return (f"while [ ! -f {SHARED_TEMPLATE} ]; do sleep 5; done; "
            f"exec vllm serve {model} {' '.join(flags)}")


LOCAL_OUT = "/tmp/out"  # the job's own disk


def trainer_cmd(code: str, config: str, out_name: str) -> str:
    """Checkpoints go to the job's disk, then to the bucket with `hf buckets sync`. Dec 7: written straight to the
    bucket mount, both merged checkpoints of the main run (and the smoke's) arrived incomplete (3 of 9 shards, no
    config or adapter) although the trainer logged every file saved; the CLI sync carried SFT v2 (40 GiB) intact."""
    dest = f"hf://buckets/{BUCKET}/{out_name}"
    hfcli = "PATH=/tmp/hfcli/bin:$PATH PYTHONPATH=/tmp/hfcli"
    return ("set -e; df -h /tmp | tail -1; "
            "python -m pip install -q --target /tmp/hfcli 'huggingface_hub>=2.6'; "
            f"{hfcli} hf version; "
            f"mkdir -p /outputs/templates && cp /workspace/{TEMPLATE} {SHARED_TEMPLATE}.tmp && "
            f"mv {SHARED_TEMPLATE}.tmp {SHARED_TEMPLATE}; "
            f"ln -sfn {code} /repo; "
            f"sed -e \"s#VLLM_HOST#${{HF_NETWORK_GROUP_PREFIX}}vllm#\" "
            f"-e \"s#^output_dir: .*#output_dir: {LOCAL_OUT}/{out_name}#\" /repo/{config} > /tmp/grpo.yaml; "
            "grep -n -E 'url:|output_dir:' /tmp/grpo.yaml; cd /workspace; rc=0; "
            "PYTHONPATH=/repo:/workspace torchrun --nproc_per_node=1 /repo/scripts/grpo_witness.py /tmp/grpo.yaml "
            "|| rc=$?; echo \"trainer exit code $rc\"; "
            f"if [ -d {LOCAL_OUT}/{out_name} ]; then "
            f"du -sh {LOCAL_OUT}/{out_name}/checkpoint-* || true; "
            f"{hfcli} hf buckets sync {LOCAL_OUT}/{out_name} {dest}; "
            f"echo VERIFY local: $(find {LOCAL_OUT}/{out_name} -type f | wc -l) files "
            f"$(find {LOCAL_OUT}/{out_name} -type f -printf '%s\\n' | awk '{{s+=$1}} END {{print s}}') bytes; "
            f"echo VERIFY bucket: $({hfcli} hf buckets ls {BUCKET}/{out_name} -R | awk 'NF>=4 {{n++; s+=$1}} END "
            "{print n\" files \"s\" bytes\"}'); fi; exit $rc")


def run_job(name, flavor, timeout_min, group, alias, env, image, cmd, dry):
    args = ["jobs", "run", "--detach", "--name", name, "--flavor", flavor, "--timeout", f"{timeout_min}m",
            "--scheduling-timeout", "30m", "--network-group", group, "--secrets", "HF_TOKEN",
            "-v", f"hf://buckets/{BUCKET}:/outputs"]
    if alias:
        args += ["--network-alias", alias]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    args += ["--dry-run"] if dry else ["-q"]
    args += [image, "--", "bash", "-lc", cmd]
    out = hf(*args)
    if dry:
        print(f"[dry-run] {name}:\n{out}\n")
        return None
    job_id = out.splitlines()[-1].strip()
    print(f"submitted {name}: {job_id}", flush=True)
    return job_id


def job_stage(job_id: str) -> str:
    info = json.loads(hf("jobs", "inspect", job_id, "--json") or "[]")
    info = info[0] if isinstance(info, list) and info else info
    status = (info or {}).get("status") or {}
    return status.get("stage", "?") if isinstance(status, dict) else str(status)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--timeout-min", type=int, default=45)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set: load .env first")
    cfg = yaml.safe_load(open(os.path.join(ROOT, a.config)))
    model = cfg["model_name_or_path"]
    if not model.startswith("/outputs/"):
        sys.exit(f"model_name_or_path must be in the bucket (/outputs/...), got {model}")
    run = f"grpo-{int(time.time())}"
    group = f"witness-{run}"
    code = stage_code(run, a.dry_run)
    label = f"hf-{run}"
    if a.dry_run:
        print(f"[dry-run] would reserve {hf_budget.cost('h200', 2, a.timeout_min * 60):.2f} USD as {label}")
    else:
        print(f"reserved worst case ${hf_budget.reserve(label, 'h200', 2, a.timeout_min * 60):.2f} for {label}",
              flush=True)
    t0, ids = time.time(), []
    try:
        server = run_job(f"{run}-vllm", "h200", a.timeout_min, group, "vllm",
                         {"VLLM_SERVER_DEV_MODE": "1", "VLLM_USE_V2_MODEL_RUNNER": "1",
                          "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "NCCL_IB_DISABLE": "1"},
                         VLLM_IMAGE, server_cmd(model), a.dry_run)
        ids += [server] if server else []
        trainer = run_job(f"{run}-trainer", "h200", a.timeout_min, group, "trainer",
                          {"DIST_NCCL_TIMEOUT_MINUTES": "30", "NCCL_IB_DISABLE": "1", "HF_HOME": "/outputs/hf-cache",
                           # Dec 7: a dataset-filter worker died (17 forked workers, arrow cache on the bucket mount);
                           # 700 prompts need neither, so one worker and a local cache.
                           "HALO_DATASET_NUM_PROC": "1", "HF_DATASETS_CACHE": "/tmp/hf-datasets"},
                          TRAIN_IMAGE, trainer_cmd(code, a.config, os.path.basename(cfg["output_dir"].rstrip("/"))), a.dry_run)
        ids += [trainer] if trainer else []
        if a.dry_run:
            return
        print(f"logs: hf jobs logs {trainer}   |   hf jobs logs {server}", flush=True)
        subprocess.run([HF, "jobs", "wait", trainer])
        print(f"trainer finished: {job_stage(trainer)}", flush=True)
    finally:
        for j in ids:  # the server never exits on its own; a failed launch leaves nothing running either
            if j == ids[0] or job_stage(j) not in ("COMPLETED", "ERROR", "CANCELED"):  # keep a finished job's stage
                subprocess.run([HF, "jobs", "cancel", j], capture_output=True)
        if not a.dry_run:
            print(f"settled ${hf_budget.settle(label, time.time() - t0):.2f} for {label} (wall clock since submit)",
                  flush=True)


if __name__ == "__main__":
    main()
