# SPDX-License-Identifier: Apache-2.0
"""Halo on Modal, staged so each stage is cheap and fails fast. Every stage reserves its worst case against the
Modal cap (witness/modal_budget.py) before it launches and settles its real cost after.

  stage selftest : CPU only, Halo's training image. Our environment adapter under Halo's reset/step API.
                   modal run scripts/modal_smoke.py::selftest
  stage sft      : CPU precheck of the SFT config and data (Halo's parser and template), then LoRA SFT on 1xH200.
                   modal run scripts/modal_smoke.py::sft_precheck ; modal run scripts/modal_smoke.py::sft
  stage grpo     : CPU precheck (combined image, config parse, env build), then a 2-step LoRA GRPO run from the SFT
                   checkpoint on 2xH200 (trainer GPU 0, vLLM server GPU 1, NCCL weight sync).
                   modal run scripts/modal_smoke.py::grpo_precheck ; modal run scripts/modal_smoke.py::grpo
  stage base     : 1xH100, Halo's vLLM image serving gpt-oss-20b (BF16, the GRPO starting point) with Halo's
                   gpt-oss tool and reasoning parsers; the untrained model is scored on dev cases.
                   modal run scripts/modal_smoke.py::base --families 0-9 --levels 1,2
                   Configs: --config config/<file>.yaml on sft_precheck, sft, grpo_precheck and grpo.

Each GPU function reports the seconds its own container ran, and the ledger settles on that (plus a start-up pad),
not on the local clock: a local client can hang long after its app stops. If the call fails before reporting, the
local wall clock is used, which can only over-count. A reservation left by a killed client is cleared with
`python -m witness.modal_budget settle <label> --seconds N` (or `release <label>`).
"""
import functools
import json
import os
import subprocess
import sys
import time

import modal


HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO = "/repo"
train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .add_local_dir("witness", f"{REPO}/witness", ignore=["__pycache__"])
    .add_local_dir("scripts", f"{REPO}/scripts", ignore=["__pycache__"])
    .add_local_dir("config", f"{REPO}/config")
    .add_local_dir("data/sft", f"{REPO}/data/sft")
)
ckpt_vol = modal.Volume.from_name("witness-ckpt", create_if_missing=True)
SFT_CONFIG = "config/sft-gptoss20b-witness-lora.yaml"
SFT_GPU, SFT_TIMEOUT = "H200", 30 * 60  # v1 ran 618 s; a short timeout keeps the reserved worst case small
app = modal.App("witness-halo-smoke")

# Halo's chat template for gpt-oss. Training and serving must use the same file, so every image takes it from the
# pinned training image (where SFT and the GRPO server read it at /workspace/<TEMPLATE>), never from a local copy.
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
MODEL = "unsloth/gpt-oss-20b-BF16"
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, setup_dockerfile_commands=[  # the image has python3 but no `python`
        "RUN ln -sf $(command -v python3) /usr/local/bin/python"]).entrypoint([])
    .dockerfile_commands([f"COPY --from={HALO_IMAGE} /workspace/{TEMPLATE} /opt/{os.path.basename(TEMPLATE)}"])
    # The image's PYTHONPATH (vLLM patches) hides Modal's own runtime; _serve_vllm passes it to vLLM explicitly.
    .env({"PYTHONPATH": ""})
    .add_local_dir("witness", f"{REPO}/witness", ignore=["__pycache__"])
)
hf_cache = modal.Volume.from_name("witness-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("witness-runs", create_if_missing=True)
BASE_TIMEOUT = 50 * 60

SELFTEST_TIMEOUT = 15 * 60
START_PAD_S = 60  # container start before the function body runs, billed but not seen by _timed


def _timed(fn):
    """Remote side: return {"out": result, "seconds": container seconds spent in the function}."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        return {"out": out, "seconds": time.time() - t0}
    return wrapper


@app.function(image=train_image, cpu=2, memory=8192, timeout=SELFTEST_TIMEOUT)
@_timed
def run_selftest() -> int:
    env = dict(os.environ, PYTHONPATH=f"{REPO}:/workspace")
    r = subprocess.run([sys.executable, f"{REPO}/scripts/halo_env_selftest.py"], cwd=REPO, env=env)
    return r.returncode


@app.function(image=train_image, cpu=4, memory=16384, timeout=SELFTEST_TIMEOUT, volumes={"/hf": hf_cache})
@_timed
def run_sft_precheck(config: str = SFT_CONFIG) -> int:
    env = dict(os.environ, PYTHONPATH=f"{REPO}:/workspace", HF_HOME="/hf")
    r = subprocess.run([sys.executable, f"{REPO}/scripts/sft_precheck.py", f"{REPO}/{config}"], cwd="/workspace",
                       env=env)
    return r.returncode


@app.function(image=train_image, gpu=SFT_GPU, timeout=SFT_TIMEOUT, volumes={"/hf": hf_cache, "/ckpt": ckpt_vol})
@_timed
def run_sft(config: str = SFT_CONFIG) -> int:
    env = dict(os.environ, PYTHONPATH=f"{REPO}:/workspace", HF_HOME="/hf")
    r = subprocess.run(["torchrun", "--nproc_per_node=1", "scripts/training/sft.py", f"{REPO}/{config}"],
                       cwd="/workspace", env=env)
    ckpt_vol.commit()
    hf_cache.commit()
    return r.returncode


def _serve_vllm(model=MODEL, extra=()):
    """Start Halo's vLLM server on :8000 and wait until it answers; returns the process."""
    import shutil
    import urllib.request
    env = dict(os.environ, PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat", HF_HOME="/hf")
    if model.startswith("/") and not os.path.exists(os.path.join(model, "generation_config.json")):
        # The served stops (<|call|> ends a tool-call turn) come from the checkpoint's generation config.
        from huggingface_hub import hf_hub_download
        os.environ["HF_HOME"] = "/hf"
        shutil.copy(hf_hub_download(MODEL, "generation_config.json"), model)
        print("copied the base generation_config.json into", model, flush=True)
    cmd = ["vllm", "serve", model, "--served-model-name", "gpt-oss-20b", "--port", "8000",
           "--chat-template", f"/opt/{os.path.basename(TEMPLATE)}",
           "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
           "--tool-call-parser", "gpt_oss_text",
           "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
           "--max-model-len", "65536", "--gpu-memory-utilization", "0.90", *extra]
    proc = subprocess.Popen(cmd, env=env)
    t0 = time.time()
    while time.time() - t0 < 20 * 60:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5).read()
            print(f"vLLM ready after {time.time() - t0:.0f}s", flush=True)
            return proc
        except OSError:
            time.sleep(5)
    raise RuntimeError("vLLM did not start within 20 minutes")


# Explicit host RAM: the server loads a 42 GB merged checkpoint through CPU memory, and a scoring run was cancelled
# mid-load without it (as GRPO was before it asked for memory). Within the ledger's per-GPU memory margin.
@app.function(image=vllm_image, gpu="H100", timeout=BASE_TIMEOUT, memory=64 * 1024,
              volumes={"/hf": hf_cache, "/runs": runs_vol, "/ckpt": ckpt_vol})
@_timed
def run_base(families: str, levels: str, effort: str, workers: int, deadline_s: int, model: str = MODEL,
             tag: str = "base20b", seeds: str = "0", temperature: float = 0.0) -> dict:
    t_start = time.time()
    proc = _serve_vllm(model)
    hf_cache.commit()
    out = {}
    try:
        # One server load serves every (seed, level); a single seed keeps the old "L<level>" keys.
        for seed, level in [(sd, lv) for sd in seeds.split(",") for lv in levels.split(",")]:
            key = f"L{level}" if "," not in seeds else f"L{level}-s{seed}"
            left = deadline_s - (time.time() - t_start)
            if left < 120:
                out[key] = {"skipped": "out of time"}
                continue
            d = f"/runs/{tag}-L{level}-{effort}-s{seed}-t{temperature:g}-{int(t_start)}"
            env = dict(os.environ, PYTHONPATH=REPO, NEBIUS_BASE_URL="http://localhost:8000/v1")
            try:
                subprocess.run([sys.executable, "-m", "witness.llm_agent", "--provider", "local",
                                "--model", "gpt-oss-20b", "--pool", "dev", "--families", families,
                                "--level", level, "--effort", effort, "--workers", str(workers),
                                "--seed", seed, "--temperature", str(temperature),
                                "--out", d, "--max-usd", "1", "--total-cap-usd", "1"],
                               cwd="/tmp", env=env, timeout=left, check=False)
                summ = os.path.join(d, "summary.json")
                out[key] = json.load(open(summ)) if os.path.exists(summ) else {"error": "no summary"}
                out[key]["dir"] = d
            except subprocess.TimeoutExpired:
                out[key] = {"error": "timed out", "dir": d}
            runs_vol.commit()
    finally:
        proc.terminate()
    return out


@app.function(image=vllm_image, cpu=1, memory=2048, timeout=600)
@_timed
def vllm_image_probe() -> str:
    code = ("import vllm, torch, sys, os; print(vllm.__version__, sys.version.split()[0], vllm.__file__, torch.__file__,"
            " torch.__version__, torch.version.cuda); print(sys.path)")
    r = subprocess.run(["bash", "-c", f"python3 -c '{code}'; which python3 vllm; ls /opt; du -sh /usr/local/lib/python3.12/dist-packages /usr/lib/python3/dist-packages 2>/dev/null; cat /etc/os-release | head -2; ls /usr/local/cuda*/ -d"],
                       env=dict(os.environ, PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat"),
                       capture_output=True, text=True)
    return (r.stdout + r.stderr)[-500:]


@app.local_entrypoint()
def probe():
    print(_run("probe", "CPU", 1, 600, vllm_image_probe))


# GRPO needs the trainer (training image) and a vLLM server (vLLM image) on one machine, joined by NCCL. A Modal
# container runs one image, so this one is the training image plus the vLLM image's Python packages and Halo's vLLM
# patches and plugins, used only by the server process (via PYTHONPATH).
VLLM_SITE = "/opt/vllm-site"
grpo_image = (
    modal.Image.from_registry(HALO_IMAGE).dockerfile_commands([
        f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
        f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_reasoning_parser.py /opt/",
        f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        # A venv without the system site-packages, whose site-packages are the vLLM image's: the server (and its
        # engine workers, spawned from the same interpreter) never sees the training image's compiled packages.
        f"RUN python3 -m venv --without-pip /opt/vllm-venv && rm -rf /opt/vllm-venv/lib/python3.12/site-packages "
        f"&& ln -s {VLLM_SITE} /opt/vllm-venv/lib/python3.12/site-packages",
    ])
    .add_local_dir("witness", f"{REPO}/witness", ignore=["__pycache__"])
    .add_local_dir("scripts", f"{REPO}/scripts", ignore=["__pycache__"])
    .add_local_dir("config", f"{REPO}/config")
    .add_local_dir("data/grpo", f"{REPO}/data/grpo")
)
GRPO_CONFIG = "config/grpo-gptoss20b-witness-smoke.yaml"
GRPO_GPU, GRPO_TIMEOUT = "H200", 45 * 60
SERVER_ENV = {"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "VLLM_USE_V2_MODEL_RUNNER": "1",
              "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
              "VLLM_SERVER_DEV_MODE": "1", "NCCL_IB_DISABLE": "1", "NCCL_P2P_LEVEL": "NVL", "HF_HOME": "/hf"}
VLLM_CMD = ["/opt/vllm-venv/bin/python", "-m", "vllm.entrypoints.cli.main", "serve"]


@app.function(image=grpo_image, cpu=4, memory=16384, timeout=SELFTEST_TIMEOUT, volumes={"/hf": hf_cache})
@_timed
def run_grpo_precheck(config: str = GRPO_CONFIG) -> str:
    out = []
    r = subprocess.run(VLLM_CMD[:-1] + ["--version"], env=dict(os.environ, **SERVER_ENV), capture_output=True,
                       text=True)
    out.append(f"vllm (server env): rc={r.returncode} {(r.stdout + r.stderr)[-400:]}")
    r = subprocess.run(["python3", "-c", "import torch, transformers, halo; print('trainer env torch', "
                        "torch.__version__)"], cwd="/workspace", capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=f"{REPO}:/workspace"))
    out.append((r.stdout + r.stderr)[-300:])
    r = subprocess.run(["python3", f"{REPO}/scripts/grpo_precheck.py", f"{REPO}/{config}"], cwd="/workspace",
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=f"{REPO}:/workspace", HF_HOME="/hf"))
    out.append(f"grpo precheck rc={r.returncode}\n" + (r.stdout + r.stderr)[-1500:])
    return "\n".join(out)


# Host RAM: the trainer loads the 20B checkpoint through CPU memory beside the server's process and 16 Ray actors;
# without an explicit request the container was stopped while the trainer loaded (twice).
@app.function(image=grpo_image, gpu=f"{GRPO_GPU}:2", timeout=GRPO_TIMEOUT, cpu=16, memory=200 * 1024,
              volumes={"/hf": hf_cache, "/ckpt": ckpt_vol, "/runs": runs_vol})
@_timed
def run_grpo(config: str = GRPO_CONFIG) -> int:
    import urllib.request

    import yaml
    model = yaml.safe_load(open(f"{REPO}/{config}"))["model_name_or_path"]  # the server boots what the trainer loads
    server = subprocess.Popen(
        VLLM_CMD + [model, "--port", "8000", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
                    "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
                    "--enable-return-routed-experts", "--return-tokens-as-token-ids",
                    "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
                    "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
                    "--tool-call-parser", "gpt_oss_text", "--chat-template", f"/workspace/{TEMPLATE}",
                    "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
                    "--reasoning-parser", "openai_gptoss", "--max-model-len", "65536"],
        # Not from /workspace: `python -m` puts the working directory first on sys.path, and the training image's own
        # `halo` package there would shadow /opt/nccl_compat/halo, giving the two sides different ncclUniqueId types.
        cwd="/tmp", env=dict(os.environ, CUDA_VISIBLE_DEVICES="1", **SERVER_ENV))
    t0 = time.time()
    while True:
        if server.poll() is not None:
            print(f"vLLM server exited with code {server.returncode}", flush=True)
            return 2
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            print(f"vLLM server healthy after {time.time() - t0:.0f}s", flush=True)
            break
        except OSError:
            if time.time() - t0 > 20 * 60:
                server.terminate()
                return 3
            time.sleep(5)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"{REPO}:/workspace", HF_HOME="/hf",
               DIST_NCCL_TIMEOUT_MINUTES="30", NCCL_IB_DISABLE="1", NCCL_P2P_LEVEL="NVL")
    try:
        r = subprocess.run(["torchrun", "--nproc_per_node=1", f"{REPO}/scripts/grpo_witness.py",
                            f"{REPO}/{config}"], cwd="/workspace", env=env,
                           timeout=GRPO_TIMEOUT - (time.time() - t0) - 120)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        print("trainer timed out", flush=True)
        rc = 4
    finally:
        server.terminate()
        ckpt_vol.commit()
    return rc


def _budget():
    """Local only: the container has no use for the ledger, and `witness` is not on its import path at load."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from witness import modal_budget
    return modal_budget


def _run(prefix, gpu, count, timeout_s, fn, *args):
    """Local side: reserve the worst case, call the remote function, settle on the seconds it reports."""
    modal_budget = _budget()
    label = f"{prefix}-{int(time.time())}"
    w = modal_budget.reserve(label, gpu, count, timeout_s)
    print(f"reserved worst case ${w:.2f} for {label}", flush=True)
    t0, seconds = time.time(), None
    try:
        res = fn.remote(*args)
        seconds = res["seconds"] + START_PAD_S
        return res["out"]
    finally:
        how = "container-measured" if seconds is not None else "local wall clock"
        cost = modal_budget.settle(label, seconds if seconds is not None else time.time() - t0)
        print(f"settled ${cost:.2f} for {label} ({how})", flush=True)


@app.local_entrypoint()
def selftest():
    print("self-test exit code:", _run("selftest", "CPU", 1, SELFTEST_TIMEOUT, run_selftest))


@app.local_entrypoint()
def base(families: str = "0-9", levels: str = "1,2", effort: str = "medium", workers: int = 24, model: str = MODEL,
         tag: str = "base20b", seeds: str = "0", temperature: float = 0.0):
    """Score a served model on dev. `model` is a hub id or a checkpoint path on the witness-ckpt volume (/ckpt/...)."""
    out = _run(tag, "H100", 1, BASE_TIMEOUT, run_base, families, levels, effort, workers, BASE_TIMEOUT - 180, model,
               tag, seeds, temperature)
    os.makedirs("runs", exist_ok=True)
    path = os.path.join("runs", f"{tag}-{int(time.time())}.json")
    json.dump(out, open(path, "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps({x: v.get(x) for x in ("family_pass", "families", "case_all_correct", "cases",
                                                    "mean_score", "false_acc", "per_variant", "statuses",
                                                    "error", "skipped")}))
    print("saved", path)


@app.local_entrypoint()
def sft_precheck(config: str = SFT_CONFIG):
    print("precheck exit code:", _run("sftcheck", "CPU", 1, SELFTEST_TIMEOUT, run_sft_precheck, config))


@app.local_entrypoint()
def sft(config: str = SFT_CONFIG):
    print("sft exit code:", _run("sft", SFT_GPU, 1, SFT_TIMEOUT, run_sft, config))


@app.local_entrypoint()
def grpo_precheck(config: str = GRPO_CONFIG):
    print(_run("grpocheck", "CPU", 1, SELFTEST_TIMEOUT, run_grpo_precheck, config))


@app.local_entrypoint()
def grpo(config: str = GRPO_CONFIG):
    print("grpo exit code:", _run("grpo", GRPO_GPU, 2, GRPO_TIMEOUT, run_grpo, config))
