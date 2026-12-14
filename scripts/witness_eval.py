# SPDX-License-Identifier: Apache-2.0
"""The Unreliable Witness: score one model on the sealed dev cases (the submission's eval_command).

Runs inside Halo's public vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) on one GPU, from the root of
a clean checkout. No tokens, no API calls: it serves the model with vLLM on localhost, generates the dev cases
deterministically (witness/generator.py, `dev` pool, families 0-9), plays every case with the investigator agent and
grades it with the deterministic grader (witness/grader.py). All training data comes from the separate `train` pool,
whose log styles, summary templates and wording are disjoint from dev's; any other `--families` range gives fresh dev cases.

    python scripts/witness_eval.py --model unsloth/gpt-oss-20b-BF16          # the base model
    python scripts/witness_eval.py --model jjweii/gpt-oss-20b-unreliable-witness   # ours

One call runs seeds 0, 1 and 2 at temperature 1.0 on levels 1 and 2 (6 runs of 70 cases, one model load), and writes
<out>/results.json plus a summary table. The headline metric is the mean case score over all 6 runs: the grader's score
per case, from -1 (a false accusation or a malformed finding) to 1 (fully correct); see witness/grader.py. GRPO's reward
is this score mapped to [0, 1].
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "jinja-templates", "gpt-oss", "gpt-oss-harmony.jinja")
SERVED = "gpt-oss-20b"


def prefetch(model: str, tries: int = 5) -> None:
    """Download a Hub model before vLLM starts, retrying dropped connections (vLLM itself tries once)."""
    if os.path.isdir(model):
        return
    from huggingface_hub import snapshot_download
    for i in range(1, tries + 1):
        try:
            snapshot_download(model, max_workers=4)
            return
        except Exception as e:  # network errors: Hub disconnects, timeouts
            if i == tries:
                raise
            print(f"download attempt {i} failed ({type(e).__name__}: {e}); retrying in {30 * i}s", flush=True)
            time.sleep(30 * i)


def serve(model: str, port: int, log: str) -> subprocess.Popen:
    """Start vLLM with the gpt-oss tool and reasoning parsers that ship in Halo's vLLM image; wait until it answers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join(p for p in ("/opt/vllm_patches", "/opt/nccl_compat", env.get("PYTHONPATH", "")) if p)
    cmd = ["vllm", "serve", model, "--served-model-name", SERVED, "--port", str(port),
           "--chat-template", TEMPLATE,
           "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
           "--tool-call-parser", "gpt_oss_text",
           "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
           "--max-model-len", "65536", "--gpu-memory-utilization", "0.90"]
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 30 * 60:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited with code {proc.returncode}; see {log}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5).read()
            print(f"vLLM ready after {time.time() - t0:.0f}s", flush=True)
            return proc
        except OSError:
            time.sleep(5)
    proc.terminate()
    raise SystemExit(f"vLLM did not start within 30 minutes; see {log}")


def run_one(a, seed: str, level: str, port: int) -> dict:
    d = os.path.join(a.out, f"L{level}-s{seed}")
    env = dict(os.environ, PYTHONPATH=ROOT, NEBIUS_BASE_URL=f"http://localhost:{port}/v1")
    # cwd is a scratch dir: llm_agent keeps a spend ledger (always $0 for a local server) under ./runs
    subprocess.run([sys.executable, "-m", "witness.llm_agent", "--provider", "local", "--model", SERVED,
                    "--pool", "dev", "--families", a.families, "--level", level, "--effort", a.effort,
                    "--workers", str(a.workers), "--seed", seed, "--temperature", str(a.temperature),
                    "--out", os.path.abspath(d), "--max-usd", "1", "--total-cap-usd", "1"],
                   cwd=tempfile.mkdtemp(prefix="witness-eval-"), env=env, check=False)
    summ = os.path.join(d, "summary.json")
    return json.load(open(summ)) if os.path.exists(summ) else {"error": "no summary.json"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="unsloth/gpt-oss-20b-BF16", help="Hub ID or local checkpoint path")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--levels", default="1,2")
    ap.add_argument("--families", default="0-9", help="dev families; 0-9 is the reported set")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default=None, help="default: <system temp dir>/witness-eval-<model>-<time>")
    a = ap.parse_args()
    # outside the checkout: the rerun must not write into the repository tree
    a.out = a.out or os.path.join(tempfile.gettempdir(),
                                  f"witness-eval-{a.model.strip('/').replace('/', '_')}-{int(time.time())}")
    os.makedirs(a.out, exist_ok=True)

    prefetch(a.model)
    proc = serve(a.model, a.port, os.path.join(a.out, "vllm.log"))
    runs = {}
    try:
        for seed in a.seeds.split(","):
            for level in a.levels.split(","):
                key = f"L{level}-s{seed}"
                runs[key] = run_one(a, seed, level, a.port)
                r = runs[key]
                print(f"{key}: score {r.get('mean_score')} correct {r.get('case_all_correct')}/{r.get('cases')} "
                      f"false accusations {r.get('false_acc')}", flush=True)
    finally:
        proc.terminate()

    def mean(level, field):
        vals = [r[field] for k, r in runs.items() if k.startswith(f"L{level}-") and r.get(field) is not None]
        return statistics.mean(vals) if vals else None

    scores = [r["mean_score"] for r in runs.values() if r.get("mean_score") is not None]
    result = {"model": a.model, "seeds": a.seeds, "levels": a.levels, "families": a.families,
              "temperature": a.temperature, "effort": a.effort,
              "mean_score": statistics.mean(scores) if scores else None,
              "complete": len(scores) == len(runs),
              "by_level": {lv: {f: mean(lv, f) for f in ("mean_score", "case_all_correct", "cases", "false_acc",
                                                         "family_pass", "families")}
                           for lv in a.levels.split(",")},
              "runs": runs}
    json.dump(result, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"\nmodel {a.model}")
    for lv, m in result["by_level"].items():
        print(f"  L{lv}: mean score {m['mean_score']:.3f}  correct {m['case_all_correct']:.1f}/{m['cases']:.0f}  "
              f"false accusations {m['false_acc']:.1f}  family pass {m['family_pass']:.1f}/{m['families']:.0f}"
              if m["mean_score"] is not None else f"  L{lv}: no result")
    print(f"MEAN SCORE {result['mean_score']}  (complete: {result['complete']})  -> {a.out}/results.json")
    sys.exit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
