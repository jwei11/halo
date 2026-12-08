# SPDX-License-Identifier: Apache-2.0
"""Hard spend cap for Modal jobs, recorded in the same locked ledger as the Nebius runs.

Every Modal job declares its GPU type, GPU count and timeout before it starts. Its worst case (all GPUs for the
whole timeout, plus a CPU/memory margin) is reserved against the cap; a job whose worst case would cross the cap
is refused before anything is launched. After the job, `settle` replaces the reservation with the cost of the
seconds it actually ran. Modal bills per second of container time, so a job's real cost is at most its
reservation as long as the Modal function sets the same `timeout`.

    python -m witness.modal_budget status
    python -m witness.modal_budget check --gpu H100 --count 1 --minutes 30
    python -m witness.modal_budget settle <label> --seconds 640   # a reservation whose client was killed
    python -m witness.modal_budget release <label>                # a job that never started on Modal
    python -m witness.modal_budget reconcile --usd 10.38          # set spent to Modal's own figure

Prices: https://modal.com/pricing, read Dec 3 2026 (per GPU, per second). Recheck before large runs.
"""
import argparse
import fcntl
import json
import os
import time
from typing import Dict, Optional

LEDGER = os.path.join("runs", "spend_ledger.json")
CAP_USD = float(os.environ.get("MODAL_CAP_USD", "30"))  # participant's limit: free credits only (Dec 3)
GPU_USD_PER_S = {
    "B300": 0.002497, "B200": 0.002081, "H200": 0.001386, "H100": 0.001192, "RTX-PRO-6000": 0.000942,
    "A100-80GB": 0.000747, "A100-40GB": 0.000608, "L40S": 0.000553, "A10": 0.000275, "L4": 0.000206,
    "T4": 0.000150, "CPU": 0.0,  # CPU-only container: only the CPU/memory margin below is charged
}
CPU_USD_PER_CORE_S = 0.0000131
MEM_USD_PER_GIB_S = 0.00000222
MARGIN_CORES, MARGIN_GIB = 16, 128  # generous CPU/memory allowance per GPU for the worst case


class OverModalBudget(Exception):
    pass


def _lock():
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    fh = open(LEDGER + ".lock", "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def _read() -> Dict:
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}


def _write(led: Dict) -> None:
    tmp = f"{LEDGER}.{os.getpid()}.tmp"
    json.dump(led, open(tmp, "w"), indent=1)
    os.replace(tmp, LEDGER)


def usd_per_second(gpu: str, count: int) -> float:
    if gpu not in GPU_USD_PER_S:
        raise ValueError(f"unknown GPU {gpu}; known: {sorted(GPU_USD_PER_S)}")
    return count * (GPU_USD_PER_S[gpu] + MARGIN_CORES * CPU_USD_PER_CORE_S + MARGIN_GIB * MEM_USD_PER_GIB_S)


def worst_case(gpu: str, count: int, timeout_s: int) -> float:
    return usd_per_second(gpu, count) * timeout_s


def _state(led: Dict) -> Dict:
    return led.setdefault("modal", {"usd": 0.0, "reserved": {}, "jobs": []})


def committed(led: Dict) -> float:
    m = _state(led)
    return m["usd"] + sum(r["usd"] for r in m["reserved"].values())


def reserve(label: str, gpu: str, count: int, timeout_s: int) -> float:
    """Reserve the job's worst case, or raise OverModalBudget. Call before launching anything."""
    w = worst_case(gpu, count, timeout_s)
    with _lock():
        led = _read()
        m = _state(led)
        if label in m["reserved"]:
            raise OverModalBudget(f"job {label} already holds a reservation")
        if committed(led) + w > CAP_USD:
            raise OverModalBudget(f"{label}: worst case ${w:.2f} would take Modal past ${CAP_USD:.2f} "
                                  f"(spent ${m['usd']:.2f}, reserved ${committed(led) - m['usd']:.2f})")
        m["reserved"][label] = {"usd": w, "gpu": gpu, "count": count, "timeout_s": timeout_s, "t0": time.time()}
        _write(led)
    return w


def settle(label: str, seconds: Optional[float] = None) -> float:
    """Replace the reservation with the cost of the seconds the job ran (wall time since reserve if omitted)."""
    with _lock():
        led = _read()
        m = _state(led)
        r = m["reserved"].pop(label)
        ran = min(seconds if seconds is not None else time.time() - r["t0"], r["timeout_s"])
        cost = usd_per_second(r["gpu"], r["count"]) * ran
        m["usd"] += cost
        m["jobs"].append({"label": label, "gpu": r["gpu"], "count": r["count"], "seconds": round(ran),
                          "usd": round(cost, 4)})
        _write(led)
    return cost


def release(label: str) -> float:
    """Drop a reservation without charging it: only for a job that never ran on Modal."""
    with _lock():
        led = _read()
        r = _state(led)["reserved"].pop(label)
        _write(led)
    return r["usd"]


def reconcile(usd: float, source: str) -> float:
    """Set spent to the figure Modal reports (`modal billing summary`), keeping the job history; returns the change."""
    with _lock():
        led = _read()
        m = _state(led)
        delta = usd - m["usd"]
        m["usd"] = usd
        m.setdefault("reconciled", []).append({"t": time.time(), "usd": usd, "delta": round(delta, 4),
                                               "source": source})
        _write(led)
    return delta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--gpu", required=True)
    c.add_argument("--count", type=int, default=1)
    c.add_argument("--minutes", type=float, required=True)
    st = sub.add_parser("settle", help="charge a leftover reservation for the seconds Modal shows it ran")
    st.add_argument("label")
    st.add_argument("--seconds", type=float, required=True)
    rl = sub.add_parser("release", help="drop a leftover reservation for a job that never ran")
    rl.add_argument("label")
    rc = sub.add_parser("reconcile", help="set spent to Modal's metered cost (modal billing summary)")
    rc.add_argument("--usd", type=float, required=True)
    rc.add_argument("--source", default="modal billing summary")
    a = ap.parse_args()
    if a.cmd == "reconcile":
        print(f"spent set to ${a.usd:.2f} (change {reconcile(a.usd, a.source):+.2f})")
        return
    if a.cmd == "settle":
        print(f"settled {a.label}: ${settle(a.label, a.seconds):.2f}")
        return
    if a.cmd == "release":
        print(f"released {a.label}: ${release(a.label):.2f} reservation dropped")
        return
    with _lock():
        led = _read()
    m = _state(led)
    if a.cmd == "status":
        print(f"Modal cap ${CAP_USD:.2f}: spent ${m['usd']:.2f}, reserved ${committed(led) - m['usd']:.2f}, "
              f"left ${CAP_USD - committed(led):.2f}")
        for k, r in m["reserved"].items():
            print(f"  RESERVED {k}: {r['count']}x{r['gpu']} ${r['usd']:.2f} (settle or release it if no job runs)")
        for j in m["jobs"]:
            print(f"  {j['label']}: {j['count']}x{j['gpu']} {j['seconds']}s ${j['usd']:.2f}")
    else:
        w = worst_case(a.gpu, a.count, int(a.minutes * 60))
        left = CAP_USD - committed(led)
        print(f"{a.count}x{a.gpu} for {a.minutes:g} min: worst case ${w:.2f}; left ${left:.2f} -> "
              f"{'OK' if w <= left else 'REFUSED'}")


if __name__ == "__main__":
    main()
