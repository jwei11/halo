# SPDX-License-Identifier: Apache-2.0
"""Hard spend cap for Hugging Face Jobs, in the same locked ledger as the Modal and Nebius runs.

Same rule as witness/modal_budget.py: every job reserves its worst case (its flavor's price for the whole timeout)
before it is submitted, and a job whose worst case would cross the cap is refused. HF bills per minute of job time
and stops a job at its timeout, so a job never costs more than its reservation. After the job, `settle` replaces the
reservation with the minutes HF reports for it (`hf jobs inspect`), rounded up.

    python -m witness.hf_budget status
    python -m witness.hf_budget check --flavor h200 --count 2 --minutes 30
    python -m witness.hf_budget settle <label> --seconds 1834
    python -m witness.hf_budget release <label>        # a job that was never submitted

Prices: `hf jobs hardware`, read Dec 6 2026 (per hour). Recheck before large runs.
"""
import argparse
import math
import os
import time
from typing import Dict

from .modal_budget import _lock, _read, _write

CAP_USD = float(os.environ.get("HF_CAP_USD", "120"))  # participant's limit: $120 of the $150 HF credits (Dec 6)
FLAVOR_USD_PER_HOUR = {
    "cpu-basic": 0.01, "cpu-upgrade": 0.03, "a100-large": 2.50, "a100x4": 10.00, "a100x8": 20.00,
    "h200": 5.00, "h200x2": 10.00, "h200x4": 20.00, "h200x8": 40.00,
}


class OverHFBudget(Exception):
    pass


def _state(led: Dict) -> Dict:
    return led.setdefault("hf", {"usd": 0.0, "reserved": {}, "jobs": []})


def committed(led: Dict) -> float:
    m = _state(led)
    return m["usd"] + sum(r["usd"] for r in m["reserved"].values())


def cost(flavor: str, count: int, seconds: float) -> float:
    if flavor not in FLAVOR_USD_PER_HOUR:
        raise ValueError(f"unknown flavor {flavor}; known: {sorted(FLAVOR_USD_PER_HOUR)}")
    return count * FLAVOR_USD_PER_HOUR[flavor] / 60 * math.ceil(seconds / 60)  # billed per started minute


def reserve(label: str, flavor: str, count: int, timeout_s: int) -> float:
    """Reserve `count` jobs of `flavor` for `timeout_s` each, or raise OverHFBudget. Call before submitting."""
    w = cost(flavor, count, timeout_s)
    with _lock():
        led = _read()
        m = _state(led)
        if label in m["reserved"]:
            raise OverHFBudget(f"job {label} already holds a reservation")
        if committed(led) + w > CAP_USD:
            raise OverHFBudget(f"{label}: worst case ${w:.2f} would take HF past ${CAP_USD:.2f} "
                               f"(spent ${m['usd']:.2f}, reserved ${committed(led) - m['usd']:.2f})")
        m["reserved"][label] = {"usd": w, "flavor": flavor, "count": count, "timeout_s": timeout_s, "t0": time.time()}
        _write(led)
    return w


def settle(label: str, seconds: float) -> float:
    """Replace the reservation with the cost of the seconds HF reports (the longest of the label's jobs)."""
    with _lock():
        led = _read()
        m = _state(led)
        r = m["reserved"].pop(label)
        ran = min(seconds, r["timeout_s"])
        c = cost(r["flavor"], r["count"], ran)
        m["usd"] += c
        m["jobs"].append({"label": label, "flavor": r["flavor"], "count": r["count"], "seconds": round(ran),
                          "usd": round(c, 4)})
        _write(led)
    return c


def release(label: str) -> float:
    """Drop a reservation without charging it: only for a job that was never submitted."""
    with _lock():
        led = _read()
        r = _state(led)["reserved"].pop(label)
        _write(led)
    return r["usd"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--flavor", required=True)
    c.add_argument("--count", type=int, default=1)
    c.add_argument("--minutes", type=float, required=True)
    st = sub.add_parser("settle")
    st.add_argument("label")
    st.add_argument("--seconds", type=float, required=True)
    rl = sub.add_parser("release")
    rl.add_argument("label")
    a = ap.parse_args()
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
        print(f"HF cap ${CAP_USD:.2f}: spent ${m['usd']:.2f}, reserved ${committed(led) - m['usd']:.2f}, "
              f"left ${CAP_USD - committed(led):.2f}")
        for j in m["jobs"]:
            print(f"  {j['label']}: {j['count']}x{j['flavor']} {j['seconds']}s ${j['usd']:.2f}")
        for k, r in m["reserved"].items():
            print(f"  RESERVED {k}: {r['count']}x{r['flavor']} ${r['usd']:.2f} (settle or release it)")
    else:
        w = cost(a.flavor, a.count, a.minutes * 60)
        left = CAP_USD - committed(led)
        print(f"{a.count}x{a.flavor} for {a.minutes:g} min: worst case ${w:.2f}; left ${left:.2f} -> "
              f"{'OK' if w <= left else 'REFUSED'}")


if __name__ == "__main__":
    main()
