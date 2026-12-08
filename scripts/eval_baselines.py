# SPDX-License-Identifier: Apache-2.0
"""Score every non-learned strategy over many generated families, per pool and per variant. CPU only."""
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from witness.baselines import STRATEGIES  # noqa: E402
from witness.env import InvestigationEnv  # noqa: E402
from witness.generator import VARIANTS, build_family  # noqa: E402
from witness.grader import grade, grade_family  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--families", type=int, default=50)
ap.add_argument("--pools", default="train,dev")
ap.add_argument("--level", type=int, default=1)
a = ap.parse_args()
for pool in a.pools.split(","):
    fams = [build_family(s, pool, a.level) for s in range(a.families)]
    print(f"\npool={pool}  level={a.level}  families={a.families}  (cases={a.families * len(VARIANTS)})")
    print(f"  {'strategy':16s} fam_pass  case_ok  mean   FA/benign  FA/total  abst/ambig  attr/resolv  " +
          " ".join(f"{v:>5s}" for v in VARIANTS))
    for name, strat in STRATEGIES.items():
        passed, per_v, scores, fa, benign_fa, n_benign, abst, attr, n_res = 0, defaultdict(int), [], 0, 0, 0, 0, 0, 0
        for fam in fams:
            res = {}
            for v in VARIANTS:
                env = InvestigationEnv(fam[v]["public"])
                strat(env)
                g = grade(env.finding, fam[v]["answer"], env.retrieved)
                res[v] = {"finding": env.finding, "grade": g}
                per_v[v] += g["all_correct"]
                scores.append(g["score"])
                fa += g["false_accusation"]
                req = fam[v]["answer"]["required"]
                if req["verdict"] == "authorized_activity":
                    n_benign += 1
                    benign_fa += g["false_accusation"]
                if req["actor"] == "unresolved":
                    abst += (env.finding or {}).get("attributable_actor") == "unresolved"
                else:
                    n_res += 1
                    attr += g.get("checks", {}).get("actor", False)
            passed += grade_family(res, {v: fam[v]["answer"] for v in VARIANTS})["passed"]
        n = a.families
        print(f"  {name:16s} {passed:3d}/{n:<4d} {sum(per_v.values()):4d}/{n * 7:<4d} {sum(scores) / len(scores):+.2f}  "
              f"{benign_fa:3d}/{n_benign:<4d}  {fa:3d}/{n * 7:<4d} {abst:3d}/{n:<6d} {attr:4d}/{n_res:<6d}  " +
              " ".join(f"{per_v[v]:5d}" for v in VARIANTS))
