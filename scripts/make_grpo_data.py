# SPDX-License-Identifier: Apache-2.0
"""Write a GRPO prompt set: one row per case, in the same shape as the scoring runner's first user turn.

Rows carry the opaque prompt the model sees and the hidden case key (`answer`) only the environment reads. Seeds
3000+ of the train pool are reserved for GRPO: SFT used 1000-1269 (level 1) and 2000-2019 (level 2), dev is its own
pool, and the blind set is generated elsewhere. Rows are shuffled with a fixed seed so each step mixes variants.

    python scripts/make_grpo_data.py --level 2 --first 3000 --count 100
"""
import argparse
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from witness.generator import VARIANTS, build_family  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--first", type=int, default=3000)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--shuffle-seed", type=int, default=0)
    a = ap.parse_args()
    if a.first < 3000:
        sys.exit("GRPO seeds start at 3000 (lower train seeds were used for SFT)")
    rows = []
    for seed in range(a.first, a.first + a.count):
        fam = build_family(seed, "train", a.level)
        for v in VARIANTS:
            rows.append({"prompt": f"Case {fam[v]['public']['case_id']}. Begin.",
                         "answer": f"train:{a.level}:{seed}:{v}"})
    random.Random(a.shuffle_seed).shuffle(rows)
    last = a.first + a.count - 1
    out = os.path.join(ROOT, "data", "grpo", f"train-L{a.level}-s{a.first}-{last}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"{out}: {len(rows)} rows from {a.count} families, sha256 {digest[:12]}")


if __name__ == "__main__":
    main()
