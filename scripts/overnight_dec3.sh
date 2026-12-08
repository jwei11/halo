#!/bin/bash
# Overnight queue, Dec 3. Waits for the running teacher job, reconciles the spend ledger, then runs
# measurements one at a time (never two writers on the ledger). Every run has its own hard cap; the ledger
# total cap is $40. caffeinate keeps the Mac from idle-sleeping (closing the lid still sleeps it).
set -u
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
PY=.venv/bin/python
log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "waiting for teacher run v1"
while pgrep -f "make_teacher_data.py --seeds 1020-1269" >/dev/null; do sleep 60; done
log "teacher run v1 finished"

# The v1 process predates the locked ledger and wrote prior+run totals; rebuild the Nebius total from the
# per-run summaries (+$0.031 of unsummarized spot checks, from their printed costs).
$PY - <<'PY'
import glob, json
usd = 0.031
for p in glob.glob("runs/*/summary.json") + glob.glob("data/teacher/*/summary.json"):
    usd += json.load(open(p)).get("usd", 0.0)
led = json.load(open("runs/spend_ledger.json"))
old = led["nebius"]["usd"]
led["nebius"]["usd"] = usd
led["nebius"]["reconciled_from_summaries"] = True
json.dump(led, open("runs/spend_ledger.json", "w"), indent=1)
print(f"ledger nebius usd: {old:.4f} -> {usd:.4f} (rebuilt from run summaries)")
PY

log "1/3 prompted 120b, level 2 dev, 30 families (cap \$5)"
$PY -m witness.llm_agent --pool dev --level 2 --families 0-29 --out runs/n120-dev30-L2 --max-usd 5 \
    --total-cap-usd 40 --workers 16 > runs/n120-dev30-L2.log 2>&1
log "2/3 prompted 120b, level 1 dev, 30 families, current prompt (cap \$3)"
$PY -m witness.llm_agent --pool dev --level 1 --families 0-29 --out runs/n120-dev30-L1b --max-usd 3 \
    --total-cap-usd 40 --workers 16 > runs/n120-dev30-L1b.log 2>&1
log "3/3 teacher pilot, level 2 train seeds 2000-2019 (cap \$4)"
$PY scripts/make_teacher_data.py --level 2 --seeds 2000-2019 --attempts 3 --out data/teacher/pilot-L2 \
    --max-usd 4 --total-cap-usd 40 > data/teacher/pilot-L2.log 2>&1
log "done"
