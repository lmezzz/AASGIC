#!/usr/bin/env bash
# AASGIC end-to-end demo:
#   local chain -> deploy contract -> API refuses unapproved model -> members vote
#   -> API serves predictions -> every prediction appears in the on-chain audit log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
GOV="$PY governance/cli.py"
API=http://127.0.0.1:8000
MODEL_DIR=${AASGIC_MODEL_DIR:-models/bert-icd10-216}
mkdir -p logs

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

[ -f "$MODEL_DIR/model.safetensors" ] || { echo "No fine-tuned model in $MODEL_DIR. Run scripts/03_finetune_bert.py first."; exit 1; }

step "1. Start local blockchain (Hardhat) and compile contract"
(cd blockchain && npx --no-install hardhat compile --quiet)
if ! curl -s -o /dev/null -X POST -H 'content-type: application/json' \
     --data '{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}' http://127.0.0.1:8545; then
  # fully detached so this script can exit while the chain keeps running
  (cd blockchain && setsid nohup npx --no-install hardhat node > ../logs/hardhat.log 2>&1 < /dev/null &)
  until grep -q "Started HTTP" logs/hardhat.log 2>/dev/null; do sleep 1; done
fi
echo "chain running at http://127.0.0.1:8545"

step "2. Deploy governance contract (members: Ayaan, Amna, Sabih; quorum 2-of-3)"
$GOV deploy

step "3. Start the API (model NOT approved yet)"
AASGIC_MODEL_DIR=$MODEL_DIR .venv/bin/uvicorn api.app:app --port 8000 > logs/api.log 2>&1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT
until curl -s $API/health > /dev/null; do sleep 1; done
curl -s $API/health; echo
echo "-> /predict before approval:"
curl -s -X POST $API/predict -H 'content-type: application/json' -d '{"text":"Type 2 diabetes"}'; echo

step "4. Governance: authorise API operator (Sabih proposes, Amna approves)"
$GOV propose-operator --by Sabih --self-vote
$GOV vote 0 --by Amna --approve

step "5. Governance: activate fine-tuned model (Ayaan proposes, Amna rejects, Sabih approves)"
$GOV propose-model --by Ayaan --model "$MODEL_DIR" --self-vote --uri "github.com/lmezzz/AASGIC@$(git rev-parse --short HEAD 2>/dev/null || echo local)"
$GOV vote 1 --by Amna --reject
$GOV vote 1 --by Sabih --approve
curl -s $API/health; echo

step "6. Predictions through the governed API"
for t in "Type 2 diabetes mellitus with diabetic chronic kidney disease" \
         "malignant neoplasm of upper-outer quadrant of left female breast" \
         "Crohn's disease of small intestine with rectal bleeding" \
         "high blood sugar, frequent urination, always thirsty"; do
  echo "INPUT: $t"
  curl -s -X POST $API/predict -H 'content-type: application/json' -d "{\"text\":\"$t\"}" \
    | $PY -c 'import json,sys; r=json.load(sys.stdin); p=r["prediction"]; a=r["audit"]
print("  -> %s  %s  (%.1f%%)" % (p["icd10_category"], p["name"][:55], 100 * p["confidence"]))
print("     on-chain audit #%s  block %s  tx %s..." % (a["prediction_id"], a["block"], a["tx_hash"][:20]))'
done

step "7. On-chain state and audit log"
$GOV status
$GOV audit
