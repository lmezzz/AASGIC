"""
AASGIC prediction API: serves the ICD-10 model ONLY if it is the version approved on-chain.

Run:   .venv/bin/uvicorn api.app:app --port 8000
       (needs: hardhat node running + contract deployed + model approved + operator approved)

Endpoints:
  GET  /health       model hash, on-chain active hash, whether serving is allowed
  GET  /governance   on-chain status (members, active model, prediction count)
  POST /predict      {"text": "..."} -> ICD-10 category + top-3 + on-chain audit receipt
"""
import json
import os
import sys
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "governance"))
import chain  # noqa: E402
from web3.logs import DISCARD  # noqa: E402

MODEL_DIR = Path(os.environ.get("AASGIC_MODEL_DIR", ROOT / "models" / "bert-icd10-216"))

app = FastAPI(title="AASGIC", description="Blockchain-governed ICD-10 classifier")
state = {}


class PredictIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=500, examples=["Type 2 diabetes with kidney complications"])


@app.on_event("startup")
def load():
    state["tok"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    state["model"] = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    state["names"] = json.loads((MODEL_DIR / "category_names.json").read_text())
    state["model_hash"] = chain.model_hash(MODEL_DIR)
    state["w3"] = chain.connect()
    state["gov"] = chain.contract(state["w3"])
    state["operator"] = chain.operator_account(state["w3"])


def governance_check():
    """Re-checked on every request, so a new vote or revocation takes effect immediately."""
    gov = state["gov"]
    active = "0x" + gov.functions.activeModelHash().call().hex()
    approved = active == state["model_hash"]
    operator_ok = gov.functions.isOperator(state["operator"]).call()
    return {"local_model_hash": state["model_hash"], "onchain_active_hash": active,
            "model_approved": approved, "operator_authorised": operator_ok,
            "serving": approved and operator_ok}


@app.get("/health")
def health():
    return governance_check()


@app.get("/governance")
def governance():
    gov = state["gov"]
    members = gov.functions.getMembers().call()
    return {"contract": gov.address, "chain_id": state["w3"].eth.chain_id,
            "members": {gov.functions.memberName(a).call(): a for a in members},
            "quorum": gov.functions.quorum().call(),
            "proposals": gov.functions.proposalCount().call(),
            "predictions_logged": gov.functions.predictionCount().call(),
            **governance_check()}


@app.post("/predict")
def predict(body: PredictIn):
    g = governance_check()
    if not g["model_approved"]:
        raise HTTPException(503, detail={"error": "Model version is not approved on-chain", **g})
    if not g["operator_authorised"]:
        raise HTTPException(503, detail={"error": "API operator is not authorised on-chain", **g})

    tok, model = state["tok"], state["model"]
    with torch.no_grad():
        x = tok(body.text, truncation=True, max_length=48, return_tensors="pt")
        probs = model(**x).logits.softmax(-1)[0]
    top = probs.topk(3)
    preds = [{"icd10_category": model.config.id2label[int(i)],
              "name": state["names"].get(model.config.id2label[int(i)], ""),
              "confidence": round(float(s), 4)} for s, i in zip(top.values, top.indices)]

    # On-chain audit: only the hash of the text is stored, never the text itself
    input_hash = chain.sha256_text(body.text)
    rcpt = chain.send(state["w3"],
                      state["gov"].functions.logPrediction(input_hash, preds[0]["icd10_category"],
                                                           round(preds[0]["confidence"] * 10000)),
                      state["operator"])
    ev = state["gov"].events.PredictionLogged().process_receipt(rcpt, errors=DISCARD)[0]["args"]
    return {"prediction": preds[0], "top3": preds,
            "audit": {"prediction_id": ev["predictionId"], "input_hash": input_hash,
                      "model_hash": "0x" + ev["modelHash"].hex(),
                      "tx_hash": "0x" + rcpt.transactionHash.hex().removeprefix("0x"),
                      "block": rcpt.blockNumber}}
