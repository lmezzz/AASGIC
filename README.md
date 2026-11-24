# AASGIC: AI Accountability System for Governed ICD Classification

**Team:** Ayaan, Amna, Sabih

AASGIC maps a disease description to its **ICD-10 category** using a fine-tuned **BERT** model.
The model sits behind a **blockchain governance layer**: a model version can only be served
after the team members approve it on-chain, and every prediction is written to an
on-chain audit log.

```
 Ayaan ─┐
 Amna  ─┼─ propose / vote (2-of-3) ──► AASGICGovernance.sol ──► activeModelHash
 Sabih ─┘                                   ▲        │
                                            │        └─ PredictionLogged events (audit trail)
 Client ──► FastAPI /predict ───────────────┘
            serves ONLY if sha256(local model) == on-chain activeModelHash
            logs sha256(input text) + ICD code + model hash for every prediction
```

## ML pipeline

| Step | Script | Output |
|---|---|---|
| 0 | `scripts/00_download.py` | Kaggle ICD-10 dataset → `data/icd10_raw/`, BERT → `models/bert-base-uncased/` |
| 1 | `scripts/01_prepare_data.py` | `data/processed/icd10_216_text.csv`: **216 classes**, 11,164 texts (9,091 train / 2,073 test) |
| 2 | `scripts/02_bert_features.py` | `data/processed/icd10_bert_516_features.csv`: **516 BERT features + label** (PCA 768→516, 99.1% variance) and a LogReg baseline |
| 3 | `scripts/03_finetune_bert.py` | Fine-tuned classifier → `models/bert-icd10-216/` |
| 4 | `scripts/04_predict.py` | Text → top-3 ICD-10 categories |

- **Classes:** the 216 ICD-10 3-character categories with the most sub-codes, from chapters A–R (diseases). Injuries and external causes (S–Z) are excluded.
- **Samples:** sub-code descriptions (long + short form) plus ICD-9→10 dictionary wording. Train and test are split **by code**, so the same code never appears in both.
- **Fine-tuning on CPU:** the top 4 of BERT's 12 layers plus the classifier are trained, and the lower 8 stay frozen. For full fine-tuning on a GPU, use `colab/icd10_bert_pipeline.ipynb`.

### Results
See `RESULTS.md` (generated after training) and `data/processed/*_metrics.json`.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Frozen BERT features (516) + Logistic Regression | 95.9% | 0.950 |
| Fine-tuned BERT (top 4 layers) | see `RESULTS.md` | |

## Governance layer

`blockchain/contracts/AASGICGovernance.sol`
- **Members:** Ayaan, Amna and Sabih, with a **2-of-3 quorum**.
- **MODEL proposal:** registers a model version (SHA-256 of the weights, SHA-256 of the training data, accuracy, URI). It becomes the active model once quorum is reached.
- **OPERATOR proposal:** authorises or revokes the API service account that may log predictions.
- **`logPrediction`:** emits an audit event with the input hash, the ICD code, the confidence and the active model hash. **Raw text is never stored on-chain.**
- A proposal is rejected automatically once quorum can no longer be reached. Double voting is blocked.

Python tools (`governance/cli.py`): `deploy`, `propose-model`, `propose-operator`, `vote`, `status`, `audit`.

API (`api/app.py`): `GET /health`, `GET /governance`, `POST /predict`. It re-checks the chain on every request, so a new vote or a revocation takes effect immediately.

## Setup

```bash
# Python (CPU)
python3 -m venv .venv            # or: uv venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# Blockchain (Node 20+)
cd blockchain && npm install && npx hardhat test && cd ..
```

## Run

```bash
# ML pipeline
.venv/bin/python -I scripts/00_download.py
.venv/bin/python -I scripts/01_prepare_data.py
.venv/bin/python -I -u scripts/02_bert_features.py
.venv/bin/python -I -u scripts/03_finetune_bert.py       # ~1.5 h on CPU
.venv/bin/python -I scripts/04_predict.py "type 2 diabetes with kidney disease"

# Full governed demo: chain + contract + votes + API + audit log
scripts/run_demo.sh
```

Manual governance (with `cd blockchain && npx hardhat node` running):

```bash
.venv/bin/python -I governance/cli.py deploy
.venv/bin/python -I governance/cli.py propose-operator --by Sabih --self-vote
.venv/bin/python -I governance/cli.py vote 0 --by Amna --approve
.venv/bin/python -I governance/cli.py propose-model --by Ayaan --self-vote
.venv/bin/python -I governance/cli.py vote 1 --by Sabih --approve
.venv/bin/uvicorn api.app:app --port 8000
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"text":"Crohn disease of small intestine"}'
.venv/bin/python -I governance/cli.py audit
```

## Repo layout

```
scripts/      ML pipeline (00-04) + run_demo.sh
blockchain/   Hardhat project: contracts/AASGICGovernance.sol, test/
governance/   web3.py helpers + CLI
api/          FastAPI governed prediction service
colab/        GPU notebook for the ML pipeline
data/processed/  216-class text dataset, label map, metrics (large feature CSV is regenerated)
TODO.md       task tracker
```

## Limitations
- The training text is formal ICD wording. Layman symptom descriptions ("always thirsty, high sugar") are much harder for the model.
- The local Hardhat chain uses well-known development accounts. A real deployment needs real member wallets (e.g. on Sepolia) and key management for the API operator.
- This is a research and education project, **not a medical device**.
