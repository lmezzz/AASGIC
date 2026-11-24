# Project TODO: Blockchain-Governed ICD-10 Disease Classifier

**Team:** Ayaan, Amna, Sabih
**Project name:** **AASGIC**: AI Accountability System for Governed ICD Classification (repo: github.com/lmezzz/AASGIC)

## What this project is

1. Take the Kaggle ICD-10 dataset (codes + disease descriptions).
2. Use **BERT** to turn each disease description into numbers (**516 features**).
3. Train / fine-tune BERT to predict the ICD-10 category (**216 classes**) from a text description.
4. Put the model behind a **blockchain governance layer**, so model updates and usage are approved and recorded on-chain.

```
Disease text ──► BERT ──► 516 features ──► classifier ──► ICD-10 code (216 classes)
                                                  ▲
                         Blockchain governance layer (approve / log / audit)
```

---

## Status

| # | Task | Status |
|---|---|---|
| 0 | Environment setup (`.venv`, PyTorch CPU, transformers) | ✅ Done |
| 0 | Download Kaggle ICD-10 dataset → `data/icd10_raw/` | ✅ Done |
| 0 | Download BERT (`bert-base-uncased`) → `models/bert-base-uncased/` | ✅ Done |
| 1 | Build 216-class text dataset (`scripts/01_prepare_data.py`) | ✅ Done |
| 2 | BERT features → PCA to 516 → new dataset + baseline (`scripts/02_bert_features.py`) | ✅ Done |
| 3 | Fine-tune BERT on 216 classes (`scripts/03_finetune_bert.py`) | ⏳ **Not finished** |
| 4 | Prediction demo (`scripts/04_predict.py`) | ⏳ Waiting on step 3 |
| 5 | Colab GPU notebook (`colab/icd10_bert_pipeline.ipynb`) | 🟡 Written, not tested in Colab |
| 6 | Blockchain governance layer | ⬜ Not started |
| 7 | Report / presentation | ⬜ Not started |

### Results so far
- Dataset: **216 classes, 11,164 samples** (9,091 train / 2,073 test), split by ICD code so there is no train/test leakage.
- PCA 768 → 516 keeps **99.1%** of the variance.
- Baseline (frozen BERT features + Logistic Regression): **95.9% test accuracy**, macro-F1 **0.950**.

---

## To do

### A. Finish the ML model
- [ ] **Run fine-tuning (step 3).** Choose one:
  - [ ] On this machine (CPU, top 4 BERT layers trainable, about 1 hour): `.venv/bin/python -I -u scripts/03_finetune_bert.py > logs_step3.txt 2>&1`
  - [ ] On Google Colab with a T4 GPU (all 12 layers, about 10–15 min): upload `colab/icd10_bert_pipeline.ipynb`
- [ ] Compare fine-tuned accuracy with the 95.9% baseline.
- [ ] Run the demo: `.venv/bin/python -I scripts/04_predict.py`
- [ ] Test with layman symptom text (e.g. *"high blood sugar, always thirsty"*). This will likely be weaker, since training data is formal ICD wording.
- [ ] *(Optional)* Try **Bio_ClinicalBERT** instead of `bert-base-uncased` for better medical understanding.
- [ ] *(Optional)* Use an LLM to generate symptom-style sentences per class to improve layman-text accuracy.
- [ ] *(Optional)* Fix approximate category names in `data/processed/label_map.json` (display only; labels are the ICD codes).

### B. Confirm with the team
- [ ] Is **516 features** (BERT 768 → PCA 516) what was intended? (517 columns = 516 features + 1 label.)
- [ ] Is picking the **216 ICD categories with the most sub-codes** (chapters A–R, diseases only) acceptable?
- [ ] Pick the final project name.

### C. Blockchain governance layer

**Default design decisions** (chosen so work can start; the team can change them):

| Question | Default |
|---|---|
| Which chain/tool? | **Solidity + Hardhat local chain** (free, no real crypto). Same contract can later go to Sepolia testnet. |
| Who are the members? | **Ayaan, Amna, Sabih**: one wallet each (Hardhat accounts 0, 1, 2) |
| What needs approval? | **Activating a model version** and **authorising an API operator**, by a **2-of-3 vote** |
| What goes on-chain? | Model hash (SHA-256 of weights), training-data hash, accuracy, votes, and **one audit record per prediction** (hash of input text + predicted ICD code + model hash). Raw patient text never goes on-chain. |

```
 Ayaan ─┐
 Amna  ─┼─ propose / vote ──► AASGICGovernance.sol ──► activeModelHash
 Sabih ─┘                           ▲      │
                                    │      └─ PredictionLogged events (audit trail)
 Client ──► FastAPI /predict ───────┘
            (refuses to serve unless local model hash == on-chain activeModelHash)
```

Tasks:
- [ ] `blockchain/contracts/AASGICGovernance.sol`: members, proposals (model / operator), 2-of-3 voting, active model, prediction audit log
- [ ] `blockchain/test/`: Hardhat tests for voting, quorum, double-vote, rejection and access control
- [ ] `governance/`: Python (web3.py) tools to hash the model, deploy, propose, vote and show status
- [ ] `api/app.py`: FastAPI service that checks the on-chain approved model before serving, and logs each prediction on-chain
- [ ] End-to-end demo script: deploy → propose fine-tuned model → 2 votes → predict → read audit log
- [ ] *(Optional)* Simple web frontend
- [ ] *(Optional)* Deploy the contract to Sepolia testnet

### D. Deliverables
- [ ] README with setup + how to run
- [ ] Architecture diagram (ML pipeline + blockchain layer)
- [ ] Report / paper
- [ ] Presentation slides

---

## Repo layout

```
blockchain/
├── TODO.md                          ← this file
├── scripts/
│   ├── 01_prepare_data.py           ← builds 216-class text dataset
│   ├── 02_bert_features.py          ← BERT → 516 features + baseline
│   ├── 03_finetune_bert.py          ← fine-tunes BERT
│   └── 04_predict.py                ← text → ICD-10 code demo
├── colab/icd10_bert_pipeline.ipynb  ← full pipeline for Colab GPU
├── data/
│   ├── icd10_raw/                   ← original Kaggle files
│   └── processed/
│       ├── icd10_216_text.csv       ← text dataset (216 classes)
│       ├── icd10_bert_516_features.csv ← NEW dataset: 516 features + label
│       ├── label_map.json           ← class id ↔ ICD category ↔ name
│       ├── baseline_metrics.json
│       └── pca_516.joblib, baseline_logreg.joblib
└── models/
    ├── bert-base-uncased/           ← original BERT
    └── bert-icd10-216/              ← fine-tuned model (created by step 3)
```
