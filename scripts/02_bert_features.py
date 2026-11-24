"""
STEP 2: BERT se text -> numbers (embeddings), phir 516 features ka naya dataset.

- Har text BERT me jaata hai -> har token ke 768 numbers -> unka average (mean pooling) = 1 vector
- PCA se 768 -> 516 numbers (aapke dataset ke 516 features)
- Output CSV: f0..f515 (516 features) + label = 517 columns (+ reference ke liye code/text)
- Ek simple classifier (Logistic Regression) se check: kya in numbers me bimari ki pehchaan hai?
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BERT = ROOT / "models" / "bert-base-uncased"
N_FEATURES = 516
torch.manual_seed(42)


@torch.no_grad()
def embed(texts, tok, model, batch=64):
    order = np.argsort([len(t) for t in texts])             # same-length texts saath -> kam padding, tez
    out = np.zeros((len(texts), 768), dtype=np.float32)
    t0 = time.time()
    for n, i in enumerate(range(0, len(texts), batch), 1):
        idx = order[i:i + batch]
        x = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=64, return_tensors="pt")
        h = model(**x).last_hidden_state                    # (batch, tokens, 768)
        mask = x["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * mask).sum(1) / mask.sum(1)).numpy()  # mean pooling -> (batch, 768)
        if n % 20 == 0:
            print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    data = pd.read_csv(PROC / "icd10_216_text.csv")
    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModel.from_pretrained(BERT).eval()

    t = time.time()
    emb = embed(data["text"].tolist(), tok, model)
    print(f"BERT embeddings   : {emb.shape}  ({time.time() - t:.0f}s)")

    tr = (data.split == "train").values
    pca = PCA(n_components=N_FEATURES, random_state=42).fit(emb[tr])  # sirf train par fit
    feats = pca.transform(emb)
    print(f"After PCA         : {feats.shape}  (variance kept: {pca.explained_variance_ratio_.sum():.1%})")

    cols = [f"f{i}" for i in range(N_FEATURES)]
    out = pd.DataFrame(feats.astype(np.float32), columns=cols)
    out["label"] = data["label"]
    out["icd10_category"] = data["category"]
    out["icd10_code"] = data["icd10_code"]
    out["split"] = data["split"]
    out["text"] = data["text"]
    out.to_csv(PROC / "icd10_bert_516_features.csv", index=False)
    joblib.dump(pca, PROC / "pca_516.joblib")
    print(f"Saved             : data/processed/icd10_bert_516_features.csv  "
          f"({len(out)} rows, {N_FEATURES} features + label)")

    print("Training baseline classifier...", flush=True)
    # Baseline: frozen BERT features + Logistic Regression
    clf = LogisticRegression(max_iter=3000, C=5.0)
    clf.fit(feats[tr], data.label[tr])
    pred = clf.predict(feats[~tr])
    y = data.label[~tr]
    res = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}
    json.dump(res, open(PROC / "baseline_metrics.json", "w"), indent=2)
    joblib.dump(clf, PROC / "baseline_logreg.joblib")
    print(f"Baseline (frozen BERT + LogReg) test accuracy: {res['accuracy']:.1%}, "
          f"macro-F1: {res['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
