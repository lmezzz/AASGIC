"""
STEP 4: Fine-tuned model se prediction - koi bhi bimari/symptom text do, ICD-10 code milega.

Usage:
  .venv/bin/python -I scripts/04_predict.py "type 2 diabetes with kidney problem"
  .venv/bin/python -I scripts/04_predict.py          # built-in demo examples
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "bert-icd10-216"

DEMO = [
    "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "malignant tumor of the breast, left side",
    "acute myocardial infarction of anterior wall",
    "Crohn's disease of small intestine with bleeding",
    "chronic obstructive pulmonary disease with acute exacerbation",
    "major depressive disorder, recurrent, severe",
    "high blood sugar, frequent urination, always thirsty",   # layman symptoms (harder!)
    "chest pain, breathlessness, heart attack",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    names = json.load(open(MODEL / "category_names.json"))
    texts = sys.argv[1:] or DEMO
    with torch.no_grad():
        x = tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
        probs = model(**x).logits.softmax(-1)
    for t, p in zip(texts, probs):
        top = p.topk(3)
        print(f"\nINPUT: {t}")
        for rank, (s, i) in enumerate(zip(top.values, top.indices), 1):
            c = model.config.id2label[int(i)]
            print(f"  {rank}. {c}  {names.get(c, '')[:60]:<60}  {s:.1%}")


if __name__ == "__main__":
    main()
