"""
STEP 3: BERT ko 216 ICD-10 classes par FINE-TUNE karna.

Step 2 me BERT "frozen" tha (uske numbers badle nahi). Yahan:
- BERT ke upar ek classification layer (768 -> 216) lagate hain
- Poore model ko ICD-10 text par train karte hain -> BERT ke andar ke numbers bhi medical
  text ke hisaab se adjust ho jaate hain
- CPU par chal raha hai, isliye max_length chhota (48) aur 3 epochs
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BERT = ROOT / "models" / "bert-base-uncased"
OUT_DIR = ROOT / "models" / "bert-icd10-216"

EPOCHS, BATCH, LR, MAX_LEN = 3, 32, 1e-4, 48
HEAD_LR = 2e-3         # naya (random) classifier layer tez seekhe -> 216 classes jaldi converge
TRAIN_TOP_LAYERS = 4   # CPU speed ke liye: sirf upar ki 4 BERT layers + classifier train (baaki 8 frozen)
torch.manual_seed(42)
torch.set_num_threads(torch.get_num_threads())


def batches(df, tok, shuffle):
    def collate(rows):
        x = tok([r[0] for r in rows], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        x["labels"] = torch.tensor([r[1] for r in rows])
        return x
    return DataLoader(list(zip(df.text, df.label)), batch_size=BATCH, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, ys = [], []
    for b in loader:
        ys.append(b.pop("labels").numpy())
        preds.append(model(**b).logits.argmax(-1).numpy())
    p, y = np.concatenate(preds), np.concatenate(ys)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


def main():
    data = pd.read_csv(PROC / "icd10_216_text.csv")
    lm = json.load(open(PROC / "label_map.json"))
    classes = lm["classes"]
    train, test = data[data.split == "train"], data[data.split == "test"]

    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT, num_labels=len(classes),
        id2label={i: c for i, c in enumerate(classes)}, label2id={c: i for i, c in enumerate(classes)})

    # Neeche ki layers freeze (unke numbers nahi badlenge) -> backward pass chhota -> tez training
    for p_ in model.bert.embeddings.parameters():
        p_.requires_grad = False
    for layer in model.bert.encoder.layer[:12 - TRAIN_TOP_LAYERS]:
        for p_ in layer.parameters():
            p_.requires_grad = False
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    print(f"Trainable params: {sum(p_.numel() for p_ in trainable) / 1e6:.1f}M / "
          f"{sum(p_.numel() for p_ in model.parameters()) / 1e6:.1f}M", flush=True)

    tr_loader, te_loader = batches(train, tok, True), batches(test, tok, False)
    head = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and n_.startswith("classifier")]
    body = [p_ for n_, p_ in model.named_parameters() if p_.requires_grad and not n_.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
    total = EPOCHS * len(tr_loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    history = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        t, run_loss = time.time(), 0.0
        for i, b in enumerate(tr_loader, 1):
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run_loss += loss.item()
            if i % 50 == 0 or i == len(tr_loader):
                print(f"  epoch {ep} batch {i}/{len(tr_loader)}  loss {run_loss / i:.3f}  "
                      f"({time.time() - t:.0f}s)", flush=True)
        m = evaluate(model, te_loader)
        m.update(epoch=ep, train_loss=run_loss / len(tr_loader))
        history.append(m)
        print(f"EPOCH {ep}: train loss {m['train_loss']:.3f} | test accuracy {m['accuracy']:.1%} | "
              f"macro-F1 {m['macro_f1']:.3f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    json.dump(lm["names"], open(OUT_DIR / "category_names.json", "w"), indent=2)
    json.dump(history, open(PROC / "finetune_metrics.json", "w"), indent=2)
    print(f"Saved fine-tuned model -> {OUT_DIR}")


if __name__ == "__main__":
    main()
