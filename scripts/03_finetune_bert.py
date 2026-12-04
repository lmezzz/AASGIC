"""
STEP 3: BERT ko 216 ICD-10 classes par FINE-TUNE karna.

Step 2 me BERT "frozen" tha (uske numbers badle nahi). Yahan:
- BERT ke upar ek classification layer (768 -> 216) lagate hain
- Poore model ko ICD-10 text par train karte hain -> BERT ke andar ke numbers bhi medical
  text ke hisaab se adjust ho jaate hain
- GPU (CUDA) mile to: saari 12 layers train, 5 epochs, mixed precision
- Sirf CPU ho to: upar ki 4 layers train (baaki 8 frozen), 3 epochs -> ~1.5 h

Usage:
  python -u scripts/03_finetune_bert.py                       # device ke hisaab se defaults
  python -u scripts/03_finetune_bert.py --epochs 4 --train-top-layers 12
"""
import argparse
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
LOCAL_BERT = ROOT / "models" / "bert-base-uncased"
BERT = LOCAL_BERT if LOCAL_BERT.exists() else "google-bert/bert-base-uncased"   # na ho to hub se
OUT_DIR = ROOT / "models" / "bert-icd10-216"

BATCH, MAX_LEN = 32, 48
HEAD_LR = 2e-3         # naya (random) classifier layer tez seekhe -> 216 classes jaldi converge
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = DEVICE.type == "cuda"
AMP = GPU and torch.cuda.is_bf16_supported()   # bf16 mixed precision on Ampere+ GPUs, else fp32
# defaults: GPU -> full fine-tune; CPU -> sirf top 4 layers (speed ke liye)
DEFAULTS = {"epochs": 5, "train_top_layers": 12, "lr": 5e-5} if GPU else \
           {"epochs": 3, "train_top_layers": 4, "lr": 1e-4}
torch.manual_seed(42)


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
        b = {k: v.to(DEVICE) for k, v in b.items()}
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=AMP):
            preds.append(model(**b).logits.argmax(-1).cpu().numpy())
    p, y = np.concatenate(preds), np.concatenate(ys)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--train-top-layers", type=int, default=DEFAULTS["train_top_layers"], choices=range(0, 13))
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--limit", type=int, help="quick smoke test: use only N train / N test rows")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="where to save the fine-tuned model")
    args = ap.parse_args()
    EPOCHS, TRAIN_TOP_LAYERS, LR = args.epochs, args.train_top_layers, args.lr
    print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if GPU else "") +
          f" | epochs {EPOCHS} | trainable top layers {TRAIN_TOP_LAYERS}/12 | lr {LR} (head {HEAD_LR})", flush=True)

    data = pd.read_csv(PROC / "icd10_216_text.csv")
    lm = json.load(open(PROC / "label_map.json"))
    classes = lm["classes"]
    train, test = data[data.split == "train"], data[data.split == "test"]
    if args.limit:
        train, test = train.head(args.limit), test.head(args.limit)

    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT, num_labels=len(classes),
        id2label={i: c for i, c in enumerate(classes)}, label2id={c: i for i, c in enumerate(classes)})

    model.to(DEVICE)
    # Neeche ki layers freeze (unke numbers nahi badlenge) -> backward pass chhota -> tez training
    if TRAIN_TOP_LAYERS < 12:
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
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=AMP):
                loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run_loss += loss.item()
            if i % 50 == 0 or i == len(tr_loader):
                print(f"  epoch {ep} batch {i}/{len(tr_loader)}  loss {run_loss / i:.3f}  "
                      f"({time.time() - t:.0f}s)", flush=True)
        m = evaluate(model, te_loader)
        m.update(epoch=ep, train_loss=run_loss / len(tr_loader), device=str(DEVICE),
                 train_top_layers=TRAIN_TOP_LAYERS)
        history.append(m)
        print(f"EPOCH {ep}: train loss {m['train_loss']:.3f} | test accuracy {m['accuracy']:.1%} | "
              f"macro-F1 {m['macro_f1']:.3f}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(out)
    tok.save_pretrained(out)
    json.dump(lm["names"], open(out / "category_names.json", "w"), indent=2)
    json.dump(history, open(out / "finetune_metrics.json", "w"), indent=2)
    if not args.limit:
        json.dump(history, open(PROC / "finetune_metrics.json", "w"), indent=2)
    print(f"Saved fine-tuned model -> {out}")


if __name__ == "__main__":
    main()
