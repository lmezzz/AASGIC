"""
STEP 1: ICD-10 Kaggle data se 216-class dataset banana.

- Class  = 3-character ICD-10 category (jaise E11 = Type 2 diabetes mellitus)
- Sample = us category ke kisi sub-code ka text description
- Sirf chapters A-R (bimariyan) liye; S-Z (injury, accidents, external causes) hataye
- Sabse zyada sub-codes wali 216 categories chuni
- Train/test split CODE ke level par (ek code ka long+short text dono ek hi side) -> no leakage
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "icd10_raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

N_CLASSES = 216
MAX_CODES_PER_CLASS = 40   # balance: bahut badi categories (jaise M84 = 928 codes) ko cap karo
TEST_FRAC = 0.2
SEED = 42

# ---- 1. ICD-10 codes load ----
df = pd.read_csv(RAW / "ICD10codes.csv", header=None, dtype=str,
                 names=["parent", "sub", "code", "short_desc", "long_desc", "group"])
df["category"] = df["code"].str[:3]
df = df[df["code"].str[0] < "S"]                      # sirf bimariyan (chapter A-R)

# ---- 2. Top 216 categories ----
top = df["category"].value_counts().head(N_CLASSES).index
df = df[df["category"].isin(top)].copy()

# Category ka naam: raw data me 3-char title nahi hai, to saare sub-group naamon ka
# common shuruaati hissa lo (jaise "Type 1 diabetes mellitus"); na mile to sabse common group
STOP = {"with", "of", "and", "in", "due", "to", "without", "other", "or", "the", "for"}
def cat_name(groups):
    words = [g.replace(",", "").split() for g in groups.unique()]
    prefix = []
    for ws in zip(*words):
        if len(set(w.lower() for w in ws)) > 1:
            break
        prefix.append(ws[0])
    while prefix and prefix[-1].lower() in STOP:
        prefix.pop()
    return " ".join(prefix) if len(prefix) >= 1 else groups.mode().iloc[0]
names = df.groupby("category")["group"].agg(cat_name).to_dict()

# Behtar naam: ICD convention me ".9" code "unspecified" hota hai, jo category ke title jaisa hai
# (jaise I50.9 "Heart failure, unspecified" -> "Heart failure"). Mile to wahi use karo.
def clean_title(t):
    t = re.sub(r",?\s*unspecified\b", "", t, flags=re.I)
    t = re.sub(r"^Unspecified\s+", "", t, flags=re.I)
    t = re.sub(r",?\s*(without complications|not intractable).*$", "", t, flags=re.I)
    t = t.strip(" ,")
    return t[:1].upper() + t[1:]
for cat, g in df.groupby("category"):
    nine = g[g["code"].str.startswith(cat + "9")]
    if len(nine):
        names[cat] = clean_title(nine.loc[nine["code"].str.len().idxmin(), "long_desc"])

# ---- 3. Har category se max 40 codes, aur unka train/test split ----
df = df.sample(frac=1, random_state=SEED)
df = df[df.groupby("category").cumcount() < MAX_CODES_PER_CLASS].copy()
df["split"] = "train"
for cat, g in df.groupby("category"):
    n_test = max(1, round(len(g) * TEST_FRAC))
    df.loc[g.sample(n_test, random_state=SEED).index, "split"] = "test"

# ---- 4. Text samples: long description + (alag ho to) short description ----
rows = []
for r in df.itertuples():
    texts = [r.long_desc.strip()]          # list (not set) -> same order every run
    if isinstance(r.short_desc, str) and r.short_desc.strip() not in texts:
        texts.append(r.short_desc.strip())
    for t in texts:
        rows.append({"text": t, "icd10_code": r.code, "category": r.category,
                     "category_name": names[r.category], "split": r.split})

# ---- 5. ICD-9 -> ICD-10 dictionary se extra wording (sirf TRAIN codes ke liye) ----
train_codes = set(df.loc[df.split == "train", "code"])
code2cat = dict(zip(df.code, df.category))
extra = 0
with open(RAW / "icd9to10dictionary.txt", encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = line.rstrip("\n").split("|")
        if len(parts) < 3:
            continue
        c10 = parts[1].replace(".", "").strip()
        if c10 in train_codes:
            rows.append({"text": parts[2].strip(), "icd10_code": c10, "category": code2cat[c10],
                         "category_name": names[code2cat[c10]], "split": "train"})
            extra += 1

data = pd.DataFrame(rows).drop_duplicates(subset=["text", "category", "split"])
# test me jo text train me already hai, use hatao (leakage)
data = data[~((data.split == "test") & data.text.isin(data.loc[data.split == "train", "text"]))]

classes = sorted(data["category"].unique())
data["label"] = data["category"].map({c: i for i, c in enumerate(classes)})
data = data.sample(frac=1, random_state=SEED).reset_index(drop=True)

data.to_csv(OUT / "icd10_216_text.csv", index=False)
json.dump({"classes": classes, "names": {c: names[c] for c in classes}},
          open(OUT / "label_map.json", "w"), indent=2)

print(f"Classes           : {len(classes)}")
print(f"Total samples     : {len(data)}  (train {sum(data.split=='train')}, test {sum(data.split=='test')})")
print(f"ICD-9 extra texts : {extra}")
spc = data[data.split == "train"].groupby("category").size()
print(f"Train samples/class: min {spc.min()}, median {int(spc.median())}, max {spc.max()}")
print("\nSample rows:")
print(data[["text", "icd10_code", "category", "category_name", "split"]].head(8).to_string(index=False))
