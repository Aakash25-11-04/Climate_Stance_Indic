#!/usr/bin/env python
"""Score saved models on one evaluation set and cache their probabilities.

    python scripts/improve_eval.py --set devhand [--models muril_pair_claim-en_weighted_ce tfidf_cnb ...]

Sets: devhand (data/validation/dev_handcrafted.csv, used for model choice), dev (data/processed/dev.csv),
gold (test-only), usertests (the two user files, labels written by hand in data/validation/user_test_labels.csv).
Probabilities go to results/improve/<set>/<model>.npy so ensembles can be searched without re-running models.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from stance.evaluation.metrics import evaluate  # noqa: E402
from stance.utils import LABELS, read_data  # noqa: E402

SETS = {"devhand": "data/validation/dev_handcrafted.csv", "dev": "data/processed/dev.csv",
        "gold": "data/gold/test_handcrafted.csv", "usertests": "data/validation/user_test_labels.csv"}


def load_set(name: str) -> pd.DataFrame:
    return read_data(ROOT / SETS[name])


def all_models() -> list[str]:
    names = []
    for p in sorted((ROOT / "models").iterdir()):
        if p.is_dir() and (p / "stance_meta.json").exists():
            names.append(p.name)
        elif p.suffix == ".pkl" and p.stem not in ("lexicon", "hybrid_baseline"):
            names.append(p.stem)
    return names


def predict(name: str, texts, langs) -> np.ndarray:
    d = ROOT / "models" / name
    if d.is_dir():
        from stance.models.transformer import TransformerStanceModel
        m = TransformerStanceModel.load(d)
        p = m.predict_proba(texts, langs)
        del m
    else:
        with open(ROOT / "models" / f"{name}.pkl", "rb") as f:
            m = pickle.load(f)
        try:
            p = m.predict_proba(texts, langs)
        except TypeError:
            p = m.predict_proba(texts)
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return np.asarray(p, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="devhand", choices=list(SETS))
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    df = load_set(args.set)
    out = ROOT / "results" / "improve" / args.set
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models or all_models():
        f = out / f"{name}.npy"
        if f.exists() and not args.force:
            p = np.load(f)
        else:
            if name.startswith("banglabert"):
                continue  # Bengali-only model, cannot score the Hindi half
            p = predict(name, df["text"].tolist(), df["language"].tolist())
            np.save(f, p)
        m = evaluate(df["label"], [LABELS[i] for i in p.argmax(1)], df["language"])
        rows.append({"model": name, "macro_f1": round(m["macro_f1"], 4),
                     **{f"f1_{c}": round(m["per_class"][c]["f1"], 3) for c in LABELS}})
        print(f"{name:45s} {m['macro_f1']:.4f}", flush=True)
    tab = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    tab.to_csv(out / "_scores.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
