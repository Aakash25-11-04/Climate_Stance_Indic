#!/usr/bin/env python
"""Build data/processed/train_targeted.csv (extra training rows) and train_plus_targeted.csv (train + extra).

    python scripts/build_targeted.py [--threshold 0.45]

Rows similar to any test-only text (gold, challenge suite, user test files) or to the hand-written
validation set are dropped (character 4-gram Jaccard >= threshold), so none of them leak into training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from check_overlap import grams, test_texts  # noqa: E402
from stance.data.targeted import generate  # noqa: E402
from stance.preprocessing.normalize import detect_script  # noqa: E402
from stance.utils import read_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = pd.DataFrame(generate(seed=args.seed)).drop_duplicates("text").reset_index(drop=True)
    refs = test_texts() + read_data(ROOT / "data/validation/dev_handcrafted.csv")["text"].tolist()
    ref_grams = [grams(r) for r in refs]
    # index reference grams for speed: only compare against refs sharing at least one gram
    from collections import defaultdict
    index = defaultdict(set)
    for i, g in enumerate(ref_grams):
        for x in g:
            index[x].add(i)
    keep, worst = [], 0.0
    for t in df["text"]:
        g = grams(t)
        cands = set().union(*(index.get(x, set()) for x in g)) if g else set()
        best = max((len(g & ref_grams[i]) / len(g | ref_grams[i]) for i in cands), default=0.0)
        keep.append(best < args.threshold)
        worst = max(worst, best if best < args.threshold else 0)
    dropped = (~pd.Series(keep)).sum()
    df = df[keep].reset_index(drop=True)
    df.insert(0, "id", [f"targeted_{i:05d}" for i in range(len(df))])
    df["script"] = df["text"].map(detect_script)
    out = ROOT / "data/processed/train_targeted.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    train = read_data(ROOT / "data/processed/train.csv")
    both = pd.concat([train, df], ignore_index=True)
    both.to_csv(ROOT / "data/processed/train_plus_targeted.csv", index=False, encoding="utf-8")
    print(f"targeted rows: {len(df)} (dropped {dropped} too similar to test/validation texts)")
    print(df.groupby(["language", "label"]).size().unstack().to_string())
    print(df.source_type.value_counts().to_dict())
    print(f"train {len(train)} + targeted {len(df)} = {len(both)}; label shares now",
          (both.label.value_counts(normalize=True).round(3)).to_dict())


if __name__ == "__main__":
    main()
