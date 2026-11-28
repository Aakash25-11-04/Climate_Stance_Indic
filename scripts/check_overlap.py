#!/usr/bin/env python
"""Report rows of a CSV that are similar to any test-only text (gold set, challenge suite, user test files).

    python scripts/check_overlap.py data/validation/dev_handcrafted.csv [--threshold 0.5] [--drop out.csv]

Similarity = Jaccard over character 4-grams of the normalised text (same idea as the dataset dedup).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stance.preprocessing.normalize import strip_for_dedup  # noqa: E402
from stance.utils import read_data  # noqa: E402

USER_TESTS = [Path.home() / "Downloads" / "test_text_only.csv", Path.home() / "Downloads" / "global_warming_comments_only.csv"]


def grams(t: str, n: int = 4) -> set[str]:
    t = strip_for_dedup(t)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def test_texts() -> list[str]:
    texts = read_data(ROOT / "data/gold/test_handcrafted.csv")["text"].tolist()
    for f in ("mft.csv", "invariance.csv", "directional.csv"):
        p = ROOT / "data/challenge" / f
        if p.exists():
            d = read_data(p)
            for c in ("text", "text_a", "text_b", "original", "perturbed"):
                if c in d.columns:
                    texts += d[c].astype(str).tolist()
    for p in USER_TESTS:
        if p.exists():
            d = pd.read_csv(p, keep_default_na=False)
            col = "text" if "text" in d.columns else "comment"
            texts += d[col].astype(str).tolist()
    return texts


def max_similarity(texts: list[str], refs: list[str]) -> list[tuple[float, str]]:
    ref_grams = [(r, grams(r)) for r in refs]
    out = []
    for t in texts:
        g = grams(t)
        best = (0.0, "")
        for r, rg in ref_grams:
            if not g or not rg:
                continue
            j = len(g & rg) / len(g | rg)
            if j > best[0]:
                best = (j, r)
        out.append(best)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--drop", default=None, help="write the CSV without the flagged rows here")
    args = ap.parse_args()
    df = read_data(args.csv)
    refs = test_texts()
    sims = max_similarity(df["text"].tolist(), refs)
    df["max_sim"] = [s for s, _ in sims]
    flagged = df[df.max_sim >= args.threshold]
    print(f"{len(df)} rows checked against {len(refs)} test texts; {len(flagged)} at or above {args.threshold}")
    for (i, r), (s, ref) in zip(flagged.iterrows(), [sims[i] for i in flagged.index]):
        print(f"  {s:.2f}  {r['text'][:60]}  <->  {ref[:60]}")
    print("highest similarity:", round(df.max_sim.max(), 3))
    if args.drop:
        df[df.max_sim < args.threshold].drop(columns=["max_sim"]).to_csv(args.drop, index=False, encoding="utf-8")
        print(f"-> {args.drop}")


if __name__ == "__main__":
    main()
