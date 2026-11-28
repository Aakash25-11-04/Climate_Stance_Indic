#!/usr/bin/env python
"""Score equal-weight ensembles of cached probabilities on one set (default: the validation set).

    python scripts/improve_ensembles.py --set devhand --pool m1 m2 ... [--max_size 4] [--top 15]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from improve_eval import load_set  # noqa: E402
from stance.evaluation.metrics import evaluate  # noqa: E402
from stance.utils import LABELS  # noqa: E402


def score(df, names, d):
    p = sum(np.load(d / f"{n}.npy") for n in names) / len(names)
    return evaluate(df["label"], [LABELS[i] for i in p.argmax(1)], df["language"])["macro_f1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="devhand")
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--max_size", type=int, default=4)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    df = load_set(a.set); d = ROOT / "results" / "improve" / a.set
    res = [(score(df, c, d), c) for k in range(1, a.max_size + 1) for c in itertools.combinations(a.pool, k)]
    for s, c in sorted(res, reverse=True)[: a.top]:
        print(f"{s:.4f}  {' + '.join(c)}")


if __name__ == "__main__":
    main()
