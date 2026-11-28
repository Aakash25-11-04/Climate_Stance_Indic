#!/usr/bin/env python
"""Refit a classical ensemble member on train + targeted rows, with the hyper-parameters chosen earlier by CV.

    python scripts/fit_member_tgt.py tfidf_cnb [--device cpu]

Saves models/<name>_tgt.pkl; the original models/<name>.pkl is left untouched.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from run_baselines import registry  # noqa: E402
from stance.utils import load_config, read_data, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--device", default=None)
    ap.add_argument("--suffix", default="tgt")
    args = ap.parse_args()
    cfg = load_config(ROOT / "configs/baselines.yaml")
    set_seed(cfg["seed"])
    params = json.loads(pd.read_csv(ROOT / "results/baselines.csv").set_index("model").loc[args.name, "params"])
    factory = registry(cfg)[args.name][0]
    model = factory(**params)
    if args.device and hasattr(model, "embedder"):
        model.embedder.device = args.device
    train = read_data(ROOT / "data/processed/train_plus_targeted.csv")
    model.fit(train["text"].tolist(), train["label"].tolist(), train["language"].tolist())
    out = ROOT / "models" / f"{args.name}_{args.suffix}.pkl"
    with open(out, "wb") as f:
        pickle.dump(model, f)
    print(f"{args.name} params={params} fitted on {len(train)} rows -> {out}")


if __name__ == "__main__":
    main()
