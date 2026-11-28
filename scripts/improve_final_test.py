#!/usr/bin/env python
"""One-time final test of the chosen improved ensemble vs the current final model, on the test-only sets
(gold set + challenge suite), plus a paired bootstrap of the gold difference.

    python scripts/improve_final_test.py
Writes results/improve/final_test.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from stance.evaluation.challenge import evaluate_challenge, load_challenge  # noqa: E402
from stance.evaluation.metrics import evaluate  # noqa: E402
from stance.models.ensemble import EnsembleModel  # noqa: E402
from stance.utils import LABELS, read_data  # noqa: E402

CURRENT = ["muril_pair_claim-en_weighted_ce", "muril_pair_claim-auto_focal", "tfidf_cnb", "emb_bgem3_lr"]
_T1 = ["muril_pair_claim-en_tgt", "muril_single_tgt", "muril_pair_claim-auto_focal_tgt", "xlmr_pair_claim-auto_tgt"]
# Round 2 (second look at the test sets): round-1 and round-2 transformers + round-1 classical members,
# chosen on the validation set (dev_hand) only.
CHOSEN = _T1 + [t + "2" for t in _T1] + ["tfidf_cnb_tgt", "emb_bgem3_lr_tgt", "tfidf_lr_tgt"]


def spec(names):
    members = []
    for n in names:
        d = ROOT / "models" / n
        members.append({"name": n, "type": "transformer", "path": str(d)} if d.is_dir()
                       else {"name": n, "type": "pickle", "path": str(ROOT / "models" / f"{n}.pkl")})
    return {"members": members, "method": "average"}


def bootstrap(y, pa, pb, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); idx = np.arange(len(y)); diffs = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        fa = evaluate(y[s], pa[s])["macro_f1"]; fb = evaluate(y[s], pb[s])["macro_f1"]
        diffs.append(fb - fa)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    gold = read_data(ROOT / "data/gold/test_handcrafted.csv")
    challenge = load_challenge()
    out, preds = {}, {}
    for label, names in (("current_final", CURRENT), ("improved", CHOSEN)):
        ens = EnsembleModel(spec(names))
        p = ens.predict_proba(gold["text"].tolist(), gold["language"].tolist())
        pred = np.array([LABELS[i] for i in np.asarray(p).argmax(1)])
        preds[label] = pred
        g = evaluate(gold["label"], pred, gold["language"])
        ch = evaluate_challenge(ens, challenge)
        out[label] = {"members": names, "gold_macro_f1": g["macro_f1"], "gold_accuracy": g["accuracy"],
                      "gold_hi": g["per_language"]["hi"]["macro_f1"], "gold_bn": g["per_language"]["bn"]["macro_f1"],
                      "gold_per_class": {c: g["per_class"][c] for c in LABELS}, "confusion": g["confusion_matrix"],
                      "challenge_fail": ch["overall_fail_rate"],
                      "challenge_per_category": {k: v["fail_rate"] for k, v in ch["per_category"].items()}}
        cats = gold["category"].values
        out[label]["gold_acc_by_category"] = {c: float((pred[cats == c] == gold["label"].values[cats == c]).mean())
                                              for c in sorted(set(cats))}
        print(f"{label:14s} gold F1 {g['macro_f1']:.4f} (hi {out[label]['gold_hi']:.3f}, bn {out[label]['gold_bn']:.3f}) "
              f"| challenge fail {ch['overall_fail_rate']:.3f}", flush=True)
        del ens
    lo, hi = bootstrap(gold["label"].values, preds["current_final"], preds["improved"])
    out["gold_diff_ci95"] = [lo, hi]
    out["gold_diff"] = out["improved"]["gold_macro_f1"] - out["current_final"]["gold_macro_f1"]
    print(f"gold difference {out['gold_diff']:+.4f}, paired bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]")
    (ROOT / "results/improve/final_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
