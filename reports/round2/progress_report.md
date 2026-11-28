## 1. Dataset description and statistics

**Task.** Classify Hindi and Bengali comments (native script, Romanized or code-mixed) as **Favour**, **Against** or **None** toward the claim *"Climate change and global warming is a serious concern."* The metric is macro F1.

**Sources.** No training data is provided, so we built it from public, licence-compatible corpora:

- SemEval-2016 Task 6, climate target (564 rows);
- GWSD (2,245 rows);
- ClimateStance (3,580 rows);
- Dhoroni, Bengali environmental news (1,461 rows).

**Adaptation pipeline:**

1. English text was translated to Hindi and Bengali with **NLLB-200**, a free model run locally.
2. Each translation was back-translated and kept only if the **LaBSE** similarity was ≥ 0.75. 93 % passed (hi 95.0 %, bn 91.1 %).
3. Romanized (Hinglish and Banglish) and code-mixed copies were added, because the hidden test contains social-media text.
4. A small share (8.9 %) of template-generated comments was also added.

All versions of one source sentence share a group id and stay in the same split, so there is no leakage.

| Split | Rows | Hindi | Bengali | Favour | Against | None | Role |
|---|---|---|---|---|---|---|---|
| Train | 19,278 | 9,788 | 9,490 | 10,982 (57 %) | 2,225 (12 %) | 6,071 (31 %) | fitting |
| Dev (translated) | 1,402 | 712 | 690 | 825 | 130 | 447 | early stopping |
| Gold test (hand-written) | 306 | 153 | 153 | 110 | 104 | 92 | test only |
| Challenge suite | 1,084 tests (780 functionality, 240 invariance, 64 negation-flip) | | | | | | test only |

**Scripts in train.** Devanagari 7,279; Bengali 7,088; Latin (Romanized) 3,449; mixed 1,462.

Against is only 12 % of training data but a third of the test set. We handle this with class-weighted loss, focal loss and the macro F1 metric.

## 2. Current methodology and implementation

- **Preprocessing.** Unicode and Indic normalisation, URL and mention placeholders, elongation reduction. Emoji, negation words and stopwords are kept, because one "नहीं / না / nahi" flips the stance.
- **Baselines.** Majority class and random; a hand-built lexicon with negation rules; TF-IDF (word 1–2 grams + char 2–5 grams) with Complement Naive Bayes, LR and SVM; BGE-M3, LaBSE and E5 sentence embeddings with LR. Hyper-parameters were chosen by cross-validation.
- **Transformers.** MuRIL, XLM-R, IndicBERT v2, mBERT and mDeBERTa, fine-tuned with **claim-aware pair input** (`[claim][SEP][comment]`) and weighted cross-entropy or focal loss. Training fits a 4 GB GPU, using frozen word embeddings, fp16 and gradient accumulation.
- **Final model (v1).** An equal-weight probability-averaging **ensemble** of four members:
  - MuRIL with pair input and the English claim;
  - MuRIL with pair input and focal loss;
  - TF-IDF + Complement NB;
  - BGE-M3 + LR.
- **Evaluation.**
  - Gold set: 306 hand-written comments covering 14 phenomena.
  - CheckList-style challenge suite: functionality, invariance and negation-flip tests.
  - Paired bootstrap confidence intervals.
- **Tooling.** `predict.py` (CSV in, CSV out; local or Hugging Face model), a Gradio demo app, YAML configs, fixed seeds and a run log. Code: github.com/Aakash25-11-04/Climate_Stance_Indic; the model is public on Hugging Face.

## 3. Experimental results and performance analysis

| Model | Gold macro F1 | Hindi | Bengali | Challenge fail ↓ |
|---|---|---|---|---|
| Majority class / Lexicon | 0.176 / 0.575 | | | 0.542 / 0.369 |
| TF-IDF + Complement NB (baseline to beat) | 0.732 | 0.727 | 0.738 | 0.287 |
| BGE-M3 embeddings + LR | 0.719 | 0.722 | 0.716 | 0.266 |
| MuRIL / XLM-R / IndicBERT v2 (single models) | 0.783 / 0.776 / 0.774 | | | 0.262 / 0.256 / **0.210** |
| **Ensemble v1 (current model)** | **0.766** | **0.800** | **0.732** | **0.209** |

**Why the ensemble despite a lower peak F1.** The ensemble beats the baseline by +0.034 F1 and has the lowest challenge failure rate. It is also more stable than any single transformer: across 3 seeds, MuRIL scored 0.718 ± 0.099.

**Per class.**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Favour | 0.84 | **0.57** | 0.68 |
| Against | 0.80 | 0.90 | 0.85 |
| None | 0.70 | 0.86 | 0.77 |

The main error is **Favour recall**: 26 Favour comments were predicted as None and 21 as Against.

**Accuracy by phenomenon (gold).**

| | Phenomena |
|---|---|
| Strong | off-topic 1.00, conspiracy 0.93, code-mixed 0.91, explicit 0.87 |
| Weak | **implicit 0.43**, **negation 0.68**, **different target 0.69**, **sarcasm 0.70**, **Romanized 0.72** |

**Challenge-suite failure rates.** The worst are implicit (57 %), sarcasm (40 %), conspiracy (33 %), different target (32 %) and negation-flip (31 %).

**Language gap.** Bengali (0.732) trails Hindi (0.800).

## 4. Challenges encountered

1. **No in-domain training data.** Translated news and tweets differ from real comments, so translated-dev F1 (about 0.65) was a poor guide to real performance. This is why we built a separate hand-written test set and challenge suite.
2. **Romanized and code-mixed text.** We wrote a rule-based Romanizer and code-mixer. Early bugs in them, such as mixing scripts inside a word, forced a dataset rebuild.
3. **Limited hardware (4 GB GPU).** This required frozen embeddings and small batches. Some transformer seeds **collapsed** to predicting a single class, which made single models unstable.
4. **Hard linguistic cases.** These include quoted denial ("people say it's a hoax, but…"), sarcasm, negation and implicit concern. The translated training data has very few examples of them.
5. **Fair evaluation.** We had to keep the gold set and the challenge suite strictly for testing, never for training.

## 5. Future work before the final evaluation

- **Targeted training data.** Generate contrast examples for the weak phenomena (implicit, negation, quoted denial, sarcasm, different target), and filter out anything that overlaps with test texts.
- **Hand-written validation set.** Use it for model selection, so that no decision depends on the test set.
- **Training stability.** Automatically detect and restart collapsed runs, and train more transformer variants (MuRIL and XLM-R) to build a larger, stronger ensemble.
- **Favour recall and Bengali.** Improve recall on Favour comments and close the Hindi–Bengali gap.
- **Robustness.** Better handling of elongated words, appended emoji and Romanized text.
- **Efficiency.** Prune or distil the ensemble for faster prediction, then publish the improved model on GitHub and Hugging Face.
