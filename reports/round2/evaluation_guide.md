## 1. Dataset

### Which data and why

The challenge supplies no training data, so the training set was **built** from public, licence-compatible stance and climate corpora and adapted to Hindi and Bengali.

| Source | Language | Rows used | Why it was chosen |
|---|---|---|---|
| SemEval-2016 Task 6, climate target (via `tweet_eval`) | English | 564 | tweets labelled for stance toward "climate change is a real concern", which is almost the same claim |
| GWSD (Luo et al., 2020) | English | 2,245 | news sentences labelled for stance toward global warming being a serious concern, which is the same claim |
| ClimateStance (Vaid et al., 2022) | English | 3,580 | climate tweets with Favour / Against / None labels |
| Dhoroni (Wasi et al., 2024, MIT) | Bengali | 1,461 | native Bengali environmental news, giving real Bengali text |

**How it was adapted.**

1. English text was translated to Hindi and Bengali with **NLLB-200**, a free model run locally.
2. Each translation was back-translated and kept only if the **LaBSE** similarity was ≥ 0.75. 93 % passed (hi 95.0 %, bn 91.1 %).
3. Romanized (Hinglish and Banglish) and code-mixed copies were added, because the hidden test has social-media text.
4. A small share (8.9 %) of template-generated comments was also added.

### Statistics

| Split | Rows | Hindi | Bengali | Favour | Against | None | Use |
|---|---|---|---|---|---|---|---|
| **Train** | **19,278** | 9,788 | 9,490 | **10,982 (57 %)** | **2,225 (12 %)** | **6,071 (31 %)** | fitting |
| Dev (translated) | 1,402 | 712 | 690 | 825 | 130 | 447 | early stopping |
| **Gold test** (hand-written) | **306** | 153 | 153 | 110 | 104 | 92 | **test only** |
| Challenge suite | 1,084 tests | | | | | | **test only** (robustness) |

**Train rows by origin:**

| Origin | Rows |
|---|---|
| Translated | 11,372 |
| Transliterated (Romanized) | 3,165 |
| Synthetic | 1,723 |
| Code-mixed | 1,720 |
| Original Bengali | 1,298 |

**Scripts in train.** Devanagari 7,279; Bengali 7,088; Latin (Romanized) 3,449; mixed 1,462.

**Class imbalance.** Against is only 12 % of training data but a third of the gold set. We handle this with weighted cross-entropy, focal loss and macro F1 as the metric.

**Data hygiene.** All translations of one source sentence share a `group_id` and stay in the same fold, so there is no leakage. No personal data is stored. The gold set and the challenge suite are never used for training.

---

## 2. Methodology

### Task

Three-way stance (Favour / Against / None) toward the claim *"Climate change and global warming is a serious concern"*, for Hindi and Bengali comments, including Romanized and code-mixed ones. Primary metric: **macro F1**.

### Workflow

```
Public corpora ─► NLLB translation ─► LaBSE back-translation filter ─► Romanize / code-mix copies
        ─► preprocessing ─► baselines + transformer fine-tuning ─► ensemble
        ─► test on gold set + challenge suite ─► predict.py / Gradio app / Hugging Face model
```

### Preprocessing

The pipeline applies the following steps:

- Unicode NFC and Indic normalisation;
- zero-width character removal;
- URL and @mention placeholders;
- elongation and repeated-punctuation reduction;
- lower-casing of Latin script;
- emoji kept as tokens.

**Negation words and stopwords are never removed**, because one "नहीं / না / nahi" flips the stance.

### Models, in three tiers

| Tier | Models | Purpose |
|---|---|---|
| 1. Reference points | majority, random, hand-built lexicon with negation rules | floor scores |
| 2. Classical | TF-IDF (word 1–2 grams + char 2–5 grams) + Complement Naive Bayes / Logistic Regression / SVM; NB-SVM; BGE-M3, LaBSE and E5 sentence embeddings + Logistic Regression | fast, strong baselines |
| 3. Transformers (fine-tuned) | **MuRIL**, **XLM-R**, **IndicBERT v2**, mBERT, mDeBERTa | best accuracy |

**Key design choices:**

- **Claim-aware pair input.** The model sees the claim and the comment together, as `[claim] [SEP] [comment]`, so it judges stance toward the claim, not just topic.
- **Loss functions.** Weighted cross-entropy and focal loss handle the class imbalance.
- **Fitting in 4 GB of GPU memory.** Word embeddings are frozen, with fp16 and gradient accumulation.
- **Augmentation ablations.** Each augmentation was tested one change at a time and kept only if it improved both CV F1 and robustness.
- **Final model (v1).** An equal-weight probability-averaging **ensemble** of four members:
  - MuRIL with pair input and the English claim;
  - MuRIL with pair input and focal loss;
  - TF-IDF + Complement NB;
  - BGE-M3 + LR.

### Evaluation design

- **Gold set.** 306 hand-written comments across 14 phenomena: sarcasm, negation, implicit, Romanized, code-mixed, typos, emoji, off-topic and others.
- **Challenge suite.** 1,084 CheckList-style tests: 780 minimum-functionality, 240 invariance (typos, emoji, elongation must not change the label) and 64 directional (negation must flip the label).
- **Statistics.** Paired bootstrap (2,000 resamples) for 95 % confidence intervals.

---

## 3. Implementation and current performance

### Running the code

```bash
python scripts/predict.py --input comments.csv --output result.csv        # local model
python scripts/predict.py --input comments.csv --output result.csv --hub Aakash25-11-04/Climate_Stance_Indic  # model from Hugging Face
python app.py                                                             # Gradio web demo
```

The input is a CSV with a `text` (or `comment`) column. The output adds the predicted stance, the probabilities and the detected language (hi / bn).

**Suggested live demo:**

1. Run `app.py`.
2. Type one clear Favour, one Against, one sarcastic and one Romanized comment.
3. Show the prediction and the probabilities.

### Results on the gold test set (macro F1)

| Model | Gold F1 | Hindi | Bengali | Challenge fail rate ↓ |
|---|---|---|---|---|
| Majority class | 0.176 | | | 0.542 |
| Random (stratified) | 0.334 | | | 0.539 |
| Lexicon + negation rules | 0.575 | | | 0.369 |
| Zero-shot NLI (mDeBERTa-XNLI) | 0.413 | | | 0.453 |
| TF-IDF + Complement NB (baseline to beat) | 0.732 | 0.727 | 0.738 | 0.287 |
| BGE-M3 embeddings + LR | 0.719 | 0.722 | 0.716 | 0.266 |
| MuRIL (single input) | 0.783 | 0.822 | 0.744 | 0.262 |
| XLM-R | 0.776 | 0.803 | 0.749 | 0.256 |
| IndicBERT v2 | 0.774 | 0.779 | 0.769 | 0.210 |
| mBERT | 0.642 | | | 0.352 |
| **Ensemble v1 (current model)** | **0.766** | **0.800** | **0.732** | **0.209** |

**Why the ensemble is the final model.** It beats the baseline (+0.034 F1) and has the lowest challenge failure rate. It is also more stable than any single transformer: across 3 seeds, MuRIL scored 0.718 ± 0.099, because some runs collapsed.

**Speed on CPU, per comment:**

| Model | Gold F1 | Time |
|---|---|---|
| TF-IDF + NB | 0.732 | 0.2 ms |
| MuRIL, 8-bit (efficient option) | 0.715 | 14 ms |
| Ensemble | 0.766 | 197 ms |

### Ensemble v1 detail (gold set)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Favour | 0.840 | 0.573 | 0.681 |
| Against | 0.797 | 0.904 | 0.847 |
| None | 0.699 | 0.859 | 0.771 |

Confusion matrix (rows = true; columns = predicted Favour / Against / None):

| True label | Favour | Against | None |
|---|---|---|---|
| Favour | 63 | 21 | 26 |
| Against | 2 | 94 | 8 |
| None | 10 | 3 | 79 |

**The main error is Favour recall:** Favour comments are often read as None or Against.

**Accuracy by phenomenon:**

| | Phenomena |
|---|---|
| Strong | off-topic 1.00, conspiracy 0.93, code-mixed 0.91, long 0.88, explicit 0.87 |
| Weak | **implicit 0.43**, **negation 0.68**, **different target 0.69**, **sarcasm 0.70**, **Romanized 0.72** |

**Challenge-suite failure rates.** The worst are implicit (57 %), sarcasm (40 %), conspiracy (33 %), different target (32 %) and negation-flip (31 %). Invariance tests are mostly passed: elongation fails 7 % and appended emoji 3 %.

**Planned next steps.** These weaknesses define the work for the next round: targeted training data for the weak phenomena, a hand-written validation set for model selection, and a larger, more stable ensemble.

---

## 4. GitHub repository

**Repository:** https://github.com/Aakash25-11-04/Climate_Stance_Indic

**Model:** public on Hugging Face at `Aakash25-11-04/Climate_Stance_Indic`; `predict.py --hub` loads it.

| Folder | Contents |
|---|---|
| `src/stance/` | library code: `data/` (loaders, translation, Romanizer, code-mixer), `models/` (classical, transformer, ensemble), `evaluation/` (metrics, challenge suite), `utils` |
| `scripts/` | one script per pipeline step: build data, train, run baselines, ensemble, evaluate, predict, upload |
| `configs/` | YAML configs for every experiment; any value can be overridden with `--set key=value` |
| `data/` | processed splits, gold test set, challenge suite |
| `results/` | `experiments.csv` (every run, with seed, config and git commit), metrics, predictions |
| `reports/`, `docs/` | technical report (IEEE), methodology, datasheet, annotation guideline |
| `notebooks/` | EDA, Colab training and Colab usage notebooks |
| `tests/` | unit tests |
| `app.py`, `run_all.ps1`, `Makefile` | demo app and one-command reproduction |

Reproducibility: every script takes a YAML config, fixes the seeds, caches translations and embeddings, and logs a row to `results/experiments.csv`.

---

## 5. Individual contributions

| Member | Responsibility | Main files |
|---|---|---|
| **Aakash Rauniar** (lead) | project planning and integration; transformer fine-tuning (MuRIL, XLM-R, IndicBERT), loss functions, ensemble; deployment (`predict.py`, Gradio app, Hugging Face) | `src/stance/models/transformer.py`, `src/stance/models/ensemble.py`, `scripts/train.py`, `scripts/run_transformers.py`, `scripts/build_final.py`, `scripts/predict.py`, `app.py` |
| **Tannu** | dataset: collecting the source corpora, label mapping, NLLB translation and LaBSE back-translation filter, Romanizer and code-mixer, EDA and datasheet | `src/stance/data/`, `scripts/build_dataset.py`, `scripts/eda.py`, `notebooks/eda.ipynb`, `docs/datasheet.md` |
| **Ayushi** | baselines: majority, random and lexicon models; TF-IDF + NB / LR / SVM; sentence embeddings + LR; cross-validation; augmentation ablations | `scripts/run_baselines.py`, `scripts/run_ablations.py`, `results/baselines.csv` |
| **Kriti** | evaluation: the hand-written gold test set and annotation guideline, the challenge suite, the bootstrap significance test, error analysis and explainability, the technical report | `data/gold/`, `scripts/build_challenge.py`, `src/stance/evaluation/`, `scripts/significance.py`, `scripts/error_analysis.py`, `scripts/explain.py`, `docs/annotation_guideline.md`, `reports/` |

### Questions every member should be able to answer

| Question | Answer |
|---|---|
| Why build our own training data? | The challenge supplies none. |
| Why macro F1? | Classes are imbalanced, and Against matters as much as Favour. |
| Why pair input? | Stance is toward a specific claim, not toward the topic. |
| Why an ensemble? | Different models make different mistakes, and averaging is more stable than one model. |
| Why is the gold set never used for training? | It is the honest estimate of performance on the hidden test. |
| What is the biggest weakness of v1? | Low Favour recall (0.57), and implicit, negation and sarcasm comments. |
