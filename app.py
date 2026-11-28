
#!/usr/bin/env python
"""Gradio demo: stance of a Hindi / Bengali comment toward
"Climate change and global warming is a serious concern."

    python app.py                      # local, uses models/final (falls back to models/efficient)
    STANCE_MODEL_REPO=<user>/indic-climate-stance python app.py   # load weights from the Hub (Space)

Shows the predicted stance, class probabilities and highlighted influential tokens
(Integrated Gradients for the transformer, LIME as fallback / for non-transformer models).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from stance.utils import LABELS  # noqa: E402

CLAIM = "Climate change and global warming is a serious concern."
EXAMPLES = [
    ["जलवायु परिवर्तन एक गंभीर समस्या है, हमें अभी कदम उठाने चाहिए।"],
    ["ग्लोबल वार्मिंग सब झूठ है भाई, पैसा कमाने का धंधा है"],
    ["কাল ঢাকায় হালকা বৃষ্টি হবে বলে আবহাওয়া অফিস জানিয়েছে।"],
    ["হ্যাঁ হ্যাঁ, পৃথিবী গরম হচ্ছে, তাই ডিসেম্বরে এত ঠান্ডা 🙄"],
    ["climate change real hai yaar, delhi me april me hi 45 degree ho gaya"],
    ["ये कहना गलत है कि जलवायु परिवर्तन एक झूठ है।"],
]


def _load_model():
    from predict import FinalModel

    repo = os.environ.get("STANCE_MODEL_REPO")
    if repo:  # e.g. on a new computer: set STANCE_MODEL_REPO=Aakash25-11-04/Climate_Stance_Indic
        fm = FinalModel("final", device="auto", hub=repo)
        return fm, fm.spec["type"]

    for kind in ("final", "efficient"):
        try:
            fm = FinalModel(kind, device="auto")
            return fm, fm.spec["type"]
        except Exception as e:  # noqa: BLE001
            print(f"[app] could not load models/{kind}: {e}")
    raise SystemExit("No model found. Run run_all.ps1 (or scripts/build_final.py) first.")


MODEL, MODEL_TYPE = _load_model()


def _inner_transformer():
    m = getattr(MODEL, "model", MODEL)
    return m if hasattr(m, "tok") and hasattr(m, "model") else None


def classify(text: str, language: str, explain: str):
    from predict import guess_language

    text = (text or "").strip()
    if not text:
        return {l: 1 / 3 for l in LABELS}, "<i>Enter a comment.</i>", ""
    lang = language if language in ("hi", "bn") else guess_language(text)
    probs = np.asarray(MODEL.predict_proba([text], [lang]))[0]
    pred = LABELS[int(probs.argmax())]
    probs_d = {l: float(p) for l, p in zip(LABELS, probs)}
    html_out = ""
    if explain == "None":
        info = f"language: **{lang}** &nbsp;|&nbsp; model type: **{MODEL_TYPE}** &nbsp;|&nbsp; prediction: **{pred}**"
        return probs_d, html_out, info
    try:
        from stance.explainability import integrated_gradients, lime_explanation, render_html

        tm = _inner_transformer()
        if explain == "Integrated Gradients" and tm is not None:
            expl = integrated_gradients(tm, text, lang)
        else:
            expl = lime_explanation(MODEL, text, lang, num_samples=200)
        html_out = render_html(expl, title="Token influence:")
    except Exception as e:  # noqa: BLE001
        html_out = f"<i>explanation unavailable: {e}</i>"
    info = f"language: **{lang}** &nbsp;|&nbsp; model type: **{MODEL_TYPE}** &nbsp;|&nbsp; prediction: **{pred}**"
    return probs_d, html_out, info


def classify_csv(file, batch_size: int = 32):
    """Batch prediction: CSV with an Id (or id) column and a text column -> CSV with Id,label in the same order."""
    import tempfile

    import pandas as pd

    from predict import guess_language

    if file is None:
        raise gr.Error("Upload a CSV file first.")
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    id_col = next((c for c in df.columns if c.strip().lower() == "id"), None)
    text_col = next((c for c in df.columns if c.strip().lower() in ("text", "comment", "comments", "sentence")), None)
    if id_col is None or text_col is None:
        raise gr.Error(f"The CSV needs an Id column and a text column; found {list(df.columns)}")
    texts = [t if t.strip() else "." for t in df[text_col].tolist()]
    langs = [guess_language(t) for t in texts]
    labels = []
    for b in range(0, len(texts), batch_size):
        p = np.asarray(MODEL.predict_proba(texts[b:b + batch_size], langs[b:b + batch_size]))
        labels += [LABELS[i] for i in p.argmax(1)]
    out = pd.DataFrame({id_col: df[id_col], "label": labels})
    stem = Path(path).stem
    dest = Path(tempfile.mkdtemp()) / f"predictions_{stem}.csv"
    out.to_csv(dest, index=False, encoding="utf-8")
    return str(dest), out.head(20)


with gr.Blocks(title="Indic Climate Stance") as demo:
    gr.Markdown(f"## Indic Climate Stance Detection\nStance of a Hindi / Bengali (native, Romanized or code-mixed) comment toward the claim: **\"{CLAIM}\"**")
    with gr.Tab("Single comment"):
      with gr.Row():
        with gr.Column(scale=3):
            txt = gr.Textbox(label="Comment", lines=4, placeholder="जलवायु परिवर्तन ... / জলবায়ু পরিবর্তন ... / climate change ...")
            with gr.Row():
                lang = gr.Radio(["auto", "hi", "bn"], value="auto", label="Language")
                expl = gr.Radio(["None", "Integrated Gradients", "LIME"], value="None", label="Explanation (slow on CPU)")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column(scale=2):
            out_label = gr.Label(label="Stance probabilities", num_top_classes=3)
            info = gr.Markdown()
      out_html = gr.HTML(label="Influential tokens")
      gr.Examples(EXAMPLES, inputs=[txt])
      btn.click(classify, inputs=[txt, lang, expl], outputs=[out_label, out_html, info], api_name="classify")
      txt.submit(classify, inputs=[txt, lang, expl], outputs=[out_label, out_html, info], api_name=False)
    with gr.Tab("CSV file (batch)"):
        gr.Markdown("Upload a CSV with an **Id** column and a **text** column. You get back a CSV with **Id,label** "
                    "in the same order as the input.")
        csv_in = gr.File(label="Input CSV", file_types=[".csv"])
        csv_btn = gr.Button("Predict all rows", variant="primary")
        csv_out = gr.File(label="Predictions (Id,label)")
        csv_preview = gr.Dataframe(label="First 20 predictions")
        csv_btn.click(classify_csv, inputs=[csv_in], outputs=[csv_out, csv_preview], api_name="classify_csv")
    gr.Markdown("Labels: **Favour** = agrees the claim / supports action; **Against** = denies or minimises; "
                "**None** = neutral, unrelated or no clear stance. See the model card for limitations.")

if __name__ == "__main__":
    # GRADIO_SHARE=1 prints a temporary public link (needed in Google Colab)
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                share=os.environ.get("GRADIO_SHARE", "0") == "1")
