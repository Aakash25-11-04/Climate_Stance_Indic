const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("./apply_theme.js");

const OUT = process.argv[2] || "progress_round2.pptx";

const THEME = {
  name: "Climate Stance",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2B2A", lt1: "FFFFFF", dk2: "0F3D3E", lt2: "EAF2EF",
    accent1: "0F766E", accent2: "E9A23B", accent3: "C2410C",
    accent4: "5B8C5A", accent5: "64748B", accent6: "A7C4BC",
    hlink: "0F766E", folHlink: "5B8C5A",
  },
};
const H = THEME.colors;
const FAV = H.accent1, AGA = H.accent3, NON = H.accent5;

async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
  pres.title = "Indic Climate Stance Detection: Round 2 Progress";
  pres.author = "Aakash Rauniar, Tannu, Ayushi, Kriti";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "Dark title",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6, fontSize: 44, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 0.9, fontSize: 20, color: C.accent6, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Content",
    background: { color: C.background1 },
    margin: [0.5, 0.5, 0.6, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 34, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "Indic Climate Stance Detection  |  Round 2 progress", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
  });
  pres.defineSlideMaster({
    title: "Dark content",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 34, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
  });

  const card = (s, x, y, w, h, fill, name) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, objectName: name });
  const circleIcon = async (s, Comp, x, y, d, bg, fg, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { type: "none" }, objectName: name + " circle" });
    const p = d * 0.25;
    s.addImage({ data: await icon(Comp, fg), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon", altText: name });
  };
  const txt = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 14, valign: "top" }, o));

  // ============ 1. Cover ============
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "Dark title", sectionTitle: "Introduction" });
  s.addText("Indic Climate Stance Detection", { placeholder: "title", align: "left" });
  s.addText("Round 2 progress report: classifying Hindi and Bengali comments as Favour, Against or None", { placeholder: "body" });
  await circleIcon(s, fa.FaGlobeAsia, 0.8, 0.8, 0.95, H.accent2, H.dk2, "Globe");
  txt(s, "Team", { x: 0.8, y: 5.25, w: 6, h: 0.35, fontSize: 14, bold: true, color: C.accent2 });
  txt(s, "Aakash Rauniar  ·  Tannu  ·  Ayushi  ·  Kriti", { x: 0.8, y: 5.6, w: 9, h: 0.45, fontSize: 20, color: C.background1 });
  txt(s, "November 2026", { x: 0.8, y: 6.3, w: 6, h: 0.35, fontSize: 14, color: C.accent6 });
  s.addNotes("Introduce the team and the task: three-way stance detection for Hindi and Bengali social-media comments toward one fixed claim about climate change. This round covers our first full system, v1.");

  // ============ 2. Problem + solution ============
  pres.addSection({ title: "Problem" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Problem" });
  s.addText("Problem statement and proposed solution", { placeholder: "title" });
  // left: problem
  txt(s, "The problem", { x: 0.6, y: 1.35, w: 6, h: 0.4, fontSize: 20, bold: true, color: C.text2, fontFace: "+mj-lt" });
  card(s, 0.6, 1.8, 5.9, 0.8, H.lt2, "Claim card");
  txt(s, [
    { text: "Claim: ", options: { bold: true } },
    { text: "“Climate change and global warming is a serious concern.”", options: { italic: true } },
  ], { x: 0.8, y: 1.85, w: 5.5, h: 0.7, fontSize: 14, valign: "middle" });
  const labels = [
    ["Favour", FAV, "जलवायु परिवर्तन एक गंभीर समस्या है", "climate change is a serious problem"],
    ["Against", AGA, "ग्लोबल वार्मिंग सब झूठ है", "global warming is all a lie"],
    ["None", NON, "कल दिल्ली में बारिश होगी", "it will rain in Delhi tomorrow"],
  ];
  labels.forEach(([lab, col, hi, en], i) => {
    const x = 0.6 + i * 2.0;
    card(s, x, 2.75, 1.9, 1.75, col, lab + " card");
    txt(s, lab, { x: x + 0.15, y: 2.85, w: 1.6, h: 0.4, fontSize: 16, bold: true, color: C.background1 });
    txt(s, hi, { x: x + 0.15, y: 3.25, w: 1.6, h: 0.65, fontSize: 12, color: C.background1, fontFace: "Nirmala UI" });
    txt(s, en, { x: x + 0.15, y: 3.9, w: 1.6, h: 0.5, fontSize: 10, italic: true, color: C.background1 });
  });
  txt(s, "Why it is hard", { x: 0.6, y: 4.7, w: 6, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  const hard = [
    [fa.FaDatabase, "No training data is provided by the challenge"],
    [fa.FaLanguage, "Romanized (Hinglish / Banglish) and code-mixed text"],
    [fa.FaTheaterMasks, "Sarcasm, negation and implicit stance"],
  ];
  for (let i = 0; i < hard.length; i++) {
    const y = 5.15 + i * 0.6;
    await circleIcon(s, hard[i][0], 0.6, y, 0.45, H.lt2, H.accent3, "Hard " + i);
    txt(s, hard[i][1], { x: 1.2, y, w: 5.3, h: 0.45, fontSize: 14, valign: "middle" });
  }
  // right: solution
  card(s, 6.95, 1.35, 5.78, 5.5, H.lt2, "Solution panel");
  txt(s, "Our solution", { x: 7.25, y: 1.5, w: 5, h: 0.4, fontSize: 20, bold: true, color: C.text2, fontFace: "+mj-lt" });
  const steps = [
    ["Build the training data", "Translate public English stance datasets and Bengali news into Hindi and Bengali, filter the translations, add Romanized and code-mixed copies"],
    ["Train three tiers of models", "Rule-based reference points, classical TF-IDF and embedding models, fine-tuned multilingual transformers"],
    ["Combine into an ensemble", "Average the probabilities of the strongest, most diverse models"],
    ["Test honestly", "306 hand-written comments and 1,084 robustness tests, never used for training"],
  ];
  steps.forEach(([h, b], i) => {
    const y = 2.05 + i * 1.18;
    s.addShape(pres.shapes.OVAL, { x: 7.25, y, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Step " + (i + 1) });
    txt(s, String(i + 1), { x: 7.25, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    txt(s, h, { x: 7.95, y: y - 0.02, w: 4.55, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
    txt(s, b, { x: 7.95, y: y + 0.33, w: 4.55, h: 0.75, fontSize: 12, color: C.text1 });
  });
  s.addNotes("The claim is fixed; we decide whether a comment agrees, disagrees, or has no stance. There is no training data and the test comments are noisy social-media text, so our solution is to build training data, train several kinds of models, combine them, and test on data we never train on. The metric is macro F1.");

  // ============ 3. Dataset ============
  pres.addSection({ title: "Dataset" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Dataset" });
  s.addText("Dataset: built from public corpora", { placeholder: "title" });
  const stats = [["19,278", "training rows"], ["1,402", "dev rows (early stopping)"], ["306", "hand-written gold test"], ["1,084", "robustness tests"]];
  stats.forEach(([n, l], i) => {
    const x = 0.6 + i * 3.075;
    card(s, x, 1.35, 2.9, 1.25, i < 2 ? H.lt2 : H.dk2, "Stat " + l);
    txt(s, n, { x: x + 0.2, y: 1.42, w: 2.5, h: 0.7, fontSize: 36, bold: true, fontFace: "+mj-lt", color: i < 2 ? C.accent1 : C.accent2 });
    txt(s, l, { x: x + 0.2, y: 2.12, w: 2.5, h: 0.35, fontSize: 13, color: i < 2 ? C.text1 : C.background1 });
  });
  const hdr = (t) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.dk2 } } });
  s.addTable([
    [hdr("Source"), hdr("Language"), hdr("Rows")],
    ["SemEval-2016 Task 6 (climate)", "English", "564"],
    ["GWSD (Luo et al., 2020)", "English", "2,245"],
    ["ClimateStance (Vaid et al., 2022)", "English", "3,580"],
    ["Dhoroni (Wasi et al., 2024)", "Bengali", "1,461"],
  ], { x: 0.6, y: 2.85, w: 6.0, colW: [3.4, 1.4, 1.2], fontSize: 13, color: H.dk1, border: { type: "solid", pt: 0.75, color: "D5E3DE" }, rowH: 0.38, margin: 0.06, objectName: "Sources table" });
  // pipeline chips
  const chips = ["NLLB-200 translation", "LaBSE quality filter, 93% kept", "Romanize + code-mix copies"];
  chips.forEach((c, i) => {
    const x = 0.6 + i * 2.05;
    card(s, x, 5.05, 1.8, 0.85, H.accent1, "Chip " + i);
    txt(s, c, { x: x + 0.08, y: 5.05, w: 1.64, h: 0.85, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    if (i < 2) txt(s, "›", { x: x + 1.8, y: 5.05, w: 0.25, h: 0.85, fontSize: 24, bold: true, color: C.accent1, align: "center", valign: "middle" });
  });
  txt(s, "Script mix: Devanagari 7,279 · Bengali 7,088 · Romanized 3,449 · mixed 1,462. Each source sentence stays in one split, so there is no leakage.", { x: 0.6, y: 6.1, w: 6.0, h: 0.75, fontSize: 12, color: C.accent5 });
  s.addChart(pres.charts.BAR, [{ name: "Train rows", labels: ["Favour", "Against", "None"], values: [10982, 2225, 6071] }], {
    x: 6.95, y: 2.8, w: 5.78, h: 3.35, barDir: "col", chartColors: [FAV, AGA, NON],
    showTitle: true, title: "Training class distribution", titleFontSize: 14, titleColor: H.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", dataLabelFontSize: 12, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 60, objectName: "Class distribution chart",
  });
  card(s, 6.95, 6.2, 5.78, 0.68, H.lt2, "Imbalance note");
  txt(s, [{ text: "Imbalance: ", options: { bold: true, color: C.accent3 } }, { text: "Against is 12% of training data but 34% of the gold test → weighted and focal loss, macro F1" }],
    { x: 7.1, y: 6.2, w: 5.5, h: 0.68, fontSize: 12, valign: "middle" });
  s.addNotes("Four public sources, chosen because they are labelled for stance toward almost exactly our claim. English text is translated with NLLB-200, kept only if the back-translation is close in meaning, then Romanized and code-mixed copies are added. Favour dominates training; Against is scarce, which we handle with the loss function and the metric.");

  // ============ 4. Methodology ============
  pres.addSection({ title: "Methodology" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Methodology" });
  s.addText("Current methodology", { placeholder: "title" });
  const flow = [[fa.FaDatabase, "Build data"], [fa.FaBroom, "Preprocess"], [fa.FaCogs, "Train 3 tiers"], [fa.FaLayerGroup, "Ensemble"], [fa.FaClipboardCheck, "Evaluate"]];
  for (let i = 0; i < flow.length; i++) {
    const x = 0.6 + i * 2.48;
    card(s, x, 1.35, 2.1, 0.85, i === 3 ? H.dk2 : H.lt2, "Flow " + flow[i][1]);
    s.addImage({ data: await icon(flow[i][0], i === 3 ? H.accent2 : H.accent1), x: x + 0.18, y: 1.55, w: 0.45, h: 0.45, objectName: "Flow icon " + i, altText: flow[i][1] });
    txt(s, flow[i][1], { x: x + 0.75, y: 1.35, w: 1.3, h: 0.85, fontSize: 15, bold: true, color: i === 3 ? C.background1 : C.text2, valign: "middle" });
    if (i < flow.length - 1) txt(s, "›", { x: x + 2.1, y: 1.35, w: 0.38, h: 0.85, fontSize: 28, bold: true, color: C.accent1, align: "center", valign: "middle" });
  }
  const tiers = [
    ["Tier 1 · Reference points", "Majority class, random guess, hand-built lexicon with negation rules", "the floor"],
    ["Tier 2 · Classical", "TF-IDF (word + character n-grams) with Naive Bayes, LR, SVM; BGE-M3, LaBSE, E5 embeddings with LR", "fast, strong baselines"],
    ["Tier 3 · Transformers", "MuRIL, XLM-R, IndicBERT v2, mBERT, mDeBERTa, fine-tuned on our data", "best accuracy"],
  ];
  tiers.forEach(([h, b, tag], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 2.5, 3.9, 1.8, H.lt2, h);
    txt(s, h, { x: x + 0.2, y: 2.62, w: 3.5, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
    txt(s, b, { x: x + 0.2, y: 3.05, w: 3.5, h: 1.15, fontSize: 13 });
    txt(s, tag, { x: x + 0.2, y: 3.92, w: 3.5, h: 0.3, fontSize: 12, italic: true, color: C.accent1 });
  });
  txt(s, "Key design choices", { x: 0.6, y: 4.65, w: 6, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  const choices = [
    [fa.FaLink, "Claim-aware input", "[claim] [SEP] [comment], so the model judges stance toward the claim"],
    [fa.FaBalanceScale, "Imbalance-aware loss", "weighted cross-entropy and focal loss"],
    [fa.FaMicrochip, "Fits a 4 GB GPU", "frozen word embeddings, fp16, gradient accumulation"],
    [fa.FaLayerGroup, "Ensemble v1", "2 × MuRIL + TF‑IDF NB + BGE‑M3, averaged probabilities"],
  ];
  for (let i = 0; i < choices.length; i++) {
    const x = 0.6 + i * 3.075;
    await circleIcon(s, choices[i][0], x, 5.15, 0.55, H.accent1, H.lt1, "Choice " + i);
    txt(s, choices[i][1], { x: x + 0.7, y: 5.13, w: 2.25, h: 0.35, fontSize: 14, bold: true, color: C.text2 });
    txt(s, choices[i][2], { x: x + 0.7, y: 5.5, w: 2.25, h: 1.1, fontSize: 12 });
  }
  s.addNotes("Pipeline: build data, normalise text without removing negation words, train three tiers of models, combine the best into an ensemble, evaluate on the hand-written gold set and challenge suite. The pair input shows the model the claim together with the comment.");

  // ============ 5. Results ============
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Results on the gold test set", { placeholder: "title" });
  const models = [["Majority class", 0.176], ["Random", 0.334], ["Zero-shot NLI", 0.413], ["Lexicon", 0.575], ["mBERT", 0.642], ["BGE-M3 + LR", 0.719],
    ["TF-IDF + NB (baseline)", 0.732], ["Ensemble v1", 0.766], ["IndicBERT v2", 0.774], ["XLM-R", 0.776], ["MuRIL", 0.783]];
  s.addChart(pres.charts.BAR, [{ name: "Gold macro F1", labels: models.map(m => m[0]), values: models.map(m => m[1]) }], {
    x: 0.6, y: 1.3, w: 7.4, h: 5.6, barDir: "bar",
    chartColors: models.map(m => m[0] === "Ensemble v1" ? H.accent2 : m[0].startsWith("TF-IDF") ? H.accent5 : H.accent1),
    showTitle: true, title: "Gold macro F1 by model (306 comments)", titleFontSize: 14, titleColor: H.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.9,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 45, objectName: "Gold F1 chart",
  });
  const call = [
    ["0.766", "Ensemble v1 gold macro F1", "Hindi 0.800 · Bengali 0.732", H.dk2, C.accent2, C.background1],
    ["+0.034", "over the TF-IDF baseline (0.732)", "the best classical model", H.lt2, C.accent1, C.text1],
    ["0.209", "challenge-suite failure rate", "lowest of all models (baseline 0.287)", H.lt2, C.accent1, C.text1],
  ];
  call.forEach(([n, l, sub, bg, nc, tc], i) => {
    const y = 1.35 + i * 1.5;
    card(s, 8.35, y, 4.38, 1.35, bg, "Callout " + l);
    txt(s, n, { x: 8.55, y: y + 0.12, w: 1.75, h: 1.1, fontSize: 36, bold: true, fontFace: "+mj-lt", color: nc, valign: "middle" });
    txt(s, l, { x: 10.3, y: y + 0.2, w: 2.3, h: 0.6, fontSize: 14, bold: true, color: tc });
    txt(s, sub, { x: 10.3, y: y + 0.8, w: 2.3, h: 0.45, fontSize: 11, color: tc });
  });
  txt(s, [{ text: "Why the ensemble: ", options: { bold: true, color: C.text2 } },
    { text: "single transformers score slightly higher once, but they are unstable. MuRIL averaged 0.718 ± 0.099 over 3 seeds. The ensemble is steady and the most robust." }],
    { x: 8.35, y: 5.9, w: 4.38, h: 1.0, fontSize: 12 });
  s.addNotes("All scores are macro F1 on the 306 hand-written gold comments, which were never used for training. The ensemble beats the strongest classical baseline and has the lowest failure rate on the robustness suite. Single transformers peak slightly higher, but vary a lot between random seeds.");

  // ============ 6. Analysis ============
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Performance analysis: where v1 struggles", { placeholder: "title" });
  const phen = [["Implicit", 0.43], ["Negation", 0.68], ["Different target", 0.69], ["Sarcasm", 0.70], ["Romanized", 0.72], ["Neutral topic", 0.77],
    ["Emoji", 0.81], ["Typos", 0.81], ["Short", 0.83], ["Explicit", 0.87], ["Long", 0.88], ["Code-mixed", 0.91], ["Conspiracy", 0.93], ["Off-topic", 1.0]].reverse();
  s.addChart(pres.charts.BAR, [{ name: "Accuracy", labels: phen.map(p => p[0]), values: phen.map(p => p[1]) }], {
    x: 0.6, y: 1.3, w: 6.2, h: 5.6, barDir: "bar", chartColors: phen.map(p => (p[1] < 0.75 ? H.accent3 : H.accent1)),
    showTitle: true, title: "Gold accuracy by phenomenon", titleFontSize: 14, titleColor: H.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.12,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 40, objectName: "Phenomenon chart",
  });
  const tb = { fontSize: 13, color: H.dk1, border: { type: "solid", pt: 0.75, color: "D5E3DE" }, rowH: 0.36, margin: 0.06, align: "center" };
  txt(s, "Per class", { x: 7.2, y: 1.35, w: 5.5, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  s.addTable([
    [hdr("Class"), hdr("Precision"), hdr("Recall"), hdr("F1")],
    ["Favour", "0.84", { text: "0.57", options: { bold: true, color: H.accent3 } }, "0.68"],
    ["Against", "0.80", "0.90", "0.85"],
    ["None", "0.70", "0.86", "0.77"],
  ], Object.assign({ x: 7.2, y: 1.75, w: 5.53, colW: [1.6, 1.31, 1.31, 1.31], objectName: "Per-class table" }, tb));
  txt(s, "Confusion matrix (rows = true label)", { x: 7.2, y: 3.4, w: 5.5, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  const hot = (t) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.accent3 } } });
  s.addTable([
    [hdr("True \\ Pred"), hdr("Favour"), hdr("Against"), hdr("None")],
    ["Favour", "63", hot("21"), hot("26")],
    ["Against", "2", "94", "8"],
    ["None", "10", "3", "79"],
  ], Object.assign({ x: 7.2, y: 3.8, w: 5.53, colW: [1.6, 1.31, 1.31, 1.31], objectName: "Confusion table" }, tb));
  card(s, 7.2, 5.45, 5.53, 1.3, H.lt2, "Insight card");
  txt(s, [
    { text: "Main weakness: Favour recall. ", options: { bold: true, color: C.accent3, breakLine: true } },
    { text: "47 of 110 Favour comments are missed, mostly implicit or negated concern. Bengali (0.732) also trails Hindi (0.800). Hardest robustness tests: implicit 57% and sarcasm 40% failure." },
  ], { x: 7.4, y: 5.55, w: 5.15, h: 1.25, fontSize: 12 });
  s.addNotes("Explicit, off-topic and code-mixed comments are handled well. Implicit concern, negation, comments aimed at a different target, sarcasm and Romanized text are the weak spots. The confusion matrix shows the main error: Favour comments predicted as None or Against.");

  // ============ 7. Future work ============
  pres.addSection({ title: "Future work" });
  s = pres.addSlide({ masterName: "Dark content", sectionTitle: "Future work" });
  s.addText("Future work before the final evaluation", { placeholder: "title" });
  const fw = [
    [fa.FaBullseye, "Targeted training data", "Contrast examples for implicit, negation, quoted denial, sarcasm and different-target comments"],
    [fa.FaClipboardList, "Hand-written validation set", "Select models on it, so no decision depends on the test set"],
    [fa.FaSyncAlt, "Stable training", "Detect and restart collapsed runs; train more MuRIL and XLM-R variants for a stronger ensemble"],
    [fa.FaBalanceScale, "Favour recall and Bengali", "Raise Favour recall above 0.57 and close the Hindi–Bengali gap"],
    [fa.FaShieldAlt, "Robustness", "Handle elongated words, appended emoji and Romanized text better"],
    [fa.FaRocket, "Efficiency and release", "Prune or distil the ensemble, then publish on GitHub and Hugging Face"],
  ];
  for (let i = 0; i < fw.length; i++) {
    const x = 0.6 + (i % 3) * 4.1, y = 1.5 + Math.floor(i / 3) * 2.75;
    card(s, x, y, 3.9, 2.5, "174A4B", "Future " + fw[i][1]);
    await circleIcon(s, fw[i][0], x + 0.25, y + 0.25, 0.65, H.accent2, H.dk2, "Future icon " + i);
    txt(s, fw[i][1], { x: x + 0.25, y: y + 1.05, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: C.background1 });
    txt(s, fw[i][2], { x: x + 0.25, y: y + 1.45, w: 3.4, h: 0.95, fontSize: 13, color: C.accent6 });
  }
  s.addNotes("Each item targets a weakness from the previous slide. The plan is to add targeted training data, select models on a separate hand-written validation set, stabilise training, and then publish the improved model.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
