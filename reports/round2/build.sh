#!/usr/bin/env bash
# Build the two Round-2 PDFs (needs pandoc and Microsoft Edge). Run from the repo root.
set -e
D=reports/round2
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
pandoc $D/evaluation_guide.md -f markdown-implicit_figures -s --toc --toc-depth=2 --embed-resources \
  --css reports/explainer_fig/style.css \
  --metadata title="Indic Climate Stance Detection: Round 2 Evaluation" \
  --metadata subtitle="Dataset, methodology, implementation, repository and contributions" \
  --metadata author="Team: Aakash Rauniar, Tannu, Ayushi, Kriti" --metadata date="November 2026" -o $D/evaluation_guide.html
pandoc $D/progress_report.md -s --embed-resources --css $D/compact.css \
  --metadata title="Indic Climate Stance Detection: Progress Report (Round 2)" \
  --metadata subtitle="Stance toward \"Climate change and global warming is a serious concern\" in Hindi and Bengali" \
  --metadata author="Team: Aakash Rauniar, Tannu, Ayushi, Kriti" --metadata date="November 2026" -o $D/progress_report.html
for f in evaluation_guide progress_report; do
  "$EDGE" --headless=new --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$(cygpath -w "$PWD/$D/$f.pdf")" "file:///$(cygpath -m "$PWD/$D/$f.html")"
done
