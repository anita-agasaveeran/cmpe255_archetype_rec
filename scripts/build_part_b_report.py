"""Build Part B's full report, as Markdown and PDF, from its two report sections.

    python scripts/build_part_b_report.py

Sources (edit these, not the outputs):
    docs/report/methods.md             Methods: models, loss, augmentation, tuning
    docs/report/experiments_part_b.md  Experiments and results

Outputs:
    docs/report/part_b_report.md       one document: summary, Methods, Experiments, references
    docs/report/part_b_report.pdf      the same, printed with headless Chrome

The sections were written for the team report, so notes meant for teammates are left out of
the combined document: each file's preface, and the "Figure:" suggestions for Part C.
Needs the `markdown` package and Google Chrome (or set CHROME to another Chromium binary).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report"
OUT_MD = REPORT / "part_b_report.md"
OUT_PDF = REPORT / "part_b_report.pdf"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

FRONT = """# ArchetypeRec, Part B: Modeling and Experiments

**CMPE 255 Data Mining, Fall 2026.** Anita Agasaveeran (Part B: modeling and experiments).
Built {built} from `docs/report/methods.md` and `docs/report/experiments_part_b.md` by
`scripts/build_part_b_report.py`; edit those files, not this one.

## Summary

ArchetypeRec recommends Steam games with LightGCN, a graph model that learns a vector for
every player and game, and describes each player as a mix of a few archetypes found by
archetypal analysis. Part B covers the models, the experiments that justify each design
choice, hyperparameter tuning, and what the player vectors make possible.

- **Model comparison (full data, 56,391 players, 4,800 games, 3 seeds).** Tuned LightGCN
  reaches 0.330 test nDCG@20, ahead of item-kNN (0.290), PureSVD (0.276) and popularity
  (0.250) in every seed. EASE, a closed-form item-item model, is more accurate (0.354) but
  has no player vectors, so LightGCN is the served model.
- **Ablations.** Graph propagation is what makes LightGCN work: without it (0 layers, plain
  matrix factorization) nDCG@20 falls by 0.044. NGCF-style weight matrices and
  non-linearities, popularity-weighted negatives and BCE loss all hurt.
- **Tuning.** 60 Optuna trials on validation; L2 regularization and learning rate explain
  most of the variation. Tuning adds 0.011 nDCG@20 and lowers catalogue coverage from 53% to
  36%.
- **Beyond accuracy.** New visitors get a vector from three games (0.384 nDCG@20, ahead of
  popularity and EASE); every recommendation's score splits exactly by archetype; and
  diversity re-ranking raises coverage from 36% to 43% at no measurable accuracy cost.

## Contents

1. Methods
2. Experiments and results
3. References
"""

EXPERIMENTS_INTRO = """All numbers in this part are test metrics on the dev sample (4,228 players, 1,639 games)
over 3 seeds, unless marked otherwise. Δ is the paired difference from the reference model,
computed seed by seed on identical splits (mean ± std over seeds). Sections 2.10 to 2.12 are on
the full data. Each subsection states the takeaway, the numbers behind it, and the file they
come from under `results/`.
"""


def body(path: Path) -> str:
    """The file from its first '## ' heading on, without teammate notes."""
    text = path.read_text()
    text = text[text.index("\n## ") + 1:]
    out, skipping = [], False
    for line in text.splitlines():
        if re.match(r"- \*\*Figures?\b", line):
            skipping = True
            continue
        if skipping and (line.startswith(" ") or line.startswith("\t")):
            continue
        skipping = False
        if line.strip() == "---":
            continue
        out.append(line)
    return "\n".join(out).strip() + "\n"


def demote(text: str) -> str:
    return re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", text, flags=re.M)


def build_markdown() -> str:
    methods = body(REPORT / "methods.md")
    methods, refs = methods.split("## References", 1)
    experiments = body(REPORT / "experiments_part_b.md")
    # Number the experiments 2.1, 2.2, ... and keep their cross-references in step.
    experiments = re.sub(r"^## (\d+)\. ", r"## 2.\1 ", experiments, flags=re.M)
    experiments = re.sub(r"\bsection (\d+)\b", r"section 2.\1", experiments)
    parts = [
        FRONT.format(built=date.today().isoformat()),
        "## 1. Methods\n",
        demote(methods.strip()) + "\n",
        "## 2. Experiments and results\n",
        EXPERIMENTS_INTRO,
        demote(experiments.strip()) + "\n",
        "## 3. References\n" + refs.rstrip() + "\n",
    ]
    return "\n".join(parts)


CSS = """
@page { size: Letter; margin: 0.85in 0.8in; }
body { font-family: "Charter", "Georgia", serif; font-size: 10.5pt; line-height: 1.45;
       color: #1b2838; }
h1 { font-size: 21pt; margin: 0 0 6pt; }
h2 { font-size: 15pt; margin: 20pt 0 6pt; border-bottom: 1px solid #c9d1d9; padding-bottom: 3pt;
     break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; break-after: avoid; }
h1, h2, h3 { font-family: "Helvetica Neue", "Arial", sans-serif; color: #1b2838; }
h2.part { break-before: page; }
p, li { orphans: 3; widows: 3; }
p:has(> strong:only-child) { break-after: avoid; }
ul, ol { padding-left: 18pt; }
li { margin: 2pt 0; }
code { font-family: "Menlo", monospace; font-size: 8.6pt; background: #f1f3f5;
       padding: 0 2pt; border-radius: 2pt; overflow-wrap: anywhere; }
pre { background: #f1f3f5; padding: 6pt; font-size: 8.4pt; white-space: pre-wrap; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 8.8pt; width: 100%;
        break-inside: avoid; }
th, td { border: 1px solid #c9d1d9; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #eef1f4; }
tr:nth-child(even) td { background: #fafbfc; }
"""


def build_pdf(md_text: str) -> None:
    html = markdown.markdown(md_text, extensions=["tables", "sane_lists"])
    # Start Methods, Experiments and References on new pages.
    html = re.sub(r"<h2>(\d\. )", r'<h2 class="part">\1', html)
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head>" \
           f"<body>{html}</body></html>"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "part_b_report.html"
        src.write_text(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp}/profile", f"--print-to-pdf={OUT_PDF}", src.as_uri()],
                       check=True, capture_output=True, timeout=180)


def main() -> None:
    md_text = build_markdown()
    OUT_MD.write_text(md_text)
    print(f"wrote {OUT_MD.relative_to(ROOT)}")
    if "--no-pdf" not in sys.argv:
        build_pdf(md_text)
        print(f"wrote {OUT_PDF.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
