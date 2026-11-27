# VoiceFind report (LaTeX)

`main.tex` follows the course format: Title, Abstract, Introduction, Literature Review,
Objective, Proposed Model, Methodology, Experimentation and Results, Conclusions and
Limitations, References (in the required author–year format).

## Compile

No LaTeX is installed on this machine. Either:

- **Overleaf (easiest):** zip this `report/` folder, upload it as a new project, set
  `main.tex` as the main file, and compile with pdfLaTeX.
- **Locally:** install MiKTeX or TeX Live, then run `latexmk -pdf main.tex` (or `pdflatex main.tex`
  twice, so the cross-references resolve) inside `report/`.

## Where the numbers come from

Nothing in the results section is typed by hand. `generated/` is written by:

```bash
# final scored run -> report/generated (macros \RunQueries, \TypedRerankNdcg, ...)
python -m eval.figures results/experiment/<run> --out report/generated
# pilot (already generated) -> report/generated-pilot (macros \PilotRunQueries, ...)
python -m eval.figures results/synthetic/20261121T091344Z --out report/generated-pilot --label pilot --prefix Pilot
```

Until `report/generated/` exists, the main-experiment tables and figures print as red
`[TODO: Final run not yet available]` markers instead of breaking compilation.

It recomputes every metric from the run's saved rankings and qrels, refuses to continue if
they disagree with the saved run, and writes:

| File | Content |
|---|---|
| `generated/tables/primary.tex` | nDCG@10, MRR, Recall@{1,5,10} |
| `generated/tables/supplementary.tex` | Precision@k, F1@k, Success@k (the course's "accuracy") |
| `generated/tables/ci.tex` | means with 95% bootstrap confidence intervals |
| `generated/tables/delta.tex` | paired spoken-minus-typed differences (only when a spoken run exists) |
| `generated/figures/*.pdf` | bar charts; WER-vs-loss scatter (only when a spoken run exists) |
| `generated/macros.tex` | `\RunQueries`, `\RunCommit`, `\TypedRerankNdcg`, … used in the prose |

The current `generated/` content is the **pilot** run (60 synthetic, filename-derived, typed
queries), and every caption says so. It is not the experiment.

## What is still missing

Red `[TODO: …]` markers in the PDF show each one.

1. Your names, course and date on the title page.
2. **The real dataset (M16):** queries, recordings, reference transcripts, blind judgments.
   Then run the ablation with both query sources and regenerate `generated/` without `--label`.
3. Results discussion, the comparison with existing work, the abstract's headline numbers and
   the conclusions, all written from the final measured numbers.
4. Hardware details in the experimental setup.
5. Read at least the abstract of each cited paper. The reference details (authors, venue,
   pages) were checked, but you must be able to defend every citation.
