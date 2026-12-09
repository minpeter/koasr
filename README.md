# KoASR

**100% Commercial-Safe (`Apache-2.0`) Korean & Korean–English Code-Switching Speech Recognition** — Technical Report, reproducible figures, evaluation artifacts, and arXiv submission bundle for [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m).

## Repository Layout

```text
koasr/
├── Makefile
├── README.md
└── paper/
    ├── main.tex                              # arXiv Technical Report LaTeX source
    ├── main.bbl                              # Pre-built bibliography for arXiv AutoTeX
    ├── references.bib                        # 18 verified BibTeX references
    ├── KoASR_Nano_450M_arXiv_Draft.pdf       # Compiled 12-page arXiv preprint draft
    ├── koasr_nano_450m_arxiv_source.tar.gz   # Clean arXiv AutoTeX submission tarball
    ├── figures/                              # Publication-grade vector figures (.pdf + .png)
    ├── scripts/make_figures.py               # Reproducible Matplotlib figure generator
    └── ref/                                  # Verified ground-truth facts, config, eval JSON
```

## Quick Commands

```bash
# Rebuild the 12-page PDF from paper/main.tex
make pdf

# Regenerate vector figures from paper/ref/eval_report.json
make figures

# Rebuild clean arXiv AutoTeX upload bundle (.tar.gz)
make arxiv

# Clean temporary LaTeX build artifacts
make clean
```

## Model & Suite Links

- **Model Weights (`Apache-2.0`)**: [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m)
- **Commercial-Safe Suite**: [KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite)
