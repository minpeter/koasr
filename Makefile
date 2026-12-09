.PHONY: pdf figures arxiv clean

PAPER_DIR := paper
PDF_OUT   := $(PAPER_DIR)/KoASR_Nano_450M_arXiv_Draft.pdf
TAR_OUT   := $(PAPER_DIR)/koasr_nano_450m_arxiv_source.tar.gz

figures:
	python3 $(PAPER_DIR)/scripts/make_figures.py

pdf:
	cd $(PAPER_DIR) && \
	  pdflatex -interaction=nonstopmode main.tex && \
	  bibtex main && \
	  pdflatex -interaction=nonstopmode main.tex && \
	  pdflatex -interaction=nonstopmode main.tex && \
	  cp main.pdf KoASR_Nano_450M_arXiv_Draft.pdf

arxiv: pdf
	cd $(PAPER_DIR) && \
	  tar -czf koasr_nano_450m_arxiv_source.tar.gz \
	    main.tex main.bbl references.bib \
	    figures/fig1_pipeline.pdf \
	    figures/fig2_sub1b_benchmark.pdf \
	    figures/fig3_zero_regression_delta.pdf

clean:
	rm -f $(PAPER_DIR)/*.aux $(PAPER_DIR)/*.log $(PAPER_DIR)/*.out $(PAPER_DIR)/*.blg $(PAPER_DIR)/main.pdf
	rm -rf $(PAPER_DIR)/pages
