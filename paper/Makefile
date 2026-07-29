# Build the OPERATOR paper. Requires a TeX distribution with IEEEtran.
main.pdf: main.tex refs.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C
	rm -f *.aux *.bbl *.blg *.log *.out *.fls *.fdb_latexmk

.PHONY: clean
