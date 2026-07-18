# Operator - build and reproduce
#
# The bare `python` alias on the dev host is the broken Windows Store shim, so pass
# the real interpreter, e.g.
#   make quick PYTHON=C:/Users/sehaj/anaconda3/python.exe
# On Colab or Linux plain `python` works.

PYTHON ?= python
SEEDS  ?= 0 1 2 3 4
export KMP_DUPLICATE_LIB_OK = TRUE

.PHONY: quick full figures paper clean

## quick: smoke-test every path in a few minutes from a clean clone
quick:
	$(PYTHON) tests/test_plant.py
	$(PYTHON) tests/test_graph.py
	$(PYTHON) experiments/plant_validation.py
	$(PYTHON) src/train.py --seed 0 --steps 800

## full: the reported numbers, every study across seeds
full:
	$(PYTHON) experiments/plant_validation.py
	$(PYTHON) experiments/baseline_across_aging.py
	for s in $(SEEDS); do $(PYTHON) src/train.py --seed $$s ; done
	$(PYTHON) experiments/operator_certify.py
	$(PYTHON) experiments/operator_across_aging.py
	$(PYTHON) experiments/boundary.py

## figures: regenerate every figure from results/*.json
figures:
	$(PYTHON) experiments/make_figures.py

## paper: compile the whitepaper PDF from those figures
paper: figures
	cd paper && latexmk -pdf main.tex

clean:
	cd paper && latexmk -C
