PYTHON ?= python3
INSTANCE ?= instances/urban_n15.json
ALGO ?= all

.PHONY: run instances experiments test clean

run:
	$(PYTHON) run.py --instance $(INSTANCE) --algo $(ALGO)

instances:
	$(PYTHON) scripts/generate_instances.py

experiments:
	$(PYTHON) experiments/run_experiments.py
	$(PYTHON) experiments/measure_memory.py
	$(PYTHON) experiments/analyze.py

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -rf results/raw.json results/memory.json results/summary.csv results/summary.json
	rm -rf results/figures/*.png
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
