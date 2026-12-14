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
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
