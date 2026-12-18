PYTHON ?= .venv/bin/python

.PHONY: init run-stad run-sals

init:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

run-stad:
	$(PYTHON) 01-stad/main.py 01-stad/data/var_01.csv --k-max 50 --orders 2 20

run-sals:
	$(PYTHON) 02-sals/main.py 01-stad/data/var_01.csv --top 2 --radius 0.99
