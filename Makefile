.PHONY: help venv install freeze

help:
	@echo "Targets:"
	@echo "  make venv      Create .venv"
	@echo "  make install   Install requirements into .venv"
	@echo "  make freeze    Write outputs/pip-freeze.txt"

venv:
	python -m venv .venv

install:
	. .venv/bin/activate && pip install -r requirements.txt

freeze:
	mkdir -p outputs && . .venv/bin/activate && pip freeze > outputs/pip-freeze.txt

