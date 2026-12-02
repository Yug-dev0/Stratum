PYTHON ?= .venv/bin/python
PORT ?= 8088
DIFFICULTY ?= easy
POLICY ?= balanced

.PHONY: run gradio test eval cli

run:
	$(PYTHON) server.py --port $(PORT)

gradio:
	$(PYTHON) app.py

test:
	$(PYTHON) -m pytest

eval:
	$(PYTHON) eval_baselines.py --difficulty $(DIFFICULTY) --episodes 5 --json

cli:
	$(PYTHON) -m ai_governance_env.cli --difficulty $(DIFFICULTY) --policy $(POLICY) --episodes 3 --json
