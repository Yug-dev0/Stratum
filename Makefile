PYTHON ?= .venv/bin/python
PORT ?= 8088
DIFFICULTY ?= easy
POLICY ?= balanced

.PHONY: run gradio test eval cli debug leaderboard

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

debug:
	$(PYTHON) -m ai_governance_env.debug_rollout --difficulty $(DIFFICULTY) --seed 42

leaderboard:
	$(PYTHON) -c "from pathlib import Path; from ai_governance_env.analyzer import analyze_jsonl_lines; [print(f'{p.name}: Grade {analyze_jsonl_lines(p.read_text().splitlines(), p.name)[\"summary\"][\"health_grade\"]} | reward={analyze_jsonl_lines(p.read_text().splitlines(), p.name)[\"summary\"][\"mean_episode_reward\"]:.2f}') for p in sorted(Path('results/step_logs').glob('*.jsonl'))]"
