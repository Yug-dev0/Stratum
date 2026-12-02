import json

from ai_governance_env.cli import main, run_episodes


def test_cli_run_episodes_returns_stats():
    stats = run_episodes(difficulty="easy", policies=["no_op", "balanced"], episodes=2, seed=42)
    assert set(stats.keys()) == {"no_op", "balanced"}
    for entry in stats.values():
        assert entry["mean_steps"] == 100.0
        assert entry["min_reward"] <= entry["mean_reward"] <= entry["max_reward"]


def test_cli_main_json_output(capsys):
    rc = main(["--difficulty", "easy", "--policy", "balanced", "--episodes", "1", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["difficulty"] == "easy"
    assert "balanced" in payload["results"]
