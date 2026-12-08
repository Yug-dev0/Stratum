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


def test_cli_adaptive_and_export_jsonl_roundtrip(tmp_path):
    from ai_governance_env.analyzer import analyze_jsonl_lines

    out_file = tmp_path / "cli_trace.jsonl"
    rc = main([
        "--difficulty", "easy",
        "--policy", "adaptive",
        "--episodes", "2",
        "--steps", "10",
        "--export-jsonl", str(out_file),
        "--json",
    ])
    assert rc == 0
    assert out_file.exists()
    rep = analyze_jsonl_lines(out_file.read_text(encoding="utf-8").splitlines(), out_file.name)
    assert rep["summary"]["parsed_steps"] == 20
    assert rep["summary"]["episodes"] == 2
    assert rep["summary"]["algos"] == ["adaptive"]
