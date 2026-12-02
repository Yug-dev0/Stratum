import csv
import pytest

import logging_utils


def test_yaml_and_json_helpers(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    logging_utils._write_yaml(cfg_path, {"algo": "ppo", "nested": {"lr": 0.0003, "active": True}, "tags": ["easy", "seed:42"]})
    text = cfg_path.read_text(encoding="utf-8")
    assert "algo: ppo" in text
    assert "active: true" in text
    assert '"seed:42"' in text


def test_create_run_dir_and_run_info_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_utils, "RUNS_ROOT", tmp_path / "runs")
    run_dir = logging_utils.create_run_dir("ppo", "easy", 42)
    assert (run_dir / "checkpoints" / "best").is_dir()
    assert (run_dir / "plots").is_dir()

    info = logging_utils.init_run_info(run_dir, "ppo", "easy", 42, notes="unit test")
    assert info["status"] == "running"
    logging_utils.finalize_run_info(run_dir, "completed")
    finalized = logging_utils._read_json(run_dir / "run_info.json")
    assert finalized["status"] == "completed"
    assert finalized["ended_at"] is not None

    with pytest.raises(ValueError, match="Unsupported algo"):
        logging_utils.create_run_dir("unknown_algo", "easy", 1)


def test_csv_logger_writes_header_and_rows(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    logger = logging_utils.CsvLogger(csv_path, ["step", "reward"])
    logger.append({"step": 1, "reward": 1.25})
    logger.append({"step": 2, "reward": 2.5})

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows == [["step", "reward"], ["1", "1.25"], ["2", "2.5"]]
