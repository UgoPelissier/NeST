"""Learning curves from log.jsonl: reading, summary and the PNG."""

import json

import pytest

from nest.training import plot_log as L
from nest.training import train
from tests.test_training import TINY


def write_log(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "log.jsonl", "w") as f:
        f.write(json.dumps({"message": "train: 3 samples"}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(path)


def test_read_and_summary(tmp_path):
    run = write_log(tmp_path / "run", [
        {"epoch": 0, "train_loss": 1.0, "val_total_error": 0.5, "val_p_rrmse": 0.5, "time": 1800},
        {"epoch": 1, "train_loss": 0.9, "val_total_error": 0.9, "val_p_rrmse": 0.9, "time": 1800},
        {"epoch": 1, "train_loss": 0.5, "val_total_error": 0.2, "val_p_rrmse": 0.2, "time": 1800},
        {"epoch": 2, "train_loss": 0.4, "val_total_error": 0.3, "val_p_rrmse": 0.3, "time": 1800},
    ])  # fmt: skip
    rows = L.read_epochs(run)
    assert [r["epoch"] for r in rows] == [0, 1, 2] and rows[1]["train_loss"] == 0.5  # resumed
    assert L.field_keys(rows) == {"p": "val_p_rrmse"}
    assert L.summary(run, rows) == (
        "run: 3 epochs (1.5 h of training), best val_total_error 0.2 at epoch 1 (last 0.3)"
    )


def test_older_and_unvalidated_runs(tmp_path):
    old = L.read_epochs(write_log(tmp_path / "old", [
        {"epoch": 0, "train_loss": 1.0, "val_score": 0.4, "val_p_rmse": 3.0},
    ]))  # fmt: skip
    assert L.score_key(old) == "val_score" and L.field_keys(old) == {"p": "val_p_rmse"}
    full = write_log(tmp_path / "full", [{"epoch": 0, "train_loss": 1.0}])
    assert L.summary(full, L.read_epochs(full)).endswith("no validation")
    with pytest.raises(ValueError, match="no epoch"):
        L.read_epochs(write_log(tmp_path / "empty", []))


def test_plot_a_real_run(data_root, tmp_path):
    pytest.importorskip("matplotlib")
    out = str(tmp_path / "run")
    train.main(["--train", data_root, "--val", data_root, "--out", out, "--epochs", "2", *TINY])
    L.main([out, out, "--out", str(tmp_path / "c.png")])
    assert (tmp_path / "c.png").stat().st_size > 10_000


def test_summary_without_matplotlib(data_root, tmp_path, capsys):
    out = str(tmp_path / "run")
    train.main(["--train", data_root, "--val", data_root, "--out", out, "--epochs", "1", *TINY])
    L.main([out, "--no_plot"])
    assert "best val_total_error" in capsys.readouterr().out
