"""Options from a JSON config file (--config) for the scripts, and the
configs in configs/{plaid,train,predict,submission}/.

Most tests use the training script, which has the most options; the config
code is shared (nest.config).
"""

import glob
import json
import os

import pytest
import torch

from nest import config as C
from nest.inference import predict, submission
from nest.preprocessing import plaid_dataset
from nest.training import train
from tests.test_training import TINY, read_log

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs")
STAGES = {"plaid": plaid_dataset, "train": train, "predict": predict, "submission": submission}


def write_config(tmp_path, config, name="config.json"):
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return str(path)


def test_options_from_config(tmp_path):
    path = write_config(
        tmp_path,
        {"train": "d/train", "val": "d/valid", "depth": 12, "lr": 1e-4, "amp": "fp16"},
    )
    args = train.parse_args(["--config", path])
    assert (args.train, args.val, args.depth, args.lr, args.amp) == (
        "d/train", "d/valid", 12, 1e-4, "fp16",
    )  # fmt: skip
    assert isinstance(args.depth, int) and isinstance(args.lr, float)
    assert args.dim == 256  # not in the config: default


def test_command_line_overrides_config(tmp_path):
    path = write_config(tmp_path, {"train": "d/train", "depth": 12, "lr": 1e-4})
    args = train.parse_args(["--lr", "3e-3", "--config", path, "--train", "other"])
    assert (args.train, args.depth, args.lr) == ("other", 12, 3e-3)


def test_flags_from_config(tmp_path):
    on = write_config(tmp_path, {"train": "d", "grad_checkpoint": True}, "on.json")
    off = write_config(tmp_path, {"train": "d", "grad_checkpoint": False}, "off.json")
    assert train.parse_args(["--config", on]).grad_checkpoint is True
    assert train.parse_args(["--config", off]).grad_checkpoint is False
    # A flag on the command line still turns it on.
    assert train.parse_args(["--config", off, "--grad_checkpoint"]).grad_checkpoint


def test_null_keeps_the_default(tmp_path):
    path = write_config(tmp_path, {"train": "d", "val": None, "workers": None})
    args = train.parse_args(["--config", path])
    assert args.val is None and args.workers is None


def test_comments_are_ignored(tmp_path):
    path = write_config(tmp_path, {"_comment": "x", "_depth": "why", "train": "d"})
    assert train.parse_args(["--config", path]).train == "d"


def test_train_is_required(tmp_path, capsys):
    path = write_config(tmp_path, {"depth": 2})
    with pytest.raises(SystemExit):
        train.parse_args(["--config", path])
    assert "--train" in capsys.readouterr().err


@pytest.mark.parametrize(
    "config, message",
    [
        (
            {"train": "d", "n_head": 4},
            "unknown option 'n_head' (did you mean 'n_heads'?)",
        ),
        ({"train": "d", "zzz": 1}, "unknown option 'zzz'"),
        ({"train": "d", "depth": "deep"}, "invalid int value: 'deep'"),
        ({"train": "d", "amp": "fp8"}, "invalid choice: 'fp8'"),
        (
            {"train": "d", "grad_checkpoint": "yes"},
            "'grad_checkpoint' must be true or false",
        ),
        ({"train": "d", "depth": True}, "'depth' cannot be true"),
        ({"train": "d", "lr": [1e-3]}, "'lr' cannot be [0.001]"),
        (["train", "d"], "a config must be a JSON object"),
    ],
)
def test_invalid_config(tmp_path, capsys, config, message):
    path = write_config(tmp_path, config)
    with pytest.raises(SystemExit):
        train.parse_args(["--config", path])
    assert message in capsys.readouterr().err


def test_missing_or_malformed_config_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--config", str(tmp_path / "missing.json")])
    assert "missing.json" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text('{"train": "d",}')
    with pytest.raises(SystemExit):
        train.parse_args(["--config", str(bad)])
    assert "bad.json" in capsys.readouterr().err


def test_args_json_of_a_run_is_a_valid_config(tmp_path):
    """args.json (all options, nulls and the config path included) reproduces the run."""
    path = write_config(tmp_path, {"train": "d", "depth": 3, "grad_checkpoint": True})
    args = train.parse_args(["--config", path, "--lr", "2e-3"])
    args_json = write_config(tmp_path, vars(args), "args.json")
    again = train.parse_args(["--config", args_json])
    assert vars(again) == {**vars(args), "config": args_json}


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_default_config_lists_every_option_with_its_default(stage):
    """configs/<stage>/default.json is kept in sync with the code: every option,
    with its default value (required options hold an example)."""
    with open(os.path.join(CONFIGS, stage, "default.json")) as f:
        config = json.load(f)
    options = {k: v for k, v in config.items() if not k.startswith("_")}
    defaults = C.defaults(STAGES[stage].build_parser())
    assert sorted(options) == sorted(defaults)
    for key, value in defaults.items():
        if value is not None or options[key] is None:  # required: example value
            assert options[key] == value, key


EXAMPLES = sorted(
    (stage, path)
    for stage in STAGES
    for path in glob.glob(os.path.join(CONFIGS, stage, "*.json"))
)


@pytest.mark.parametrize(
    "stage, path",
    EXAMPLES,
    ids=["%s/%s" % (s, os.path.basename(p)) for s, p in EXAMPLES],
)
def test_example_configs_are_valid(stage, path):
    STAGES[stage].parse_args(["--config", path])


def test_every_stage_has_example_configs():
    for stage in STAGES:
        names = sorted(os.path.basename(p) for s, p in EXAMPLES if s == stage)
        assert names == [
            "2d_multiscale_hyperelasticity.json", "2d_profile.json", "default.json",
            "tensile2d.json",
        ], stage


def load_example(stage, name):
    with open(os.path.join(CONFIGS, stage, name + ".json")) as f:
        return json.load(f)


@pytest.mark.parametrize("name", ["2d_profile", "tensile2d", "2d_multiscale_hyperelasticity"])
def test_example_configs_chain_up(name):
    """The conversion writes dst/{train,valid}, the training inputs; the
    training output is what predict reads, on the validation split."""
    pre, tr, pr = (load_example(s, name) for s in ("plaid", "train", "predict"))
    assert [tr["train"], tr["val"]] == [
        os.path.join(pre["dst"], "train"), os.path.join(pre["dst"], "valid"),
    ]  # fmt: skip
    assert pr["ckpt"] == os.path.join(tr["out"], "best.pt") and pr["data"] == tr["val"]


def test_predict_device_defaults_to_the_gpu_if_there_is_one():
    args = predict.parse_args(["--ckpt", "c.pt", "--data", "d"])
    assert args.device == ("cuda" if torch.cuda.is_available() else "cpu")


def test_train_then_predict_from_configs(data_root, tmp_path):
    out = str(tmp_path / "run")
    cfg = {"train": data_root, "val": data_root, "out": out, "epochs": 1, "val_vtu_every": 0}
    train.main(["--config", write_config(tmp_path, cfg, "train.json"), *TINY])
    assert [r["epoch"] for r in read_log(out)] == [0]
    pred_cfg = {"ckpt": os.path.join(out, "best.pt"), "data": data_root,
                "out": str(tmp_path / "pred"), "device": "cpu"}  # fmt: skip
    predict.main(["--config", write_config(tmp_path, pred_cfg, "predict.json")])
    with open(tmp_path / "pred" / "summary.json") as f:
        assert json.load(f)["scored"] == 3
