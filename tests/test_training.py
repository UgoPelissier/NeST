"""Training: helpers, loss, validation and the train command end to end."""

import argparse
import json
import os

import pytest
import torch

from nest.data.dataset import SteadyDataset, collate
from nest.model.transformer import MeshTransformer
from nest.training import train
from tests.synthetic import write_steady_sample


def make_args(**kw):
    base = {
        "lr": 1e-3,
        "min_lr": 1e-5,
        "warmup_steps": 10,
        "weight_decay": 0.05,
        "amp": "none",
        "batch_size": 2,
        "val_vtu_every": 0,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def model_for(data_root, **kw):
    args = train.parse_args(["--train", data_root, "--dim", "32", "--depth", "1",
                             "--n_heads", "2", *kw.pop("argv", [])])  # fmt: skip
    ds = SteadyDataset(data_root)
    return ds, train.build_model(args, ds)


def test_lr_schedule():
    args = make_args()
    total = 100
    lrs = [train.lr_at(s, total, args) for s in range(total + 5)]
    assert lrs[0] == pytest.approx(args.lr / args.warmup_steps)
    warmup = lrs[: args.warmup_steps]
    assert all(a < b for a, b in zip(warmup, warmup[1:]))
    assert lrs[args.warmup_steps - 1] == pytest.approx(args.lr)
    assert lrs[args.warmup_steps] == pytest.approx(args.lr)
    decay = lrs[args.warmup_steps :]
    assert all(a >= b for a, b in zip(decay, decay[1:]))
    assert lrs[total] == pytest.approx(args.min_lr)
    assert lrs[-1] == pytest.approx(args.min_lr)  # clamped after the end


def test_optimizer_groups_exclude_norms_and_biases_from_decay():
    model = MeshTransformer(dim=32, depth=2, n_heads=2, targets=[["p", 1]])
    opt = train.make_optimizer(model, make_args())
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay["params"])
    assert all(p.ndim < 2 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(
        list(model.parameters())
    )
    assert opt.defaults["betas"] == (0.9, 0.95)


def test_compile_unsupported_on_cpu():
    assert train.compile_unsupported(torch.device("cpu")) is not None


def test_hms():
    assert train._hms(5) == "00:05"
    assert train._hms(125) == "02:05"
    assert train._hms(3725) == "1:02:05"


def test_progress_prints_lines_when_not_a_tty(capsys):
    bar = train.Progress(3, "epoch 1/1", batch_size=4, file_interval=1e9)
    for _ in range(3):
        bar.update(loss=torch.tensor(0.5), lr=1e-3)
    bar.close()
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1  # only the final update, interval is huge
    assert "3/3" in out[0] and "loss=0.5" in out[0] and "lr=0.001" in out[0]


def test_loss_of_untrained_model(data_root):
    """The untrained model predicts the mean: the normalized MSE is the
    variance of the normalized fields over the training nodes, i.e. 1."""
    ds, m = model_for(data_root)
    b = collate([ds[0], ds[1], ds[2]])
    loss = train.compute_loss(m, m, b, make_args())
    assert loss.item() == pytest.approx(1.0, rel=1e-4)


def test_loss_ignores_padding(data_root):
    ds, m = model_for(data_root)
    alone = train.compute_loss(m, m, collate([ds[2]]), make_args())
    b = collate([ds[2], ds[1]])
    b = {k: v[:1] for k, v in b.items()}  # sample 2, padded to sample 1's size
    torch.testing.assert_close(train.compute_loss(m, m, b, make_args()), alone)


def test_model_can_overfit(data_root):
    ds, m = model_for(data_root)
    b = collate([ds[0], ds[1], ds[2]])
    args = make_args(lr=3e-3, weight_decay=0.0)
    opt = train.make_optimizer(m, args)
    losses = []
    for _ in range(80):
        loss = train.compute_loss(m, m, b, args)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_validate_metrics(data_root):
    ds, m = model_for(data_root)
    out = train.validate(m, ds, make_args(), "cpu")
    # Untrained: prediction = training mean, so RMSE = std over the nodes.
    y = torch.cat([torch.from_numpy(s.fields) for s in ds.samples]).double()
    std = y.std(0, unbiased=False)
    assert out["val_pressure_rmse"] == pytest.approx(float(std[0]), rel=1e-4)
    v_rmse = float(std[1:].pow(2).mean().sqrt())
    assert out["val_velocity_rmse"] == pytest.approx(v_rmse, rel=1e-4)
    assert out["val_score"] == pytest.approx(1.0, rel=1e-4)
    assert out["val_loss"] == pytest.approx(1.0, rel=1e-3)


def test_field_scales(data_root):
    _, m = model_for(data_root)
    m.field_std.copy_(torch.tensor([2.0, 3.0, 4.0]))
    assert train.field_scales(m) == {
        "pressure": pytest.approx(2.0), "velocity": pytest.approx((12.5) ** 0.5),
    }  # fmt: skip


def run_train(*argv):
    train.main(list(argv))


def read_log(out, kind="epoch"):
    """Epoch rows (default) or startup messages of <out>/log.jsonl."""
    with open(os.path.join(out, "log.jsonl")) as f:
        rows = [json.loads(line) for line in f]  # every line must be JSON
    return [r for r in rows if kind in r]


TINY = [
    "--dim", "32", "--depth", "1", "--n_heads", "2",
    "--batch_size", "2", "--warmup_steps", "2", "--workers", "0", "--no_compile",
]  # fmt: skip


@pytest.mark.parametrize("data_on_cpu", [False, True])
def test_train_end_to_end_and_resume(data_root, tmp_path, data_on_cpu):
    out = str(tmp_path / "run")
    extra = ["--data_on_cpu"] if data_on_cpu else []
    run_train("--train", data_root, "--val", data_root, "--out", out,
              "--epochs", "2", *TINY, *extra)  # fmt: skip

    for name in ("args.json", "log.jsonl", "last.pt", "best.pt"):
        assert os.path.exists(os.path.join(out, name)), name
    log = read_log(out)
    assert [r["epoch"] for r in log] == [0, 1]
    for key in ("train_loss", "val_loss", "val_score", "val_pressure_rmse",
                "val_velocity_rmse", "lr", "data_wait_frac"):  # fmt: skip
        assert key in log[0], key
    assert sorted(os.listdir(os.path.join(out, "val_vtu"))) == [
        "epoch_0000.vtu", "epoch_0001.vtu",
    ]  # fmt: skip

    ckpt = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert ckpt["epoch"] == 1 and ckpt["config"]["depth"] == 1
    assert ckpt["step"] == 2  # 3 samples, batch 2, last batch dropped
    assert ckpt["config"]["geometry"][-1] == "log_wall_distance"

    run_train("--train", data_root, "--val", data_root, "--out", out, "--epochs", "3",
              "--resume", os.path.join(out, "last.pt"), "--val_vtu_every", "0",
              *TINY, *extra)  # fmt: skip
    log = read_log(out)
    assert [r["epoch"] for r in log] == [0, 1, 2]
    assert log[2]["step"] == 3


def test_train_without_validation(data_root, tmp_path):
    out = str(tmp_path / "run")
    run_train("--train", data_root, "--out", out, "--epochs", "1", *TINY)
    (row,) = read_log(out)
    assert "val_loss" not in row
    messages = [r["message"] for r in read_log(out, "message")]
    assert messages[0].startswith("train: 3 samples (2D), read in ")
    assert messages[1] == (
        "targets: pressure (1), velocity (2); geometry features: "
        "wall_distance, wall_normal_x, wall_normal_y, log_wall_distance"
    )
    assert messages[2].startswith("device: ") and "attention: mesh" in messages[2]
    assert "global blocks: none" in messages[2]
    assert os.path.exists(os.path.join(out, "best.pt"))


def test_train_hybrid(data_root, tmp_path):
    out = str(tmp_path / "run")
    run_train("--train", data_root, "--val", data_root, "--out", out, "--epochs", "1",
              "--global_every", "1", "--n_slices", "4", "--val_vtu_every", "0",
              *TINY)  # fmt: skip
    messages = [r["message"] for r in read_log(out, "message")]
    assert "global blocks: 1 (every 1 local blocks, 4 slices)" in messages[2]
    ckpt = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    assert ckpt["config"]["global_every"] == 1
    assert "val_score" in read_log(out)[0]


def test_train_selected_targets(data_root, tmp_path):
    out = str(tmp_path / "run")
    run_train("--train", data_root, "--val", data_root, "--out", out, "--epochs", "1",
              "--targets", "velocity", "--val_vtu_every", "0", *TINY)  # fmt: skip
    ckpt = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    assert ckpt["config"]["targets"] == [["velocity", 2]]
    assert "val_pressure_rmse" not in read_log(out)[0]


def test_train_errors(data_root, tmp_path):
    out = str(tmp_path / "run")
    with pytest.raises(SystemExit, match="target fields Mach not found"):
        run_train("--train", data_root, "--out", out, "--targets", "Mach", *TINY)
    with pytest.raises(SystemExit, match="larger than the 3 training samples"):
        run_train("--train", data_root, "--out", out, *TINY, "--batch_size", "8")
    other = tmp_path / "other"
    write_steady_sample(other / "s", geometry=False)
    with pytest.raises(SystemExit, match="geometry features differ"):
        run_train("--train", data_root, "--val", str(other), "--out", out, *TINY)


# ------------------------------------------------- final model on train + val


def split_root(tmp_path):
    """train (3 samples) and valid (2 others), like the converted dataset."""
    root = tmp_path / "dataset"
    for split, ids in (("train", (0, 1, 2)), ("valid", (3, 4))):
        for i in ids:
            write_steady_sample(root / split / ("sample_%06d" % i), nx=5 + i % 3, seed=i)
    return str(root / "train"), str(root / "valid")


def test_merge_val_trains_on_both(tmp_path):
    tr, va = split_root(tmp_path)
    out = str(tmp_path / "full")
    train.main(["--train", tr, "--val", va, "--merge_val", "--out", out, "--epochs", "2", *TINY])
    rows = read_log(out)
    assert len(rows) == 2 and not any(k.startswith("val_") for k in rows[-1])
    messages = [r["message"] for r in read_log(out, "message")]
    assert any(m.startswith("train: 5 samples (2D) from ") for m in messages), messages
    # best.pt is the last epoch, even when the train loss went up;
    # best_train.pt the epoch of the lowest train loss.
    best = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    assert best["epoch"] == 1
    lowest = min(rows, key=lambda r: r["train_loss"])["epoch"]
    assert torch.load(os.path.join(out, "best_train.pt"), map_location="cpu")["epoch"] == lowest


def test_best_train_survives_resume(data_root, tmp_path):
    out = str(tmp_path / "run")
    train.main(["--train", data_root, "--out", out, "--epochs", "2", *TINY])
    ckpt = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert ckpt["best_train"] == min(r["train_loss"] for r in read_log(out))
    # Resume with an unbeatable record: best_train.pt must not be rewritten.
    resume = str(tmp_path / "resume.pt")
    torch.save(dict(ckpt, best_train=-1.0), resume)
    before = torch.load(os.path.join(out, "best_train.pt"), map_location="cpu")["epoch"]
    train.main(["--train", data_root, "--out", out, "--epochs", "4", "--resume", resume, *TINY])
    assert torch.load(os.path.join(out, "best_train.pt"), map_location="cpu")["epoch"] == before
    assert torch.load(os.path.join(out, "last.pt"), map_location="cpu")["best_train"] == -1.0
