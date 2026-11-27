"""The exponential moving average of the weights (--ema) and the AdaLN
conditioning by the per-sample scalars (--scalar_cond)."""

import json
import os

import pytest
import torch

from nest.data import dataset as D
from nest.data.dataset import SteadyDataset, collate
from nest.inference import predict as P
from nest.model import transformer as T
from nest.model.transformer import MeshTransformer
from nest.training import train
from tests.test_mechanics import SCALARS, TARGETS, tensile_root  # noqa: F401 (fixture)
from tests.test_training import TINY

# ------------------------------------------------------------------------ EMA


def small_model():
    return MeshTransformer(dim=16, depth=1, n_heads=2, targets=[["p", 1]])


def test_ema_starts_as_a_frozen_copy():
    model = small_model()
    ema = train.ModelEMA(model, 0.99)
    assert ema.module is not model and not ema.module.training
    assert all(not p.requires_grad for p in ema.module.parameters())
    for a, b in zip(ema.module.parameters(), model.parameters()):
        torch.testing.assert_close(a, b)


def test_ema_update_formula_and_warmup():
    model = small_model()
    ema = train.ModelEMA(model, 0.9)
    old = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    assert ema.beta() == pytest.approx(0.1)  # warm-up: (1 + 0) / (10 + 0)
    ema.update(model)
    for e, o, p in zip(ema.module.parameters(), old, model.parameters()):
        torch.testing.assert_close(e, 0.1 * o + 0.9 * p)
    ema.updates = 1000
    assert ema.beta() == pytest.approx(0.9)  # the decay once warmed up
    before = [e.clone() for e in ema.module.parameters()]
    ema.update(model)
    for e, b, p in zip(ema.module.parameters(), before, model.parameters()):
        torch.testing.assert_close(e, 0.9 * b + 0.1 * p)
    assert ema.updates == 1001


def test_ema_copies_the_buffers():
    model = small_model()
    ema = train.ModelEMA(model, 0.999)
    model.field_mean.fill_(3.0)
    ema.update(model)
    assert ema.module.field_mean.item() == 3.0


def test_ema_does_not_change_the_model():
    model = small_model()
    ema = train.ModelEMA(model, 0.5)
    with torch.no_grad():
        for p in ema.module.parameters():
            p.add_(5.0)
    before = [p.clone() for p in model.parameters()]
    ema.update(model)
    for a, b in zip(model.parameters(), before):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("value", ["1", "-0.1", "1.5"])
def test_ema_must_be_below_one(value):
    with pytest.raises(SystemExit):
        train.parse_args(["--train", "d", "--ema", value])


def run_training(data_root, out, *extra):
    train.main(["--train", data_root, "--val", data_root, "--out", out,
                "--val_vtu_every", "0", *TINY, *extra])  # fmt: skip
    return out


def read_epochs(out):
    with open(os.path.join(out, "log.jsonl")) as f:
        return [json.loads(line) for line in f if '"epoch"' in line]


def test_train_without_ema_saves_no_raw_weights(data_root, tmp_path):
    out = run_training(data_root, str(tmp_path / "run"), "--epochs", "1")
    ckpt = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert "raw_model" not in ckpt and "ema" not in ckpt
    assert "ema_beta" not in read_epochs(out)[0]


def test_train_with_ema_validates_and_saves_the_average(data_root, tmp_path):
    out = run_training(data_root, str(tmp_path / "run"), "--epochs", "3", "--ema", "0.9",
                       "--lr", "1e-2")  # fmt: skip
    ckpt = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert ckpt["ema"] == {"decay": 0.9, "updates": ckpt["step"]}
    assert "model" in ckpt and "raw_model" in ckpt
    differ = [k for k, v in ckpt["model"].items()
              if v.is_floating_point() and not torch.equal(v, ckpt["raw_model"][k])]  # fmt: skip
    assert differ, "the average should differ from the trained weights"
    assert read_epochs(out)[-1]["ema_beta"] == pytest.approx(
        min(0.9, (1 + ckpt["step"]) / (10 + ckpt["step"])), rel=1e-4
    )
    # What predict scores (the checkpoint's model) is what was validated.
    best = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    P.main(["--ckpt", os.path.join(out, "best.pt"), "--data", data_root,
            "--out", str(tmp_path / "pred"), "--device", "cpu"])  # fmt: skip
    with open(tmp_path / "pred" / "summary.json") as f:
        assert json.load(f)["total_error"] == pytest.approx(best["best"], rel=1e-3)


def test_resume_with_ema_continues_the_average(data_root, tmp_path):
    out = run_training(data_root, str(tmp_path / "run"), "--epochs", "1", "--ema", "0.9")
    first = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    run_training(data_root, out, "--epochs", "2", "--ema", "0.9",
                 "--resume", os.path.join(out, "last.pt"))  # fmt: skip
    second = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert second["epoch"] == 1 and second["ema"]["updates"] == second["step"]
    assert second["step"] == 2 * first["step"]


def test_resume_adds_ema_to_a_run_without(data_root, tmp_path):
    out = run_training(data_root, str(tmp_path / "run"), "--epochs", "1")
    first = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    run_training(data_root, out, "--epochs", "2", "--ema", "0.9",
                 "--resume", os.path.join(out, "last.pt"))  # fmt: skip
    second = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
    assert second["ema"]["updates"] == second["step"] == 2 * first["step"]


# --------------------------------------------------------------------- AdaLN


def tensile_model(ds, scalar_cond, **kw):
    kw = {"dim": 32, "depth": 2, "n_heads": 2, **kw}
    return MeshTransformer(targets=ds.targets, scalars=SCALARS, scalar_cond=scalar_cond, **kw)


def batch_args(ds, k=0):
    b = collate([ds[k]])
    return (b["pos"], b["node_type"], b["geometry"], b["mask"], b["nbr"], b["nbr_mask"]), b


@pytest.fixture
def tensile_ds(tensile_root):  # noqa: F811
    return SteadyDataset(tensile_root, TARGETS, scalars=SCALARS)


@pytest.mark.parametrize("cond, concat", [("concat", True), ("adaln", False), ("both", True)])
def test_scalar_cond_modules(tensile_ds, cond, concat):
    model = tensile_model(tensile_ds, cond, global_every=1)
    extra = len(SCALARS) if concat else 0
    assert model.encoder[0].in_features == D.NUM_NODE_TYPES + 2 + extra
    adaln = cond != "concat"
    assert (model.cond is not None) == adaln and (model.final_ada is not None) == adaln
    assert all((blk.ada is not None) == adaln for blk in model.blocks)
    assert any(isinstance(b, T.SliceBlock) for b in model.blocks)
    assert model.config["scalar_cond"] == cond


def test_scalar_cond_errors(tensile_ds):
    with pytest.raises(ValueError, match="scalar_cond must be one of"):
        tensile_model(tensile_ds, "film")
    with pytest.raises(ValueError, match="needs input scalars"):
        MeshTransformer(dim=16, depth=1, n_heads=2, targets=[["p", 1]], scalar_cond="adaln")
    with pytest.raises(SystemExit):
        train.parse_args(["--train", "d", "--scalar_cond", "film"])


def test_adaln_starts_as_the_unconditioned_network(tensile_ds):
    """Zero-initialized modulations: at first the scalars change nothing,
    and the network is the plain one with the same weights."""
    model = tensile_model(tensile_ds, "adaln", global_every=1)
    torch.nn.init.normal_(model.decoder.weight)
    args, b = batch_args(tensile_ds)
    out = model(*args, b["scalars"])
    torch.testing.assert_close(out, model(*args, b["scalars"] * 3 + 1))
    plain = MeshTransformer(dim=32, depth=2, n_heads=2, targets=tensile_ds.targets,
                            global_every=1)  # fmt: skip
    # scalar_* (the scalars' statistics) have another shape in a model without them.
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("scalar_")}
    missing, unexpected = plain.load_state_dict(state, strict=False)
    assert all(k.startswith("scalar_") for k in missing)
    assert all(k.startswith(("cond.", "final_ada.")) or ".ada." in k for k in unexpected)
    torch.testing.assert_close(out, plain(*args))


def test_adaln_modulations_learn(tensile_ds):
    """The zero-initialized projections get gradients at the first step."""
    model = tensile_model(tensile_ds, "adaln", global_every=1)
    torch.nn.init.normal_(model.decoder.weight)  # else no gradient reaches the blocks
    args, b = batch_args(tensile_ds)
    model(*args, b["scalars"]).square().mean().backward()
    for m in model.modules():
        if isinstance(m, T.Modulation):
            assert m.proj.weight.grad is not None and m.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("which", ["local", "slice", "final"])
def test_each_modulation_conditions_the_output(tensile_ds, which):
    model = tensile_model(tensile_ds, "adaln", global_every=1)
    torch.nn.init.normal_(model.decoder.weight)
    if which == "final":
        m = model.final_ada
    else:
        kind = T.SliceBlock if which == "slice" else T.Block
        m = next(blk.ada for blk in model.blocks if type(blk) is kind)
    torch.nn.init.normal_(m.proj.weight, std=0.5)
    args, b = batch_args(tensile_ds)
    out = model(*args, b["scalars"])
    assert not torch.allclose(out, model(*args, b["scalars"] * 3 + 1))


def test_adaln_with_gradient_checkpointing(tensile_ds):
    model = tensile_model(tensile_ds, "both", global_every=1)
    for m in model.modules():
        if isinstance(m, T.Modulation):
            torch.nn.init.normal_(m.proj.weight, std=0.1)
    torch.nn.init.normal_(model.decoder.weight)
    args, b = batch_args(tensile_ds)
    model.train()
    ref = model(*args, b["scalars"])
    model.grad_checkpoint = True
    torch.testing.assert_close(model(*args, b["scalars"]), ref)


def test_adaln_needs_the_scalars(tensile_ds):
    model = tensile_model(tensile_ds, "adaln")
    args, _ = batch_args(tensile_ds)
    with pytest.raises(ValueError, match="needs scalars"):
        model(*args)


def test_old_configs_default_to_concat(tensile_ds):
    cfg = dict(tensile_model(tensile_ds, "concat").config)
    del cfg["scalar_cond"]
    assert MeshTransformer(**cfg).scalar_cond == "concat"


def test_train_adaln_with_ema_then_predict(tensile_root, tmp_path):  # noqa: F811
    out = str(tmp_path / "run")
    train.main(["--train", tensile_root, "--val", tensile_root, "--out", out,
                "--epochs", "2", "--targets", *TARGETS, "--scalars", *SCALARS,
                "--scalar_cond", "adaln", "--global_every", "1", "--ema", "0.9",
                "--val_vtu_every", "0", *TINY])  # fmt: skip
    ckpt_path = os.path.join(out, "best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert ckpt["config"]["scalar_cond"] == "adaln"
    model = P.load_model(ckpt_path, "cpu")
    assert model.cond is not None
    P.main(["--ckpt", ckpt_path, "--data", tensile_root, "--out", str(tmp_path / "pred"),
            "--device", "cpu"])  # fmt: skip
    with open(tmp_path / "pred" / "summary.json") as f:
        assert json.load(f)["total_error"] == pytest.approx(ckpt["best"], rel=1e-3)
