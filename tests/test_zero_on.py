"""Fields imposed to zero on some node types (zero_on, e.g. a no-slip wall)
and errors per node type (validation and predict)."""

import json
import os

import numpy as np
import pytest
import torch

from nest.data import dataset as D
from nest.data.dataset import SteadyDataset, collate
from nest.data.storage import WALL, write_sample
from nest.inference import predict as P
from nest.model.transformer import MeshTransformer
from nest.training import train
from tests.synthetic import GEOMETRY, LX, LY, make_mesh
from tests.test_training import TINY, read_log

WALL_ZERO = {"u": ["wall"]}


def write_wall_samples(root, n=3):
    """Channel samples whose field u = y (LY - y) is 0 on the walls (top and
    bottom); p is not."""
    for k in range(n):
        pos, cells, node_type = make_mesh(6 + k, 4)
        x, y = pos[:, 0], pos[:, 1]
        amp = 1.0 + 0.3 * k
        u = amp * y * (LY - y)
        u[node_type == WALL] = 0.0  # exactly, like the RANS no-slip wall
        fields = {"p": amp * (LX - x) + 1.0, "u": u}
        geometry = dict(zip(GEOMETRY, (y, np.zeros_like(y), np.ones_like(y))))
        write_sample(os.path.join(root, "sample_%03d" % k), pos, cells, node_type, fields, geometry)
    return str(root)


@pytest.fixture
def wall_root(tmp_path):
    return write_wall_samples(tmp_path / "wall")


def randomize(model):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


def model_for(ds, **kw):
    m = MeshTransformer(dim=32, depth=1, n_heads=2, ndim=ds.ndim, targets=ds.targets,
                        geometry=ds.feature_names, **kw)  # fmt: skip
    m.set_stats(D.compute_stats(ds))
    return m


def inputs(b):
    return [b[k] for k in ("pos", "node_type", "geometry", "mask", "nbr", "nbr_mask")]


# ------------------------------------------------------------------ resolving


def test_resolve_zero_on():
    targets = [("p", 1), ("v", 2)]
    assert D.resolve_zero_on(None, targets) == {}
    assert D.resolve_zero_on({"v": ["airfoil", "wall", 6]}, targets) == {"v": [2, 6]}
    table = D.zero_table({"v": [2]}, targets)
    assert table.shape == (D.NUM_NODE_TYPES, 3)
    assert table[2].tolist() == [False, True, True] and not table[0].any()


@pytest.mark.parametrize(
    "zero_on, message",
    [
        ({"Mach": ["wall"]}, "not targets: Mach"),
        ({"p": []}, "non-empty list"),
        ({"p": "wall"}, "non-empty list"),
        ({"p": ["rock"]}, "unknown node type 'rock'"),
        ({"p": [99]}, "unknown node type 99"),
        (["p"], "JSON object"),
    ],
)
def test_resolve_zero_on_errors(zero_on, message):
    with pytest.raises(ValueError, match=message):
        D.resolve_zero_on(zero_on, [("p", 1), ("v", 2)])


# ---------------------------------------------------------------------- model


def test_model_imposes_zero(wall_root):
    ds = SteadyDataset(wall_root)
    free = randomize(model_for(ds))
    model = model_for(ds, zero_on=WALL_ZERO)
    model.load_state_dict(free.state_dict())
    b = collate([ds[0], ds[1]])
    wall = (b["node_type"] == WALL) & b["mask"]
    out, ref = model(*inputs(b)), free(*inputs(b))
    u = 1  # channels: p, u
    zero = float(-model.field_mean[u] / model.field_std[u])
    assert torch.allclose(out[..., u][wall], torch.full_like(out[..., u][wall], zero))
    torch.testing.assert_close(out[..., u][~wall], ref[..., u][~wall])
    torch.testing.assert_close(out[..., 0], ref[..., 0])  # p is free everywhere
    pred = model.predict(*inputs(b))
    assert (pred[..., u][wall] == 0).all()  # exactly, not up to rounding
    assert (pred[..., 0][wall] != 0).all()


def test_zero_on_nodes_add_no_loss(wall_root):
    ds = SteadyDataset(wall_root)
    model = randomize(model_for(ds, zero_on=WALL_ZERO))
    b = collate([ds[0]])
    target = (b["target"] - model.field_mean) / model.field_std
    sq = (model(*inputs(b)) - target) ** 2
    assert sq[..., 1][b["node_type"] == WALL].max() < 1e-10


def test_zero_on_config_round_trip(wall_root):
    ds = SteadyDataset(wall_root)
    model = randomize(model_for(ds, zero_on={"u": ["wall"]}))
    assert model.config["zero_on"] == {"u": [WALL]}
    copy = MeshTransformer(**model.config)
    copy.load_state_dict(model.state_dict())  # zero_table is not in the state dict
    b = collate([ds[0]])
    torch.testing.assert_close(copy(*inputs(b)), model(*inputs(b)))


def test_check_zero_on_refuses_contradicting_data(wall_root):
    ds = SteadyDataset(wall_root)
    train.check_zero_on(model_for(ds, zero_on=WALL_ZERO), ds)  # u is 0 on walls
    with pytest.raises(SystemExit, match="zero_on: p reaches .* not zero there"):
        train.check_zero_on(model_for(ds, zero_on={"p": ["wall"]}), ds)


# ------------------------------------------------------------ train / predict


def test_train_with_zero_on_and_per_type_rmse(wall_root, tmp_path):
    out = str(tmp_path / "run")
    train.main(["--train", wall_root, "--val", wall_root, "--out", out, "--epochs", "1",
                "--zero_on", json.dumps(WALL_ZERO), "--val_vtu_every", "1", *TINY])  # fmt: skip
    (row,) = read_log(out)
    assert row["val_u_rmse_wall"] == 0.0
    for key in ("val_p_rmse_wall", "val_u_rmse_fluid", "val_p_rmse_inflow", "val_u_rmse_outflow"):
        assert key in row, key
    messages = [r["message"] for r in read_log(out, "message")]
    assert "imposed zeros: u on wall" in messages
    ckpt = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    assert ckpt["config"]["zero_on"] == {"u": [WALL]}


def test_train_refuses_wrong_zero_on(wall_root, tmp_path):
    with pytest.raises(SystemExit, match="zero_on: p reaches"):
        train.main(["--train", wall_root, "--out", str(tmp_path / "r"),
                    "--zero_on", '{"p": ["wall"]}', *TINY])  # fmt: skip


def test_validate_per_type_rmse_adds_up(wall_root):
    ds = SteadyDataset(wall_root)
    model = randomize(model_for(ds))
    args = train.parse_args(["--train", "x", "--amp", "none", "--val_vtu_every", "0"])
    res = train.validate(model, ds, args, "cpu")
    counts = np.bincount(np.concatenate([s.node_type for s in ds.samples]))
    for f in ("p", "u"):
        total = sum(
            counts[t] * res["val_%s_rmse_%s" % (f, D.node_type_name(t))] ** 2
            for t in np.flatnonzero(counts)
        )
        assert np.sqrt(total / counts.sum()) == pytest.approx(res["val_%s_rmse" % f], rel=1e-6)
    assert not any(k.endswith("_airfoil") for k in res)  # no such node in the data


def test_predict_zero_and_summary_by_node_type(wall_root, tmp_path):
    ds = SteadyDataset(wall_root)
    model = randomize(model_for(ds, zero_on=WALL_ZERO))
    ckpt = str(tmp_path / "m.pt")
    torch.save({"model": model.state_dict(), "config": model.config}, ckpt)
    out = tmp_path / "pred"
    P.main(["--ckpt", ckpt, "--data", wall_root, "--out", str(out), "--device", "cpu"])
    pred = np.load(out / "sample_000" / "pred.npz")
    nt = ds.samples[0].node_type
    assert (pred["u"][nt == WALL] == 0).all() and (pred["p"][nt == WALL] != 0).all()
    with open(out / "summary.json") as f:
        by_type = json.load(f)["rmse_by_node_type"]
    assert sorted(by_type) == ["fluid", "inflow", "outflow", "wall"]
    assert by_type["wall"]["u"] == 0.0 and by_type["wall"]["p"] > 0


def test_rmse_by_node_type():
    targets = [["p", 1], ["v", 2]]
    pred = np.array([[1.0, 0, 0], [0, 2.0, 2.0], [3.0, 0, 0]])
    nt = np.array([0, 2, 0])
    sq, count = P.squared_errors_by_node_type(targets, pred, np.zeros_like(pred), nt)
    r = P.rmse_by_node_type(targets, sq, count)
    assert r == {
        "fluid": {"p": pytest.approx(np.sqrt(5)), "v": 0.0},
        "airfoil": {"p": 0.0, "v": pytest.approx(2.0)},
    }
