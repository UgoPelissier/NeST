"""What 2D_Multiscale_Hyperelasticity-like datasets need: a periodic cell
whose displacement is a macroscopic part L X (L L^T = C, from the input
scalars) plus a periodic fluctuation, the baseline that carries L X, the
periodic node type, and output scalars predicted by a pooling head."""

import json
import os
import pickle

import numpy as np
import pytest
import torch

from nest.data import dataset as D
from nest.data.dataset import DeviceBatches, Sample, SteadyDataset, collate
from nest.data.storage import FREE, PERIODIC, write_sample
from nest.inference import predict as P
from nest.inference import submission as SUB
from nest.model.transformer import MeshTransformer, ScalarHead
from nest.preprocessing import plaid_dataset as PD
from nest.training import train
from tests.synthetic import LX, LY, make_mesh

TARGETS = ["u1", "u2", "psi"]
SCALARS = ["C11", "C12", "C22"]
MACRO = {"fields": ["u1", "u2"], "scalars": SCALARS}


def cell_fields(pos, c, amp=0.01):
    """u = L X + a periodic fluctuation on the [0, LX] x [0, LY] cell, and
    an energy density."""
    lo = np.linalg.cholesky(np.array([[c[0], c[1]], [c[1], c[2]]]))
    x, y = pos[:, 0].astype(np.float64), pos[:, 1].astype(np.float64)
    w = amp * np.sin(2 * np.pi * x / LX) * np.cos(2 * np.pi * y / LY)
    u = pos.astype(np.float64) @ lo.T
    return {"u1": u[:, 0] + w, "u2": u[:, 1] - w, "psi": 1.0 + x * y * c[0]}


def write_cell_sample(path, nx=6, ny=4, seed=0, fields=True):
    pos, cells, _ = make_mesh(nx, ny)
    nt = np.zeros(len(pos), np.int64)
    x, y = pos[:, 0], pos[:, 1]
    nt[np.isclose(x, 0) | np.isclose(x, LX) | np.isclose(y, 0) | np.isclose(y, LY)] = PERIODIC
    rng = np.random.default_rng(seed)
    c = (1.0 + 0.2 * rng.random(), 0.1 * rng.standard_normal(), 1.0 + 0.2 * rng.random())
    sc = dict(zip(SCALARS, c))
    f = cell_fields(pos, c)
    if fields:
        sc["effective_energy"] = float(f["psi"].mean() * 1e3)
    base = PD.macro_displacement(pos.astype(np.float64), sc, MACRO, str(path))
    write_sample(str(path), pos, cells, nt, f if fields else {}, scalars=sc, baseline=base)
    return f, sc, base


@pytest.fixture
def cell_root(tmp_path):
    root = tmp_path / "cells"
    for k, (nx, ny) in enumerate(((6, 4), (7, 5), (5, 4), (6, 5))):
        write_cell_sample(root / ("sample_%03d" % k), nx, ny, seed=k)
    return str(root)


# --------------------------------------------------- storage and dataset


def test_periodic_node_type():
    assert D.node_type_number("periodic") == PERIODIC and D.node_type_name(PERIODIC) == "periodic"
    assert PERIODIC < D.NUM_NODE_TYPES and PERIODIC not in (FREE, D.FIXED, D.LOADED)


def test_baseline_is_stored_and_aligned_with_the_targets(tmp_path):
    f, _, base = write_cell_sample(tmp_path / "s")
    s = Sample(str(tmp_path / "s"), TARGETS)
    assert s.baseline_names == ["u1", "u2"]
    b = s.baseline_for(s.targets, ["u1", "u2"])
    np.testing.assert_allclose(b[:, 0], base["u1"], rtol=1e-6)
    np.testing.assert_allclose(b[:, 1], base["u2"], rtol=1e-6)
    assert (b[:, 2] == 0).all()  # psi: no baseline
    with pytest.raises(ValueError, match="no baseline for psi"):
        s.baseline_for(s.targets, ["psi"])


def test_baseline_name_is_checked(tmp_path):
    pos, cells, nt = make_mesh()
    with pytest.raises(ValueError, match="bad baseline"):
        write_sample(str(tmp_path / "s"), pos, cells, nt, {}, baseline={"u1": np.zeros(3)})
    with pytest.raises(ValueError, match="cannot be used"):
        write_sample(str(tmp_path / "s"), pos, cells, nt, {}, baseline={"pos": np.zeros(len(pos))})


def test_dataset_items_and_stats_with_baseline_and_head(cell_root):
    ds = SteadyDataset(cell_root, TARGETS, scalars=SCALARS, head_scalars=["effective_energy"])
    assert ds.baseline_fields == ["u1", "u2"] and ds.head_names == ["effective_energy"]
    item = ds[0]
    assert item["baseline"].shape == item["target"].shape and item["head_target"].shape == (1,)
    batch = collate([ds[0], ds[1]])
    assert batch["head_target"].shape == (2, 1)  # per sample: stacked
    assert batch["baseline"].shape == batch["target"].shape
    db = DeviceBatches(ds, "cpu").make_batch(torch.tensor([1, 0]))
    torch.testing.assert_close(db["head_target"], batch["head_target"].flip(0))
    n = len(ds.samples[1].pos)
    torch.testing.assert_close(db["baseline"][0, :n], batch["baseline"][1, :n])
    # Field statistics of target - baseline: the fluctuation of u is small.
    stats = D.compute_stats(ds)
    assert stats["field_std"][0] < 0.05 and stats["field_std"][2] > 0.05
    assert stats["head_mean"].item() == pytest.approx(
        np.mean([s.scalars["effective_energy"] for s in ds.samples]), rel=1e-6
    )
    assert SteadyDataset(cell_root, TARGETS, baseline=False).baseline_fields == []


def test_head_scalars_cannot_be_inputs(cell_root):
    with pytest.raises(ValueError, match="both input and head"):
        SteadyDataset(cell_root, TARGETS, scalars=SCALARS, head_scalars=["C11"])


# ------------------------------------------------------------------ model


def model_for(ds, **kw):
    m = MeshTransformer(dim=32, depth=1, n_heads=2, targets=ds.targets,
                        scalars=ds.scalar_names, baseline_fields=ds.baseline_fields,
                        head_scalars=ds.head_names, **kw)  # fmt: skip
    m.set_stats(D.compute_stats(ds))
    return m.eval()


def inputs(b):
    return (b["pos"], b["node_type"], b["geometry"], b["mask"], b["nbr"], b["nbr_mask"],
            b["scalars"])  # fmt: skip


def test_untrained_model_predicts_baseline_plus_mean(cell_root):
    ds = SteadyDataset(cell_root, TARGETS, scalars=SCALARS, head_scalars=["effective_energy"])
    m = model_for(ds)
    b = collate([ds[0]])
    out, h = m(*inputs(b), with_head=True)
    phys = m.denormalize(out, b["node_type"], b["baseline"])
    torch.testing.assert_close(phys, b["baseline"] + m.field_mean)
    torch.testing.assert_close(m.denormalize_head(h).float(), m.head_mean[None])
    with pytest.raises(ValueError, match="needs the baseline"):
        m.denormalize(out, b["node_type"])


def test_scalar_head_ignores_padding():
    head = ScalarHead(8, 2)
    torch.nn.init.normal_(head.mlp[-1].weight)
    h = torch.randn(1, 5, 8)
    mask = torch.tensor([[True, True, True, False, False]])
    padded = h.clone()
    padded[:, 3:] = 100.0
    torch.testing.assert_close(head(h, mask), head(padded, mask))
    torch.testing.assert_close(head(h, mask), head(h[:, :3]))


def test_model_config_checks():
    t = [["u", 2], ["p", 1]]
    with pytest.raises(ValueError, match="not a 1-component target"):
        MeshTransformer(dim=32, depth=1, n_heads=2, targets=t, baseline_fields=["u"])
    with pytest.raises(ValueError, match="cannot also be in zero_on"):
        MeshTransformer(dim=32, depth=1, n_heads=2, targets=t, baseline_fields=["p"],
                        zero_on={"p": ["wall"]})  # fmt: skip
    with pytest.raises(ValueError, match="also input scalars"):
        MeshTransformer(dim=32, depth=1, n_heads=2, targets=t, scalars=["a"], head_scalars=["a"])
    with pytest.raises(ValueError, match="no head scalars"):
        m = MeshTransformer(dim=32, depth=1, n_heads=2, targets=t, attention="full")
        m(torch.zeros(1, 3, 2), torch.zeros(1, 3, dtype=torch.long), with_head=True)


def test_padding_does_not_change_the_head(cell_root):
    ds = SteadyDataset(cell_root, TARGETS, scalars=SCALARS, head_scalars=["effective_energy"])
    m = model_for(ds)
    for p in m.head.parameters():
        torch.nn.init.normal_(p, std=0.1)
    alone = m(*inputs(collate([ds[0]])), with_head=True)[1]
    padded = m(*inputs(collate([ds[0], ds[1]])), with_head=True)[1]  # ds[1] is larger
    torch.testing.assert_close(alone[0], padded[0], rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------- end to end

TINY = ["--dim", "32", "--depth", "1", "--n_heads", "2", "--batch_size", "2",
        "--warmup_steps", "2", "--workers", "0", "--no_compile", "--val_vtu_every", "0"]  # fmt: skip


@pytest.fixture
def cell_ckpt(cell_root, tmp_path):
    out = str(tmp_path / "run")
    train.main(["--train", cell_root, "--val", cell_root, "--out", out, "--epochs", "2",
                "--targets", *TARGETS, "--scalars", *SCALARS, "--scalar_cond", "both",
                "--head_scalars", "effective_energy", "--ema", "0.5", *TINY])  # fmt: skip
    return os.path.join(out, "best.pt")


def test_train_scores_fields_and_head_scalars(cell_ckpt):
    with open(os.path.join(os.path.dirname(cell_ckpt), "log.jsonl")) as f:
        last = [json.loads(line) for line in f if '"epoch"' in line][-1]
    rr = [last["val_%s_rrmse" % n] for n in TARGETS + ["effective_energy"]]
    assert last["val_total_error"] == pytest.approx(np.mean(rr), rel=1e-4)
    cfg = torch.load(cell_ckpt, map_location="cpu")["config"]
    assert cfg["baseline_fields"] == ["u1", "u2"] and cfg["head_scalars"] == ["effective_energy"]


def test_predict_and_submission_agree_with_validation(cell_ckpt, cell_root, tmp_path):
    P.main(["--ckpt", cell_ckpt, "--data", cell_root, "--out", str(tmp_path / "pred"),
            "--device", "cpu"])  # fmt: skip
    with open(tmp_path / "pred" / "summary.json") as f:
        summary = json.load(f)
    assert sorted(summary["rrmse"]) == sorted(TARGETS + ["effective_energy"])
    best = torch.load(cell_ckpt, map_location="cpu")["best"]
    assert summary["total_error"] == pytest.approx(best, rel=1e-3)
    with open(tmp_path / "pred" / "sample_000" / "pred_scalars.json") as f:
        assert list(json.load(f)) == ["effective_energy"]

    out = str(tmp_path / "sub.pkl")
    SUB.main(["--ckpt", cell_ckpt, "--data", cell_root, "--out", out, "--device", "cpu"])
    with open(out, "rb") as f:
        sub = pickle.load(f)
    assert sorted(sub[0]) == sorted(TARGETS + ["effective_energy"])
    assert isinstance(sub[0]["effective_energy"], float)
    with open(out[:-4] + ".json") as f:
        report = json.load(f)
    for k in TARGETS + ["effective_energy"]:
        assert report["rrmse"][k] == pytest.approx(summary["rrmse"][k], rel=1e-6)


def test_submission_of_unlabelled_samples_uses_their_baseline(cell_ckpt, tmp_path):
    root = tmp_path / "test"
    _, _, base = write_cell_sample(root / "sample_000007", fields=False)
    model = P.load_model(cell_ckpt, "cpu")
    pred, head = P.predict_sample(model, Sample(str(root / "sample_000007")), with_head=True)
    # The fluctuation the model adds is small next to L X.
    assert np.abs(pred[:, 0] - base["u1"]).max() < 0.5 * np.abs(base["u1"]).max()
    assert list(head) == ["effective_energy"]
    out = str(tmp_path / "sub.pkl")
    SUB.main(["--ckpt", cell_ckpt, "--data", str(root), "--out", out, "--device", "cpu",
              "--expect", "1"])  # fmt: skip


def test_model_with_baseline_refuses_samples_without(cell_ckpt, data_root):
    model = P.load_model(cell_ckpt, "cpu")
    with pytest.raises(ValueError):
        P.check_compatible(model, Sample(os.path.join(data_root, "sample_000")))


# -------------------------------------------------------------- conversion


def test_macro_gradient_is_the_lower_cholesky_factor():
    lo = PD.macro_gradient({"a": 1.2, "b": -0.17, "c": 1.16}, ["a", "b", "c"], "s")
    assert lo[0, 1] == 0 and lo[0, 0] > 0 and lo[1, 1] > 0
    np.testing.assert_allclose(lo @ lo.T, [[1.2, -0.17], [-0.17, 1.16]], rtol=1e-12)
    with pytest.raises(ValueError, match="not positive definite"):
        PD.macro_gradient({"a": 1.0, "b": 2.0, "c": 1.0}, ["a", "b", "c"], "s")
    with pytest.raises(ValueError, match="no scalar c"):
        PD.macro_gradient({"a": 1.0, "b": 0.0}, ["a", "b", "c"], "s")


def test_check_periodic():
    pos = make_mesh(7, 5)[0].astype(np.float64)
    c = (1.1, 0.05, 0.9)
    f = cell_fields(pos, c)
    base = PD.macro_displacement(pos, dict(zip(SCALARS, c)), MACRO, "s")
    PD.check_periodic(pos, f, base, "s")
    wrong = PD.macro_displacement(pos, dict(zip(SCALARS, (1.0, 0.0, 1.0))), MACRO, "s")
    with pytest.raises(ValueError, match="not periodic"):
        PD.check_periodic(pos, f, wrong, "s")


@pytest.mark.parametrize(
    "value",
    ['{"fields": ["u1"], "scalars": ["a", "b", "c"]}', '{"fields": ["u", "u"], '
     '"scalars": ["a", "b", "c"]}', '{"fields": ["u", "v"]}', "[1]"],
)
def test_parse_macro_errors(value):
    with pytest.raises(Exception, match="expected a JSON object"):
        PD.parse_macro(value)


def test_conversion_writes_the_macroscopic_baseline(tmp_path):
    """A periodic cell (the box of test_plaid_dataset with its hole):
    labelled samples get the baseline after the periodicity check, test
    samples get it from their scalars alone."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("yaml")
    from tests.test_plaid_dataset import make_profile_mesh, make_sample, node

    pos, _, _ = make_profile_mesh()
    box = pos - pos.min(0)
    span = box.max(0)
    blobs, cs = [], []
    for i in range(4):
        smp = make_sample(i, with_fields=False,
                          bc_names={"Ext_bound": "Ext", "Airfoil": "Holes"})  # fmt: skip
        zbc = PD.child(PD.zone_of(smp, "s"), "ZoneBC_t")
        zbc[2] = [bc for bc in zbc[2] if bc[0] != "Inlet"]
        c = (1.0 + 0.1 * i, 0.05 * i, 1.1)
        cs.append(c)
        smp["scalars"] = {np.str_(k): np.float64(v) for k, v in zip(SCALARS, c)}
        if i < 3:
            lo = np.linalg.cholesky(np.array([[c[0], c[1]], [c[1], c[2]]]))
            w = 0.01 * np.sin(2 * np.pi * box[:, 0] / span[0]) * np.cos(2 * np.pi * box[:, 1] / span[1])
            u = box @ lo.T
            sol = PD.child(PD.zone_of(smp, "s"), name="PointData")
            sol[2] += [node("u1", u[:, 0] + w), node("u2", u[:, 1] + w), node("psi", 1 + w)]
            smp["scalars"][np.str_("effective_energy")] = np.float64(10.0 + i)
        blobs.append(pickle.dumps(smp))
    root = tmp_path / "hf"
    os.makedirs(root / "data")
    pq.write_table(pa.table({"sample": pa.array(blobs, pa.binary())}),
                   str(root / "data" / "all-00000.parquet"))  # fmt: skip
    with open(root / "README.md", "w") as f:
        f.write("---\ndataset_info:\n  description:\n    split:\n"
                "      DOE_train: [0, 1, 2]\n      DOE_test: [3]\n---\n")  # fmt: skip
    dst = tmp_path / "out"
    PD.main([
        "--config", os.path.join(os.path.dirname(__file__), "..", "configs", "plaid",
                                 "2d_multiscale_hyperelasticity.json"),
        "--src", str(root), "--dst", str(dst), "--val_fraction", "0.34", "--workers", "1",
        "--bc_node_types", json.dumps({"Ext": "periodic", "Holes": "free"}),
    ])  # fmt: skip
    with open(dst / "splits.json") as f:
        splits = json.load(f)
    assert splits["DOE_test"] == ["sample_000003"] and len(splits["train"]) == 2
    s = Sample(str(dst / "train" / splits["train"][0]))
    assert s.baseline_names == ["u1", "u2"] and set(np.unique(s.node_type)) == {0, FREE, PERIODIC}
    assert s.geometry_names == ["wall_distance", "wall_normal_x", "wall_normal_y"]
    t = Sample(str(dst / "DOE_test" / "sample_000003"))
    lo = np.linalg.cholesky(np.array([[cs[3][0], cs[3][1]], [cs[3][1], cs[3][2]]]))
    np.testing.assert_allclose(t.baseline, box @ lo.T, rtol=1e-5, atol=1e-6)
    assert t.targets == [] and "effective_energy" not in t.scalars
