"""What Tensile2d-like datasets need: per-sample input scalars, output
scalars derived from the fields (and their metric), the structural
mechanics node types, the dataset-specific conversion options, and
checkpoints from before them."""

import json
import os
import pickle

import numpy as np
import pytest
import torch

from nest.data import dataset as D
from nest.data.dataset import DeviceBatches, Sample, SteadyDataset, collate
from nest.data.storage import FIXED, FREE, LOADED, ROLLER, write_sample
from nest.inference import metric
from nest.inference import predict as P
from nest.inference import scalars as S
from nest.inference import submission as SUB
from nest.model.transformer import MeshTransformer
from nest.training import train
from tests.synthetic import make_mesh

SCALARS = ["P", "E"]
OUT_SCALARS = {
    "max_vm": {"of": "von_mises"},
    "max_u2_top": {"of": "U2", "on": ["loaded"]},
}
TARGETS = ["U1", "U2", "sig11", "sig22", "sig12"]


def write_tensile_sample(path, nx=6, ny=4, seed=0, fields=True):
    """A plate: bottom roller, bottom-left corner fixed, top loaded, sides
    free; displacements and stresses scaled by the load P / E."""
    pos, cells, _ = make_mesh(nx, ny)
    x, y = pos[:, 0].astype(np.float64), pos[:, 1].astype(np.float64)
    nt = np.zeros(len(pos), np.int64)
    nt[np.isclose(x, 0) | np.isclose(x, x.max())] = FREE
    nt[np.isclose(y, 0)] = ROLLER
    nt[np.isclose(y, y.max())] = LOADED
    nt[np.isclose(x, 0) & np.isclose(y, 0)] = FIXED
    rng = np.random.default_rng(seed)
    p, e = 1.0 + rng.random(), 10.0 + 5 * rng.random()
    f = {
        "U1": p / e * x * y,
        "U2": p / e * y * (1 + 0.1 * x),
        "sig11": p * np.sin(x),
        "sig22": p * (1 + 0.2 * y),
        "sig12": 0.1 * p * x,
    }
    sc = {"P": p, "E": e}
    if fields:
        vm = np.sqrt(f["sig11"] ** 2 - f["sig11"] * f["sig22"] + f["sig22"] ** 2
                     + 3 * f["sig12"] ** 2)  # fmt: skip
        sc["max_vm"] = float(vm.max())
        sc["max_u2_top"] = float(f["U2"][nt == LOADED].max())
    write_sample(str(path), pos, cells, nt, f if fields else {}, scalars=sc)
    return f, sc, nt


@pytest.fixture
def tensile_root(tmp_path):
    root = tmp_path / "tensile"
    for k, (nx, ny) in enumerate(((6, 4), (7, 5), (5, 4), (6, 5))):
        write_tensile_sample(root / ("sample_%03d" % k), nx, ny, seed=k)
    return str(root)


# --------------------------------------------------------------- storage


def test_scalars_are_stored_and_read(tmp_path):
    _, sc, _ = write_tensile_sample(tmp_path / "s")
    s = Sample(str(tmp_path / "s"))
    assert s.scalars == pytest.approx(sc)
    np.testing.assert_allclose(s.scalar_vector(["E", "P"]), [sc["E"], sc["P"]], rtol=1e-6)
    with pytest.raises(ValueError, match="scalars nu not found"):
        s.scalar_vector(["nu"])


def test_non_finite_scalar_is_refused(tmp_path):
    pos, cells, nt = make_mesh()
    with pytest.raises(ValueError, match="non-finite scalar 'P'"):
        write_sample(str(tmp_path / "s"), pos, cells, nt, {}, scalars={"P": float("nan")})


def test_mechanics_node_types_and_aliases():
    assert [D.node_type_number(n) for n in ("fixed", "roller", "loaded", "free")] == [
        FIXED, ROLLER, LOADED, FREE,
    ]  # fmt: skip
    assert D.node_type_number("interior") == D.node_type_number("solid") == D.NORMAL
    assert D.node_type_number("12") == 12 and D.node_type_name(0) == "fluid"
    assert D.NUM_NODE_TYPES > FREE and D.LEGACY_NUM_NODE_TYPES == 9


# ----------------------------------------------------------- dataset, model


def test_dataset_items_and_batches_carry_the_scalars(tensile_root):
    ds = SteadyDataset(tensile_root, TARGETS, scalars=SCALARS)
    assert ds.scalar_names == SCALARS and ds[0]["scalars"].shape == (2,)
    batch = collate([ds[0], ds[1]])
    assert batch["scalars"].shape == (2, 2)  # stacked, not padded per node
    db = DeviceBatches(ds, "cpu").make_batch(torch.tensor([1, 0]))
    torch.testing.assert_close(db["scalars"], batch["scalars"].flip(0))
    stats = D.compute_stats(ds)
    torch.testing.assert_close(
        stats["scalar_mean"], torch.tensor(np.stack(ds.scalars).mean(0), dtype=torch.float32)
    )


def test_missing_scalar_is_an_error(tensile_root):
    with pytest.raises(ValueError, match="scalars nu not found"):
        SteadyDataset(tensile_root, TARGETS, scalars=["nu"])


def test_model_output_depends_on_the_scalars(tensile_root):
    ds = SteadyDataset(tensile_root, TARGETS, scalars=SCALARS)
    model = MeshTransformer(dim=32, depth=1, n_heads=2, targets=ds.targets, scalars=SCALARS)
    torch.nn.init.normal_(model.decoder.weight)  # not the zero init
    b = collate([ds[0]])
    args = (b["pos"], b["node_type"], b["geometry"], b["mask"], b["nbr"], b["nbr_mask"])
    out = model(*args, b["scalars"])
    assert not torch.allclose(out, model(*args, b["scalars"] + 1))
    assert model.encoder[0].in_features == D.NUM_NODE_TYPES + 2 + len(SCALARS)
    with pytest.raises(ValueError, match="needs scalars"):
        model(*args)


def test_legacy_checkpoint_loads(tmp_path, data_root):
    """A checkpoint from before num_node_types and the input scalars."""
    ds = SteadyDataset(data_root)
    model = MeshTransformer(dim=32, depth=1, n_heads=2, targets=ds.targets,
                            geometry=ds.feature_names, num_node_types=9)  # fmt: skip
    cfg = dict(model.config)
    del cfg["num_node_types"], cfg["scalars"]
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("scalar_")}
    path = str(tmp_path / "old.pt")
    torch.save({"model": state, "config": cfg}, path)
    loaded = P.load_model(path, "cpu")
    assert loaded.num_node_types == 9 and loaded.out_scalars == {}
    s = ds.samples[0]
    np.testing.assert_allclose(P.predict_sample(loaded, s), P.predict_sample(model.eval(), s))


# ---------------------------------------------------------- output scalars


def test_derive_von_mises_and_restricted_max(tmp_path):
    f, sc, nt = write_tensile_sample(tmp_path / "s")
    targets = [(n, 1) for n in TARGETS]
    spec = S.parse_spec({**OUT_SCALARS, "min_s11": {"of": "sig11", "reduce": "min"},
                         "mean_u1": {"of": "U1", "reduce": "mean"}}, targets)  # fmt: skip
    fields = np.stack([f[n] for n in TARGETS], 1)
    got = S.derive_numpy(spec, targets, fields, nt)
    assert got["max_vm"] == pytest.approx(sc["max_vm"], rel=1e-12)
    assert got["max_u2_top"] == pytest.approx(sc["max_u2_top"], rel=1e-12)
    assert got["min_s11"] == pytest.approx(f["sig11"].min())
    assert got["mean_u1"] == pytest.approx(f["U1"].mean())


def test_derive_ignores_padding():
    targets = [("U2", 1)]
    spec = S.parse_spec({"m": {"of": "U2"}}, targets)
    fields = torch.tensor([[[1.0], [2.0], [99.0]]])
    mask = torch.tensor([[True, True, False]])
    out = S.derive(spec, targets, fields, torch.zeros(1, 3, dtype=torch.long), mask)
    assert out["m"].item() == 2.0


def test_component_of_a_vector_field():
    targets = [("U", 2)]
    spec = S.parse_spec({"m": {"of": "U[1]"}}, targets)
    fields = np.array([[1.0, -3.0], [5.0, 4.0]])
    assert S.derive_numpy(spec, targets, fields, np.zeros(2, np.int64))["m"] == 4.0


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"m": {"of": "q"}}, "neither a target field"),
        ({"m": {"of": "U"}}, "has 2 components"),
        ({"m": {"of": "U[2]"}}, "has 2 components"),
        ({"m": {"of": "von_mises"}}, "needs the target fields sig11, sig22, sig12"),
        ({"m": {"of": "s", "reduce": "sum"}}, "reduce must be"),
        ({"m": {"of": "s", "on": ["rock"]}}, "unknown node type"),
        ({"m": {"of": "s", "where": 1}}, "unknown keys"),
        ({"m": "s"}, "must be an object"),
    ],
)
def test_parse_spec_errors(spec, message):
    with pytest.raises(ValueError, match=message):
        S.parse_spec(spec, [("U", 2), ("s", 1)])


def test_scalar_metric():
    t = metric.scalar_terms({"a": 9.0, "b": 1.0}, {"a": 10.0, "b": 1.0})
    assert t == pytest.approx({"a": 0.01, "b": 0.0})
    with pytest.raises(ValueError, match="no prediction for b"):
        metric.scalar_terms({"a": 1.0}, {"a": 1.0, "b": 1.0})


# ------------------------------------------------------------- end to end

TINY = ["--dim", "32", "--depth", "1", "--n_heads", "2", "--batch_size", "2",
        "--warmup_steps", "2", "--workers", "0", "--no_compile", "--val_vtu_every", "0"]  # fmt: skip


@pytest.fixture
def tensile_ckpt(tensile_root, tmp_path):
    out = str(tmp_path / "run")
    train.main([
        "--train", tensile_root, "--val", tensile_root, "--out", out, "--epochs", "2",
        "--targets", *TARGETS, "--scalars", *SCALARS,
        "--out_scalars", json.dumps(OUT_SCALARS),
        "--zero_on", json.dumps({"U1": ["fixed"], "U2": ["roller", "fixed"]}),
        "--loss_weights", json.dumps({"sig12": 0.5}),
        *TINY,
    ])  # fmt: skip
    return os.path.join(out, "best.pt")


def test_train_scores_the_output_scalars(tensile_ckpt):
    with open(os.path.join(os.path.dirname(tensile_ckpt), "log.jsonl")) as f:
        last = [json.loads(line) for line in f if '"epoch"' in line][-1]
    names = TARGETS + list(OUT_SCALARS)
    rr = [last["val_%s_rrmse" % n] for n in names]
    assert last["val_total_error"] == pytest.approx(np.mean(rr), rel=1e-4)
    ckpt = torch.load(tensile_ckpt, map_location="cpu")
    assert list(ckpt["out_scalars"]) == list(OUT_SCALARS)
    assert ckpt["config"]["scalars"] == SCALARS


def test_predict_and_submission_agree_with_validation(tensile_ckpt, tensile_root, tmp_path):
    with open(os.path.join(os.path.dirname(tensile_ckpt), "log.jsonl")) as f:
        last = [json.loads(line) for line in f if '"epoch"' in line][-1]
    P.main(["--ckpt", tensile_ckpt, "--data", tensile_root, "--out", str(tmp_path / "pred"),
            "--device", "cpu"])  # fmt: skip
    with open(tmp_path / "pred" / "summary.json") as f:
        summary = json.load(f)
    assert sorted(summary["rrmse"]) == sorted(TARGETS + list(OUT_SCALARS))
    # best.pt is the best epoch, not necessarily the last: compare with the
    # checkpoint's own score.
    best = torch.load(tensile_ckpt, map_location="cpu")["best"]
    assert summary["total_error"] == pytest.approx(best, rel=1e-3)
    assert os.path.exists(tmp_path / "pred" / "sample_000" / "pred_scalars.json")

    out = str(tmp_path / "sub.pkl")
    SUB.main(["--ckpt", tensile_ckpt, "--data", tensile_root, "--out", out, "--device", "cpu",
              "--fields", "U1", "U2", "--scalars", "max_vm"])  # fmt: skip
    with open(out, "rb") as f:
        sub = pickle.load(f)
    assert sorted(sub[0]) == ["U1", "U2", "max_vm"] and isinstance(sub[0]["max_vm"], float)
    with open(out[:-4] + ".json") as f:
        report = json.load(f)
    for k in ("U1", "U2", "max_vm"):
        assert report["rrmse"][k] == pytest.approx(summary["rrmse"][k], rel=1e-6)
    assert last  # the run logged epochs


def test_submission_refuses_unknown_scalars(tensile_ckpt, tensile_root, tmp_path):
    with pytest.raises(SystemExit, match="not output scalars"):
        SUB.main(["--ckpt", tensile_ckpt, "--data", tensile_root, "--out",
                  str(tmp_path / "s.pkl"), "--device", "cpu", "--scalars", "max_q"])  # fmt: skip


def test_check_submission_with_scalars():
    good = [{"a": np.zeros(3), "m": 1.0}]
    SUB.check_submission(good, ["a"], [3], ["m"])
    with pytest.raises(ValueError, match="finite float"):
        SUB.check_submission([{"a": np.zeros(3), "m": np.zeros(1)}], ["a"], [3], ["m"])
    with pytest.raises(ValueError, match="expected"):
        SUB.check_submission(good, ["a"], [3])


# ------------------------------------------------------------- conversion


def test_conversion_with_tensile_options(tmp_path):
    """Renamed boundary conditions with mechanics node types, an unlabelled
    boundary (the hole) as free nodes and wall, no arc length, named
    train / test splits, and the scalars."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("yaml")
    from nest.preprocessing import plaid_dataset as PD
    from tests.test_plaid_dataset import make_profile_mesh, make_sample

    blobs = []
    for i in range(4):
        smp = make_sample(i, with_fields=i < 3,
                          bc_names={"Ext_bound": "Side", "Inlet": "Bottom"})  # fmt: skip
        zbc = PD.child(PD.zone_of(smp, "s"), "ZoneBC_t")
        zbc[2] = [bc for bc in zbc[2] if bc[0] != "Airfoil"]  # the hole: no BC
        smp["scalars"] = {np.str_("P"): np.float64(-40.0 - i)}
        if i < 3:
            smp["scalars"][np.str_("max_x")] = np.float64(i)
        blobs.append(pickle.dumps(smp))
    root = tmp_path / "hf"
    os.makedirs(root / "data")
    table = pa.table({"sample": pa.array(blobs, pa.binary())})
    pq.write_table(table, str(root / "data" / "all-00000.parquet"))
    with open(root / "README.md", "w") as f:
        f.write("---\ndataset_info:\n  description:\n    split:\n"
                "      train_3: [0, 1, 2]\n      train_1: [0]\n      test: [3]\n---\n")  # fmt: skip
    dst = tmp_path / "out"
    PD.main([
        "--src", str(root), "--dst", str(dst), "--val_fraction", "0.34",
        "--train_split", "train_3", "--test_splits", "test",
        "--bc_node_types", json.dumps({"Side": "free", "Bottom": "fixed"}),
        "--free_node_type", "loaded", "--wall", "free", "--no_arclength", "--workers", "1",
    ])  # fmt: skip
    with open(dst / "splits.json") as f:
        splits = json.load(f)
    assert len(splits["train"]) == 2 and splits["test"] == ["sample_000003"]
    pos, _, bcs = make_profile_mesh()
    s = Sample(str(dst / "train" / splits["train"][0]))
    assert (s.node_type[bcs["Airfoil"]] == LOADED).all()
    assert (s.node_type[bcs["Inlet"]] == FIXED).all()
    assert s.geometry_names == ["wall_distance", "wall_normal_x", "wall_normal_y"]
    hole_center = np.array([0.25, -0.25])
    far = np.argmax(np.linalg.norm(pos - hole_center, axis=1))
    assert s.geometry[bcs["Airfoil"], 0] == pytest.approx(0, abs=1e-12)
    assert s.geometry[far, 0] > 1.0
    assert set(s.scalars) == {"P", "max_x"}
    t = Sample(str(dst / "test" / "sample_000003"))
    assert t.scalars == {"P": -43.0}
