"""Predictions of a trained model on validation (scored) and test samples."""

import csv
import json
import os

import numpy as np
import pytest
import torch

from nest.data.dataset import Sample, SteadyDataset, collate
from nest.inference import predict as P
from nest.training import train
from tests.synthetic import write_steady_sample


def randomize(model):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


@pytest.fixture
def ckpt(data_root, tmp_path):
    """A random model trained on data_root's layout, saved like train.py does."""
    args = train.parse_args(["--train", data_root, "--dim", "32", "--depth", "1",
                             "--n_heads", "2"])  # fmt: skip
    model = randomize(train.build_model(args, SteadyDataset(data_root)))
    path = str(tmp_path / "model.pt")
    torch.save({"model": model.state_dict(), "config": model.config}, path)
    return path


def test_load_model_round_trip(ckpt, data_root):
    model = P.load_model(ckpt, "cpu")
    assert not model.training
    ds = SteadyDataset(data_root)
    b = collate([ds[0]])
    ref = torch.load(ckpt)["model"]
    assert torch.equal(model.field_std, ref["field_std"])
    out = model.predict(b["pos"], b["node_type"], b["geometry"], b["mask"], b["nbr"], b["nbr_mask"])
    assert out.shape == (1, 24, 3)


def test_predict_sample_matches_batched_model(ckpt, data_root):
    model = P.load_model(ckpt, "cpu")
    ds = SteadyDataset(data_root)
    b = collate([ds[1]])
    ref = model.predict(b["pos"], b["node_type"], b["geometry"], b["mask"], b["nbr"], b["nbr_mask"])[0]
    pred = P.predict_sample(model, ds.samples[1])
    np.testing.assert_allclose(pred, ref.numpy(), rtol=1e-5, atol=1e-5)


def test_predict_refuses_other_geometry(ckpt, tmp_path):
    write_steady_sample(tmp_path / "s", geometry=False)
    model = P.load_model(ckpt, "cpu")
    with pytest.raises(ValueError, match="needs the geometry features"):
        P.predict_sample(model, Sample(str(tmp_path / "s"), []))
    write_steady_sample(tmp_path / "t", nx=4, ny=3, nz=3)
    with pytest.raises(ValueError, match="is 3D but the model was trained on 2D"):
        P.predict_sample(model, Sample(str(tmp_path / "t"), []))


def test_rmse_and_split_fields():
    targets = [["p", 1], ["v", 2]]
    pred = np.array([[1.0, 0.0, 0.0], [3.0, 2.0, 2.0]])
    truth = np.zeros_like(pred)
    assert P.rmse(targets, pred, truth) == {"p": pytest.approx(np.sqrt(5)), "v": pytest.approx(np.sqrt(2))}
    f = P.split_fields(targets, pred)
    assert f["p"].shape == (2,) and f["v"].shape == (2, 2)


def test_main_scores_validation_samples(ckpt, data_root, tmp_path):
    out = tmp_path / "pred"
    P.main(["--ckpt", ckpt, "--data", data_root, "--out", str(out), "--device", "cpu", "--write_vtu"])
    model = P.load_model(ckpt, "cpu")
    for name in ("sample_000", "sample_001", "sample_002"):
        pred = np.load(out / name / "pred.npz")
        assert sorted(pred.files) == ["pressure", "velocity"]
        s = Sample(os.path.join(data_root, name))
        assert pred["pressure"].shape == (len(s.pos),)
        assert pred["velocity"].shape == (len(s.pos), 2)
        np.testing.assert_allclose(
            pred["pressure"], P.predict_sample(model, s)[:, 0], rtol=1e-5, atol=1e-6
        )
        assert (out / name / "pred.vtu").exists()
    with open(out / "errors.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["sample"] for r in rows] == ["sample_000", "sample_001", "sample_002"]
    with open(out / "summary.json") as f:
        summary = json.load(f)
    assert summary["samples"] == summary["scored"] == 3
    assert summary["rmse_mean"]["velocity"] == pytest.approx(
        np.mean([float(r["velocity_rmse"]) for r in rows]), rel=1e-4
    )


def test_main_predicts_test_samples_without_truth(ckpt, tmp_path):
    test = tmp_path / "test"
    for k in range(2):
        write_steady_sample(test / ("sample_%03d" % k), seed=k, fields=False)
    out = tmp_path / "pred"
    P.main(["--ckpt", ckpt, "--data", str(test), "--out", str(out), "--device", "cpu", "--write_vtu"])
    assert (out / "sample_001" / "pred.npz").exists()
    assert not (out / "errors.csv").exists()
    with open(out / "summary.json") as f:
        assert json.load(f) == {"samples": 2, "scored": 0}


def test_write_vtu_contents(ckpt, sample_dir, tmp_path):
    meshio = pytest.importorskip("meshio")
    model = P.load_model(ckpt, "cpu")
    s = Sample(sample_dir)
    pred = P.predict_sample(model, s)
    P.write_vtu(s, model.targets, pred, str(tmp_path / "x.vtu"), truth=s.fields)
    m = meshio.read(str(tmp_path / "x.vtu"))
    assert m.points.shape == (24, 3) and (m.points[:, 2] == 0).all()
    assert m.point_data["velocity"].shape == (24, 3)  # 2D vectors padded with z = 0
    np.testing.assert_allclose(m.point_data["pressure_error"], pred[:, 0] - s.fields[:, 0], rtol=1e-5)
    np.testing.assert_array_equal(m.point_data["node_type"], s.node_type)


def test_main_without_samples(ckpt, tmp_path):
    with pytest.raises(SystemExit, match="no preprocessed samples"):
        P.main(["--ckpt", ckpt, "--data", str(tmp_path), "--device", "cpu"])
