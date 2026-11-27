"""The PLAID competition metric (RRMSE, total_error) and the submission file:
format, sample order, and the same score from training, predict and the
file itself."""

import json
import os
import pickle

import numpy as np
import pytest

from nest.data.dataset import SteadyDataset
from nest.inference import metric
from nest.inference import predict as P
from nest.inference import submission as S
from nest.training import train
from tests.synthetic import write_steady_sample
from tests.test_predict import ckpt  # noqa: F401 (fixture)

# ------------------------------------------------------------------- metric


def test_rrmse_formula():
    # Sample 1: errors 1, 1 on |ref|_inf = 2 -> 1/4. Sample 2: errors 0, 3 on
    # |ref|_inf = 10 -> (9/2)/100.
    truth = [{"p": np.array([2.0, -1.0])}, {"p": np.array([-10.0, 5.0])}]
    pred = [{"p": np.array([1.0, 0.0])}, {"p": np.array([-10.0, 8.0])}]
    terms = [metric.sample_terms(p, t) for p, t in zip(pred, truth)]
    assert terms[0]["p"] == pytest.approx(0.25) and terms[1]["p"] == pytest.approx(0.045)
    r = metric.rrmse(terms)
    assert r["p"] == pytest.approx(np.sqrt((0.25 + 0.045) / 2))
    assert metric.total_error({"a": 0.1, "b": 0.3}) == pytest.approx(0.2)


OUT_FIELDS = ["Mach", "Pressure", "Velocity-x", "Velocity-y"]


def official_metric(reference_split, prediction_split):
    """The competition's scoring function, as published on the Space
    (out_fields_names made explicit)."""
    out_fields_names = OUT_FIELDS
    assert len(reference_split) == len(prediction_split)
    errors = {name: 0.0 for name in out_fields_names}
    n_samples = len(reference_split)
    for i in range(n_samples):
        for fn in out_fields_names:
            errors[fn] += (np.linalg.norm(prediction_split[i][fn] - reference_split[i][fn]) ** 2) / (
                reference_split[i][fn].shape[0]
                * np.linalg.norm(reference_split[i][fn], ord=np.inf) ** 2
            )
    for fn in out_fields_names:
        errors[fn] = np.sqrt(errors[fn] / n_samples)
    return errors


def test_metric_is_the_official_one():
    rng = np.random.default_rng(0)
    ref, pred = [], []
    for n in (37, 50, 41):  # meshes of different sizes, fields of different scales
        r = {f: rng.normal(loc=10.0 ** k, scale=1 + k, size=n) for k, f in enumerate(OUT_FIELDS)}
        ref.append(r)
        pred.append({f: v + 0.05 * rng.normal(size=n) for f, v in r.items()})
    expected = official_metric(ref, pred)
    by_field, total, _ = S.score_submission(pred, ref)
    assert by_field == pytest.approx(expected, rel=1e-12)
    assert total == pytest.approx(np.mean(list(expected.values())), rel=1e-12)


def test_rrmse_is_relative_per_sample():
    rng = np.random.default_rng(0)
    ref, err = rng.normal(size=50), 0.01 * rng.normal(size=50)
    small = metric.sample_terms({"f": ref + err}, {"f": ref})
    big = metric.sample_terms({"f": 1e4 * (ref + err)}, {"f": 1e4 * ref})
    assert small["f"] == pytest.approx(big["f"])


def test_sample_terms_errors():
    with pytest.raises(ValueError, match="no prediction for b"):
        metric.sample_terms({"a": np.zeros(2)}, {"a": np.ones(2), "b": np.ones(2)})
    with pytest.raises(ValueError, match="prediction"):
        metric.sample_terms({"a": np.zeros(3)}, {"a": np.ones(2)})


def test_validation_matches_the_metric(ckpt, data_root):  # noqa: F811
    """The batched (padded) val_total_error is the per-sample metric."""
    model = P.load_model(ckpt, "cpu")
    ds = SteadyDataset(data_root)
    args = train.parse_args(["--train", "x", "--amp", "none", "--val_vtu_every", "0",
                             "--batch_size", "2"])  # fmt: skip
    res = train.validate(model, ds, args, "cpu")
    terms = []
    for s in ds.samples:
        pred = P.split_fields(model.targets, P.predict_sample(model, s))
        terms.append(metric.sample_terms(pred, P.split_fields(model.targets, s.fields)))
    by_field = metric.rrmse(terms)
    for name, r in by_field.items():
        assert res["val_%s_rrmse" % name] == pytest.approx(r, rel=1e-4)
    assert res["val_total_error"] == pytest.approx(metric.total_error(by_field), rel=1e-4)


# --------------------------------------------------------------- submission


def run(ckpt, data, out, *extra):  # noqa: F811
    S.main(["--ckpt", ckpt, "--data", str(data), "--out", str(out), "--device", "cpu", *extra])
    with open(out, "rb") as f:
        sub = pickle.load(f)
    with open(os.path.splitext(str(out))[0] + ".json") as f:
        return sub, json.load(f)


def test_rehearsal_file_and_score(ckpt, data_root, tmp_path):  # noqa: F811
    sub, report = run(ckpt, data_root, tmp_path / "sub" / "valid.pkl", "--expect", "3")
    model = P.load_model(ckpt, "cpu")
    ds = SteadyDataset(data_root)
    assert isinstance(sub, list) and len(sub) == 3
    assert report["samples"] == ["sample_000", "sample_001", "sample_002"]
    for entry, s in zip(sub, ds.samples):
        assert sorted(entry) == ["pressure", "velocity"]
        assert entry["pressure"].dtype == np.float64 and entry["pressure"].shape == (len(s.pos),)
        np.testing.assert_allclose(
            entry["pressure"], P.predict_sample(model, s)[:, 0], rtol=1e-6
        )
    # Same score as predict.py on the same samples.
    out = tmp_path / "pred"
    P.main(["--ckpt", ckpt, "--data", data_root, "--out", str(out), "--device", "cpu"])
    with open(out / "summary.json") as f:
        summary = json.load(f)
    assert report["total_error"] == pytest.approx(summary["total_error"], rel=1e-6)
    assert report["rrmse"] == pytest.approx(summary["rrmse"], rel=1e-6)
    assert sorted(report["rrmse_by_sample"]) == report["samples"]


def test_samples_in_id_order(ckpt, tmp_path):  # noqa: F811
    test = tmp_path / "test"
    for i in (310, 9, 300):  # written out of order; 9 sorts after 300 as text
        write_steady_sample(test / ("sample_%d" % i), seed=i, fields=False)
    sub, report = run(ckpt, test, tmp_path / "t.pkl")
    assert report["samples"] == ["sample_9", "sample_300", "sample_310"]
    assert "total_error" not in report and len(sub) == 3


def test_checks_against_splits_json(ckpt, tmp_path):  # noqa: F811
    root = tmp_path / "dataset"
    for i in (300, 301):
        write_steady_sample(root / "test" / ("sample_%06d" % i), seed=i, fields=False)
    splits = {"test": ["sample_000300", "sample_000301"]}
    (root / "splits.json").write_text(json.dumps(splits))
    sub, _ = run(ckpt, root / "test", tmp_path / "ok.pkl")
    assert len(sub) == 2
    splits["test"].append("sample_000302")  # converted only in part
    (root / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(SystemExit, match="missing: \\['sample_000302'\\]"):
        run(ckpt, root / "test", tmp_path / "bad.pkl")


def test_order_of_splits_json(ckpt, tmp_path):  # noqa: F811
    """The order of the dataset card (kept in splits.json), even unsorted."""
    root = tmp_path / "dataset"
    listed = ["sample_000302", "sample_000300", "sample_000301"]
    for name in listed:
        write_steady_sample(root / "test" / name, seed=int(name[-3:]), fields=False)
    (root / "splits.json").write_text(json.dumps({"test": listed}))
    _, report = run(ckpt, root / "test", tmp_path / "t.pkl")
    assert report["samples"] == listed


def test_refuses_wrong_count(ckpt, data_root, tmp_path):  # noqa: F811
    with pytest.raises(SystemExit, match="has 3 samples, the competition expects 100"):
        run(ckpt, data_root, tmp_path / "x.pkl", "--expect", "100")
    assert not (tmp_path / "x.pkl").exists()


def test_check_submission():
    good = [{"a": np.zeros(3)}, {"a": np.ones(2)}]
    S.check_submission(good, ["a"], [3, 2])
    bad = [
        ([{"a": np.zeros(3)}], "list of 2"),
        ([{"a": np.zeros(3)}, {"b": np.ones(2)}], "fields"),
        ([{"a": np.zeros(3)}, {"a": np.ones(2, np.float32)}], "float64"),
        ([{"a": np.zeros(3)}, {"a": np.ones(4)}], "float64 \\[2\\]"),
        ([{"a": np.zeros(3)}, {"a": np.array([1.0, np.nan])}], "non-finite"),
    ]
    for sub, message in bad:
        with pytest.raises(ValueError, match=message):
            S.check_submission(sub, ["a"], [3, 2])
