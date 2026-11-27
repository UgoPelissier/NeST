"""Rotary embedding in the body-fitted frame (arc length along the wall, log
wall distance): input features, BodyRope, the rope_frame options of the
model, and training / prediction with them."""

import json
import os

import numpy as np
import pytest
import torch

from nest.data import dataset as D
from nest.data.dataset import Sample, SteadyDataset, collate
from nest.data.storage import write_sample
from nest.inference import predict as P
from nest.model import transformer as T
from nest.model.transformer import MeshTransformer
from nest.training import train
from tests.synthetic import LX, LY, make_mesh
from tests.test_training import TINY, read_log

BODY_GEOMETRY = ["wall_distance", "wall_normal_x", "wall_normal_y", "wall_arclength"]


def body_geometry(pos):
    x, y = pos[:, 0].astype(np.float64), pos[:, 1].astype(np.float64)
    return dict(zip(BODY_GEOMETRY, (y, np.zeros_like(y), np.ones_like(y), np.mod(x / LX, 1.0))))


def write_body_samples(root, n=3):
    for k in range(n):
        pos, cells, node_type = make_mesh(6 + k, 4)
        x, y = pos[:, 0], pos[:, 1]
        fields = {"p": (1 + 0.3 * k) * (LX - x), "u": y * (LY - y)}
        write_sample(os.path.join(root, "sample_%03d" % k), pos, cells, node_type, fields,
                     body_geometry(pos))  # fmt: skip
    return str(root)


@pytest.fixture
def body_root(tmp_path):
    return write_body_samples(tmp_path / "body")


def model_for(ds, **kw):
    kw = {"dim": 32, "depth": 2, "n_heads": 4, **kw}
    m = MeshTransformer(ndim=ds.ndim, targets=ds.targets, geometry=ds.feature_names, **kw)
    m.set_stats(D.compute_stats(ds))
    return m


def inputs(b):
    return [b[k] for k in ("pos", "node_type", "geometry", "mask", "nbr", "nbr_mask")]


# ------------------------------------------------------------------ features


def test_periodic_feature_names_and_values(body_root):
    assert D.feature_names(BODY_GEOMETRY) == [
        "wall_distance", "wall_normal_x", "wall_normal_y", "log_wall_distance",
        "cos_wall_arclength", "sin_wall_arclength",
    ]  # fmt: skip
    # Without the arc length, the features are those of the older data.
    assert D.feature_names(BODY_GEOMETRY[:3]) == BODY_GEOMETRY[:3] + ["log_wall_distance"]
    s = Sample(os.path.join(body_root, "sample_000"))
    f = s.features()
    arc = s.geometry[:, 3].astype(np.float64)
    np.testing.assert_allclose(f[:, 4], np.cos(2 * np.pi * arc), atol=1e-6)
    np.testing.assert_allclose(f[:, 5], np.sin(2 * np.pi * arc), atol=1e-6)
    np.testing.assert_allclose(f[:, :3], s.geometry[:, :3])


# ------------------------------------------------------------------ BodyRope


def test_harmonics():
    assert T.harmonics(8, 128).tolist() == [1, 2, 4, 8, 16, 32, 64, 128]
    h = T.harmonics(6, 3).tolist()  # more pairs than harmonics up to 3
    assert h[0] == 1 and all(b > a for a, b in zip(h, h[1:]))


def test_body_rope_is_periodic_around_the_wall():
    rope = T.BodyRope(16, 128, 0.25, 32.0)
    d = torch.tensor([[1e-3, 1e-3]])
    s = torch.tensor([[0.0, 1.0 - 1e-7]])
    cos, sin = rope(d, torch.cos(2 * np.pi * s), torch.sin(2 * np.pi * s))
    assert cos.shape == (1, 1, 2, 8)
    torch.testing.assert_close(cos[..., 0, :], cos[..., 1, :], atol=1e-3, rtol=0)
    torch.testing.assert_close(sin[..., 0, :], sin[..., 1, :], atol=1e-3, rtol=0)


def rope_scores(rope, d, s, q, k):
    """q_i . k_j after the rotary embedding, [N, N]."""
    ang = 2 * np.pi * s
    cos, sin = rope(d[None], torch.cos(ang)[None], torch.sin(ang)[None])
    qr = T.apply_rope(q[None, None], cos, sin)[0, 0]
    kr = T.apply_rope(k[None, None], cos, sin)[0, 0]
    return qr @ kr.T


def test_body_rope_is_relative_in_arclength_and_log_distance():
    """Moving the start of the arc length, or scaling every wall distance by
    the same factor, leaves the attention scores unchanged: they only depend
    on how far along the wall, and how many times closer to it."""
    g = torch.Generator().manual_seed(0)
    rope = T.BodyRope(16, 64, 0.25, 32.0).double()
    n = 6
    d = torch.rand(n, generator=g, dtype=torch.float64) * 1e-2 + 1e-5
    s = torch.rand(n, generator=g, dtype=torch.float64)
    q = torch.randn(n, 16, generator=g, dtype=torch.float64)
    k = torch.randn(n, 16, generator=g, dtype=torch.float64)
    ref = rope_scores(rope, d, s, q, k)
    moved = rope_scores(rope, 7.0 * d, torch.remainder(s + 0.3, 1.0), q, k)
    torch.testing.assert_close(moved, ref, atol=1e-3, rtol=1e-3)
    # But the scores do depend on the frame.
    assert not torch.allclose(rope_scores(rope, d, s.flip(0), q, k), ref, atol=1e-2)


def test_near_wall_nodes_get_distinct_angles():
    """1e-8 and 1e-7 from the wall: the same Cartesian RoPE angles to 1e-4,
    clearly different body-fitted ones."""
    rope = T.BodyRope(16, 128, 0.25, 32.0)
    d = torch.tensor([[1e-8, 1e-7]])
    cos, _ = rope(d, torch.ones(1, 2), torch.zeros(1, 2))
    assert (cos[..., 0, 4:] - cos[..., 1, 4:]).abs().max() > 0.5  # the eta pairs
    cart = T.Rope(16, 0.005, 4.0, ndim=2)
    pos = torch.tensor([[[0.0, 1e-8], [0.0, 1e-7]]])
    c2, _ = cart(pos)
    assert (c2[..., 0, :] - c2[..., 1, :]).abs().max() < 1e-4


# --------------------------------------------------------------------- model


def test_rotary_of_each_frame(body_root):
    ds = SteadyDataset(body_root)
    b = collate([ds[0], ds[1]])
    pos, geom = b["pos"], b["geometry"]
    cart = model_for(ds).rotary(pos, geom)
    assert cart[0].shape[1] == 1
    body_model = model_for(ds, rope_frame="body")
    body = body_model.rotary(pos, geom)
    # The body frame does not look at the Cartesian coordinates.
    torch.testing.assert_close(body_model.rotary(pos + 3.0, geom)[0], body[0])
    mixed = model_for(ds, rope_frame="mixed").rotary(pos, geom)
    assert mixed[0].shape == (2, 4, pos.shape[1], 4)
    torch.testing.assert_close(mixed[0][:, :2], cart[0].expand(-1, 2, -1, -1))
    torch.testing.assert_close(mixed[0][:, 2:], body[0].expand(-1, 2, -1, -1))


@pytest.mark.parametrize("frame", ["body", "mixed"])
def test_model_runs_and_round_trips(body_root, frame):
    ds = SteadyDataset(body_root)
    model = model_for(ds, rope_frame=frame, global_every=1, n_slices=4)
    b = collate([ds[0], ds[2]])
    out = model(*inputs(b))
    assert out.shape == (2, b["pos"].shape[1], 2) and torch.isfinite(out).all()
    copy = MeshTransformer(**model.config)
    copy.load_state_dict(model.state_dict())  # no new persistent buffer
    torch.testing.assert_close(copy(*inputs(b)), out)
    out.sum().backward()


def test_model_frame_errors(body_root, data_root):
    ds = SteadyDataset(data_root)  # no wall arc length
    with pytest.raises(ValueError, match="needs the geometry features .*missing: cos_wall_arc"):
        model_for(ds, rope_frame="body")
    with pytest.raises(ValueError, match="rope_frame must be one of"):
        model_for(ds, rope_frame="polar")
    with pytest.raises(ValueError, match="n_heads >= 2"):
        model_for(SteadyDataset(body_root), rope_frame="mixed", n_heads=1)


def test_old_configs_load_as_cartesian(body_root):
    ds = SteadyDataset(body_root)
    config = dict(model_for(ds).config)
    for key in ("rope_frame", "rope_max_harmonic", "rope_logdist_min_wavelength",
                "rope_logdist_max_wavelength"):  # fmt: skip
        config.pop(key)
    assert MeshTransformer(**config).rope_frame == "cartesian"


# ----------------------------------------------------------- train / predict


def test_train_and_predict_mixed(body_root, tmp_path):
    out = str(tmp_path / "run")
    train.main(["--train", body_root, "--val", body_root, "--out", out, "--epochs", "1",
                "--rope_frame", "mixed", *TINY])  # fmt: skip (TINY: 2 heads)
    assert "val_total_error" in read_log(out)[0]
    messages = [r["message"] for r in read_log(out, "message")]
    assert any("RoPE frame: mixed" in m for m in messages)
    ckpt = torch.load(os.path.join(out, "best.pt"), map_location="cpu")
    assert ckpt["config"]["rope_frame"] == "mixed"
    pred = tmp_path / "pred"
    P.main(["--ckpt", os.path.join(out, "best.pt"), "--data", body_root, "--out", str(pred),
            "--device", "cpu"])  # fmt: skip
    with open(pred / "summary.json") as f:
        assert json.load(f)["scored"] == 3


def test_train_refuses_body_frame_without_arclength(data_root, tmp_path):
    with pytest.raises(SystemExit, match="convert the data again"):
        train.main(["--train", data_root, "--out", str(tmp_path / "r"),
                    "--rope_frame", "body", *TINY])  # fmt: skip
