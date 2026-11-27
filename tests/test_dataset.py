"""Sample folders, the steady dataset, batching and normalization statistics."""

import json
import os

import numpy as np
import pytest
import torch

from nest.data import storage
from nest.data.dataset import (
    LOG_EPS,
    DeviceBatches,
    Sample,
    SteadyDataset,
    collate,
    compute_stats,
    feature_names,
    field_slices,
    mesh_edges,
    neighbor_table,
    pad_neighbors,
)
from tests.synthetic import GEOMETRY, make_mesh, make_mesh_3d, write_steady_sample

FEATURES = GEOMETRY + ["log_wall_distance"]


def neighbor_sets(nbr, mask):
    return [set(row[m].tolist()) for row, m in zip(np.asarray(nbr), np.asarray(mask))]


def expected_neighbor_sets(cells, n):
    """Brute force: each node's set of nodes it shares a triangle edge with, plus itself."""
    sets = [{i} for i in range(n)]
    for tri in cells:
        for a in tri:
            for b in tri:
                sets[a].add(int(b))
    return sets


def test_mesh_edges_single_triangle():
    e = mesh_edges(np.array([[0, 1, 2]]), 3)
    assert e.shape == (2, 9)  # 6 directed edges + 3 self-loops
    pairs = set(map(tuple, e.T.tolist()))
    assert pairs == {(i, j) for i in range(3) for j in range(3)}


def test_mesh_edges_symmetric_unique_with_self_loops():
    pos, cells, _ = make_mesh(5, 4)
    e = mesh_edges(cells, len(pos))
    pairs = list(map(tuple, e.T.tolist()))
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == {(b, a) for a, b in pairs}
    assert all((i, i) in set(pairs) for i in range(len(pos)))
    assert e.dtype == np.int64


def test_neighbor_table_matches_mesh_connectivity():
    pos, cells, _ = make_mesh(5, 4)
    n = len(pos)
    nbr, mask = neighbor_table(mesh_edges(cells, n), n)
    expected = expected_neighbor_sets(cells, n)
    assert nbr.shape == mask.shape == (n, max(len(s) for s in expected))
    assert neighbor_sets(nbr, mask) == expected
    # Unused slots point at the node itself, so gathers stay in bounds.
    rows = np.repeat(np.arange(n)[:, None], nbr.shape[1], 1)
    assert (nbr[~mask] == rows[~mask]).all()


def test_pad_neighbors():
    pos, cells, _ = make_mesh(3, 3)
    n = len(pos)
    nbr, mask = neighbor_table(mesh_edges(cells, n), n)
    k = nbr.shape[1]
    out, m = pad_neighbors(nbr, mask, n + 3, k + 2)
    assert out.shape == m.shape == (n + 3, k + 2)
    assert torch.equal(out[:n, :k], torch.as_tensor(nbr))
    assert torch.equal(m[:n, :k], torch.as_tensor(mask))
    assert not m[:n, k:].any()
    # Padding nodes: exactly one valid slot, pointing at themselves.
    assert m[n:].sum(1).tolist() == [1, 1, 1]
    assert out[n:, 0].tolist() == [n, n + 1, n + 2]
    # Real nodes never point at padding nodes.
    assert (out[:n][m[:n]] < n).all()


def test_mesh_edges_of_tetrahedra():
    e = mesh_edges(np.array([[0, 1, 2, 3]]), 4)
    assert set(map(tuple, e.T.tolist())) == {(i, j) for i in range(4) for j in range(4)}
    pos, cells, _ = make_mesh_3d(4, 3, 3)
    nbr, mask = neighbor_table(mesh_edges(cells, len(pos)), len(pos))
    assert neighbor_sets(nbr, mask) == expected_neighbor_sets(cells, len(pos))


def test_mesh_edges_matches_2d_unique():
    """The fast 1D-key version gives the same edges as np.unique(axis=0)."""
    pos, cells, _ = make_mesh(7, 5)
    e = mesh_edges(cells, len(pos))
    pairs = np.concatenate([cells[:, [i, j]] for i in range(3) for j in range(3)])
    ref = np.unique(pairs, axis=0).T
    np.testing.assert_array_equal(e, ref)


def test_field_slices():
    assert field_slices([("a", 1), ("v", 2), ("b", 1)]) == {
        "a": slice(0, 1), "v": slice(1, 3), "b": slice(3, 4),
    }  # fmt: skip


# ------------------------------------------------------------------ storage


def test_write_and_read_sample(tmp_path):
    arrays = write_steady_sample(tmp_path / "s")
    s = Sample(str(tmp_path / "s"))
    assert s.name == "s" and s.ndim == 2
    assert s.targets == [("pressure", 1), ("velocity", 2)]  # every field, sorted
    np.testing.assert_allclose(s.fields[:, 0], arrays["pressure"])
    np.testing.assert_allclose(s.fields[:, 1:], arrays["velocity"])
    assert s.geometry_names == GEOMETRY and s.geometry.shape == (24, 3)
    assert np.load(tmp_path / "s" / "pressure.npy").shape == (24,)  # scalars as [N]
    with open(tmp_path / "s" / "fields.json") as f:
        assert json.load(f) == {"pressure": 1, "velocity": 2}


def test_sample_target_order_and_missing_field(sample_dir):
    s = Sample(sample_dir, ["velocity", "pressure"])
    assert s.targets == [("velocity", 2), ("pressure", 1)]
    with pytest.raises(ValueError, match="target fields Mach not found"):
        Sample(sample_dir, ["Mach"])
    assert Sample(sample_dir, []).fields is None


def test_sample_without_fields_or_geometry(tmp_path):
    write_steady_sample(tmp_path / "s", fields=False, geometry=False)
    s = Sample(str(tmp_path / "s"))
    assert s.targets == [] and s.fields is None
    assert s.geometry.shape == (24, 0) and s.features().shape == (24, 0)


def test_features_add_log_distance(sample_dir):
    s = Sample(sample_dir)
    f = s.features()
    assert feature_names(s.geometry_names) == FEATURES
    np.testing.assert_allclose(f[:, :3], s.geometry)
    np.testing.assert_allclose(f[:, 3], np.log(s.geometry[:, 0] + LOG_EPS), rtol=1e-6)


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"cells": np.zeros((1, 4), np.int64)}, "need cells with 3 nodes"),
        ({"cells": np.array([[0, 1, 99]])}, "cells out of range"),
        ({"node_type": np.full(24, 42)}, "bad node types"),
        ({"fields": {"pos": np.zeros(24)}}, "cannot be used"),
        ({"fields": {"p": np.zeros(5)}}, "has shape"),
        ({"fields": {"p": np.full(24, np.nan)}}, "non-finite"),
        ({"geometry": {"d": np.zeros(5)}}, "bad geometry"),
    ],
)
def test_write_sample_validates(tmp_path, kw, message):
    pos, cells, node_type = make_mesh(6, 4)
    args = {"pos": pos, "cells": cells, "node_type": node_type, "fields": {}, **kw}
    with pytest.raises(ValueError, match=message):
        storage.write_sample(str(tmp_path / "s"), **args)


def test_list_samples(data_root, sample_dir, tmp_path):
    names = [os.path.basename(p) for p in storage.list_samples(data_root)]
    assert names == ["sample_000", "sample_001", "sample_002"]
    assert storage.list_samples(sample_dir) == [sample_dir]
    assert storage.list_samples(str(tmp_path / "nothing")) == []


# ------------------------------------------------------------------ dataset


def test_dataset_items(data_root):
    ds = SteadyDataset(data_root)
    assert len(ds) == 3 and ds.ndim == 2 and ds.channels == 3
    assert ds.targets == [("pressure", 1), ("velocity", 2)]
    assert ds.feature_names == FEATURES
    item = ds[1]
    n = 7 * 5
    assert item["pos"].shape == (n, 2) and item["node_type"].shape == (n,)
    assert item["geometry"].shape == (n, 4) and item["target"].shape == (n, 3)
    assert item["nbr"].shape == item["nbr_mask"].shape and item["nbr"].shape[0] == n


def test_dataset_without_targets_reads_test_samples(tmp_path):
    for k in range(2):
        write_steady_sample(tmp_path / ("s%d" % k), seed=k, fields=False)
    ds = SteadyDataset(str(tmp_path), with_targets=False)
    assert "target" not in ds[0] and ds.channels == 0
    with pytest.raises(ValueError, match="no fields to predict"):
        SteadyDataset(str(tmp_path))


def test_dataset_errors(tmp_path):
    with pytest.raises(ValueError, match="no preprocessed samples"):
        SteadyDataset(str(tmp_path))
    write_steady_sample(tmp_path / "a")
    write_steady_sample(tmp_path / "b", geometry=False)
    with pytest.raises(ValueError, match="different geometry features"):
        SteadyDataset(str(tmp_path))


def test_dataset_mixing_2d_and_3d_raises(tmp_path):
    write_steady_sample(tmp_path / "a")
    write_steady_sample(tmp_path / "b", nx=4, ny=3, nz=3)
    with pytest.raises(ValueError, match="different dimensions"):
        SteadyDataset(str(tmp_path), ["pressure"])


def test_collate_pads_meshes_of_different_sizes(data_root):
    ds = SteadyDataset(data_root)
    b = collate([ds[0], ds[1]])
    assert b["pos"].shape == (2, 35, 2) and b["target"].shape == (2, 35, 3)
    assert b["mask"].sum(1).tolist() == [24, 35]
    assert (b["target"][0, 24:] == 0).all() and (b["geometry"][0, 24:] == 0).all()
    k = max(ds[0]["nbr"].shape[1], ds[1]["nbr"].shape[1])
    assert b["nbr"].shape == (2, 35, k)


def test_compute_stats(data_root):
    ds = SteadyDataset(data_root)
    stats = compute_stats(ds)
    y = np.concatenate([s.fields for s in ds.samples]).astype(np.float64)
    np.testing.assert_allclose(stats["field_mean"], y.mean(0), rtol=1e-5)
    np.testing.assert_allclose(stats["field_std"], y.std(0), rtol=1e-5)
    g = np.concatenate(ds.features).astype(np.float64)
    np.testing.assert_allclose(stats["geom_mean"], g.mean(0), rtol=1e-5, atol=1e-7)
    p = np.concatenate([s.pos for s in ds.samples]).astype(np.float64)
    np.testing.assert_allclose(stats["pos_std"], p.std(0), rtol=1e-5)
    # Constant features get the 1e-8 floor instead of a zero std.
    assert stats["geom_std"][1] == pytest.approx(1e-8)


def test_compute_stats_without_targets_or_geometry(tmp_path):
    write_steady_sample(tmp_path / "s", fields=False, geometry=False)
    stats = compute_stats(SteadyDataset(str(tmp_path), with_targets=False))
    assert sorted(stats) == ["pos_mean", "pos_std"]


@pytest.mark.parametrize("with_targets", [True, False])
def test_device_batches_match_collate(data_root, with_targets):
    ds = SteadyDataset(data_root, with_targets=with_targets)
    src = DeviceBatches(ds, "cpu")
    for i in range(len(ds)):
        batch = src.make_batch(torch.tensor([i]))
        ref = collate([ds[i]])
        n, k = ref["nbr"].shape[1:]
        for key in ref:
            if key in ("nbr", "nbr_mask"):
                torch.testing.assert_close(batch[key][:, :n, :k], ref[key], msg=key)
            else:
                torch.testing.assert_close(batch[key][:, :n], ref[key], msg=key)
        assert not batch["mask"][:, n:].any()
    assert ("target" in batch) == with_targets
    assert src.nbytes() > 0


def test_device_batches_cover_every_sample(data_root):
    src = DeviceBatches(SteadyDataset(data_root), "cpu")
    assert src.num_batches(2) == 1 and src.num_batches(2, drop_last=False) == 2
    seen = [b["pos"].shape[0] for b in src.batches(2, shuffle=True, drop_last=False)]
    assert sum(seen) == 3
