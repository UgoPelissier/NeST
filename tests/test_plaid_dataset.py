"""PLAID v0.1 Hugging Face datasets (2D_profile) -> .npy arrays.

The synthetic samples mimic 2D_profile: a pickled dict whose 'meshes' hold a
CGNS tree (1-based triangle connectivity, Airfoil / Ext_bound / Inlet
boundaries, vertex fields), stored in data/*.parquet next to a README.md
whose YAML header gives the train and test ids. The domain is the
[-1, 2] x [-2, 2] box with 0.5 spacing; the "airfoil" is the hole left by
removing the grid cell [0, 0.5] x [-0.5, 0].
"""

import json
import os
import pickle

import numpy as np
import pytest

from nest.data import dataset as D
from nest.data.dataset import Sample
from nest.preprocessing import plaid_dataset as P

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("yaml")

FIELDS = ("Mach", "Pressure", "Velocity-x", "Velocity-y")


def make_profile_mesh():
    """pos [N, 2] float64, cells [C, 3] (0-based, counter-clockwise),
    {bc: 0-based node ids}."""
    xs, ys = np.linspace(-1, 2, 7), np.linspace(-2, 2, 9)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel()], 1)
    idx = np.arange(pos.shape[0]).reshape(len(xs), len(ys))
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if (xs[i], ys[j]) == (0.0, -0.5):  # the hole
                continue
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            cells += [(a, b, c), (a, c, d)]
    hole = [idx[2, 3], idx[3, 3], idx[3, 4], idx[2, 4]]
    outer = np.unique(np.concatenate([idx[0], idx[-1], idx[:, 0], idx[:, -1]]))
    bcs = {"Airfoil": np.array(hole), "Ext_bound": outer, "Inlet": idx[0]}
    return pos, np.array(cells, dtype=np.int64), bcs


def node(name, value, children=(), cgns_type="DataArray_t"):
    return [name, value, list(children), cgns_type]


def label(s):
    return np.frombuffer(s.encode(), dtype="|S1").copy()


def make_sample(seed, with_fields=True, bc_names=None):
    pos, cells, bcs = make_profile_mesh()
    if bc_names is not None:
        bcs = {bc_names.get(k, k): v for k, v in bcs.items()}
    rng = np.random.default_rng(seed)
    n = len(pos)
    solution = [node("GridLocation", label("Vertex"), cgns_type="GridLocation_t")]
    if with_fields:
        solution += [node(f, rng.normal(size=n) + k) for k, f in enumerate(FIELDS)]
    zone_bc = [
        node(
            name,
            label("Null"),
            [
                node("PointList", (ids + 1).astype(np.int32)[None], cgns_type="IndexArray_t"),
                node("GridLocation", label("Vertex"), cgns_type="GridLocation_t"),
            ],
            "BC_t",
        )
        for name, ids in bcs.items()
    ]
    zone = node(
        "Zone",
        np.array([[n, len(cells), 0]]),
        [
            node("ZoneType", label("Unstructured"), cgns_type="ZoneType_t"),
            node(
                "GridCoordinates",
                None,
                [node("CoordinateX", pos[:, 0].copy()), node("CoordinateY", pos[:, 1].copy())],
                "GridCoordinates_t",
            ),
            node(
                "Elements_TRI_3",
                np.array([5, 0], dtype=np.int32),
                [
                    node("ElementRange", np.array([1, len(cells)]), cgns_type="IndexRange_t"),
                    node("ElementConnectivity", (cells + 1).ravel()),
                ],
                "Elements_t",
            ),
            node("PointData", None, solution, "FlowSolution_t"),
            node(
                "CellData",
                None,
                [node("GridLocation", label("CellCenter"), cgns_type="GridLocation_t")],
                "FlowSolution_t",
            ),
            node("ZoneBC", None, zone_bc, "ZoneBC_t"),
        ],
        "Zone_t",
    )
    tree = node(
        "CGNSTree",
        None,
        [
            node("CGNSLibraryVersion", np.array([4.0], np.float32), cgns_type="CGNSLibraryVersion_t"),
            node("Base_2_2", np.array([2, 2], np.int32), [zone], "CGNSBase_t"),
        ],
        "CGNSTree_t",
    )
    return {"mesh_base_name": "Base", "mesh_zone_name": "Zone", "meshes": {np.float64(0.0): tree},
            "scalars": None, "time_series": None}  # fmt: skip


def write_dataset(root, train=(0, 1, 2), test=(3,), files=2):
    """README.md + data/*.parquet holding samples 0..n-1 in order."""
    ids = sorted(train + test)
    blobs = [pickle.dumps(make_sample(i, with_fields=i in train)) for i in ids]
    os.makedirs(os.path.join(root, "data"))
    for k, part in enumerate(np.array_split(np.arange(len(blobs)), files)):
        table = pa.table({"sample": pa.array([blobs[i] for i in part], pa.binary())})
        pq.write_table(table, os.path.join(root, "data", "all-%05d.parquet" % k))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write("---\nlicense: cc-by-sa-4.0\ndataset_info:\n  description:\n")
        f.write("    split:\n      train: %s\n      test: %s\n" % (list(train), list(test)))
        f.write("---\n\n# Dataset Card\n")
    return str(root)


# ------------------------------------------------------------------ unpickling


class Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_loads_reads_numpy_trees():
    sample = make_sample(0)
    back = P.safe_loads(pickle.dumps(sample))
    tree = back["meshes"][0.0]
    np.testing.assert_array_equal(
        P.child(P.zone_of(back, "x"), "GridCoordinates_t")[2][0][1],
        sample["meshes"][0.0][2][1][2][0][2][1][2][0][1],
    )
    assert tree[0] == "CGNSTree"


def test_safe_loads_refuses_other_globals():
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        P.safe_loads(pickle.dumps({"a": Evil()}))


# ----------------------------------------------------------------- CGNS reading


def test_read_zone_converts_to_zero_based():
    pos, cells, bcs = make_profile_mesh()
    zone = P.zone_of(make_sample(0), "s")
    p, c, b, fields = P.read_zone(zone, "s")
    np.testing.assert_array_equal(p, pos)
    np.testing.assert_array_equal(c, cells)
    assert sorted(b) == sorted(bcs)
    for k in bcs:
        np.testing.assert_array_equal(b[k], bcs[k])
    assert sorted(fields) == sorted(FIELDS)


def test_node_types_priority():
    pos, _, bcs = make_profile_mesh()
    nt = P.node_types(len(pos), bcs, "s")
    assert (nt[bcs["Airfoil"]] == D.AIRFOIL).all()
    assert (nt[bcs["Inlet"]] == D.INFLOW).all()  # Inlet wins over Ext_bound
    rest = np.setdiff1d(bcs["Ext_bound"], bcs["Inlet"])
    assert (nt[rest] == D.OUTFLOW).all()
    inner = np.setdiff1d(np.arange(len(pos)), np.concatenate(list(bcs.values())))
    assert (nt[inner] == D.NORMAL).all()


def test_node_type_constants_match_dataset():
    assert (P.NORMAL, P.AIRFOIL, P.INFLOW, P.OUTFLOW) == (
        D.NORMAL, D.AIRFOIL, D.INFLOW, D.OUTFLOW,
    )  # fmt: skip


def test_unknown_boundary_is_an_error():
    pos, _, bcs = make_profile_mesh()
    bcs["Farfield"] = bcs.pop("Ext_bound")
    with pytest.raises(ValueError, match="unknown boundaries Farfield"):
        P.node_types(len(pos), bcs, "s")


# -------------------------------------------------------------------- geometry


def test_wall_geometry_on_square_hole():
    pos, cells, bcs = make_profile_mesh()
    dist, nrm, _ = P.wall_geometry(pos, cells, bcs["Airfoil"])
    at = lambda x, y: int(np.flatnonzero((pos == (x, y)).all(1))[0])
    # Right of the hole: closest point (0.5, y) on its right side.
    np.testing.assert_allclose(dist[at(1.0, -0.5)], 0.5)
    np.testing.assert_allclose(nrm[at(1.0, -0.5)], [1, 0], atol=1e-12)
    # Above: closest point on the top side.
    np.testing.assert_allclose(dist[at(0.0, 0.5)], 0.5)
    np.testing.assert_allclose(nrm[at(0.0, 0.5)], [0, 1], atol=1e-12)
    # Diagonal from a corner.
    np.testing.assert_allclose(dist[at(-0.5, -1.0)], np.sqrt(0.5))
    np.testing.assert_allclose(nrm[at(-0.5, -1.0)], [-np.sqrt(0.5)] * 2)
    # On the wall: distance 0, normal pointing out of the hole.
    np.testing.assert_allclose(dist[bcs["Airfoil"]], 0.0)
    np.testing.assert_allclose(nrm[at(0.0, 0.0)], [-np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_allclose(np.linalg.norm(nrm, axis=1), 1.0)


def test_wall_geometry_does_not_depend_on_orientation():
    pos, cells, bcs = make_profile_mesh()
    d1, n1, s1 = P.wall_geometry(pos, cells, bcs["Airfoil"])
    d2, n2, s2 = P.wall_geometry(pos, cells[:, ::-1].copy(), bcs["Airfoil"], chunk=7)
    np.testing.assert_allclose(d1, d2)
    np.testing.assert_allclose(n1, n2)
    np.testing.assert_allclose(s1, s2)


def periodic_close(a, b, atol=1e-12):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 1.0
    assert (np.minimum(d, 1 - d) < atol).all(), (a, b)


def test_wall_arclength_on_square_hole():
    """Hole (0, -0.5)-(0.5, 0), perimeter 2. Counter-clockwise from the
    "trailing edge" (largest x, then smallest y): (0.5, -0.5) -> (0.5, 0) ->
    (0, 0) -> (0, -0.5), at s = 0, 0.25, 0.5, 0.75."""
    pos, cells, bcs = make_profile_mesh()
    extra = np.array([[0.25, 1.0], [0.25, -2.0], [1.0, -0.25]])  # off the mesh
    pos = np.concatenate([pos, extra])
    _, _, s = P.wall_geometry(pos, cells, bcs["Airfoil"])
    at = lambda x, y: int(np.flatnonzero((pos == (x, y)).all(1))[0])
    periodic_close(s[[at(0.5, -0.5), at(0.5, 0.0), at(0.0, 0.0), at(0.0, -0.5)]],
                   [0.0, 0.25, 0.5, 0.75])  # fmt: skip
    periodic_close(s[-3:], [0.375, 0.875, 0.125])  # top, bottom, right sides
    assert ((s >= 0) & (s < 1)).all()
    # Whatever the order of the wall nodes and of the edges.
    _, _, s2 = P.wall_geometry(pos, cells[::-1].copy(), bcs["Airfoil"][::-1].copy())
    np.testing.assert_allclose(s, s2)


def test_wall_loop_errors():
    pos = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [3, 0], [4, 0], [4, 1]], float)
    with pytest.raises(ValueError, match="not a closed curve"):
        P.wall_loop(pos, np.array([[0, 1], [1, 2], [2, 3]]))
    two = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 4]])
    with pytest.raises(ValueError, match="several closed curves"):
        P.wall_loop(pos, two)
    loop = P.wall_loop(pos, two[:4][::-1, ::-1].copy())  # given clockwise
    assert loop.tolist() == [1, 2, 3, 0]  # starts at (1, 0), counter-clockwise


# --------------------------------------------------------------------- splits


def test_read_split_ids(tmp_path):
    root = write_dataset(tmp_path / "hf")
    assert P.read_split_ids(os.path.join(root, "README.md")) == {
        "train": [0, 1, 2], "test": [3],
    }  # fmt: skip


def test_assign_splits_is_seeded_and_from_train():
    ids = {"train": list(range(20)), "test": [20, 21]}
    a = P.assign_splits(ids, 0.25, seed=0)
    assert a == P.assign_splits(ids, 0.25, seed=0)
    valid = [i for i, s in a.items() if s == "valid"]
    assert len(valid) == 5 and all(i < 20 for i in valid)
    assert a[20] == a[21] == "test"
    assert a != P.assign_splits(ids, 0.25, seed=1)


def test_assign_splits_rejects_overlap():
    with pytest.raises(ValueError, match="both train and test"):
        P.assign_splits({"train": [0, 1], "test": [1]}, 0.0, 0)


# ------------------------------------------------------------------- end to end


def test_main_writes_train_valid_test(tmp_path):
    src = write_dataset(tmp_path / "hf")
    dst = str(tmp_path / "data")
    P.main(["--src", src, "--dst", dst, "--val_fraction", "0.34", "--seed", "0"])

    with open(os.path.join(dst, "splits.json")) as f:
        splits = json.load(f)
    assert len(splits["train"]) == 2 and len(splits["valid"]) == 1
    assert splits["test"] == ["sample_000003"]
    assert sorted(splits["train"] + splits["valid"]) == [
        "sample_000000", "sample_000001", "sample_000002",
    ]  # fmt: skip

    pos, cells, _ = make_profile_mesh()
    name = splits["train"][0]
    path = os.path.join(dst, "train", name)
    sample = Sample(path, list(FIELDS))
    assert sample.ndim == 2 and np.load(os.path.join(path, "pos.npy")).dtype == np.float32
    np.testing.assert_array_equal(sample.cells, cells)
    assert not os.path.exists(os.path.join(path, "steps.npy"))
    assert np.load(os.path.join(path, "Mach.npy")).shape == (len(pos),)
    expected = make_sample(int(name[-6:]))["meshes"][0.0]
    values = {
        c[0]: c[1]
        for c in P.child(P.zone_of({"meshes": {0: expected}}, "e"), name="PointData")[2]
    }
    for k, f in enumerate(FIELDS):
        np.testing.assert_allclose(sample.fields[:, k], values[f], rtol=1e-6)
    geom = np.load(os.path.join(path, "geometry.npy"))
    assert geom.shape == (len(pos), 4) and geom.dtype == np.float32
    with open(os.path.join(path, "geometry.json")) as f:
        assert json.load(f) == list(P.GEOMETRY)

    test_dir = os.path.join(dst, "test", "sample_000003")
    with open(os.path.join(test_dir, "fields.json")) as f:
        assert json.load(f) == {}
    assert os.path.exists(os.path.join(test_dir, "geometry.npy"))
    assert not os.path.exists(os.path.join(test_dir, "Mach.npy"))


@pytest.mark.parametrize("workers", ["1", "2"])
def test_main_is_the_same_with_workers(tmp_path, workers):
    src = write_dataset(tmp_path / "hf")
    dst = tmp_path / ("data" + workers)
    P.main(["--src", src, "--dst", str(dst), "--workers", workers])
    with open(dst / "splits.json") as f:
        splits = json.load(f)
    assert splits["test"] == ["sample_000003"]
    for name in splits["train"] + splits["valid"]:
        split = "train" if name in splits["train"] else "valid"
        assert Sample(str(dst / split / name)).targets == sorted((f, 1) for f in FIELDS)


def test_main_refuses_samples_missing_from_the_card(tmp_path):
    root = tmp_path / "hf"
    write_dataset(root)
    with open(root / "README.md", "w") as f:
        f.write("---\ndataset_info:\n  description:\n    split:\n      train: [0, 1]\n      test: [2]\n---\n")
    with pytest.raises(SystemExit, match="in no split of the dataset card: \\[3\\]"):
        P.main(["--src", str(root), "--dst", str(tmp_path / "out")])


def test_main_refuses_unknown_boundary(tmp_path):
    root = tmp_path / "hf"
    write_dataset(root)
    blob = pickle.dumps(make_sample(0, bc_names={"Ext_bound": "Farfield"}))
    table = pa.table({"sample": pa.array([blob], pa.binary())})
    for f in os.listdir(root / "data"):
        os.remove(root / "data" / f)
    pq.write_table(table, str(root / "data" / "all-00000.parquet"))
    with open(root / "README.md", "w") as f:
        f.write("---\ndataset_info:\n  description:\n    split:\n      train: [0]\n      test: []\n---\n")
    with pytest.raises(SystemExit, match="unknown boundaries Farfield"):
        P.main(["--src", str(root), "--dst", str(tmp_path / "out"), "--val_fraction", "0"])
