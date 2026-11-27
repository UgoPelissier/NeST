"""Convert a PLAID v0.1 Hugging Face dataset (e.g. PLAID-datasets/2D_profile,
PLAID-datasets/Tensile2d) to the .npy layout of data/storage.py.

    python -m nest.preprocessing.plaid_dataset --config configs/plaid/2d_profile.json
    python -m nest.preprocessing.plaid_dataset --config configs/plaid/tensile2d.json
    python -m nest.preprocessing.plaid_dataset --src hf/2D_profile --dst data/2d_profile

--src is a local copy of the dataset repository (README.md and data/*.parquet,
e.g. from huggingface_hub.snapshot_download). Writes dst/train, dst/valid
(--val_fraction of the train split, drawn with --seed), dst/test and
dst/splits.json. Each sample becomes dst/<split>/sample_<id> with pos.npy,
cells.npy, node_type.npy, one <field>.npy [N] per output field (none for test
samples, whose outputs are not published), fields.json, and geometry.npy
[N, 4] with, for the closest airfoil point, the distance to it, the unit
normal there and its arc length along the airfoil (geometry.json gives the
names). The arc length runs counter-clockwise from the trailing edge (the
airfoil node of largest x), so over the upper side first, divided by the
airfoil's perimeter: in [0, 1), periodic. The geometry is computed in
float64 from the raw coordinates: pos.npy is float32, which loses the
smallest near-wall edges (down to ~1e-8 in 2D_profile).

The defaults are those of 2D_profile; other datasets set:
  --train_split, --test_splits  the dataset card's splits to convert (e.g.
      train_500; test OOD): the train split gives dst/train and dst/valid,
      each test split dst/<its name>
  --bc_node_types  {boundary condition name: node type} (later entries win
      where they overlap)
  --free_node_type  node type of the boundary nodes in no boundary condition
  --wall  the boundary whose distance, normal (and arc length) are the
      geometry features: a boundary condition name, "free" (the boundary
      edges with a node in no boundary condition) or "none"
  --no_arclength  no arc length (needed when the wall is not one closed curve)
  --macro_displacement  {"fields": [u1, u2], "scalars": [C11, C12, C22]}: a
      periodic cell under a macroscopic displacement gradient L, the lower
      Cholesky factor of [[C11, C12], [C12, C22]] (L L^T = C), as in
      2D_Multiscale_Hyperelasticity: u = L (X - X0) + a periodic
      fluctuation, X0 the lower-left corner of the cell. L (X - X0) is
      written as the baseline of the fields (baseline.npy), for every
      sample; on labelled samples, the fluctuation is checked to be periodic
The scalars of each sample (inputs, and outputs for labelled samples) go to
scalars.json.

Samples are pickled dicts. They are read with an unpickler that only accepts
the numpy types these files need, so a tampered file cannot run code.
"""

import argparse
import io
import json
import multiprocessing
import os
import pickle
import sys

import numpy as np

from nest import config
from nest.data.storage import (
    AIRFOIL,
    INFLOW,
    NORMAL,
    OUTFLOW,
    node_type_name,
    node_type_number,
    write_sample,
)
# Boundary condition name -> node type. Later entries win where they overlap
# (Ext_bound is the whole outer boundary, Inlet its left side).
BC_NODE_TYPES = (("Ext_bound", OUTFLOW), ("Inlet", INFLOW), ("Airfoil", AIRFOIL))
WALL_BC = "Airfoil"
GEOMETRY = ("wall_distance", "wall_normal_x", "wall_normal_y", "wall_arclength")
SPLITS = ("train", "valid", "test")
FREE_WALL, NO_WALL = "free", "none"
TRI_3 = 5  # CGNS ElementType_t

ALLOWED_GLOBALS = {
    (module, name)
    for module in ("numpy.core.multiarray", "numpy._core.multiarray")
    for name in ("_reconstruct", "scalar")
} | {("numpy", "ndarray"), ("numpy", "dtype")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                "refused to load %s.%s: not a numpy array type" % (module, name)
            )
        return super().find_class(module, name)


def safe_loads(data):
    return SafeUnpickler(io.BytesIO(data)).load()


# ------------------------------------------------------------------ CGNS tree
# A node is [name, value, children, type].


def children(node, cgns_type=None, name=None):
    return [
        c
        for c in node[2]
        if (cgns_type is None or c[3] == cgns_type) and (name is None or c[0] == name)
    ]


def child(node, cgns_type=None, name=None, where=""):
    found = children(node, cgns_type, name)
    if len(found) != 1:
        raise ValueError(
            "%s: expected one %s under %s, found %d"
            % (where, name or cgns_type, node[0], len(found))
        )
    return found[0]


def text(node):
    v = node[1]
    return v.tobytes().decode() if isinstance(v, np.ndarray) else str(v)


def zone_of(sample, where):
    meshes = sample.get("meshes") if isinstance(sample, dict) else None
    if not meshes or len(meshes) != 1:
        raise ValueError("%s: expected one time step in 'meshes'" % where)
    tree = next(iter(meshes.values()))
    base = child(tree, "CGNSBase_t", where=where)
    return child(base, "Zone_t", where=where)


def read_zone(zone, where):
    """pos [N, 2] float64, cells [C, 3] int64 (0-based), {bc: node ids},
    {field: [N] float64}."""
    coords = child(zone, "GridCoordinates_t", where=where)
    x = child(coords, name="CoordinateX", where=where)[1]
    y = child(coords, name="CoordinateY", where=where)[1]
    pos = np.stack([x, y], 1).astype(np.float64)
    n = len(pos)

    elements = children(zone, "Elements_t")
    if len(elements) != 1 or int(elements[0][1][0]) != TRI_3:
        raise ValueError(
            "%s: expected one block of 3-node triangles, got %s"
            % (where, [(e[0], e[1].tolist()) for e in elements])
        )
    conn = child(elements[0], name="ElementConnectivity", where=where)[1]
    cells = conn.astype(np.int64).reshape(-1, 3) - 1
    if cells.min() < 0 or cells.max() >= n:
        raise ValueError("%s: connectivity out of range for %d nodes" % (where, n))

    bcs = {}
    for zbc in children(zone, "ZoneBC_t"):
        for bc in children(zbc, "BC_t"):
            loc = children(bc, "GridLocation_t")
            if loc and text(loc[0]) != "Vertex":
                raise ValueError(
                    "%s: boundary %s is on %s, not vertices" % (where, bc[0], text(loc[0]))
                )
            ids = child(bc, name="PointList", where=where)[1].astype(np.int64).ravel() - 1
            if ids.size and (ids.min() < 0 or ids.max() >= n):
                raise ValueError("%s: boundary %s out of range" % (where, bc[0]))
            bcs[bc[0]] = ids

    fields = {}
    for sol in children(zone, "FlowSolution_t"):
        loc = children(sol, "GridLocation_t")
        arrays = children(sol, "DataArray_t")
        if not arrays:
            continue
        if not loc or text(loc[0]) != "Vertex":
            raise ValueError(
                "%s: %s holds fields not located at vertices (%s)"
                % (where, sol[0], ", ".join(a[0] for a in arrays))
            )
        for a in arrays:
            v = np.asarray(a[1], dtype=np.float64).ravel()
            if v.shape != (n,):
                raise ValueError(
                    "%s: field %s has %d values for %d nodes" % (where, a[0], v.size, n)
                )
            fields[a[0]] = v
    return pos, cells, bcs, fields


def node_types(n, bcs, where, bc_node_types=BC_NODE_TYPES, wall=WALL_BC,
               free_nodes=None, free_type=None):  # fmt: skip
    """[N] node types: NORMAL, then free_type on free_nodes (if given), then
    each boundary condition's type, in the order of bc_node_types."""
    known = dict(bc_node_types)
    unknown = sorted(set(bcs) - set(known))
    if unknown:
        raise ValueError(
            "%s: unknown boundaries %s (known: %s)"
            % (where, ", ".join(unknown), ", ".join(known))
        )
    if wall not in (FREE_WALL, NO_WALL) and wall not in bcs:
        raise ValueError("%s: no %s boundary" % (where, wall))
    node_type = np.full(n, NORMAL, dtype=np.int64)
    if free_type is not None and free_nodes is not None:
        node_type[free_nodes] = free_type
    for name, t in bc_node_types:
        if name in bcs:
            node_type[bcs[name]] = t
    return node_type


def boundary_nodes(cells):
    """Sorted ids of the nodes on a boundary edge (an edge of one triangle)."""
    edges = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), 1)
    u, counts = np.unique(edges, axis=0, return_counts=True)
    return np.unique(u[counts == 1])


# ------------------------------------------------------------------- geometry


def wall_segments(cells, wall_nodes, any_end=False):
    """Boundary edges [S, 2] with both ends (any_end: at least one end) on
    the wall, and for each the third node of its triangle (on the fluid
    side)."""
    tri_edges = np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    opposite = np.concatenate([cells[:, 2], cells[:, 0], cells[:, 1]])
    key = np.sort(tri_edges, 1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    on = np.isin(tri_edges, wall_nodes)
    on_wall = on.any(1) if any_end else on.all(1)
    keep = (counts[inverse.ravel()] == 1) & on_wall
    return tri_edges[keep], opposite[keep]


def wall_loop(pos, seg):
    """The wall edges seg [S, 2] as one closed curve: its node ids [S],
    counter-clockwise, from the trailing edge (the node of largest x; of
    smallest y among ties), so that the upper side comes first."""
    nodes, counts = np.unique(seg, return_counts=True)
    if (counts != 2).any():
        raise ValueError(
            "the wall is not a closed curve: node %d has %d wall edges"
            % (nodes[counts != 2][0], counts[counts != 2][0])
        )
    nbrs = {}
    for a, b in seg.tolist():
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    start = int(nodes[np.lexsort((pos[nodes, 1], -pos[nodes, 0]))[0]])
    loop, prev, cur = [start], None, start
    while True:
        a, b = nbrs[cur]
        nxt = b if a == prev else a
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
    if len(loop) != len(nodes):
        raise ValueError(
            "the wall is made of several closed curves (%d of its %d nodes on the "
            "first); expected one airfoil" % (len(loop), len(nodes))
        )
    p = pos[loop]
    area2 = (p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()
    if area2 < 0:  # clockwise: same start, other way round
        loop = loop[:1] + loop[:0:-1]
    return np.array(loop, dtype=np.int64)


def wall_geometry(pos, cells, wall_nodes, chunk=4096, arclength=True, any_end=False):
    """For the closest wall point of each node: the distance to it [N], the
    unit normal there [N, 2], pointing into the fluid, and its arc length
    along the wall [N] (wall_loop's direction and start, divided by the
    perimeter: in [0, 1)); None without arclength (the wall need not be one
    closed curve then). On the wall itself (distance 0) the normal is the
    mean of the normals of the wall edges at that node. any_end: see
    wall_segments."""
    seg, opp = wall_segments(cells, wall_nodes, any_end)
    if not len(seg):
        raise ValueError("no boundary edge on the wall")
    if arclength:
        loop = wall_loop(pos, seg)
        loop_len = np.linalg.norm(pos[np.roll(loop, -1)] - pos[loop], axis=1)
        start_s = np.concatenate([[0.0], np.cumsum(loop_len)[:-1]])
        perimeter = loop_len.sum()
        # Each edge of seg: its place in the loop, and whether it runs the same way.
        place = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(loop, np.roll(loop, -1)))}
        seg_place = np.empty(len(seg), dtype=np.int64)
        seg_forward = np.empty(len(seg), dtype=bool)
        for k, (a, b) in enumerate(seg.tolist()):
            seg_forward[k] = (a, b) in place
            seg_place[k] = place[(a, b)] if seg_forward[k] else place[(b, a)]
    a, b = pos[seg[:, 0]], pos[seg[:, 1]]
    ab = b - a
    seg_len2 = (ab**2).sum(1)
    normal = np.stack([-ab[:, 1], ab[:, 0]], 1) / np.sqrt(seg_len2)[:, None]
    # Point the normals away from the wall, towards the triangle's third node.
    flip = ((pos[opp] - a) * normal).sum(1) < 0
    normal[flip] *= -1

    vertex_normal = np.zeros_like(pos)
    np.add.at(vertex_normal, seg[:, 0], normal)
    np.add.at(vertex_normal, seg[:, 1], normal)

    dist = np.empty(len(pos))
    nrm = np.empty_like(pos)
    arclength = np.empty(len(pos)) if arclength else None
    for s in range(0, len(pos), chunk):
        p = pos[s : s + chunk]
        t = np.clip(((p[:, None] - a) * ab).sum(-1) / seg_len2, 0.0, 1.0)
        closest = a + t[..., None] * ab  # [P, S, 2]
        d2 = ((p[:, None] - closest) ** 2).sum(-1)
        k = d2.argmin(1)
        rows = np.arange(len(p))
        dist[s : s + chunk] = np.sqrt(d2[rows, k])
        nrm[s : s + chunk] = p - closest[rows, k]
        if arclength is not None:
            tk = t[rows, k]
            along = np.where(seg_forward[k], tk, 1.0 - tk) * loop_len[seg_place[k]]
            arclength[s : s + chunk] = start_s[seg_place[k]] + along
    off = dist > 1e-12 * max(1.0, np.abs(pos).max())
    nrm[off] /= dist[off, None]
    nrm[~off] = vertex_normal[~off]
    length = np.linalg.norm(nrm, axis=1)
    if (length[~off] == 0).any():
        raise ValueError("wall nodes without a wall edge")
    nrm[~off] /= length[~off, None]
    dist[~off] = 0.0
    if arclength is None:
        return dist, nrm, None
    return dist, nrm, np.mod(arclength / perimeter, 1.0)


# ------------------------------------------------------------------- dataset


def read_split_ids(readme):
    """{split: [sample ids]} from the dataset card's YAML header."""
    import yaml

    with open(readme) as f:
        content = f.read()
    parts = content.split("---")
    if len(parts) < 3:
        raise ValueError("%s: no YAML header" % readme)
    info = yaml.safe_load(parts[1]).get("dataset_info", {})
    split = info.get("description", {}).get("split")
    if not isinstance(split, dict) or not split:
        raise ValueError("%s: no dataset_info.description.split" % readme)
    return {str(k): [int(i) for i in v] for k, v in split.items()}


def parquet_files(src):
    import glob

    files = sorted(glob.glob(os.path.join(src, "data", "*.parquet")))
    if not files:
        raise ValueError("no data/*.parquet under %s" % src)
    return files


def count_samples(src):
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(f).metadata.num_rows for f in parquet_files(src))


def iter_samples(src):
    """(sample id, raw bytes) in dataset order: the id is the row number."""
    import pyarrow.parquet as pq

    i = 0
    for f in parquet_files(src):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8, columns=["sample"]):
            for data in batch.column(0).to_pylist():
                yield i, data
                i += 1


def assign_splits(split_ids, val_fraction, seed, train_split="train", test_splits=("test",)):
    """{sample id: our split}: train and valid (drawn from the dataset's
    train_split), and each of test_splits under its own name."""
    missing = [s for s in (train_split, *test_splits) if s not in split_ids]
    if missing:
        raise ValueError(
            "expected the splits %s, got %s" % (", ".join(missing), sorted(split_ids))
        )
    for s in test_splits:
        if s in ("train", "valid"):
            raise ValueError("a test split cannot be named %s" % s)
    train = sorted(split_ids[train_split])
    n_val = int(round(val_fraction * len(train)))
    if not 0 <= n_val < len(train):
        raise ValueError("val_fraction %g leaves no training sample" % val_fraction)
    valid = set(np.random.default_rng(seed).permutation(train)[:n_val].tolist())
    out = {i: ("valid" if i in valid else "train") for i in train}
    for s in test_splits:
        for i in split_ids[s]:
            if i in out:
                raise ValueError(
                    "sample %d is in both %s and %s"
                    % (i, train_split if out[i] in ("train", "valid") else out[i], s)
                )
            out[i] = s
    return out


# How a sample is converted (the dataset-specific options), 2D_profile's by default.
DEFAULT_LAYOUT = {
    "bc_node_types": BC_NODE_TYPES,
    "free_type": None,
    "wall": WALL_BC,
    "arclength": True,
    "macro": None,
}
# Largest jump of the fluctuation across the cell, relative to max |u|,
# accepted by check_periodic (the data: ~1e-12).
PERIODIC_TOL = 1e-6


def macro_gradient(scalars, names, where):
    """The lower Cholesky factor L of C = [[C11, C12], [C12, C22]] (names:
    the scalars C11, C12, C22)."""
    missing = [n for n in names if n not in scalars]
    if missing:
        raise ValueError("%s: no scalar %s for the macroscopic displacement"
                         % (where, ", ".join(missing)))  # fmt: skip
    c11, c12, c22 = (scalars[n] for n in names)
    try:
        return np.linalg.cholesky(np.array([[c11, c12], [c12, c22]], np.float64))
    except np.linalg.LinAlgError:
        raise ValueError("%s: [[%s, %s], [%s, %s]] is not positive definite"
                         % (where, c11, c12, c12, c22)) from None  # fmt: skip


def macro_displacement(pos, scalars, macro, where):
    """{field: [N]} the macroscopic displacement L (X - X0) (see
    --macro_displacement)."""
    gradient = macro_gradient(scalars, macro["scalars"], where)
    u = (pos - pos.min(0)) @ gradient.T
    return dict(zip(macro["fields"], u.T))


def opposite_pairs(pos, axis, tol=1e-7):
    """(lo, hi) node ids facing each other on the two sides of the bounding
    box normal to axis (same other coordinate)."""
    span = pos.max(0) - pos.min(0)
    other = 1 - axis
    lo = np.flatnonzero(np.abs(pos[:, axis] - pos[:, axis].min()) <= tol * span[axis])
    hi = np.flatnonzero(np.abs(pos[:, axis] - pos[:, axis].max()) <= tol * span[axis])
    key = lambda ids: np.round(pos[ids, other] / (tol * span[other])).astype(np.int64)
    common, i, j = np.intersect1d(key(lo), key(hi), return_indices=True)
    return lo[i], hi[j]


def check_periodic(pos, fields, baseline, where):
    """The fluctuation field - baseline takes the same values on facing
    nodes of opposite sides of the cell (ValueError otherwise)."""
    scale = max(max(np.abs(fields[n]).max() for n in baseline), 1e-300)
    for axis in (0, 1):
        lo, hi = opposite_pairs(pos, axis)
        if not len(lo):
            raise ValueError("%s: no facing nodes on the sides of the cell" % where)
        for n, b in baseline.items():
            w = fields[n] - b
            jump = np.abs(w[hi] - w[lo]).max() / scale
            if jump > PERIODIC_TOL:
                raise ValueError(
                    "%s: %s - its macroscopic displacement jumps by %.3g x max|%s| across "
                    "the cell (axis %d): not periodic, so not the macroscopic displacement "
                    "of --macro_displacement" % (where, n, jump, n, axis)
                )


def read_scalars(sample, where):
    """{name: float} of a PLAID sample's scalars (possibly none)."""
    raw = sample.get("scalars") if isinstance(sample, dict) else None
    out = {}
    for k, v in (raw or {}).items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            raise ValueError("%s: scalar %s is not a number" % (where, k)) from None
    return out


def convert_sample(data, out_dir, where, expect_fields, layout=None):
    layout = {**DEFAULT_LAYOUT, **(layout or {})}
    sample = safe_loads(data)
    zone = zone_of(sample, where)
    pos, cells, bcs, fields = read_zone(zone, where)
    if expect_fields and not fields:
        raise ValueError("%s: no output fields in a training sample" % where)
    wall = layout["wall"]
    free = None
    if layout["free_type"] is not None or wall == FREE_WALL:
        in_bc = np.concatenate([np.asarray(v).ravel() for v in bcs.values()] or [[]])
        free = np.setdiff1d(boundary_nodes(cells), in_bc.astype(np.int64))
    node_type = node_types(
        len(pos), bcs, where, layout["bc_node_types"], wall, free, layout["free_type"]
    )
    geometry = None
    if wall != NO_WALL:
        wall_nodes = free if wall == FREE_WALL else bcs[wall]
        dist, nrm, arclength = wall_geometry(
            pos, cells, wall_nodes, arclength=layout["arclength"], any_end=wall == FREE_WALL
        )
        values = (dist, nrm[:, 0], nrm[:, 1]) + ((arclength,) if layout["arclength"] else ())
        geometry = dict(zip(GEOMETRY, values))
    scalars = read_scalars(sample, where)
    baseline = None
    if layout["macro"]:
        baseline = macro_displacement(pos, scalars, layout["macro"], where)
        if fields:
            missing = [n for n in baseline if n not in fields]
            if missing:
                raise ValueError("%s: no field %s for the macroscopic displacement"
                                 % (where, ", ".join(missing)))  # fmt: skip
            check_periodic(pos, fields, baseline, where)
    write_sample(
        out_dir,
        pos,
        cells,
        node_type,
        dict(sorted(fields.items())),
        geometry=geometry,
        where=where,
        scalars=scalars,
        baseline=baseline,
    )
    return len(pos), sorted(fields)


def convert_job(job):
    """(id, data, out_dir, where, expect_fields, layout) -> (id, out_dir,
    nodes, fields) or (id, None, error message, None). Runs in a worker
    process."""
    i, data, out_dir, where, expect_fields, layout = job
    try:
        n, names = convert_sample(data, out_dir, where, expect_fields, layout)
    except (ValueError, pickle.UnpicklingError) as e:
        return i, None, str(e), None
    return i, out_dir, n, names


def sample_name(i):
    return "sample_%06d" % i


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_option(p)
    p.add_argument(
        "--src", required=True, help="local copy of the dataset (README.md, data/)"
    )
    p.add_argument("--dst", required=True, help="output folder")
    p.add_argument(
        "--val_fraction",
        type=float,
        default=0.1,
        help="fraction of the train split kept for validation",
    )
    p.add_argument("--seed", type=int, default=0, help="seed of the validation draw")
    p.add_argument(
        "--train_split",
        default="train",
        help="split of the dataset card with the labelled samples (-> train, valid)",
    )
    p.add_argument(
        "--test_splits",
        nargs="+",
        default=["test"],
        help="splits of the dataset card to convert as unlabelled samples, each to "
        "dst/<split> (e.g. test OOD)",
    )
    p.add_argument(
        "--bc_node_types",
        type=parse_bc_node_types,
        default=None,
        help="JSON object {boundary condition: node type (name or number)}, later "
        "entries winning where they overlap (default: 2D_profile's %s)"
        % json.dumps({k: node_type_name(v) for k, v in BC_NODE_TYPES}).replace("%", "%%"),
    )
    p.add_argument(
        "--free_node_type",
        default=None,
        help="node type of the boundary nodes in no boundary condition (default: "
        "that of the interior nodes)",
    )
    p.add_argument(
        "--wall",
        default=WALL_BC,
        help="boundary of the geometry features (distance, normal, arc length): a "
        'boundary condition, "free" (boundary edges with a node in no boundary '
        'condition) or "none" (no geometry features)',
    )
    p.add_argument(
        "--no_arclength",
        action="store_true",
        help="no arc length feature (for a wall that is not one closed curve)",
    )
    p.add_argument(
        "--macro_displacement",
        type=parse_macro,
        default=None,
        help='JSON object {"fields": [u1, u2], "scalars": [C11, C12, C22]}: write '
        "the macroscopic displacement L (X - X0), L L^T = C, as the baseline of the "
        "fields (periodic cells; see above)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="processes converting samples in parallel (default: CPUs - 1, at most 8)",
    )
    return p


@config.json_object_type
def parse_macro(text):
    """A JSON object {"fields": [2 names], "scalars": [3 names]}."""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    ok = (
        isinstance(value, dict) and sorted(value) == ["fields", "scalars"]
        and isinstance(value["fields"], list) and len(value["fields"]) == 2
        and isinstance(value["scalars"], list) and len(value["scalars"]) == 3
        and all(isinstance(v, str) for v in value["fields"] + value["scalars"])
        and len(set(value["fields"])) == 2
    )  # fmt: skip
    if not ok:
        raise argparse.ArgumentTypeError(
            'expected a JSON object {"fields": [u1, u2], "scalars": [C11, C12, C22]}, '
            "got %r" % text
        )
    return value


@config.json_object_type
def parse_bc_node_types(text):
    """A JSON object {boundary condition: node type}."""
    try:
        value = json.loads(text, object_pairs_hook=list)
    except ValueError:
        value = None
    if not isinstance(value, list) or not value:
        raise argparse.ArgumentTypeError(
            "expected a JSON object {boundary condition: node type}, got %r" % text
        )
    try:
        return [(str(k), node_type_number(v)) for k, v in value]
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def parse_args(argv=None):
    parser = build_parser()
    args = config.parse_args(parser, argv)
    if not 0 <= args.val_fraction < 1:
        parser.error("--val_fraction must be in [0, 1), got %g" % args.val_fraction)
    if args.free_node_type is not None:
        try:
            args.free_node_type = node_type_number(args.free_node_type)
        except ValueError as e:
            parser.error("--free_node_type: %s" % e)
    return args


def layout_of(args):
    return {
        "bc_node_types": args.bc_node_types or BC_NODE_TYPES,
        "free_type": args.free_node_type,
        "wall": args.wall,
        "arclength": not args.no_arclength and args.wall != NO_WALL,
        "macro": args.macro_displacement,
    }


def main(argv=None):
    args = parse_args(argv)
    split_ids = read_split_ids(os.path.join(args.src, "README.md"))
    try:
        ours = assign_splits(
            split_ids, args.val_fraction, args.seed, args.train_split, args.test_splits
        )
    except ValueError as e:
        raise SystemExit(str(e)) from None
    splits = ("train", "valid") + tuple(args.test_splits)
    layout = layout_of(args)
    workers = args.workers or min(8, max(1, (os.cpu_count() or 2) - 1))
    n_rows = count_samples(args.src)
    unlisted = sorted(set(range(n_rows)) - set(ours))
    if unlisted:
        raise SystemExit(
            "samples in no split of the dataset card: %s (or in none of --train_split "
            "and --test_splits)" % unlisted[:10]
        )
    absent = sorted(set(ours) - set(range(n_rows)))
    if absent:
        raise SystemExit("samples listed in the dataset card but absent: %s" % absent[:10])

    def jobs():
        for i, data in iter_samples(args.src):
            split = ours[i]
            out = os.path.join(args.dst, split, sample_name(i))
            where = "%s sample %d" % (args.src, i)
            yield i, data, out, where, split in ("train", "valid"), layout

    done = {s: [] for s in splits}
    field_sets = set()
    # spawn, not fork: pyarrow has started threads, and fork() could deadlock.
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        results = pool.imap(convert_job, jobs()) if pool else map(convert_job, jobs())
        for i, out, n, names in results:
            if out is None:
                raise SystemExit(n)
            split = ours[i]
            if split in ("train", "valid"):
                field_sets.add(tuple(names))
            done[split].append(i)
            print("%s -> %s: %d nodes, fields: %s" % (i, out, n, ", ".join(names) or "none"))
            sys.stdout.flush()
    finally:
        if pool:
            pool.terminate()
    if len(field_sets) > 1:
        raise SystemExit("training samples have different fields: %s" % field_sets)
    # Each split in the order of the dataset card (the order of ids_test,
    # hence of the submission file), whatever order the workers finished in.
    order = list(split_ids[args.train_split])
    for s in args.test_splits:
        order += list(split_ids[s])
    rank = {i: k for k, i in enumerate(order)}
    with open(os.path.join(args.dst, "splits.json"), "w") as f:
        json.dump(
            {
                "val_fraction": args.val_fraction,
                "seed": args.seed,
                **{s: [sample_name(i) for i in sorted(done[s], key=rank.get)] for s in splits},
            },
            f,
            indent=2,
        )
    print(", ".join("%s: %d" % (s, len(done[s])) for s in splits))


if __name__ == "__main__":
    main()
