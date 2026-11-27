"""On-disk layout of a preprocessed sample (numpy only, no torch).

A sample is a folder holding:

    pos.npy        [N, D] float32   node coordinates (D = 2 or 3)
    cells.npy      [C, D+1] int64   triangles or tetrahedra, 0-based
    node_type.npy  [N] int64        one of the NODE_TYPES below
    fields.json    {name: components}, possibly empty (test samples)
    <name>.npy     [N] (1 component) or [N, k] float32, one per field
    geometry.npy   [N, G] float32   per-node input features (optional)
    geometry.json  [names of the G features]
    scalars.json   {name: value} per-sample scalars (optional): inputs such
                   as a load or material parameters, and, for labelled
                   samples, reference output scalars
    baseline.npy   [N, B] float64   a known part of some output fields
    baseline.json  [names of the B fields] (optional; e.g. the macroscopic
                   displacement L X of a periodic cell, from its inputs:
                   the model then predicts field - baseline)

The baseline is computed from the inputs only, so test samples have it too.
"""

import json
import os

import numpy as np

# Fluid dynamics (0-6) and structural mechanics (7-11) node types. Type 0 is
# any interior node ("fluid", or "interior" / "solid", aliases).
NORMAL, OBSTACLE, AIRFOIL, HANDLE, INFLOW, OUTFLOW, WALL = 0, 1, 2, 3, 4, 5, 6
FIXED, ROLLER, LOADED, FREE, PERIODIC = 7, 8, 9, 10, 11
NUM_NODE_TYPES = 16  # 12-15 unnamed (give them as numbers)
# Models trained before the mechanics types existed have 9 one-hot inputs.
LEGACY_NUM_NODE_TYPES = 9
NODE_TYPES = {
    "fluid": NORMAL,
    "obstacle": OBSTACLE,
    "airfoil": AIRFOIL,
    "handle": HANDLE,
    "inflow": INFLOW,
    "outflow": OUTFLOW,
    "wall": WALL,
    "fixed": FIXED,  # every displacement component imposed (clamped, pinned)
    "roller": ROLLER,  # the normal displacement imposed (sliding support)
    "loaded": LOADED,  # an imposed traction (pressure, force)
    "free": FREE,  # traction-free boundary
    "periodic": PERIODIC,  # periodic boundary of a unit cell
}
NODE_TYPE_ALIASES = {"interior": NORMAL, "solid": NORMAL}
RESERVED = ("pos", "cells", "node_type", "fields", "geometry", "scalars", "baseline")


def node_type_number(t):
    """A node type given by name (NODE_TYPES, NODE_TYPE_ALIASES) or number."""
    if isinstance(t, str) and t.lower() in NODE_TYPES:
        return NODE_TYPES[t.lower()]
    if isinstance(t, str) and t.lower() in NODE_TYPE_ALIASES:
        return NODE_TYPE_ALIASES[t.lower()]
    if isinstance(t, str) and t.isdigit():
        t = int(t)
    if isinstance(t, int) and not isinstance(t, bool) and 0 <= t < NUM_NODE_TYPES:
        return t
    raise ValueError(
        "unknown node type %r: use a number from 0 to %d or one of %s"
        % (t, NUM_NODE_TYPES - 1, ", ".join(NODE_TYPES))
    )


def node_type_name(t):
    names = {v: k for k, v in NODE_TYPES.items()}
    return names.get(int(t), "type%d" % int(t))


def check_field_name(name, where):
    if name in RESERVED or os.sep in name or name.startswith(".") or not name:
        raise ValueError("%s: field name %r cannot be used" % (where, name))


def write_sample(
    out_dir, pos, cells, node_type, fields, geometry=None, where="", scalars=None,
    baseline=None,
):  # fmt: skip
    """fields: {name: [N] or [N, k]}; geometry: optional {name: [N]};
    scalars: optional {name: number}; baseline: optional {field name: [N]},
    a known part of 1-component fields (see the module docstring)."""
    pos = np.asarray(pos, dtype=np.float32)
    n, ndim = pos.shape
    cells = np.asarray(cells, dtype=np.int64)
    node_type = np.asarray(node_type, dtype=np.int64).reshape(-1)
    if ndim not in (2, 3) or cells.ndim != 2 or cells.shape[1] != ndim + 1:
        raise ValueError(
            "%s: %dD positions need cells with %d nodes, got %s"
            % (where, ndim, ndim + 1, cells.shape)
        )
    if cells.size and (cells.min() < 0 or cells.max() >= n):
        raise ValueError("%s: cells out of range for %d nodes" % (where, n))
    if node_type.shape != (n,) or node_type.min() < 0 or node_type.max() >= NUM_NODE_TYPES:
        raise ValueError("%s: bad node types" % where)
    arrays = {}
    for name, a in fields.items():
        check_field_name(name, where)
        a = np.asarray(a, dtype=np.float32)
        a = a[:, None] if a.ndim == 1 else a
        if a.ndim != 2 or a.shape[0] != n:
            raise ValueError("%s: field %r has shape %s for %d nodes" % (where, name, a.shape, n))
        if not np.isfinite(a).all():
            raise ValueError("%s: non-finite values in field %r" % (where, name))
        arrays[name] = a
    values = {}
    for name, v in (scalars or {}).items():
        v = float(v)
        if not np.isfinite(v):
            raise ValueError("%s: non-finite scalar %r" % (where, name))
        values[str(name)] = v

    base = None
    if baseline:
        for name in baseline:
            check_field_name(name, where)
            if name in arrays and arrays[name].shape[1] != 1:
                raise ValueError("%s: baseline of %r, a %d-component field"
                                 % (where, name, arrays[name].shape[1]))  # fmt: skip
        base = np.stack([np.asarray(v, np.float64).reshape(-1) for v in baseline.values()], 1)
        if base.shape[0] != n or not np.isfinite(base).all():
            raise ValueError("%s: bad baseline %s" % (where, base.shape))

    os.makedirs(out_dir, exist_ok=True)
    save = lambda name, arr: np.save(os.path.join(out_dir, name + ".npy"), arr)
    save("pos", pos)
    save("cells", cells)
    save("node_type", node_type)
    for name, a in arrays.items():
        save(name, a[:, 0] if a.shape[1] == 1 else a)
    with open(os.path.join(out_dir, "fields.json"), "w") as f:
        json.dump({name: a.shape[1] for name, a in arrays.items()}, f, indent=2)
    if geometry:
        g = np.stack([np.asarray(v, np.float64).reshape(-1) for v in geometry.values()], 1)
        if g.shape[0] != n or not np.isfinite(g).all():
            raise ValueError("%s: bad geometry features %s" % (where, g.shape))
        save("geometry", g.astype(np.float32))
        with open(os.path.join(out_dir, "geometry.json"), "w") as f:
            json.dump(list(geometry), f, indent=2)
    if values:
        with open(os.path.join(out_dir, "scalars.json"), "w") as f:
            json.dump(values, f, indent=2)
    if base is not None:
        save("baseline", base)
        with open(os.path.join(out_dir, "baseline.json"), "w") as f:
            json.dump(list(baseline), f, indent=2)


def is_sample(path):
    return os.path.exists(os.path.join(path, "fields.json"))


def list_samples(root):
    """The sample folder root, or the sample folders right under it, sorted."""
    if is_sample(root):
        return [root]
    if not os.path.isdir(root):
        return []
    return sorted(
        os.path.join(root, d)
        for d in os.listdir(root)
        if is_sample(os.path.join(root, d))
    )
