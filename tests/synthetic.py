"""Small synthetic samples for the tests.

The real dataset is not in the repository, so every test builds its own data:
a structured triangulation of the 1.6 x 0.41 channel with node types (inflow
on the left, outflow on the right, walls top and bottom), steady fields that
depend smoothly on the position and on a per-sample amplitude, and geometry
features (distance to the bottom wall and its normal).

With nz given, the channel becomes a 1.6 x 0.41 x 0.41 duct split into
tetrahedra (walls on the four sides).
"""

import itertools

import numpy as np

from nest.data.storage import INFLOW, NORMAL, OUTFLOW, WALL, write_sample

LX, LY = 1.6, 0.41
LZ = 0.41
GEOMETRY = ["wall_distance", "wall_normal_x", "wall_normal_y"]


def make_mesh(nx=6, ny=4):
    """Structured triangulation of the channel: (pos [N, 2], cells [C, 3], node_type [N])."""
    xs, ys = np.meshgrid(np.linspace(0, LX, nx), np.linspace(0, LY, ny), indexing="ij")
    pos = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    idx = np.arange(nx * ny).reshape(nx, ny)
    cells = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            cells += [(a, b, c), (a, c, d)]
    cells = np.array(cells, dtype=np.int64)

    node_type = np.full(nx * ny, NORMAL, dtype=np.int64)
    node_type[idx[:, 0]] = WALL
    node_type[idx[:, -1]] = WALL
    node_type[idx[0, :]] = INFLOW
    node_type[idx[-1, 1:-1]] = OUTFLOW
    return pos, cells, node_type


def make_mesh_3d(nx=5, ny=3, nz=3):
    """Structured tetrahedral mesh of the duct: (pos [N, 3], cells [C, 4], node_type [N]).

    Each hexahedron is split into 6 tetrahedra along its main diagonal (Kuhn
    triangulation): one per order in which the path from corner (0, 0, 0) to
    corner (1, 1, 1) steps along x, y and z. Neighbouring hexahedra are split
    the same way, so their shared faces match.
    """
    grid = np.meshgrid(
        np.linspace(0, LX, nx), np.linspace(0, LY, ny), np.linspace(0, LZ, nz),
        indexing="ij",
    )  # fmt: skip
    pos = np.stack([g.ravel() for g in grid], 1).astype(np.float32)
    idx = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    cells = []
    for i, j, k in itertools.product(range(nx - 1), range(ny - 1), range(nz - 1)):
        for order in itertools.permutations(range(3)):
            corner = [i, j, k]
            tet = [idx[tuple(corner)]]
            for axis in order:
                corner[axis] += 1
                tet.append(idx[tuple(corner)])
            cells.append(tet)
    cells = np.array(cells, dtype=np.int64)

    node_type = np.full(nx * ny * nz, NORMAL, dtype=np.int64)
    for side in (idx[:, 0], idx[:, -1], idx[:, :, 0], idx[:, :, -1]):
        node_type[side.ravel()] = WALL
    node_type[idx[0].ravel()] = INFLOW
    node_type[idx[-1, 1:-1, 1:-1].ravel()] = OUTFLOW
    return pos, cells, node_type


def sample_arrays(nx=6, ny=4, seed=0, nz=None):
    """pos, cells, node_type, {velocity [N, D], pressure [N]}, geometry {name: [N]}."""
    pos, cells, node_type = make_mesh(nx, ny) if nz is None else make_mesh_3d(nx, ny, nz)
    amp = 1.0 + 0.5 * np.random.default_rng(seed).random()
    x, y = pos[:, 0], pos[:, 1]
    comps = [amp * y * (LY - y), 0.1 * amp * np.sin(x)]
    if nz is not None:
        comps.append(0.05 * amp * np.cos(x))
    fields = {
        "velocity": np.stack(comps, -1).astype(np.float32),
        "pressure": (amp * (LX - x)).astype(np.float32),
    }
    geometry = dict(zip(GEOMETRY, (y, np.zeros_like(y), np.ones_like(y))))
    return pos, cells, node_type, fields, geometry


def write_steady_sample(path, nx=6, ny=4, seed=0, nz=None, geometry=True, fields=True):
    """Writes one sample (see sample_arrays); returns its arrays."""
    pos, cells, node_type, f, g = sample_arrays(nx, ny, seed, nz)
    write_sample(
        str(path), pos, cells, node_type, f if fields else {}, g if geometry else None
    )
    return {"pos": pos, "cells": cells, "node_type": node_type, **f, **g}
