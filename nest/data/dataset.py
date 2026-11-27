"""Preprocessed samples (see storage.py), datasets and batching.

A sample is one steady simulation: its mesh and input features (per node,
and optionally per sample: global scalars such as a load or material
parameters), and the target fields concatenated per node (C channels).
Optionally, a baseline (a known part of some fields, computed from the
inputs: the model predicts target - baseline) and per-sample output scalars
that the model predicts directly (head scalars, e.g. an effective energy).
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from nest.data.storage import (  # noqa: F401 (re-exported)
    AIRFOIL,
    FIXED,
    FREE,
    HANDLE,
    INFLOW,
    LEGACY_NUM_NODE_TYPES,
    LOADED,
    NODE_TYPE_ALIASES,
    NODE_TYPES,
    NORMAL,
    NUM_NODE_TYPES,
    ROLLER,
    OBSTACLE,
    OUTFLOW,
    PERIODIC,
    WALL,
    list_samples,
    node_type_name,
    node_type_number,
)

# Geometry features that span many orders of magnitude (the wall distance goes
# down to ~1e-8): the model also gets log(value + LOG_EPS).
LOG_GEOMETRY = ("wall_distance",)
LOG_EPS = 1e-6
# Periodic geometry features in [0, 1) (the arc length around the airfoil,
# 0 and 1 being the trailing edge): the model gets cos(2 pi value) and
# sin(2 pi value) instead of the value, which jumps from 1 to 0 there.
PERIODIC_GEOMETRY = ("wall_arclength",)


def field_slices(targets):
    """{name: channel slice} for targets [(name, components), ...]."""
    out, start = {}, 0
    for name, k in targets:
        out[name] = slice(start, start + k)
        start += k
    return out


def resolve_zero_on(zero_on, targets):
    """{field: sorted node type numbers} where the field is zero by
    construction (e.g. the velocity on a no-slip wall), from {field: [node
    types, as names or numbers]}."""
    if not zero_on:
        return {}
    if not isinstance(zero_on, dict):
        raise ValueError("zero_on must be a JSON object {field: [node types]}")
    names = [name for name, _ in targets]
    unknown = sorted(set(zero_on) - set(names))
    if unknown:
        raise ValueError(
            "zero_on names fields that are not targets: %s (targets: %s)"
            % (", ".join(unknown), ", ".join(names))
        )
    out = {}
    for name in names:
        if name not in zero_on:
            continue
        types = zero_on[name]
        if not isinstance(types, (list, tuple)) or not types:
            raise ValueError("zero_on[%r] must be a non-empty list of node types" % name)
        out[name] = sorted({node_type_number(t) for t in types})
    return out


def zero_table(zero_on, targets, num_node_types=NUM_NODE_TYPES):
    """[num_node_types, C] bool, True where a channel is zero on a node type."""
    table = np.zeros((num_node_types, sum(k for _, k in targets)), dtype=bool)
    for name, sl in field_slices(targets).items():
        table[zero_on.get(name, []), sl] = True
    return table


def mesh_edges(cells, n_nodes):
    """Directed edges [2, E] between all node pairs of each cell, plus
    self-loops, sorted by (source, destination) and without duplicates."""
    k = cells.shape[1]
    pairs = [(i, j) for i in range(k) for j in range(k) if i != j]
    src = np.concatenate([cells[:, i] for i, _ in pairs]).astype(np.int64)
    dst = np.concatenate([cells[:, j] for _, j in pairs]).astype(np.int64)
    loops = np.arange(n_nodes, dtype=np.int64)
    key = np.concatenate([src * n_nodes + dst, loops * n_nodes + loops])
    key = np.unique(key)  # 1D: much faster than np.unique(axis=0)
    return np.stack([key // n_nodes, key % n_nodes])


def neighbor_table(edges, n_nodes):
    """nbr [N, K] and nbr_mask [N, K], K = max degree. Unused slots point at
    the node itself and are masked out."""
    src, dst = edges
    order = np.lexsort((src, dst))
    src, dst = src[order], dst[order]
    deg = np.bincount(dst, minlength=n_nodes)
    start = np.concatenate([[0], np.cumsum(deg)[:-1]])
    slot = np.arange(len(dst)) - start[dst]
    nbr = np.repeat(np.arange(n_nodes, dtype=np.int64)[:, None], deg.max(), 1)
    mask = np.zeros(nbr.shape, dtype=bool)
    nbr[dst, slot] = src
    mask[dst, slot] = True
    return nbr, mask


def pad_neighbors(nbr, mask, n_max, k_max):
    # Padding nodes get one valid slot (themselves) so no softmax row is all -inf.
    n, k = nbr.shape
    out = torch.arange(n_max)[:, None].repeat(1, k_max)
    m = torch.zeros(n_max, k_max, dtype=torch.bool)
    out[:n, :k] = torch.as_tensor(nbr)
    m[:n, :k] = torch.as_tensor(mask)
    m[n:, 0] = True
    return out, m


def feature_names(geometry_names):
    """Names of the model's input features for these geometry features: the
    non-periodic ones, log_<name> of those in LOG_GEOMETRY, then cos_<name>
    and sin_<name> of those in PERIODIC_GEOMETRY."""
    names = [n for n in geometry_names if n not in PERIODIC_GEOMETRY]
    names += ["log_" + n for n in geometry_names if n in LOG_GEOMETRY]
    for n in geometry_names:
        if n in PERIODIC_GEOMETRY:
            names += ["cos_" + n, "sin_" + n]
    return names


class Sample:
    """One preprocessed sample. targets=None: every field on disk (possibly
    none, for test samples); otherwise those fields, which must exist."""

    def __init__(self, path, targets=None):
        self.path = path
        self.name = os.path.basename(path.rstrip("/"))
        load = lambda n: np.load(os.path.join(path, n + ".npy"))
        self.pos = load("pos").astype(np.float32)
        self.cells = load("cells").astype(np.int64)
        self.node_type = load("node_type").astype(np.int64)
        self.ndim = self.pos.shape[1]
        if self.ndim not in (2, 3):
            raise ValueError("%s: pos.npy has %d columns" % (path, self.ndim))
        if self.cells.shape[1] != self.ndim + 1:
            raise ValueError(
                "%s: %dD positions but cells %s" % (path, self.ndim, self.cells.shape)
            )
        if self.node_type.shape != (len(self.pos),):
            raise ValueError(
                "%s: node_type.npy has shape %s" % (path, self.node_type.shape)
            )
        with open(os.path.join(path, "fields.json")) as f:
            available = {str(k): int(v) for k, v in json.load(f).items()}
        names = sorted(available) if targets is None else list(targets)
        missing = [t for t in names if t not in available]
        if missing:
            raise ValueError(
                "%s: target fields %s not found (available: %s)"
                % (path, ", ".join(missing), ", ".join(available) or "none")
            )
        self.targets = [(t, available[t]) for t in names]
        self.channels = sum(k for _, k in self.targets)
        self.fields = None
        if self.targets:
            parts = []
            for name, k in self.targets:
                a = load(name).astype(np.float32)
                a = a[:, None] if a.ndim == 1 else a
                if a.shape != (len(self.pos), k):
                    raise ValueError(
                        "%s: %s.npy has shape %s, expected (%d, %d)"
                        % (path, name, a.shape, len(self.pos), k)
                    )
                parts.append(a)
            self.fields = np.concatenate(parts, 1)  # [N, C]

        self.geometry_names = []
        self.geometry = np.zeros((len(self.pos), 0), np.float32)
        if os.path.exists(os.path.join(path, "geometry.npy")):
            with open(os.path.join(path, "geometry.json")) as f:
                self.geometry_names = [str(n) for n in json.load(f)]
            self.geometry = load("geometry").astype(np.float32)
            expected = (len(self.pos), len(self.geometry_names))
            if self.geometry.shape != expected:
                raise ValueError(
                    "%s: geometry.npy has shape %s, expected %s"
                    % (path, self.geometry.shape, expected)
                )
        self.scalars = {}
        if os.path.exists(os.path.join(path, "scalars.json")):
            with open(os.path.join(path, "scalars.json")) as f:
                self.scalars = {str(k): float(v) for k, v in json.load(f).items()}
        self.baseline_names = []
        self.baseline = np.zeros((len(self.pos), 0), np.float32)
        if os.path.exists(os.path.join(path, "baseline.npy")):
            with open(os.path.join(path, "baseline.json")) as f:
                self.baseline_names = [str(n) for n in json.load(f)]
            self.baseline = load("baseline").astype(np.float32)
            expected = (len(self.pos), len(self.baseline_names))
            if self.baseline.shape != expected:
                raise ValueError(
                    "%s: baseline.npy has shape %s, expected %s"
                    % (path, self.baseline.shape, expected)
                )
        self.nbr, self.nbr_mask = neighbor_table(
            mesh_edges(self.cells, len(self.pos)), len(self.pos)
        )

    def scalar_vector(self, names):
        """[S] float32 of the scalars names (ValueError if one is missing)."""
        missing = [n for n in names if n not in self.scalars]
        if missing:
            raise ValueError(
                "%s: scalars %s not found (available: %s)"
                % (self.path, ", ".join(missing), ", ".join(self.scalars) or "none")
            )
        return np.array([self.scalars[n] for n in names], dtype=np.float32)

    def baseline_for(self, targets, names):
        """[N, C] float32 for targets [(name, components), ...]: the
        baseline of the fields names (1-component), 0 elsewhere."""
        slices = field_slices(targets)
        missing = [n for n in names if n not in self.baseline_names]
        if missing:
            raise ValueError(
                "%s: no baseline for %s (baseline.json: %s)"
                % (self.path, ", ".join(missing), ", ".join(self.baseline_names) or "none")
            )
        out = np.zeros((len(self.pos), sum(k for _, k in targets)), np.float32)
        for n in names:
            if slices[n].stop - slices[n].start != 1:
                raise ValueError("%s: a baseline needs a 1-component field, not %s" % (self.path, n))
            out[:, slices[n].start] = self.baseline[:, self.baseline_names.index(n)]
        return out

    def features(self):
        """[N, F] input features, named by feature_names(geometry_names)."""
        names = self.geometry_names
        cols = [self.geometry[:, i : i + 1] for i, n in enumerate(names)
                if n not in PERIODIC_GEOMETRY]  # fmt: skip
        for i, n in enumerate(names):
            if n in LOG_GEOMETRY:
                g = np.maximum(self.geometry[:, i : i + 1].astype(np.float64), 0)
                cols.append(np.log(g + LOG_EPS))
        for i, n in enumerate(names):
            if n in PERIODIC_GEOMETRY:
                ang = 2 * np.pi * self.geometry[:, i : i + 1].astype(np.float64)
                cols += [np.cos(ang), np.sin(ang)]
        if not cols:
            return np.zeros((len(self.pos), 0), np.float32)
        return np.concatenate(cols, 1).astype(np.float32)


class SteadyDataset(Dataset):
    """One item per sample: pos, node_type, geometry (input features), nbr,
    nbr_mask, scalars [S] (the input scalars, possibly none) and, when
    with_targets, target [N, C].

    root: a folder of samples, or a list of them (read in that order).
    targets: field names to predict (default: every field of the samples);
    with_targets=False reads the inputs only (e.g. test samples).
    scalars: names of the per-sample input scalars (scalars.json).
    baseline: use the samples' baseline of the target fields (item
    "baseline" [N, C]; baseline_fields names them, [] without).
    head_scalars: names of per-sample output scalars (scalars.json) the
    model predicts directly (item "head_target" [H], with the targets)."""

    def __init__(self, root, targets=None, with_targets=True, scalars=None,
                 baseline=True, head_scalars=None):  # fmt: skip
        roots = [root] if isinstance(root, (str, os.PathLike)) else list(root)
        paths = []
        for r in roots:
            found = list_samples(r)
            if not found:
                raise ValueError("no preprocessed samples under %s" % r)
            paths += found
        names = [os.path.basename(os.path.normpath(p)) for p in paths]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(
                "the same samples are in several of %s: %s"
                % (", ".join(map(str, roots)), twice[:5])
            )
        root = " + ".join(map(str, roots))
        self.with_targets = with_targets
        self.samples = [Sample(p, targets if with_targets else []) for p in paths]
        for what, values in (
            ("dimensions", [s.ndim for s in self.samples]),
            ("target fields", [tuple(s.targets) for s in self.samples]),
            ("geometry features", [tuple(s.geometry_names) for s in self.samples]),
            ("baselines", [tuple(s.baseline_names) for s in self.samples]),
        ):
            if len(set(values)) > 1:
                raise ValueError(
                    "%s: the samples have different %s: %s"
                    % (root, what, sorted(set(values)))
                )
        first = self.samples[0]
        if with_targets and not first.targets:
            raise ValueError("%s: the samples have no fields to predict" % root)
        self.ndim = first.ndim
        self.targets = list(first.targets)
        self.channels = first.channels
        self.geometry_names = list(first.geometry_names)
        self.feature_names = feature_names(self.geometry_names)
        self.features = [s.features() for s in self.samples]
        self.scalar_names = [str(n) for n in (scalars or [])]
        self.scalars = [s.scalar_vector(self.scalar_names) for s in self.samples]
        names = [n for n, _ in self.targets]
        self.baseline_fields = (
            [n for n in first.baseline_names if n in names] if baseline else []
        )
        self.baselines = None
        if self.baseline_fields:
            self.baselines = [s.baseline_for(self.targets, self.baseline_fields)
                              for s in self.samples]  # fmt: skip
        self.head_names = [str(n) for n in (head_scalars or [])] if with_targets else []
        both = sorted(set(self.head_names) & set(self.scalar_names))
        if both:
            raise ValueError("%s: %s both input and head scalars" % (root, ", ".join(both)))
        self.head_targets = [s.scalar_vector(self.head_names) for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k):
        s = self.samples[k]
        item = {
            "pos": torch.from_numpy(s.pos),
            "node_type": torch.from_numpy(s.node_type),
            "geometry": torch.from_numpy(self.features[k]),
            "nbr": torch.from_numpy(s.nbr),
            "nbr_mask": torch.from_numpy(s.nbr_mask),
            "scalars": torch.from_numpy(self.scalars[k]),
        }
        if self.with_targets:
            item["target"] = torch.from_numpy(s.fields)
        if self.baselines is not None:
            item["baseline"] = torch.from_numpy(self.baselines[k])
        if self.head_names:
            item["head_target"] = torch.from_numpy(self.head_targets[k])
        return item


# Per-sample (not per-node) items: stacked, not padded.
PER_SAMPLE = ("scalars", "head_target")


def collate(batch):
    """Pads to the largest mesh in the batch; `mask` is True on real nodes."""
    n_max = max(b["pos"].shape[0] for b in batch)
    k_max = max(b["nbr"].shape[1] for b in batch)
    tables = [pad_neighbors(b["nbr"], b["nbr_mask"], n_max, k_max) for b in batch]
    out = {
        "nbr": torch.stack([t[0] for t in tables]),
        "nbr_mask": torch.stack([t[1] for t in tables]),
    }
    for key in batch[0]:
        if key in out:
            continue
        if key in PER_SAMPLE:
            out[key] = torch.stack([b[key] for b in batch])
            continue
        x = batch[0][key]
        padded = x.new_zeros((len(batch), n_max) + tuple(x.shape[1:]))
        for i, b in enumerate(batch):
            padded[i, : b[key].shape[0]] = b[key]
        out[key] = padded
    mask = torch.zeros(len(batch), n_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        mask[i, : b["pos"].shape[0]] = True
    out["mask"] = mask
    return out


def compute_stats(dataset):
    """Per-channel mean / std over every node of every sample, in float64:
    field_* for the targets (minus their baseline, if any), geom_* for the
    input features, pos_* for the coordinates, scalar_* for the input
    scalars, head_* for the head scalars. Stds are floored at 1e-8
    (constant channels)."""
    acc = {"pos": [s.pos for s in dataset.samples], "geom": dataset.features}
    if dataset.scalar_names:
        acc["scalar"] = [v[None] for v in dataset.scalars]
    if dataset.head_names:
        acc["head"] = [v[None] for v in dataset.head_targets]
    if dataset.with_targets:
        acc["field"] = [s.fields for s in dataset.samples]
        if dataset.baselines is not None:
            acc["field"] = [s.fields.astype(np.float64) - b
                            for s, b in zip(dataset.samples, dataset.baselines)]  # fmt: skip
    stats = {}
    for k, v in acc.items():
        x = np.concatenate(v, 0).astype(np.float64)
        if x.shape[1] == 0:
            continue
        stats[k + "_mean"] = torch.from_numpy(x.mean(0)).float()
        stats[k + "_std"] = torch.from_numpy(x.std(0)).clamp_min(1e-8).float()
    return stats


class DeviceBatches:
    """The whole dataset on the GPU, padded to one mesh size: a batch is a
    few gathers, batch shapes are fixed for torch.compile and building a
    batch never syncs with the CPU."""

    def __init__(self, ds, device):
        samples = ds.samples
        n_max = max(len(s.pos) for s in samples) + 1
        k_max = max(s.nbr.shape[1] for s in samples)
        n = len(samples)
        self.device = torch.device(device)
        self.n = n
        self.with_targets = ds.with_targets
        self.pos = torch.zeros(n, n_max, ds.ndim, device=device)
        self.node_type = torch.zeros(n, n_max, dtype=torch.long, device=device)
        self.mask = torch.zeros(n, n_max, dtype=torch.bool, device=device)
        self.nbr = torch.zeros(n, n_max, k_max, dtype=torch.long, device=device)
        self.nbr_mask = torch.zeros(n, n_max, k_max, dtype=torch.bool, device=device)
        self.geometry = torch.zeros(n, n_max, len(ds.feature_names), device=device)
        self.scalars = torch.from_numpy(
            np.stack(ds.scalars) if ds.scalars else np.zeros((n, 0), np.float32)
        ).to(device)
        if self.with_targets:
            self.target = torch.zeros(n, n_max, ds.channels, device=device)
        self.baseline = None
        if ds.baselines is not None:
            self.baseline = torch.zeros(n, n_max, ds.channels, device=device)
        self.head_target = None
        if ds.head_names:
            self.head_target = torch.from_numpy(np.stack(ds.head_targets)).to(device)
        for i, s in enumerate(samples):
            m = len(s.pos)
            self.pos[i, :m] = torch.from_numpy(s.pos)
            self.node_type[i, :m] = torch.from_numpy(s.node_type)
            self.mask[i, :m] = True
            nbr, nbr_mask = pad_neighbors(s.nbr, s.nbr_mask, n_max, k_max)
            self.nbr[i], self.nbr_mask[i] = nbr, nbr_mask
            self.geometry[i, :m] = torch.from_numpy(ds.features[i])
            if self.with_targets:
                self.target[i, :m] = torch.from_numpy(s.fields)
            if self.baseline is not None:
                self.baseline[i, :m] = torch.from_numpy(ds.baselines[i])

    def tensors(self):
        out = [self.pos, self.node_type, self.mask, self.nbr, self.nbr_mask]
        out += [self.geometry, self.scalars]
        out += [t for t in (self.baseline, self.head_target) if t is not None]
        return out + ([self.target] if self.with_targets else [])

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in self.tensors())

    def num_batches(self, batch_size, drop_last=True):
        return self.n // batch_size if drop_last else -(-self.n // batch_size)

    def batches(self, batch_size, shuffle=True, drop_last=True):
        order = (
            torch.randperm(self.n, device=self.device)
            if shuffle
            else torch.arange(self.n, device=self.device)
        )
        for b in range(self.num_batches(batch_size, drop_last)):
            yield self.make_batch(order[b * batch_size : (b + 1) * batch_size])

    def make_batch(self, idx):
        batch = {
            "pos": self.pos[idx],
            "node_type": self.node_type[idx],
            "mask": self.mask[idx],
            "geometry": self.geometry[idx],
            "nbr": self.nbr[idx],
            "nbr_mask": self.nbr_mask[idx],
            "scalars": self.scalars[idx],
        }
        if self.with_targets:
            batch["target"] = self.target[idx]
        if self.baseline is not None:
            batch["baseline"] = self.baseline[idx]
        if self.head_target is not None:
            batch["head_target"] = self.head_target[idx]
        return batch
