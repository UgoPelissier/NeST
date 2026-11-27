"""Predict the fields of preprocessed samples with a trained model.

    python -m nest.inference.predict --config configs/predict/2d_profile.json
    python -m nest.inference.predict --ckpt runs/exp/best.pt --data data/valid

Writes <out>/<sample>/pred.npz (one array per field, [N] or [N, k], in the
node order of the sample), <out>/<sample>/pred_scalars.json if the model has
output scalars (--out_scalars, derived from the fields, and --head_scalars,
predicted directly, of the training) and, with --write_vtu,
<out>/<sample>/pred.vtu.
Samples that have the target fields (e.g. validation) are also scored:
errors.csv (RMSE and RRMSE per sample and field) and summary.json, which
has the competition score total_error (see metric.py), over the fields and
the output scalars; samples without them
(e.g. test) are only predicted. To build the file to submit, see submission.py.
"""

import argparse
import contextlib
import csv
import json
import os

import numpy as np
import torch

from nest import config
from nest.data.dataset import (
    NUM_NODE_TYPES,
    Sample,
    collate,
    feature_names,
    field_slices,
    node_type_name,
)
from nest.data.storage import list_samples
from nest.data.storage import LEGACY_NUM_NODE_TYPES
from nest.inference import metric
from nest.inference import scalars as out_scalars
from nest.model.transformer import MeshTransformer

AMP = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def autocast_ctx(device, amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype)


def load_model(path, device):
    """The model of a checkpoint; model.out_scalars is its output scalar
    spec ({} if none)."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = dict(ckpt["config"])
    # Checkpoints from before the mechanics node types and the input scalars.
    cfg.setdefault("num_node_types", LEGACY_NUM_NODE_TYPES)
    model = MeshTransformer(**cfg)
    state = dict(ckpt["model"])
    for k in ("scalar_mean", "scalar_std", "head_mean", "head_std"):
        state.setdefault(k, getattr(model, k))
    model.load_state_dict(state)
    model.out_scalars = ckpt.get("out_scalars") or {}
    return model.to(device).eval()


def sample_inputs(sample, scalars=(), model=None):
    """A one-sample batch (dict of tensors) of a Sample's inputs; with the
    model, its baseline too (if the model has baseline_fields)."""
    item = {
        "pos": torch.from_numpy(sample.pos),
        "node_type": torch.from_numpy(sample.node_type),
        "geometry": torch.from_numpy(sample.features()),
        "nbr": torch.from_numpy(sample.nbr),
        "nbr_mask": torch.from_numpy(sample.nbr_mask),
        "scalars": torch.from_numpy(sample.scalar_vector(scalars)),
    }
    if model is not None and model.baseline_fields:
        item["baseline"] = torch.from_numpy(
            sample.baseline_for(model.targets, model.baseline_fields)
        )
    return collate([item])


def check_compatible(model, sample):
    if sample.ndim != model.ndim:
        raise ValueError(
            "%s is %dD but the model was trained on %dD data"
            % (sample.path, sample.ndim, model.ndim)
        )
    names = feature_names(sample.geometry_names)
    if names != model.geometry:
        raise ValueError(
            "%s: the model needs the geometry features %s, the sample has %s"
            % (sample.path, model.geometry, names)
        )
    sample.scalar_vector(model.scalars)  # ValueError if one is missing
    if model.baseline_fields:
        sample.baseline_for(model.targets, model.baseline_fields)  # ValueError if missing
    if sample.node_type.max(initial=0) >= model.num_node_types:
        raise ValueError(
            "%s has node type %d; the model knows %d node types"
            % (sample.path, sample.node_type.max(), model.num_node_types)
        )


@torch.no_grad()
def predict_sample(model, sample, device="cpu", amp_dtype=None, with_head=False):
    """[N, C] float32 prediction in physical units; with_head: and {head
    scalar: float} ({} if the model has none)."""
    check_compatible(model, sample)
    batch = {k: v.to(device) for k, v in sample_inputs(sample, model.scalars, model).items()}
    head = bool(model.head_scalars)
    with autocast_ctx(device, amp_dtype):
        out = model(
            batch["pos"], batch["node_type"], batch["geometry"], batch["mask"],
            batch["nbr"], batch["nbr_mask"], batch["scalars"], with_head=head,
        )  # fmt: skip
    out, h = out if head else (out, None)
    fields = model.denormalize(out.float(), batch["node_type"], batch.get("baseline"))
    fields = fields[0].cpu().numpy()
    if not with_head:
        return fields
    values = {}
    if head:
        values = dict(zip(model.head_scalars, model.denormalize_head(h)[0].tolist()))
    return fields, values


def output_scalars(model, pred, node_type, head=None):
    """{name: float}: the output scalars derived from the prediction pred
    [N, C] (the checkpoint's out_scalars), then the head scalars."""
    out = out_scalars.derive_numpy(model.out_scalars, model.targets, pred, node_type)
    out.update(head or {})
    return out


def output_scalar_names(model):
    return list(model.out_scalars) + list(model.head_scalars)


def reference_scalars(model, sample, names=None):
    """{name: float} of the reference output scalars of a sample with its
    fields: the derived ones (scalars.json, or else derived from the
    reference fields) and the head ones (scalars.json)."""
    names = output_scalar_names(model) if names is None else list(names)
    spec = {k: v for k, v in model.out_scalars.items() if k in names}
    out = {k: v[0] for k, v in out_scalars.reference(spec, model.targets, [sample]).items()}
    for k in names:
        if k in model.head_scalars:
            if k not in sample.scalars:
                raise ValueError("%s: no reference value of %s in scalars.json" % (sample.path, k))
            out[k] = sample.scalars[k]
    return {k: out[k] for k in names}


def split_fields(targets, state):
    """{field: [N] or [N, k]} of a state [N, C]."""
    out = {}
    for (name, k), sl in zip(targets, field_slices(targets).values()):
        out[name] = state[:, sl][:, 0] if k == 1 else state[:, sl]
    return out


def rmse(targets, pred, truth):
    """{field: RMSE over every node and component}."""
    return {
        name: float(np.sqrt(((pred[:, sl] - truth[:, sl]) ** 2).mean()))
        for name, sl in field_slices(targets).items()
    }


def squared_errors_by_node_type(targets, pred, truth, node_type):
    """sq [NUM_NODE_TYPES, C] (sums of squared errors) and count
    [NUM_NODE_TYPES] (nodes), to be summed over samples."""
    sq = np.zeros((NUM_NODE_TYPES, pred.shape[1]))
    np.add.at(sq, node_type, (pred.astype(np.float64) - truth) ** 2)
    return sq, np.bincount(node_type, minlength=NUM_NODE_TYPES)


def rmse_by_node_type(targets, sq, count):
    """{node type name: {field: RMSE}} for the node types present."""
    out = {}
    for t in np.flatnonzero(count):
        out[node_type_name(t)] = {
            name: float(np.sqrt(sq[t, sl].sum() / (count[t] * (sl.stop - sl.start))))
            for name, sl in field_slices(targets).items()
        }
    return out


def write_vtu(sample, targets, pred, path, truth=None):
    """One .vtu with the predicted fields and node_type; with truth, also
    <field>_true and <field>_error. 2D: z = 0 is added to points and to
    2-component fields."""
    import meshio

    pad = lambda a: np.concatenate([a, np.zeros((len(a), 3 - a.shape[1]), a.dtype)], 1)
    pts = pad(sample.pos) if sample.ndim == 2 else sample.pos

    def vtu_fields(state, suffix=""):
        out = {}
        for name, v in split_fields(targets, state).items():
            if v.ndim == 2 and v.shape[1] == 2 and sample.ndim == 2:
                v = pad(v)
            out[name + suffix] = v
        return out

    data = vtu_fields(pred)
    data["node_type"] = sample.node_type.astype(np.int32)
    if truth is not None:
        data.update(vtu_fields(truth, "_true"))
        data.update(vtu_fields(pred - truth, "_error"))
    cell_type = {2: "triangle", 3: "tetra"}[sample.ndim]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meshio.write(path, meshio.Mesh(pts, [(cell_type, sample.cells)], point_data=data))


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_option(p)
    p.add_argument("--ckpt", required=True, help="checkpoint, e.g. runs/exp/best.pt")
    p.add_argument("--data", required=True, help="preprocessed sample or folder of them")
    p.add_argument("--out", default="predictions")
    p.add_argument("--write_vtu", action="store_true")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return p


def parse_args(argv=None):
    args = config.parse_args(build_parser(), argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(args.ckpt, args.device)
    names = [name for name, _ in model.targets]
    sc_names = output_scalar_names(model)
    paths = list_samples(args.data)
    if not paths:
        raise SystemExit("no preprocessed samples under %s" % args.data)
    rows = []
    sq_t, count_t = np.zeros((NUM_NODE_TYPES, model.channels)), np.zeros(NUM_NODE_TYPES)
    for path in paths:
        try:
            sample = Sample(path, targets=[])
            check_compatible(model, sample)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        pred, head = predict_sample(model, sample, args.device, AMP[args.amp], with_head=True)
        out = os.path.join(args.out, sample.name)
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, "pred.npz"), **split_fields(model.targets, pred))
        pred_sc = output_scalars(model, pred, sample.node_type, head)
        if sc_names:
            with open(os.path.join(out, "pred_scalars.json"), "w") as f:
                json.dump(pred_sc, f, indent=2)
        truth = None
        try:
            truth = Sample(path, names).fields
        except ValueError:
            pass  # no ground truth (test sample)
        if args.write_vtu:
            write_vtu(sample, model.targets, pred, os.path.join(out, "pred.vtu"), truth)
        if truth is not None:
            err = rmse(model.targets, pred, truth)
            terms = metric.sample_terms(
                split_fields(model.targets, pred), split_fields(model.targets, truth)
            )
            if sc_names:
                sample.fields = truth
                try:
                    ref = reference_scalars(model, sample)
                except ValueError as e:
                    raise SystemExit(str(e)) from None
                terms.update(metric.scalar_terms(pred_sc, ref))
            rows.append((sample.name, err, terms))
            sq, count = squared_errors_by_node_type(model.targets, pred, truth, sample.node_type)
            sq_t += sq
            count_t += count
            report = ", ".join(
                "%s %.4g (RRMSE %.4g)" % (k, err[k], np.sqrt(terms[k])) for k in names
            )
            if sc_names:
                report += "; scalars RRMSE " + ", ".join(
                    "%s %.4g" % (k, np.sqrt(terms[k])) for k in sc_names
                )
            print("%s: %d nodes, RMSE %s" % (sample.name, len(sample.pos), report))
        else:
            print("%s: %d nodes, predicted (no ground truth)" % (sample.name, len(sample.pos)))
    os.makedirs(args.out, exist_ok=True)
    summary = {"samples": len(paths), "scored": len(rows)}
    if rows:
        with open(os.path.join(args.out, "errors.csv"), "w", newline="") as f:
            w = csv.writer(f)
            scored = names + sc_names
            w.writerow(
                ["sample"] + ["%s_rmse" % k for k in names] + ["%s_rrmse" % k for k in scored]
            )
            for name, err, terms in rows:
                w.writerow(
                    [name]
                    + ["%.6g" % err[k] for k in names]
                    + ["%.6g" % np.sqrt(terms[k]) for k in scored]
                )
        by_field = metric.rrmse([t for _, _, t in rows])
        summary["total_error"] = metric.total_error(by_field)
        summary["rrmse"] = by_field
        summary["rmse_mean"] = {k: float(np.mean([e[k] for _, e, _ in rows])) for k in names}
        # Over every node of the given type in every scored sample.
        summary["rmse_by_node_type"] = rmse_by_node_type(model.targets, sq_t, count_t)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if rows:
        print("total_error %.5g (%s)" % (
            summary["total_error"], ", ".join("%s %.4g" % kv for kv in by_field.items())
        ))  # fmt: skip


if __name__ == "__main__":
    main()
