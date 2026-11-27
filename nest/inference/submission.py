"""Build the file to upload to a PLAID Hugging Face competition, and score
it locally when the samples have their reference fields.

    # Rehearsal on the validation split: same file, scored by the metric.
    python -m nest.inference.submission \\
        --config configs/submission/2d_profile.json \\
        --data data/2d_profile/valid --out submissions/2d_profile_valid.pkl --expect 30
    # The real one, on the test split (no reference fields).
    python -m nest.inference.submission \\
        --config configs/submission/2d_profile.json

The format is that of the PLAID baselines (github.com/PLAID-lib/plaid-benchmarks,
e.g. FNO/2D_profile/construct_prediction.py): a pickle of a list with one
dict per test sample, in the order of the dataset's test split, mapping each
output field name ("Mach", "Pressure", "Velocity-x", "Velocity-y") to a
float64 array [N] of its values at the N nodes of the sample's mesh, in the
mesh's own node order (the preprocessing keeps it), and each output scalar
(Tensile2d: "max_von_mises", "max_U2_top", "max_sig22_top", derived from the
predicted fields, see scalars.py; 2D_Multiscale_Hyperelasticity:
"effective_energy", predicted by the model's scalar head) to a float.
--fields and --scalars choose what is submitted (default: every target
field, every output scalar of the checkpoint).

The samples are taken in the order splits.json (next to the split folder,
written by preprocessing/plaid_dataset.py) lists them: the order of the
dataset card's split, i.e. of ids_test in the competition's reference file.
Without splits.json, by increasing id (sample_<id>).

Next to <out>, <out minus .pkl>.json records what was submitted (checkpoint,
samples, nodes) and, for a rehearsal, the scores. The pickle is read back
and checked (and scored) from the file itself, not from memory.
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from nest import config
from nest.data.dataset import Sample
from nest.data.storage import list_samples
from nest.inference import metric
from nest.inference.predict import (
    AMP,
    check_compatible,
    load_model,
    output_scalar_names,
    output_scalars,
    predict_sample,
    reference_scalars,
    split_fields,
)

# Old enough for any Python 3 a grader may run.
PICKLE_PROTOCOL = 4


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_option(p)
    p.add_argument("--ckpt", required=True, help="checkpoint, e.g. runs/exp/best.pt")
    p.add_argument("--data", required=True, help="folder of preprocessed samples (a split)")
    p.add_argument("--out", required=True, help="the .pkl to write")
    p.add_argument(
        "--fields",
        nargs="+",
        default=None,
        help="target fields to submit (default: every target of the model)",
    )
    p.add_argument(
        "--scalars",
        nargs="+",
        default=None,
        help="output scalars to submit (default: every output scalar of the "
        "checkpoint, i.e. the training's --out_scalars and --head_scalars)",
    )
    p.add_argument(
        "--expect",
        type=int,
        default=None,
        help="number of samples the competition expects (2D_profile: 100); "
        "refuse to write a file with another count",
    )
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    return p


def parse_args(argv=None):
    args = config.parse_args(build_parser(), argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def sample_id(path):
    """The dataset id of a sample folder named sample_<id>."""
    name = os.path.basename(os.path.normpath(path))
    prefix, _, digits = name.rpartition("_")
    if prefix != "sample" or not digits.isdigit():
        raise ValueError("%s: expected a folder named sample_<id>" % path)
    return int(digits)


def ordered_samples(data):
    """Sample folders of a split, in the order of the split's list in
    <data>/../splits.json (which must name exactly these samples), or by
    increasing id when there is none."""
    paths = sorted(list_samples(data), key=sample_id)
    if not paths:
        raise ValueError("no preprocessed samples under %s" % data)
    split = os.path.basename(os.path.normpath(data))
    splits_path = os.path.join(os.path.dirname(os.path.normpath(data)), "splits.json")
    if os.path.exists(splits_path):
        with open(splits_path) as f:
            listed = json.load(f).get(split)
        names = [os.path.basename(os.path.normpath(p)) for p in paths]
        if listed is not None and sorted(listed, key=sample_id) != names:
            missing = sorted(set(listed) - set(names))
            extra = sorted(set(names) - set(listed))
            raise ValueError(
                "%s does not match the %s split of %s (missing: %s; not listed: %s)"
                % (data, split, splits_path, missing[:5] or "none", extra[:5] or "none")
            )
        if listed is not None:
            by_name = dict(zip(names, paths))
            paths = [by_name[n] for n in listed]
    return paths


def to_submission(targets, pred, fields=None, scalars=None):
    """{field: float64 [N] or [N, k]} of a prediction [N, C] (the fields
    named, default all), plus {scalar: float} of scalars."""
    out = {
        name: np.ascontiguousarray(v, dtype=np.float64)
        for name, v in split_fields(targets, pred).items()
        if fields is None or name in fields
    }
    for name, v in (scalars or {}).items():
        out[name] = float(v)
    return out


def check_submission(prediction, names, nodes, scalar_names=()):
    """Raise ValueError unless prediction is a list of one dict per sample,
    with exactly the fields names, of finite float64 values, one per node,
    and the scalars scalar_names, finite floats."""
    if not isinstance(prediction, list) or len(prediction) != len(nodes):
        raise ValueError("expected a list of %d dicts" % len(nodes))
    expected = sorted(list(names) + list(scalar_names))
    for i, (entry, n) in enumerate(zip(prediction, nodes)):
        if not isinstance(entry, dict) or sorted(entry) != expected:
            raise ValueError("entry %d: fields %s, expected %s" % (i, sorted(entry), expected))
        for name, v in entry.items():
            if name in scalar_names:
                if not isinstance(v, float) or not np.isfinite(v):
                    raise ValueError("entry %d, %s: expected a finite float, got %r" % (i, name, v))
                continue
            if not isinstance(v, np.ndarray) or v.dtype != np.float64 or len(v) != n:
                raise ValueError(
                    "entry %d, %s: expected float64 [%d], got %s %s"
                    % (i, name, n, getattr(v, "dtype", type(v)), getattr(v, "shape", ""))
                )
            if not np.isfinite(v).all():
                raise ValueError("entry %d, %s: non-finite values" % (i, name))


def score_submission(prediction, references, scalar_references=None):
    """{field or scalar: RRMSE} and total_error of a submission against the
    reference fields (and scalars) of the same samples, in the same order."""
    terms = []
    for i, (p, r) in enumerate(zip(prediction, references)):
        t = metric.sample_terms({k: p[k] for k in r}, r)
        if scalar_references:
            t.update(metric.scalar_terms(p, scalar_references[i]))
        terms.append(t)
    by_field = metric.rrmse(terms)
    return by_field, metric.total_error(by_field), terms


def main(argv=None):
    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        paths = ordered_samples(args.data)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.expect is not None and len(paths) != args.expect:
        raise SystemExit(
            "%s has %d samples, the competition expects %d" % (args.data, len(paths), args.expect)
        )
    model = load_model(args.ckpt, args.device)
    targets = [name for name, _ in model.targets]
    names = targets if args.fields is None else list(args.fields)
    unknown = sorted(set(names) - set(targets))
    if unknown:
        raise SystemExit("--fields: %s are not targets of the model (%s)"
                         % (", ".join(unknown), ", ".join(targets)))  # fmt: skip
    available = output_scalar_names(model)
    sc_names = available if args.scalars is None else list(args.scalars)
    unknown = sorted(set(sc_names) - set(available))
    if unknown:
        raise SystemExit("--scalars: %s are not output scalars of the checkpoint (%s)"
                         % (", ".join(unknown), ", ".join(available) or "none"))  # fmt: skip

    prediction, references, sc_references, nodes, samples = [], [], [], [], []
    t0 = time.time()
    for path in paths:
        try:
            sample = Sample(path, targets=[])
            check_compatible(model, sample)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        pred, head = predict_sample(model, sample, args.device, AMP[args.amp], with_head=True)
        sc = output_scalars(model, pred, sample.node_type, head)
        sc = {k: sc[k] for k in sc_names}
        prediction.append(to_submission(model.targets, pred, names, sc))
        nodes.append(len(sample.pos))
        samples.append(sample.name)
        try:
            truth = Sample(path, targets)
        except ValueError:
            references.append(None)  # test sample: no reference fields
            sc_references.append(None)
        else:
            ref = split_fields(model.targets, truth.fields)
            references.append({k: ref[k] for k in names})
            try:
                sc_references.append(reference_scalars(model, truth, sc_names))
            except ValueError as e:
                raise SystemExit(str(e)) from None
        print("%s: %d nodes" % (sample.name, len(sample.pos)), flush=True)
    seconds = time.time() - t0
    scored = [r is not None for r in references]
    if any(scored) and not all(scored):
        raise SystemExit("%s mixes samples with and without reference fields" % args.data)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(prediction, f, protocol=PICKLE_PROTOCOL)
    # Check (and score) what is in the file, not what is in memory.
    with open(args.out, "rb") as f:
        written = pickle.load(f)
    try:
        check_submission(written, names, nodes, sc_names)
    except ValueError as e:
        raise SystemExit("%s: %s" % (args.out, e)) from None

    report = {
        "file": os.path.abspath(args.out),
        "ckpt": os.path.abspath(args.ckpt),
        "data": os.path.abspath(args.data),
        "fields": names,
        "scalars": sc_names,
        "samples": samples,
        "nodes": nodes,
        "seconds": round(seconds, 1),
    }
    if all(scored):
        by_field, total, terms = score_submission(written, references, sc_references)
        report["total_error"] = total
        report["rrmse"] = by_field
        report["rrmse_by_sample"] = {
            s: {k: float(np.sqrt(v)) for k, v in t.items()} for s, t in zip(samples, terms)
        }
        fields = ", ".join("%s %.4g" % kv for kv in by_field.items())
        print("total_error %.5g (%s)" % (total, fields))
    else:
        print("no reference fields (test split): not scored")
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=2)
    print("%d samples -> %s" % (len(written), args.out))


if __name__ == "__main__":
    main()
