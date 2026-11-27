"""Train the mesh transformer to predict the fields of steady simulations
from their mesh (node types, positions and geometry features) and, with
--scalars, per-sample input scalars (e.g. a load and material parameters).

    python -m nest.training.train --config configs/train/2d_profile.json
    python -m nest.training.train --train data/train --val data/valid
    # Final model on every labelled sample (train + valid), no validation:
    python -m nest.training.train --config configs/train/2d_profile.json \\
        --merge_val --epochs 150 --out runs/2d_profile_full

Command-line options override the config file. configs/train/default.json
lists every option with its default. With --out_scalars (output scalars
derived from the fields, see inference/scalars.py), the validation also
scores those, and val_total_error is the mean over fields and scalars.
With --head_scalars, the model also predicts per-sample output scalars
directly (e.g. an effective energy), trained with --head_loss_weight and
scored like the derived ones. Samples converted with a baseline (a known
part of some fields, e.g. the macroscopic displacement of a periodic cell)
are learned as target - baseline unless --no_baseline.
With --ema, the validation and the saved weights are an exponential moving
average of the trained weights (see ModelEMA).
"""

import argparse
import copy
import json
import logging
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from nest import config
from nest.data.dataset import (
    NUM_NODE_TYPES,
    DeviceBatches,
    SteadyDataset,
    collate,
    compute_stats,
    field_slices,
    node_type_name,
)
from nest.inference import metric
from nest.inference import scalars as out_scalars
from nest.inference.predict import AMP, autocast_ctx, write_vtu
from nest.model.transformer import MeshTransformer


@config.json_object_type
def parse_zero_on(text):
    """A JSON object {field: [node types]}."""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict) or not all(isinstance(v, list) for v in value.values()):
        raise argparse.ArgumentTypeError(
            "expected a JSON object {field: [node types]}, got %r" % text
        )
    return value


@config.json_object_type
def parse_loss_weights(text):
    """A JSON object {field: weight >= 0}."""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict) or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
        for v in value.values()
    ):
        raise argparse.ArgumentTypeError(
            "expected a JSON object {field: weight >= 0}, got %r" % text
        )
    return value


@config.json_object_type
def parse_out_scalars(text):
    """A JSON object {name: {"of", "reduce", "on"}} (inference/scalars.py)."""
    try:
        return out_scalars.parse_json(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected a JSON object {scalar: {\"of\": ..., \"on\": [...]}}, got %r" % text
        ) from None


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    config.add_config_option(p)
    p.add_argument(
        "--train", required=True, help="preprocessed training samples (required)"
    )
    p.add_argument("--val", default=None, help="preprocessed validation samples")
    p.add_argument(
        "--merge_val",
        action="store_true",
        help="train on the --train and --val samples together, without validation "
        "(final model once the epochs are chosen on a run with validation); "
        "best.pt is then the last epoch (best_train.pt: the lowest train loss)",
    )
    p.add_argument("--out", default="runs/exp")
    p.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="fields to predict, as named in the data (default: every field), "
        'e.g. Mach Pressure (in a config: ["Mach", "Pressure"])',
    )
    p.add_argument(
        "--scalars",
        nargs="+",
        default=None,
        help="per-sample input scalars (scalars.json of the samples), given to "
        'every node, e.g. P p1 p2 (in a config: ["P", "p1", "p2"])',
    )
    p.add_argument(
        "--scalar_cond",
        choices=["concat", "adaln", "both"],
        default="concat",
        help="how the --scalars condition the network: concat (given to every node "
        "with its features), adaln (modulate every block: per-channel shift, scale "
        "and residual gate computed from the scalars, AdaLN-style), both",
    )
    p.add_argument(
        "--out_scalars",
        type=parse_out_scalars,
        default=None,
        help="JSON object: output scalars derived from the predicted fields, "
        'scored on the validation samples, e.g. \'{"max_U2_top": {"of": "U2", '
        '"on": ["loaded"]}, "max_von_mises": {"of": "von_mises"}}\' '
        "(see inference/scalars.py)",
    )
    p.add_argument(
        "--head_scalars",
        nargs="+",
        default=None,
        help="per-sample output scalars (scalars.json of the labelled samples) that "
        "the model predicts directly, with a pooling head, e.g. effective_energy",
    )
    p.add_argument(
        "--head_loss_weight",
        type=float,
        default=1.0,
        help="weight of the head scalars' normalized MSE, added to the fields' loss",
    )
    p.add_argument(
        "--no_baseline",
        action="store_true",
        help="ignore the samples' baseline (baseline.npy): learn the whole fields",
    )
    # model
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=float, default=4.0)
    p.add_argument("--rope_min_wavelength", type=float, default=0.005)
    p.add_argument("--rope_max_wavelength", type=float, default=4.0)
    p.add_argument(
        "--rope_frame",
        choices=["cartesian", "body", "mixed"],
        default="cartesian",
        help="coordinates of the rotary embedding: cartesian (x, y); body (arc "
        "length along the airfoil, log wall distance; needs data converted with "
        "the wall arc length); mixed (half the heads each)",
    )
    p.add_argument(
        "--rope_max_harmonic",
        type=int,
        default=128,
        help="body frame: highest harmonic of the arc length (wavelength = "
        "perimeter / harmonic)",
    )
    p.add_argument("--rope_logdist_min_wavelength", type=float, default=0.25)
    p.add_argument("--rope_logdist_max_wavelength", type=float, default=32.0)
    p.add_argument(
        "--attention",
        choices=["mesh", "full"],
        default="mesh",
        help="mesh: attend to mesh-edge neighbours only; full: all-to-all",
    )
    p.add_argument(
        "--global_every",
        type=int,
        default=0,
        help="insert a global Transolver slice block after every N local blocks "
        "(0: local blocks only)",
    )
    p.add_argument(
        "--n_slices", type=int, default=64, help="slices of each global block"
    )
    p.add_argument(
        "--zero_on",
        type=parse_zero_on,
        default=None,
        help="JSON object: per field, the node types (names or numbers) where it is "
        "zero by construction and imposed as such, e.g. a no-slip wall: "
        '\'{"Velocity-x": ["airfoil"], "Velocity-y": ["airfoil"]}\'. The training '
        "data must agree (|value| <= 1e-3 * std there)",
    )
    p.add_argument(
        "--loss_weights",
        type=parse_loss_weights,
        default=None,
        help="JSON object {field: weight} of the normalized MSE terms (default 1 "
        "for every field)",
    )
    p.add_argument("--grad_checkpoint", action="store_true")
    p.add_argument(
        "--no_compile",
        action="store_true",
        help="disable torch.compile (on by default when the GPU / torch / Python allow it)",
    )
    # optimization
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=4, help="samples per step")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument(
        "--ema",
        type=float,
        default=0.0,
        help="decay of an exponential moving average of the weights, updated after "
        "every step (e.g. 0.999; 0: off). The average is what is validated and "
        "saved as the checkpoint's model (the trained weights: raw_model)",
    )
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="bf16")
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="data workers with --data_on_cpu (default: allocated CPUs - 2, at most 6)",
    )
    p.add_argument(
        "--data_on_cpu",
        action="store_true",
        help="stream batches with a DataLoader instead of keeping the dataset on the GPU "
        "(for datasets that do not fit in GPU memory)",
    )
    p.add_argument(
        "--progress_interval",
        type=float,
        default=30.0,
        help="seconds between progress lines when stdout is a file (SLURM log)",
    )
    p.add_argument("--seed", type=int, default=0)
    # evaluation
    p.add_argument(
        "--val_vtu_every",
        type=int,
        default=1,
        help="every N epochs, save the prediction, truth and error on the first "
        "validation sample as <out>/val_vtu/epoch_XXXX.vtu (0 = never)",
    )
    p.add_argument("--resume", default=None)
    return p


def parse_args(argv=None):
    parser = build_parser()
    args = config.parse_args(parser, argv)
    if args.merge_val and not args.val:
        parser.error("--merge_val needs --val (the samples to add to --train)")
    if not 0 <= args.ema < 1:
        parser.error("--ema must be in [0, 1), got %g" % args.ema)
    if args.head_loss_weight < 0:
        parser.error("--head_loss_weight must be >= 0")
    return args


def allocated_cpus():
    # The CPUs allocated to the job (SLURM), not the whole node.
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class Progress:
    """tqdm-like progress bar; prints one line every file_interval seconds
    when stdout is a file."""

    def __init__(self, total, desc, batch_size, file_interval=30.0):
        self.total, self.desc, self.batch_size = total, desc, batch_size
        self.tty = sys.stdout.isatty()
        self.interval = 0.2 if self.tty else file_interval
        self.t0 = self.t_last = time.time()
        self.n = self.n_last = 0
        self.loss_sum, self.loss_n = 0.0, 0

    def update(self, loss=None, lr=None):
        self.n += 1
        if loss is not None:
            self.loss_sum = self.loss_sum + loss  # stays on the GPU
            self.loss_n += 1
        now = time.time()
        if now - self.t_last >= self.interval or self.n == self.total:
            self._draw(now, lr)

    def _draw(self, now, lr):
        rate = (self.n - self.n_last) / max(now - self.t_last, 1e-9)
        mean_rate = self.n / max(now - self.t0, 1e-9)
        eta = (self.total - self.n) / mean_rate
        speed = "%.2f it/s" % rate if rate >= 1 else "%.2f s/it" % (1 / max(rate, 1e-9))
        frac = self.n / self.total
        width = 20
        bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
        extra = ", %.0f samples/s" % (rate * self.batch_size)
        if self.loss_n:
            loss = float(self.loss_sum) / self.loss_n
            extra += ", loss=%.5g" % loss
            self.loss_sum, self.loss_n = 0.0, 0
        if lr is not None:
            extra += ", lr=%.3g" % lr
        line = "%s %3d%%|%s| %d/%d [%s<%s, %s%s]" % (
            self.desc,
            100 * frac,
            bar,
            self.n,
            self.total,
            _hms(now - self.t0),
            _hms(eta),
            speed,
            extra,
        )
        if self.tty:
            sys.stdout.write("\r" + line + "\x1b[K")
            sys.stdout.flush()
        else:
            print(line, flush=True)
        self.t_last, self.n_last = now, self.n

    def close(self):
        if self.tty:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _hms(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return "%d:%02d:%02d" % (h, m, s) if h else "%02d:%02d" % (m, s)


def log_message(out, message, print_to_stdout=True):
    if print_to_stdout:
        print(message, flush=True)
    with open(os.path.join(out, "log.jsonl"), "a") as f:
        f.write(json.dumps({"message": message}) + "\n")


def compile_unsupported(device):
    """Why torch.compile can't be used here, or None."""
    if not hasattr(torch, "compile"):
        return "needs torch >= 2.0"
    if device.type != "cuda":
        return "only enabled on GPU"
    torch_version = tuple(
        int(x) for x in torch.__version__.split("+")[0].split(".")[:2]
    )
    if sys.version_info >= (3, 12) and torch_version < (2, 4):
        return "torch < 2.4 does not support Python 3.12+"
    return None


def lr_at(step, total, args):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    t = min(1.0, (step - args.warmup_steps) / max(1, total - args.warmup_steps))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * t))


def make_optimizer(model, args):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kw = {}
    if (
        torch.cuda.is_available()
        and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    ):
        kw["fused"] = True
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), **kw)


def prediction(net, batch, args, with_head=False):
    """Normalized prediction [B, N, C] (and head scalars [B, H] with
    with_head); net may be the compiled model."""
    pos = batch["pos"]
    with autocast_ctx(pos.device, AMP[args.amp] if pos.is_cuda else None):
        return net(
            pos, batch["node_type"], batch["geometry"], batch["mask"],
            batch["nbr"], batch["nbr_mask"], batch.get("scalars"), with_head=with_head,
        )  # fmt: skip


def normalized_target(m, batch):
    """The normalized target [B, N, C] (minus the baseline, if any)."""
    target = batch["target"]
    if m.baseline_fields:
        target = target - batch["baseline"]
    return (target - m.field_mean) / m.field_std


def compute_loss(net, m, batch, args):
    """MSE on the normalized fields over the real (unpadded) nodes, plus
    head_loss_weight x the MSE of the normalized head scalars. net may be
    the compiled model; m is the plain one."""
    target = normalized_target(m, batch)
    head = bool(m.head_scalars)
    pred = prediction(net, batch, args, with_head=head)
    pred, h = pred if head else (pred, None)
    w = batch["mask"][..., None].to(pred.dtype)
    sq = (pred - target) ** 2 * w
    cw = getattr(m, "loss_weight", None)
    if cw is not None:
        sq = sq * cw
        loss = sq.sum() / (w.sum() * cw.sum()).clamp_min(1e-12)
    else:
        loss = sq.sum() / (w.sum() * m.channels).clamp_min(1)
    if head:
        h_target = (batch["head_target"] - m.head_mean) / m.head_std
        loss = loss + args.head_loss_weight * ((h.float() - h_target) ** 2).mean()
    return loss


class ModelEMA:
    """Exponential moving average of a model's parameters:

        ema <- beta * ema + (1 - beta) * weights,  beta = min(decay, (1 + t) / (10 + t))

    after the t-th update (t from 0). The warm-up of beta keeps the average
    from remembering the random initial weights: it follows the model closely
    at first, and averages over about 1 / (1 - decay) steps later. Buffers
    (normalization statistics) are copied, not averaged. self.module is a
    frozen copy of the model, in eval mode, never compiled."""

    def __init__(self, model, decay):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.updates = 0

    def beta(self):
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    @torch.no_grad()
    def update(self, model):
        w = 1.0 - self.beta()
        ema_p = list(self.module.parameters())
        cur_p = [p.detach() for p in model.parameters()]
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(ema_p, cur_p, w)
        else:  # torch < 2.0
            for e, c in zip(ema_p, cur_p):
                e.lerp_(c, w)
        for e, c in zip(self.module.buffers(), model.buffers()):
            e.copy_(c)
        self.updates += 1

    def state_dict(self):
        """The counters; the averaged weights are the checkpoint's "model"."""
        return {"decay": self.decay, "updates": self.updates}

    def load_state_dict(self, state, weights):
        self.updates = int(state["updates"])
        self.module.load_state_dict(weights)


def describe_global(model):
    n = sum(1 for b in model.blocks if b.__class__.__name__ == "SliceBlock")
    if not n:
        return "none"
    return "%d (every %d local blocks, %d slices)" % (
        n, model.config["global_every"], model.config["n_slices"],
    )  # fmt: skip


def load_datasets(args):
    kw = dict(scalars=args.scalars, baseline=not args.no_baseline,
              head_scalars=args.head_scalars)  # fmt: skip
    try:
        if args.merge_val:
            ds = SteadyDataset([args.train, args.val], args.targets, **kw)
            return ds, None
        train_ds = SteadyDataset(args.train, args.targets, **kw)
        val_ds = None
        if args.val:
            names = [name for name, _ in train_ds.targets]
            val_ds = SteadyDataset(args.val, names, **kw)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if val_ds is not None:
        for what, a, b in (
            ("dimension", train_ds.ndim, val_ds.ndim),
            ("geometry features", train_ds.feature_names, val_ds.feature_names),
            ("baselines", train_ds.baseline_fields, val_ds.baseline_fields),
        ):
            if a != b:
                raise SystemExit(
                    "the %s differ between train (%s) and validation (%s) data"
                    % (what, a, b)
                )
    return train_ds, val_ds


def build_model(args, train_ds):
    try:
        model = new_model(args, train_ds)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    model.set_stats(compute_stats(train_ds))
    check_zero_on(model, train_ds)
    if args.loss_weights:
        slices = field_slices(model.targets)
        unknown = sorted(set(args.loss_weights) - set(slices))
        if unknown:
            raise SystemExit("loss_weights: %s are not targets" % ", ".join(unknown))
        w = torch.ones(model.channels)
        for name, v in args.loss_weights.items():
            w[slices[name]] = float(v)
        if not w.sum() > 0:
            raise SystemExit("loss_weights: every weight is 0")
        model.register_buffer("loss_weight", w, persistent=False)
    return model


def scalar_spec(args, targets):
    try:
        return out_scalars.parse_spec(args.out_scalars, targets)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def new_model(args, train_ds):
    return MeshTransformer(
        dim=args.dim,
        depth=args.depth,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        rope_min_wavelength=args.rope_min_wavelength,
        rope_max_wavelength=args.rope_max_wavelength,
        rope_frame=args.rope_frame,
        rope_max_harmonic=args.rope_max_harmonic,
        rope_logdist_min_wavelength=args.rope_logdist_min_wavelength,
        rope_logdist_max_wavelength=args.rope_logdist_max_wavelength,
        attention=args.attention,
        grad_checkpoint=args.grad_checkpoint,
        global_every=args.global_every,
        n_slices=args.n_slices,
        zero_on=args.zero_on,
        ndim=train_ds.ndim,
        targets=train_ds.targets,
        geometry=train_ds.feature_names,
        scalars=train_ds.scalar_names,
        scalar_cond=args.scalar_cond,
        baseline_fields=train_ds.baseline_fields,
        head_scalars=train_ds.head_names,
    )


def check_zero_on(model, ds, tol=1e-3):
    """The fields that zero_on imposes must be ~0 there in the data."""
    table = model.zero_table.cpu().numpy()
    std = model.field_std.cpu().numpy()
    worst = np.zeros(model.channels)
    for s in ds.samples:
        zero = table[s.node_type]  # [N, C]
        if zero.any():
            worst = np.maximum(worst, np.where(zero, np.abs(s.fields), 0).max(0))
    for name, sl in field_slices(model.targets).items():
        if name in model.zero_on and (worst[sl] > tol * std[sl]).any():
            raise SystemExit(
                "zero_on: %s reaches %.3g on node types %s in the training data, "
                "more than %g x its std (%.3g): it is not zero there"
                % (name, worst[sl].max(), [node_type_name(t) for t in model.zero_on[name]],
                   tol, std[sl].max())
            )  # fmt: skip


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    t_load = time.time()
    train_ds, val_ds = load_datasets(args)
    val_info = "; val: %d samples" % len(val_ds) if val_ds else ""
    if args.merge_val:
        val_info = " from %s + %s, no validation (best.pt = last epoch)" % (args.train, args.val)
    log_message(
        args.out,
        "train: %d samples (%dD)%s, read in %.1fs"
        % (len(train_ds), train_ds.ndim, val_info, time.time() - t_load),
    )
    if args.zero_on:
        log_message(
            args.out,
            "imposed zeros: "
            + "; ".join(
                "%s on %s" % (name, ", ".join(map(str, types)))
                for name, types in args.zero_on.items()
            ),
        )
    log_message(
        args.out,
        "targets: %s; geometry features: %s"
        % (
            ", ".join("%s (%d)" % (n, k) for n, k in train_ds.targets),
            ", ".join(train_ds.feature_names) or "none",
        ),
    )

    if train_ds.scalar_names:
        log_message(
            args.out,
            "input scalars: %s (conditioning: %s)"
            % (", ".join(train_ds.scalar_names), args.scalar_cond),
        )
    if train_ds.baseline_fields:
        log_message(
            args.out,
            "baseline (known part, the model learns the rest): %s"
            % ", ".join(train_ds.baseline_fields),
        )
    spec = scalar_spec(args, train_ds.targets)
    clash = sorted(set(spec) & set(train_ds.head_names))
    if clash:
        raise SystemExit("%s both --out_scalars and --head_scalars" % ", ".join(clash))
    if train_ds.head_names:
        log_message(
            args.out,
            "head scalars (predicted directly, loss weight %g): %s"
            % (args.head_loss_weight, ", ".join(train_ds.head_names)),
        )
    if spec:
        log_message(
            args.out,
            "output scalars: "
            + "; ".join(
                "%s = %s %s%s" % (n, e["reduce"], e["of"],
                                  " on " + ", ".join(map(node_type_name, e["on"])) if e["on"] else "")
                for n, e in spec.items()
            ),
        )  # fmt: skip
    model = build_model(args, train_ds).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log_message(
        args.out,
        "device: %s, attention: %s, RoPE frame: %s, global blocks: %s, parameters: %.2fM"
        % (device, args.attention, args.rope_frame, describe_global(model), n_params),
    )

    opt = make_optimizer(model, args)
    use_scaler = args.amp == "fp16" and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    start_epoch, step, best, best_train = 0, 0, float("inf"), float("inf")
    ema = ModelEMA(model, args.ema) if args.ema > 0 else None
    if ema is not None:
        log_message(
            args.out,
            "EMA of the weights: decay %g (about %d steps)" % (args.ema, round(1 / (1 - args.ema))),
        )
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        # With EMA, "model" is the average and "raw_model" the trained weights.
        model.load_state_dict(ckpt.get("raw_model", ckpt["model"]))
        if ema is not None:
            if "ema" in ckpt:
                ema.load_state_dict(ckpt["ema"], ckpt["model"])
            else:  # a run without EMA: start the average from its weights
                ema.module.load_state_dict(ckpt["model"])
                ema.updates = ckpt["step"]
        opt.load_state_dict(ckpt["opt"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        best = ckpt.get("best", best)
        best_train = ckpt.get("best_train", best_train)

    net = model
    reason = (
        compile_unsupported(device) if not args.no_compile else "disabled (--no_compile)"
    )
    if reason is None:
        # Silences a harmless "indirectN is not in var_ranges" warning (torch 2.3/2.4).
        logging.getLogger("torch.fx.experimental.symbolic_shapes").setLevel(
            logging.ERROR
        )
        net = torch.compile(model)
        log_message(args.out, "torch.compile: on")
    else:
        log_message(args.out, "torch.compile: off (%s)" % reason)

    if device.type == "cuda" and not args.data_on_cpu:
        t_load = time.time()
        train_src = DeviceBatches(train_ds, device)
        val_src = DeviceBatches(val_ds, device) if val_ds is not None else None
        gb = (train_src.nbytes() + (val_src.nbytes() if val_src else 0)) / 1e9
        log_message(
            args.out,
            "dataset on %s: %.2f GB, loaded in %.1fs" % (device, gb, time.time() - t_load),
        )
        n_batches = train_src.num_batches(args.batch_size)
        epoch_batches = lambda: train_src.batches(args.batch_size, shuffle=True)
    else:
        val_src = None
        workers = (
            args.workers
            if args.workers is not None
            else min(6, max(0, allocated_cpus() - 2))
        )
        extra = {"persistent_workers": True, "prefetch_factor": 4} if workers > 0 else {}
        loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=workers,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
            drop_last=True,
            **extra,
        )
        n_batches = len(loader)
        epoch_batches = lambda: iter(loader)
    if n_batches == 0:
        raise SystemExit(
            "batch_size %d is larger than the %d training samples"
            % (args.batch_size, len(train_ds))
        )
    total_steps = args.epochs * n_batches

    for epoch in range(start_epoch, args.epochs):
        net.train()
        t0 = time.time()
        run = torch.zeros((), device=device)
        bar = Progress(
            n_batches,
            "epoch %d/%d" % (epoch + 1, args.epochs),
            args.batch_size,
            file_interval=args.progress_interval,
        )
        data_wait, t_fetch = 0.0, time.time()
        for batch in epoch_batches():
            data_wait += time.time() - t_fetch
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args)
            loss = compute_loss(net, model, batch, args)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            run += loss.detach()
            step += 1
            bar.update(loss=loss.detach(), lr=opt.param_groups[0]["lr"])
            t_fetch = time.time()
        bar.close()

        log = {
            "epoch": epoch,
            "step": step,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": (run / n_batches).item(),
            "time": time.time() - t0,
            "data_wait_frac": data_wait / max(1e-9, time.time() - t0),
        }
        if device.type == "cuda":
            log["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if ema is not None:
            log["ema_beta"] = ema.beta()
        evaluated = ema.module if ema is not None else model
        if val_ds is not None:
            log.update(validate(evaluated, val_ds, args, device, val_src, epoch, spec))
        log = {k: float("%.5g" % v) if isinstance(v, float) else v for k, v in log.items()}
        # print(json.dumps(log), flush=True)
        with open(os.path.join(args.out, "log.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        score = log.get("val_total_error", log["train_loss"])
        ckpt = {
            "model": evaluated.state_dict(),
            "config": model.config,
            "opt": opt.state_dict(),
            "epoch": epoch,
            "step": step,
            "best": min(best, score),
            "best_train": min(best_train, log["train_loss"]),
            "args": vars(args),
            "out_scalars": spec,
        }
        if ema is not None:
            ckpt["raw_model"] = model.state_dict()
            ckpt["ema"] = ema.state_dict()
        # last.pt: this epoch; best.pt: the best validation score (with
        # --merge_val, no validation: this epoch); best_train.pt: the lowest
        # train loss (the mean over the epoch, so a little behind the weights).
        torch.save(ckpt, os.path.join(args.out, "last.pt"))
        if score < best or args.merge_val:
            best = score
            torch.save(ckpt, os.path.join(args.out, "best.pt"))
        if log["train_loss"] < best_train:
            best_train = log["train_loss"]
            torch.save(ckpt, os.path.join(args.out, "best_train.pt"))


def field_scales(model):
    """{field: rms of its channels' std}, the scale the score divides by."""
    return {
        name: max(float(model.field_std[sl].pow(2).mean().sqrt()), 1e-12)
        for name, sl in field_slices(model.targets).items()
    }


@torch.no_grad()
def validate(model, val_ds, args, device, val_src=None, epoch=0, spec=None):
    """val_loss (normalized MSE) and val_<field>_rmse over every node of every
    sample, val_<field>_rmse_<node type> over the nodes of each node type
    present, val_score: the mean over fields of rmse / std (std of the
    training data), and the competition metric (inference/metric.py):
    val_<field>_rrmse and val_total_error, their mean, which picks best.pt.
    With spec (output scalars, inference/scalars.py) and head scalars:
    val_<scalar>_rrmse too, and val_total_error is the mean over fields and
    scalars."""
    model.eval()
    if val_src is not None:
        loader = val_src.batches(args.batch_size, shuffle=False, drop_last=False)
    else:
        loader = DataLoader(
            val_ds, batch_size=args.batch_size, collate_fn=collate, num_workers=0
        )
    # Squared errors and node counts per node type.
    sq = torch.zeros(NUM_NODE_TYPES, model.channels, dtype=torch.float64, device=device)
    count = torch.zeros(NUM_NODE_TYPES, dtype=torch.float64, device=device)
    sq_norm = torch.zeros((), dtype=torch.float64, device=device)
    slices = field_slices(model.targets)
    # Per field: sum over samples of ||ref - pred||^2 / (N ||ref||_inf^2).
    rr_terms = torch.zeros(len(slices), dtype=torch.float64, device=device)
    n_samples = 0
    spec = spec or {}
    heads = list(model.head_scalars)
    sc_terms = {name: 0.0 for name in list(spec) + heads}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        m = batch["mask"]
        full = prediction(model, batch, args, with_head=bool(heads))
        if heads:
            full, h = full
            got_h = model.denormalize_head(h.float()).cpu().numpy()
            want_h = batch["head_target"].double().cpu().numpy()
            for j, name in enumerate(heads):
                sc_terms[name] += float(((got_h[:, j] - want_h[:, j]) ** 2
                                         / np.maximum(want_h[:, j] ** 2, metric.TINY)).sum())  # fmt: skip
        full = full.float()
        base = batch.get("baseline")
        out, nt = full[m], batch["node_type"][m]
        truth = batch["target"][m]
        # Per sample (padding nodes masked out) for the RRMSE.
        mf = m.unsqueeze(-1).double()
        ref = batch["target"].double()
        phys = model.denormalize(full, batch["node_type"], base)
        diff = (phys.double() - ref) ** 2 * mf
        if spec:
            got = out_scalars.derive(spec, model.targets, phys, batch["node_type"], m)
            samples = val_ds.samples[n_samples : n_samples + m.shape[0]]
            want = out_scalars.reference(spec, model.targets, samples)
            for name in spec:
                p = got[name].cpu().numpy()
                for i, ref_v in enumerate(want[name]):
                    sc_terms[name] += (p[i] - ref_v) ** 2 / max(ref_v**2, metric.TINY)
        linf = (ref.abs() * mf).amax(1)  # [B, C]
        nodes = m.sum(1).double()  # [B]
        for j, sl in enumerate(slices.values()):
            k = sl.stop - sl.start
            mse = diff[..., sl].sum((1, 2)) / (nodes * k)
            scale = linf[:, sl].amax(-1).square().clamp_min(metric.TINY)
            rr_terms[j] += (mse / scale).sum()
        n_samples += m.shape[0]
        target = normalized_target(model, batch)[m]
        sq_norm += ((out - target) ** 2).double().sum()
        err = (phys[m] - truth).double() ** 2
        sq.index_add_(0, nt, err)
        count.index_add_(0, nt, torch.ones_like(nt, dtype=torch.float64))
    n_nodes = float(count.sum())
    result = {"val_loss": float(sq_norm / max(n_nodes * model.channels, 1))}
    scales = field_scales(model)
    scores = []
    present = [t for t in range(NUM_NODE_TYPES) if count[t] > 0]
    for name, sl in field_slices(model.targets).items():
        k = sl.stop - sl.start
        rmse = float((sq[:, sl].sum() / (n_nodes * k)).sqrt())
        result["val_%s_rmse" % name] = rmse
        scores.append(rmse / scales[name])
        for t in present:
            r = float((sq[t, sl].sum() / (count[t] * k)).sqrt())
            result["val_%s_rmse_%s" % (name, node_type_name(t))] = r
    result["val_score"] = sum(scores) / len(scores)
    rr = (rr_terms / max(n_samples, 1)).sqrt().tolist()
    for name, r in zip(slices, rr):
        result["val_%s_rrmse" % name] = r
    for name in sc_terms:
        r = float(np.sqrt(sc_terms[name] / max(n_samples, 1)))
        result["val_%s_rrmse" % name] = r
        rr.append(r)
    result["val_total_error"] = sum(rr) / len(rr)
    if args.val_vtu_every > 0 and (epoch + 1) % args.val_vtu_every == 0:
        save_val_vtu(model, val_ds, args, device, epoch)
    return result


def save_val_vtu(model, val_ds, args, device, epoch):
    """Prediction, truth and error on the first validation sample."""
    sample = val_ds.samples[0]
    batch = {k: v.to(device) for k, v in collate([val_ds[0]]).items()}
    out = model.denormalize(prediction(model, batch, args).float(), batch["node_type"],
                            batch.get("baseline"))  # fmt: skip
    pred = out[0, : len(sample.pos)].cpu().numpy()
    path = os.path.join(args.out, "val_vtu", "epoch_%04d.vtu" % epoch)
    try:
        write_vtu(sample, model.targets, pred, path, truth=sample.fields)
    except ImportError:
        print("meshio not installed: skipping .vtu export of %s" % sample.name, flush=True)


if __name__ == "__main__":
    main()
