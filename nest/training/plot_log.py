"""Learning curves of one or more training runs, from their log.jsonl.

    python -m nest.training.plot_log runs/2d_profile
    python -m nest.training.plot_log runs/local runs/hybrid --out compare.png

Writes a PNG (default: <first run>/curves.png) and prints, per run, the epoch
of the best validation score: the one to give --epochs (about +10%) when
retraining on every sample with --merge_val.

Panels: train and validation loss (normalized MSE, log scale), the
competition score val_total_error (or val_score for runs logged before it
existed), the learning rate, and one panel per field: its validation RRMSE
(or RMSE for older runs). Color is the run; dashed is train, solid is
validation. Needs matplotlib (pip install matplotlib); the summary does not.
"""

import argparse
import json
import os
import sys

# Light-mode categorical palette, in fixed order (one color per run).
COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]  # fmt: skip
GRID, TEXT, MUTED = "#e6e6e6", "#1f1f1f", "#6b6b6b"


def log_path(run):
    return os.path.join(run, "log.jsonl") if os.path.isdir(run) else run


def read_epochs(run):
    """Epoch rows of a run, one per epoch (the last one logged when a resumed
    run logged an epoch twice), by increasing epoch."""
    rows = {}
    with open(log_path(run)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "epoch" in row:
                rows[row["epoch"]] = row
    if not rows:
        raise ValueError("%s: no epoch in the log yet" % log_path(run))
    return [rows[e] for e in sorted(rows)]


def score_key(rows):
    """The validation score the run picked best.pt with, or None."""
    for key in ("val_total_error", "val_score"):
        if any(key in r for r in rows):
            return key
    return None


def field_keys(rows):
    """{field: key} of the per-field validation error: RRMSE if logged,
    else RMSE. Fields in the order of the log."""
    keys = {}
    for suffix in ("_rrmse", "_rmse"):
        for k in rows[-1]:
            if k.startswith("val_") and k.endswith(suffix):
                keys.setdefault(k[len("val_") : -len(suffix)], k)
        if keys:
            return keys
    return keys


def series(rows, key):
    pts = [(r["epoch"], r[key]) for r in rows if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def summary(run, rows):
    """One line: epochs done, and the best validation score with its epoch."""
    name = run_name(run)
    hours = sum(r.get("time", 0) for r in rows) / 3600  # training time per epoch
    line = "%s: %d epochs (%.1f h of training)" % (name, rows[-1]["epoch"] + 1, hours)
    key = score_key(rows)
    if key is None:
        return line + ", no validation"
    epochs, values = series(rows, key)
    best = min(range(len(values)), key=values.__getitem__)
    line += ", best %s %.5g at epoch %d (last %.5g)" % (key, values[best], epochs[best], values[-1])
    return line


def run_name(run):
    return os.path.basename(os.path.normpath(os.path.dirname(log_path(run))))


def plot(runs, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("plotting needs matplotlib: pip install matplotlib") from None

    data = [(run, read_epochs(run)) for run in runs]
    fields = []
    for _, rows in data:
        for f in field_keys(rows):
            if f not in fields:
                fields.append(f)
    ncols = max(3, len(fields))
    fig, axes = plt.subplots(2 if fields else 1, ncols, figsize=(4.2 * ncols, 7 if fields else 3.6),
                             squeeze=False, constrained_layout=True)  # fmt: skip
    for ax in axes.flat:
        ax.set_visible(False)

    def style(ax, title, ylabel, log=True):
        ax.set_visible(True)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("epoch", color=MUTED)
        ax.set_ylabel(ylabel, color=MUTED)
        if log:
            ax.set_yscale("log")
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)

    lw = 1.5
    ax_loss, ax_score, ax_lr = axes[0, 0], axes[0, 1], axes[0, 2]
    style(ax_loss, "Loss (normalized MSE)", "loss")
    style(ax_lr, "Learning rate", "lr", log=False)
    keys = {score_key(rows) for _, rows in data} - {None}
    if keys:
        label = "val_total_error" if keys == {"val_total_error"} else " / ".join(sorted(keys))
        style(ax_score, "Validation score: %s (lower is better)" % label, "score")
    for i, (run, rows) in enumerate(data):
        c, name = COLORS[i % len(COLORS)], run_name(run)
        ax_loss.plot(*series(rows, "train_loss"), color=c, lw=lw, ls="--", label="%s train" % name)
        if any("val_loss" in r for r in rows):
            ax_loss.plot(*series(rows, "val_loss"), color=c, lw=lw, label="%s val" % name)
        ax_lr.plot(*series(rows, "lr"), color=c, lw=lw, label=name)
        key = score_key(rows)
        if key:
            x, y = series(rows, key)
            ax_score.plot(x, y, color=c, lw=lw, label=name)
            b = min(range(len(y)), key=y.__getitem__)
            ax_score.plot(x[b], y[b], "o", color=c, ms=7, mec="white", mew=1.5)
            ax_score.annotate("%.4g @ %d" % (y[b], x[b]), (x[b], y[b]), textcoords="offset points",
                              xytext=(6, 6), color=TEXT, fontsize=9)  # fmt: skip
        for j, f in enumerate(fields):
            fk = field_keys(rows).get(f)
            if fk:
                ax = axes[1, j]
                style(ax, "%s: validation %s" % (f, fk.rsplit("_", 1)[1].upper()), "error")
                ax.plot(*series(rows, fk), color=c, lw=lw, label=name)
    ax_loss.legend(frameon=False, fontsize=9)
    if len(data) > 1:
        ax_lr.legend(frameon=False, fontsize=9)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("runs", nargs="+", help="run folders (or their log.jsonl)")
    p.add_argument("--out", default=None, help="PNG to write (default: <first run>/curves.png)")
    p.add_argument("--no_plot", action="store_true", help="only print the summary")
    args = p.parse_args(argv)
    for run in args.runs:
        try:
            print(summary(run, read_epochs(run)))
        except (OSError, ValueError) as e:
            raise SystemExit(str(e)) from None
    if not args.no_plot:
        out = args.out or os.path.join(os.path.dirname(log_path(args.runs[0])), "curves.png")
        plot(args.runs, out)
        print("-> %s" % out)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
