"""The PLAID benchmark metric (https://plaid-lib.readthedocs.io, "PLAID
Benchmarks"), used to rank the Hugging Face competitions.

For a field U and n test samples, sample i having N_i nodes:

    RRMSE(U) = sqrt( 1/n sum_i  ||U_ref^i - U_pred^i||_2^2 / (N_i ||U_ref^i||_inf^2) )

and for an output scalar s (the same formula with N_i = 1):

    RRMSE(s) = sqrt( 1/n sum_i  (s_ref^i - s_pred^i)^2 / (s_ref^i)^2 )

The score of a submission, total_error, is the mean of the RRMSEs of the
output fields and scalars (2D_profile: Mach, Pressure, Velocity-x,
Velocity-y; Tensile2d: U1, U2, sig11, sig22, sig12, max_von_mises,
max_U2_top, max_sig22_top).

Each sample is normalized by the largest |value| of its own reference field,
so every sample counts the same whatever its scale, and a field whose values
are far from 0 (Pressure) is judged relative to that offset, not to its
spread. A field with k > 1 components is taken as k * N values.
"""

import numpy as np

# Floor of ||U_ref||_inf^2, so that a field that is 0 everywhere gives a
# large term instead of a division by zero.
TINY = 1e-30


def sample_terms(pred, truth):
    """{field: ||ref - pred||^2 / (N ||ref||_inf^2)} of one sample, from
    {field: array [N] or [N, k]} predictions and references."""
    missing = sorted(set(truth) - set(pred))
    if missing:
        raise ValueError("no prediction for %s" % ", ".join(missing))
    terms = {}
    for name, ref in truth.items():
        ref = np.asarray(ref, np.float64)
        p = np.asarray(pred[name], np.float64)
        if p.shape != ref.shape:
            raise ValueError("%s: prediction %s, reference %s" % (name, p.shape, ref.shape))
        terms[name] = float(((p - ref) ** 2).mean() / max(np.abs(ref).max() ** 2, TINY))
    return terms


def scalar_terms(pred, truth):
    """{scalar: (ref - pred)^2 / ref^2} of one sample, from {scalar: number}."""
    missing = sorted(set(truth) - set(pred))
    if missing:
        raise ValueError("no prediction for %s" % ", ".join(missing))
    return {
        name: float((float(pred[name]) - float(ref)) ** 2 / max(float(ref) ** 2, TINY))
        for name, ref in truth.items()
    }


def rrmse(terms):
    """{field: RRMSE} of a list of sample_terms (one per sample)."""
    if not terms:
        raise ValueError("no samples")
    return {name: float(np.sqrt(np.mean([t[name] for t in terms]))) for name in terms[0]}


def total_error(rrmse_by_field):
    """The competition score: the mean of the RRMSEs of the fields (and
    scalars)."""
    return float(np.mean(list(rrmse_by_field.values())))
