"""Output scalars derived from the predicted fields, e.g. for Tensile2d:

    {"max_von_mises": {"of": "von_mises"},
     "max_U2_top":    {"of": "U2", "on": ["loaded"]},
     "max_sig22_top": {"of": "sig22", "on": ["loaded"]}}

Each output scalar is a reduction ("reduce": max (default), min or mean) of
a quantity ("of") over the nodes of a sample, or over the nodes of some
node types only ("on"). The quantity is a 1-component target field, a
component of one ("U[1]", 0-based), or a derived quantity of DERIVED.

The spec is given to the training (--out_scalars), which scores the scalars
on the validation samples and saves the spec in the checkpoint, where
predict and submission find it.
"""

import json

import torch

from nest.data.dataset import field_slices, node_type_number

REDUCTIONS = ("max", "min", "mean")


def von_mises(get):
    """Von Mises stress from the components sig11, sig22, sig12 (2D) and, if
    they are targets, sig33, sig13, sig23 (missing ones count as 0, which in
    2D is the in-plane formula sqrt(s11^2 - s11 s22 + s22^2 + 3 s12^2))."""
    s11, s22, s12 = get("sig11"), get("sig22"), get("sig12")
    zero = torch.zeros_like(s11)
    s33, s13, s23 = (get(n, zero) for n in ("sig33", "sig13", "sig23"))
    return torch.sqrt(
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12**2 + s13**2 + s23**2)
    )


# name: (function of get(field[, default]) -> [B, N], required fields)
DERIVED = {"von_mises": (von_mises, ("sig11", "sig22", "sig12"))}


def parse_spec(spec, targets):
    """Checks a spec {name: {"of", "reduce", "on"}} against the targets and
    returns it normalized: {name: {"of": str, "reduce": str, "on": [node
    type numbers] or None}}, in the given order."""
    if not spec:
        return {}
    if not isinstance(spec, dict):
        raise ValueError("out_scalars must be a JSON object {name: {of, reduce, on}}")
    slices = field_slices(targets)
    out = {}
    for name, entry in spec.items():
        if not isinstance(entry, dict) or "of" not in entry:
            raise ValueError("out_scalars[%r] must be an object with 'of'" % name)
        unknown = sorted(set(entry) - {"of", "reduce", "on"})
        if unknown:
            raise ValueError("out_scalars[%r]: unknown keys %s" % (name, unknown))
        of, reduce = str(entry["of"]), str(entry.get("reduce", "max"))
        if reduce not in REDUCTIONS:
            raise ValueError("out_scalars[%r]: reduce must be one of %s" % (name, REDUCTIONS))
        if of in DERIVED:
            missing = [n for n in DERIVED[of][1] if n not in slices]
            if missing:
                raise ValueError(
                    "out_scalars[%r]: %s needs the target fields %s"
                    % (name, of, ", ".join(missing))
                )
        else:
            field, comp = split_component(of)
            if field not in slices:
                raise ValueError(
                    "out_scalars[%r]: %r is neither a target field nor one of %s"
                    % (name, field, ", ".join(DERIVED))
                )
            k = slices[field].stop - slices[field].start
            if comp is None and k != 1 or comp is not None and not 0 <= comp < k:
                raise ValueError(
                    "out_scalars[%r]: %s has %d components: give one, e.g. %s[0]"
                    % (name, field, k, field)
                )
        on = entry.get("on")
        if on is not None:
            if not isinstance(on, (list, tuple)) or not on:
                raise ValueError("out_scalars[%r]: on must be a non-empty list" % name)
            on = sorted({node_type_number(t) for t in on})
        out[str(name)] = {"of": of, "reduce": reduce, "on": on}
    return out


def split_component(of):
    """"U[1]" -> ("U", 1); "U" -> ("U", None)."""
    if of.endswith("]") and "[" in of:
        field, _, comp = of[:-1].partition("[")
        if comp.isdigit():
            return field, int(comp)
    return of, None


def derive(spec, targets, fields, node_type, mask=None):
    """{name: [B] tensor} of the output scalars of fields [B, N, C] (physical
    units), node_type [B, N] and mask [B, N] (real nodes; default all)."""
    slices = field_slices(targets)
    if mask is None:
        mask = torch.ones(node_type.shape, dtype=torch.bool, device=node_type.device)

    def get(n, default=None):
        if n not in slices:
            return default
        return fields[..., slices[n].start]

    out = {}
    for name, e in spec.items():
        if e["of"] in DERIVED:
            q = DERIVED[e["of"]][0](get)
        else:
            field, comp = split_component(e["of"])
            q = fields[..., slices[field].start + (comp or 0)]
        q = q.double()
        m = mask
        if e["on"] is not None:
            on = torch.tensor(e["on"], device=node_type.device)
            m = m & (node_type[..., None] == on).any(-1)
        if e["reduce"] == "max":
            v = q.masked_fill(~m, float("-inf")).amax(-1)
        elif e["reduce"] == "min":
            v = q.masked_fill(~m, float("inf")).amin(-1)
        else:
            v = (q * m).sum(-1) / m.sum(-1).clamp_min(1)
        out[name] = v
    return out


def derive_numpy(spec, targets, fields, node_type):
    """{name: float} of one sample: fields [N, C], node_type [N] (numpy)."""
    f = torch.as_tensor(fields)[None].double()
    nt = torch.as_tensor(node_type)[None]
    return {k: float(v[0]) for k, v in derive(spec, targets, f, nt).items()}


def reference(spec, targets, samples):
    """{name: [value per sample]}: the sample's scalars.json value, or else
    the scalar derived from its reference fields."""
    out = {name: [] for name in spec}
    for s in samples:
        derived = None
        for name in spec:
            if name in s.scalars:
                out[name].append(s.scalars[name])
                continue
            if derived is None:
                derived = derive_numpy(spec, targets, s.fields, s.node_type)
            out[name].append(derived[name])
    return out


def parse_json(text):
    """--out_scalars on the command line: a JSON object."""
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value
