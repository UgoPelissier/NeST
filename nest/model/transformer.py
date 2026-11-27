"""Mesh transformer for steady simulations: one token per node, attention
restricted to mesh neighbours (or all-to-all). Maps a mesh (node types,
positions, per-node geometry features) and optional per-sample scalars
(e.g. a load, material parameters) to the fields on its nodes.

Pre-norm blocks with RMSNorm, SwiGLU, QK-norm and rotary embeddings (RoPE).
The per-sample scalars are concatenated to the node features, and/or
modulate every block (AdaLN, scalar_cond="adaln" or "both"; see Modulation).
The rotary embeddings use the Cartesian coordinates, or the body-fitted frame
of the airfoil (rope_frame="body"), or both, split between the heads
("mixed"); see BodyRope. Optionally, a baseline (a known part of some
fields, e.g. the macroscopic displacement of a periodic cell) is added to
the prediction, and a head predicts per-sample output scalars (e.g. an
effective energy) by attention pooling over the nodes (see ScalarHead).
Works with torch >= 1.12.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from nest.data.dataset import resolve_zero_on, zero_table
from nest.data.storage import NUM_NODE_TYPES

HAS_SDPA = hasattr(F, "scaled_dot_product_attention")

ROPE_FRAMES = ("cartesian", "body", "mixed")
SCALAR_CONDS = ("concat", "adaln", "both")
# The input features BodyRope reads (see data/dataset.py, feature_names).
BODY_FEATURES = ("wall_distance", "cos_wall_arclength", "sin_wall_arclength")
# eta = log(d + ROPE_DIST_EPS): below the first cell heights (~1e-8), so that
# every layer of the boundary layer has its own eta.
ROPE_DIST_EPS = 1e-10


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Rope(nn.Module):
    """Rotary embedding on physical coordinates. The rotation pairs are split
    between the axes; per axis, wavelengths are log-spaced between
    min_wavelength and max_wavelength."""

    def __init__(self, head_dim, min_wavelength, max_wavelength, ndim=2):
        super().__init__()
        pairs = head_dim // 2
        if head_dim % 2 or pairs < ndim:
            raise ValueError(
                "head_dim must be even and at least %d for %dD RoPE" % (2 * ndim, ndim)
            )
        freqs, axis = [], []
        for a in range(ndim):
            n = pairs // ndim + (a < pairs % ndim)
            wl = torch.logspace(
                math.log10(min_wavelength), math.log10(max_wavelength), n
            )
            freqs.append(2 * math.pi / wl)
            axis += [a] * n
        self.register_buffer("freqs", torch.cat(freqs), persistent=False)
        self.register_buffer("axis", torch.tensor(axis), persistent=False)

    def forward(self, pos):
        ang = pos.float()[..., self.axis] * self.freqs
        return ang.cos()[:, None], ang.sin()[:, None]


def harmonics(n, max_harmonic):
    """n strictly increasing integers, log-spaced from 1 to about max_harmonic."""
    m = torch.logspace(0, math.log10(max(max_harmonic, 1)), n).round().long().tolist()
    for i in range(1, n):
        m[i] = max(m[i], m[i - 1] + 1)
    return torch.tensor(m, dtype=torch.float32)


class BodyRope(nn.Module):
    """Rotary embedding in the body-fitted frame of the airfoil: theta, the
    arc length of the closest wall point as an angle (2 pi s, s in [0, 1)
    from the trailing edge), and eta = log(wall distance + ROPE_DIST_EPS).

    These are the coordinates of boundary-layer theory: relative positions
    in them mean "this far along the wall, this many times closer to it",
    much the same on every airfoil. eta spreads the near-wall cells (1e-8 to
    1e-3 thick), which Cartesian RoPE cannot tell apart, evenly over the
    log scale. Half the rotation pairs go to theta, with integer harmonics
    (log-spaced from 1 to max_harmonic) so that the encoding is exactly
    periodic around the airfoil; the other half to eta, with wavelengths
    log-spaced between eta_min_wavelength and eta_max_wavelength."""

    def __init__(self, head_dim, max_harmonic, eta_min_wavelength, eta_max_wavelength):
        super().__init__()
        pairs = head_dim // 2
        if head_dim % 2 or pairs < 2:
            raise ValueError("head_dim must be even and at least 4 for the body-fitted RoPE")
        n_theta = (pairs + 1) // 2
        wl = torch.logspace(
            math.log10(eta_min_wavelength), math.log10(eta_max_wavelength), pairs - n_theta
        )
        self.register_buffer("theta_freqs", harmonics(n_theta, max_harmonic), persistent=False)
        self.register_buffer("eta_freqs", 2 * math.pi / wl, persistent=False)

    def forward(self, dist, cos_s, sin_s):
        theta = torch.atan2(sin_s.float(), cos_s.float())[..., None]
        eta = torch.log(dist.float().clamp_min(0) + ROPE_DIST_EPS)[..., None]
        ang = torch.cat([theta * self.theta_freqs, eta * self.eta_freqs], -1)
        return ang.cos()[:, None], ang.sin()[:, None]


def apply_rope(x, cos, sin):
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


def attention(q, k, v, mask):
    if HAS_SDPA:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is not None:
        att = att.masked_fill(~mask, float("-inf"))
    return att.softmax(-1) @ v


def neighbor_attention(q, k, v, nbr, nbr_mask):
    """Attention over the K neighbour slots of each node.

    q, k, v: [B, H, N, hd]; nbr, nbr_mask: [B, N, K]. Returns [B, N, H, hd].
    """
    b, h, n, hd = q.shape
    flat = lambda t: t.transpose(1, 2).reshape(b * n, h, hd)
    idx = nbr + (torch.arange(b, device=nbr.device) * n)[:, None, None]
    k_n = flat(k)[idx]
    v_n = flat(v)[idx]
    score = torch.einsum(
        "bnhd,bnkhd->bnkh", q.transpose(1, 2), k_n
    ).float() / math.sqrt(hd)
    score = score.masked_fill(~nbr_mask[..., None], float("-inf"))
    w = score.softmax(dim=2).to(v.dtype)
    return torch.einsum("bnkh,bnkhd->bnhd", w, v_n)


class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin, mask, nbr=None, nbr_mask=None):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(x)
            .view(b, n, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        if nbr is None:
            out = attention(q, k, v, mask).transpose(1, 2)
        else:
            out = neighbor_attention(q, k, v, nbr, nbr_mask)
        return self.proj(out.reshape(b, n, d))


class Modulation(nn.Module):
    """AdaLN: from the conditioning vector c [B, cond_dim] of a sample, per
    channel shift, scale and gate of each of n sub-layers:

        h = norm(x) * (1 + scale) + shift,    x = x + (1 + gate) * f(h)

    The projection starts at zero, so that the block starts as the plain
    (unconditioned) one; the scalars then learn to rescale and shift the
    channels and to open or close the residual branches of every block."""

    def __init__(self, cond_dim, dim, n):
        super().__init__()
        self.n = n
        self.proj = nn.Linear(cond_dim, 3 * n * dim)

    def zero_(self):
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, c):
        """n tuples (shift, scale, gate), each [B, 1, dim]."""
        m = self.proj(c)[:, None, :].chunk(3 * self.n, -1)
        return [m[3 * i : 3 * i + 3] for i in range(self.n)]


def modulate(h, shift, scale):
    return h * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio, cond_dim=0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        # 2/3: same parameter count as a GELU MLP of mlp_ratio.
        hidden = int(2 * mlp_ratio * dim / 3)
        self.mlp = SwiGLU(dim, (hidden + 63) // 64 * 64)
        self.ada = Modulation(cond_dim, dim, 2) if cond_dim else None

    def forward(self, x, cos, sin, mask, nbr=None, nbr_mask=None, cond=None):
        if self.ada is None or cond is None:
            x = x + self.attn(self.norm1(x), cos, sin, mask, nbr, nbr_mask)
            return x + self.mlp(self.norm2(x))
        (s1, c1, g1), (s2, c2, g2) = self.ada(cond)
        h = modulate(self.norm1(x), s1, c1)
        x = x + (1 + g1) * self.attn(h, cos, sin, mask, nbr, nbr_mask)
        return x + (1 + g2) * self.mlp(modulate(self.norm2(x), s2, c2))


class SliceAttention(nn.Module):
    """Transolver's physics attention (Wu et al., ICML 2024): global
    interactions in O(N * n_slices).

    Per head, each node is softly assigned to n_slices slices (softmax of a
    projection of its token, divided by a learned temperature). A slice token
    is the assignment-weighted mean of the nodes' values; the slice tokens
    attend to each other; each node gets back the assignment-weighted sum of
    the updated slice tokens. mask [B, N] (True on real nodes) keeps padding
    nodes out of the slice tokens. Sums over nodes run in float32.
    """

    def __init__(self, dim, n_heads, n_slices):
        super().__init__()
        if n_slices < 1:
            raise ValueError("n_slices must be >= 1")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_slices = n_slices
        self.to_x = nn.Linear(dim, dim, bias=False)  # what decides the slices
        self.to_v = nn.Linear(dim, dim, bias=False)  # what the slices carry
        self.to_slice = nn.Linear(self.head_dim, n_slices)
        # Per head; 1D so that make_optimizer does not decay it.
        self.log_temperature = nn.Parameter(torch.full((n_heads,), math.log(0.5)))
        self.qkv = nn.Linear(self.head_dim, 3 * self.head_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def slice_weights(self, x, mask=None):
        """[B, H, N, M] assignment of each node to the slices (sums to 1 over
        M on real nodes, 0 on padding nodes)."""
        b, n, _ = x.shape
        xh = self.to_x(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        temperature = self.log_temperature.exp().clamp_min(1e-2)[None, :, None, None]
        w = (self.to_slice(xh).float() / temperature).softmax(-1)
        if mask is not None:
            w = w * mask[:, None, :, None]
        return w

    def forward(self, x, mask=None):
        b, n, d = x.shape
        w = self.slice_weights(x, mask)  # [B, H, N, M] float32
        v = self.to_v(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        tokens = torch.einsum("bhnm,bhnd->bhmd", w, v.float())
        tokens = tokens / (w.sum(2)[..., None] + 1e-5)  # [B, H, M, hd]
        tokens = tokens.to(x.dtype)
        q, k, val = self.qkv(tokens).chunk(3, -1)
        tokens = attention(self.q_norm(q), self.k_norm(k), val, None)
        out = torch.einsum("bhnm,bhmd->bhnd", w, tokens.float()).to(x.dtype)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SliceBlock(nn.Module):
    """Pre-norm block with slice attention instead of the mesh attention."""

    def __init__(self, dim, n_heads, mlp_ratio, n_slices, cond_dim=0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SliceAttention(dim, n_heads, n_slices)
        self.norm2 = RMSNorm(dim)
        hidden = int(2 * mlp_ratio * dim / 3)
        self.mlp = SwiGLU(dim, (hidden + 63) // 64 * 64)
        self.ada = Modulation(cond_dim, dim, 2) if cond_dim else None

    def forward(self, x, mask=None, cond=None):
        if self.ada is None or cond is None:
            x = x + self.attn(self.norm1(x), mask)
            return x + self.mlp(self.norm2(x))
        (s1, c1, g1), (s2, c2, g2) = self.ada(cond)
        x = x + (1 + g1) * self.attn(modulate(self.norm1(x), s1, c1), mask)
        return x + (1 + g2) * self.mlp(modulate(self.norm2(x), s2, c2))


class ScalarHead(nn.Module):
    """Per-sample output scalars from the node tokens h [B, N, dim]: per
    node and scalar, a value and a pooling logit; each scalar is the
    softmax(logit)-weighted sum of the values over the real nodes, so that
    the network can learn a weighting by, e.g., the area of each node (an
    integral over the domain). The last layer starts at zero: uniform
    weights, zero values (the training mean once denormalized)."""

    def __init__(self, dim, n):
        super().__init__()
        self.n = n
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 2 * n))

    def forward(self, h, mask=None):
        value, logit = self.mlp(h).float().chunk(2, -1)  # [B, N, n] each
        if mask is not None:
            logit = logit.masked_fill(~mask[..., None], float("-inf"))
        return (logit.softmax(1) * value).sum(1)  # [B, n]


class MeshTransformer(nn.Module):
    """Predicts the normalized target fields [B, N, C] of each node.

    targets: [[name, components], ...], the channels of the output.
    geometry: names of the per-node input features (forward's geometry
    [B, N, G]).
    scalars: names of the per-sample input scalars (forward's scalars
    [B, S]); normalized, they condition the network as scalar_cond says:
    "concat": given to every node with its features (encoder input);
    "adaln": an MLP maps them to a conditioning vector that modulates every
    block (and the final norm) with AdaLN (see Modulation); "both".
    The field_*, pos_*, geom_* and scalar_* buffers hold the normalization
    statistics (set_stats).
    num_node_types: width of the node type one-hot (LEGACY_NUM_NODE_TYPES
    for models trained before the mechanics node types).
    global_every: insert a SliceBlock (global, Transolver) after every
    global_every of the depth local blocks (0: local blocks only). E.g.
    depth=6, global_every=2: L L G L L G L L G.
    zero_on: {field: [node types]} where the field is zero by construction
    (e.g. the velocity on a no-slip wall): the output is set to the
    normalized value of 0 there, and denormalize(out, node_type) gives
    exactly 0.
    rope_frame: the coordinates of the rotary embedding in the local
    blocks: "cartesian" (x, y), "body" (BodyRope: arc length along the wall
    and log wall distance; needs the geometry features BODY_FEATURES), or
    "mixed": the first n_heads // 2 heads Cartesian, the others body-fitted.
    rope_max_harmonic, rope_logdist_*_wavelength: BodyRope's frequencies.
    baseline_fields: 1-component targets with a known part (the sample's
    baseline, given to denormalize): the network predicts the rest, and
    field_* are the statistics of target - baseline.
    head_scalars: names of per-sample output scalars predicted by a
    ScalarHead (forward(..., with_head=True)); head_* hold their
    normalization statistics.
    """

    def __init__(
        self,
        dim=256,
        depth=8,
        n_heads=8,
        mlp_ratio=4.0,
        rope_min_wavelength=0.005,
        rope_max_wavelength=4.0,
        attention="mesh",
        grad_checkpoint=False,
        ndim=2,
        targets=None,
        geometry=(),
        global_every=0,
        n_slices=64,
        zero_on=None,
        rope_frame="cartesian",
        rope_max_harmonic=128,
        rope_logdist_min_wavelength=0.25,
        rope_logdist_max_wavelength=32.0,
        scalars=(),
        num_node_types=NUM_NODE_TYPES,
        scalar_cond="concat",
        baseline_fields=(),
        head_scalars=(),
    ):
        super().__init__()
        if global_every < 0:
            raise ValueError("global_every must be >= 0")
        if attention not in ("mesh", "full"):
            raise ValueError("attention must be 'mesh' or 'full'")
        if ndim not in (2, 3):
            raise ValueError("ndim must be 2 or 3")
        if not targets:
            raise ValueError("targets must be [[name, components >= 1], ...]")
        targets = [[str(name), int(k)] for name, k in targets]
        if any(k < 1 for _, k in targets):
            raise ValueError("targets must be [[name, components >= 1], ...]")
        geometry = [str(g) for g in geometry]
        scalars = [str(n) for n in scalars]
        if scalar_cond not in SCALAR_CONDS:
            raise ValueError("scalar_cond must be one of %s" % ", ".join(SCALAR_CONDS))
        if scalar_cond != "concat" and not scalars:
            raise ValueError("scalar_cond=%r needs input scalars" % scalar_cond)
        if not 1 <= num_node_types <= NUM_NODE_TYPES:
            raise ValueError("num_node_types must be in [1, %d]" % NUM_NODE_TYPES)
        zero_on = resolve_zero_on(zero_on, targets)
        bad = [t for types in zero_on.values() for t in types if t >= num_node_types]
        if bad:
            raise ValueError("zero_on: node type %d >= num_node_types" % bad[0])
        baseline_fields = [str(n) for n in baseline_fields]
        k_of = dict(targets)
        for n in baseline_fields:
            if k_of.get(n) != 1:
                raise ValueError("baseline_fields: %r is not a 1-component target" % n)
            if n in zero_on:
                raise ValueError("baseline_fields: %r cannot also be in zero_on" % n)
        head_scalars = [str(n) for n in head_scalars]
        clash = sorted(set(head_scalars) & set(scalars))
        if clash:
            raise ValueError("head_scalars %s are also input scalars" % ", ".join(clash))
        if rope_frame not in ROPE_FRAMES:
            raise ValueError("rope_frame must be one of %s" % ", ".join(ROPE_FRAMES))
        if rope_frame != "cartesian":
            missing = [f for f in BODY_FEATURES if f not in geometry]
            if missing:
                raise ValueError(
                    "rope_frame=%r needs the geometry features %s (missing: %s); "
                    "convert the data again to add the wall arc length"
                    % (rope_frame, ", ".join(BODY_FEATURES), ", ".join(missing))
                )
            if ndim != 2:
                raise ValueError("the body-fitted RoPE is for 2D meshes")
        if rope_frame == "mixed" and n_heads < 2:
            raise ValueError("rope_frame='mixed' needs n_heads >= 2")
        self.config = dict(
            dim=dim,
            depth=depth,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            rope_min_wavelength=rope_min_wavelength,
            rope_max_wavelength=rope_max_wavelength,
            attention=attention,
            ndim=ndim,
            targets=targets,
            geometry=geometry,
            global_every=global_every,
            n_slices=n_slices,
            zero_on=zero_on,
            rope_frame=rope_frame,
            rope_max_harmonic=rope_max_harmonic,
            rope_logdist_min_wavelength=rope_logdist_min_wavelength,
            rope_logdist_max_wavelength=rope_logdist_max_wavelength,
            scalars=scalars,
            num_node_types=num_node_types,
            scalar_cond=scalar_cond,
            baseline_fields=baseline_fields,
            head_scalars=head_scalars,
        )
        self.scalar_cond = scalar_cond
        self.concat_scalars = bool(scalars) and scalar_cond in ("concat", "both")
        cond_dim = dim if scalars and scalar_cond in ("adaln", "both") else 0
        self.zero_on = zero_on
        self.scalars = scalars
        self.baseline_fields = baseline_fields
        self.head_scalars = head_scalars
        self.num_node_types = num_node_types
        self.ndim = ndim
        self.targets = targets
        self.geometry = geometry
        self.channels = sum(k for _, k in targets)
        self.mesh = attention == "mesh"
        self.grad_checkpoint = grad_checkpoint

        in_dim = num_node_types + ndim + len(geometry)
        in_dim += len(scalars) if self.concat_scalars else 0
        # The conditioning vector of the AdaLN modulations, once per sample.
        self.cond = None
        if cond_dim:
            self.cond = nn.Sequential(
                nn.Linear(len(scalars), dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU()
            )
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.rope_frame = rope_frame
        self.n_heads = n_heads
        self.rope = Rope(dim // n_heads, rope_min_wavelength, rope_max_wavelength, ndim)
        self.body_rope = None
        if rope_frame != "cartesian":
            self.body_rope = BodyRope(dim // n_heads, rope_max_harmonic,
                                      rope_logdist_min_wavelength, rope_logdist_max_wavelength)
            self.body_index = [geometry.index(f) for f in BODY_FEATURES]
        blocks = []
        for i in range(depth):
            blocks.append(Block(dim, n_heads, mlp_ratio, cond_dim))
            if global_every and (i + 1) % global_every == 0:
                blocks.append(SliceBlock(dim, n_heads, mlp_ratio, n_slices, cond_dim))
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(dim)
        # Final norm: shift and scale only (the gate of its sub-layer is unused).
        self.final_ada = Modulation(cond_dim, dim, 1) if cond_dim else None
        self.decoder = nn.Linear(dim, self.channels)
        self.head = ScalarHead(dim, len(head_scalars)) if head_scalars else None

        for name, n in (
            ("field", self.channels), ("pos", ndim), ("geom", len(geometry)),
            ("scalar", len(scalars)), ("head", len(head_scalars)),
        ):  # fmt: skip
            self.register_buffer(name + "_mean", torch.zeros(n))
            self.register_buffer(name + "_std", torch.ones(n))
        # Rebuilt from the config, not saved.
        table = torch.from_numpy(zero_table(zero_on, targets, num_node_types))
        self.register_buffer("zero_table", table, persistent=False)

        self.apply(self._init)
        for blk in self.blocks:
            for lin in (blk.attn.proj, blk.mlp.w_down):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * len(self.blocks)))
        # AdaLN starts as the plain network (zero modulation).
        for m in self.modules():
            if isinstance(m, Modulation):
                m.zero_()
        # Zero output: an untrained model predicts the training mean.
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)
        if self.head is not None:
            nn.init.zeros_(self.head.mlp[-1].weight)
            nn.init.zeros_(self.head.mlp[-1].bias)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def set_stats(self, stats):
        for k, v in stats.items():
            if hasattr(self, k):
                getattr(self, k).copy_(v)

    def features(self, pos, node_type, geometry=None, scalars=None):
        # F.one_hot validates its input on the GPU, which forces a sync.
        types = torch.arange(self.num_node_types, device=node_type.device)
        feats = [
            (node_type[..., None] == types).to(pos.dtype),
            (pos - self.pos_mean) / self.pos_std,
        ]
        if self.geometry:
            if geometry is None or geometry.shape[-1] != len(self.geometry):
                raise ValueError(
                    "the model needs geometry [B, N, %d] (%s)"
                    % (len(self.geometry), ", ".join(self.geometry))
                )
            feats.append((geometry.to(pos.dtype) - self.geom_mean) / self.geom_std)
        if self.concat_scalars:
            s = self.normalized_scalars(scalars).to(pos.dtype)
            feats.append(s[:, None, :].expand(-1, pos.shape[1], -1))
        return torch.cat(feats, -1)

    def normalized_scalars(self, scalars):
        if scalars is None or scalars.shape[-1] != len(self.scalars):
            raise ValueError(
                "the model needs scalars [B, %d] (%s)"
                % (len(self.scalars), ", ".join(self.scalars))
            )
        return (scalars.float() - self.scalar_mean) / self.scalar_std

    def forward(
        self, pos, node_type, geometry=None, mask=None, nbr=None, nbr_mask=None,
        scalars=None, with_head=False,
    ):  # fmt: skip
        """Normalized fields [B, N, C] (minus the baseline, if any). mask
        [B, N]: real (not padding) nodes, used by the full attention, the
        slice blocks and the scalar head; nbr / nbr_mask: neighbour table,
        needed by the mesh attention; scalars [B, S]: the per-sample input
        scalars, if the model has some. with_head: also the normalized head
        scalars [B, H] (a tuple)."""
        x = self.encoder(self.features(pos, node_type, geometry, scalars))
        cond = None
        if self.cond is not None:
            cond = self.cond(self.normalized_scalars(scalars).to(x.dtype))
        cos, sin = self.rotary(pos, geometry)
        attn_mask = None
        if self.mesh:
            if nbr is None:
                raise ValueError("attention='mesh' needs the neighbour table")
        else:
            nbr = nbr_mask = None
            if mask is not None:
                attn_mask = mask[:, None, None, :]
        for blk in self.blocks:
            if isinstance(blk, SliceBlock):
                args = (x, mask, cond)
            else:
                args = (x, cos, sin, attn_mask, nbr, nbr_mask, cond)
            if self.grad_checkpoint and self.training:
                x = cp.checkpoint(blk, *args, use_reentrant=False)
            else:
                x = blk(*args)
        h = self.norm(x)
        if self.final_ada is not None:
            (shift, scale, _), = self.final_ada(cond)
            h = modulate(h, shift, scale)
        out = self.decoder(h).float()
        if self.zero_on:
            zero = -self.field_mean / self.field_std  # normalized value of 0
            out = torch.where(self.zero_table[node_type], zero, out)
        if not with_head:
            return out
        if self.head is None:
            raise ValueError("the model has no head scalars")
        return out, self.head(h, mask)

    def rotary(self, pos, geometry=None):
        """cos, sin [B, 1 or n_heads, N, head_dim // 2] of the rope_frame."""
        if self.body_rope is None:
            return self.rope(pos)
        body = self.body_rope(*(geometry[..., i] for i in self.body_index))
        if self.rope_frame == "body":
            return body
        cart = self.rope(pos)
        h = self.n_heads // 2
        b, _, n, p = cart[0].shape
        return tuple(
            torch.cat([c.expand(b, h, n, p), y.expand(b, self.n_heads - h, n, p)], 1)
            for c, y in zip(cart, body)
        )

    def denormalize(self, out, node_type=None, baseline=None):
        """Physical units; with node_type, exact zeros where zero_on says;
        plus the baseline [..., C] (required if the model has
        baseline_fields)."""
        out = out * self.field_std + self.field_mean
        if self.baseline_fields:
            if baseline is None or baseline.shape[-1] != self.channels:
                raise ValueError(
                    "the model needs the baseline [..., %d] of %s"
                    % (self.channels, ", ".join(self.baseline_fields))
                )
            out = out + baseline.to(out.dtype)
        if node_type is not None and self.zero_on:
            out = out.masked_fill(self.zero_table[node_type], 0.0)
        return out

    def denormalize_head(self, head):
        """Head scalars [B, H] in physical units."""
        return head.double() * self.head_std.double() + self.head_mean.double()

    @torch.no_grad()
    def predict(
        self, pos, node_type, geometry=None, mask=None, nbr=None, nbr_mask=None,
        scalars=None, baseline=None,
    ):  # fmt: skip
        """The fields [B, N, C] in physical units."""
        out = self.forward(pos, node_type, geometry, mask, nbr, nbr_mask, scalars)
        return self.denormalize(out, node_type, baseline)
