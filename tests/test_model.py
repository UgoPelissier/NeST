"""The mesh transformer: blocks, attention, and the model on synthetic samples."""

import math

import pytest
import torch

from nest.data.dataset import NUM_NODE_TYPES, SteadyDataset, collate
from nest.model import transformer as T
from nest.model.transformer import (
    MeshTransformer,
    RMSNorm,
    Rope,
    apply_rope,
    attention,
    neighbor_attention,
)


def full_table(b, n):
    """Neighbour table in which every node attends to every node."""
    nbr = torch.arange(n).repeat(b, n, 1)
    return nbr, torch.ones(b, n, n, dtype=torch.bool)


def randomize(model):
    """Random weights everywhere (the decoder starts at zero, which hides bugs)."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


def model_for(ds, **kw):
    return MeshTransformer(
        ndim=ds.ndim, targets=ds.targets, geometry=ds.feature_names, **kw
    )


def inputs(batch):
    keys = ("pos", "node_type", "geometry", "mask", "nbr", "nbr_mask")
    return [batch[k] for k in keys]


def test_rmsnorm():
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    x = torch.randn(3, 5, 8) * 10
    y = norm(x)
    rms = y.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.full_like(rms, 2.0), rtol=1e-4, atol=1e-4)
    assert norm(x.to(torch.bfloat16)).dtype == torch.bfloat16


@pytest.mark.parametrize("head_dim, ndim", [(7, 2), (2, 2), (4, 3)])
def test_rope_invalid_head_dim(head_dim, ndim):
    with pytest.raises(ValueError, match="head_dim must be even"):
        Rope(head_dim, 0.01, 1.0, ndim)


@pytest.mark.parametrize(
    "head_dim, ndim, counts",
    [(16, 2, [4, 4]), (16, 3, [3, 3, 2]), (12, 3, [2, 2, 2]), (6, 2, [2, 1])],
)
def test_rope_splits_pairs_between_axes(head_dim, ndim, counts):
    rope = Rope(head_dim, 0.01, 1.0, ndim)
    assert rope.axis.tolist() == sum(([a] * n for a, n in enumerate(counts)), [])
    # Each axis gets its own log-spaced range from the shortest to the longest wavelength.
    for a, n in enumerate(counts):
        wl = 2 * math.pi / rope.freqs[rope.axis == a]
        torch.testing.assert_close(wl[0], torch.tensor(0.01), rtol=1e-5, atol=0)
        if n > 1:
            torch.testing.assert_close(wl[-1], torch.tensor(1.0), rtol=1e-5, atol=0)


def test_rope_2d_is_unchanged():
    """The 2D embedding is the one from before 3D support: x pairs, then y pairs."""
    rope = Rope(16, 0.005, 4.0)
    freqs = 2 * math.pi / torch.logspace(math.log10(0.005), math.log10(4.0), 4)
    pos = torch.rand(2, 5, 2)
    ang = torch.cat([pos[..., :1] * freqs, pos[..., 1:2] * freqs], -1)
    cos, sin = rope(pos)
    torch.testing.assert_close(cos, ang.cos()[:, None])
    torch.testing.assert_close(sin, ang.sin()[:, None])


def test_rope_scores_depend_only_on_relative_position():
    rope = Rope(16, 0.05, 4.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    pq, pk = torch.tensor([[[0.3, 0.1]]]), torch.tensor([[[0.9, 0.35]]])

    def score(shift):
        cq, sq = rope(pq + shift)
        ck, sk = rope(pk + shift)
        return (apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum()

    s0 = score(torch.zeros(2))
    for shift in ([0.7, -0.2], [-1.3, 0.05]):
        torch.testing.assert_close(score(torch.tensor(shift)), s0, rtol=1e-4, atol=1e-5)
    # ...and it does depend on the relative position.
    cq, sq = rope(pq)
    ck, sk = rope(pk + 0.1)
    assert not torch.allclose((apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum(), s0)


def test_rope_preserves_norm():
    rope = Rope(16, 0.05, 4.0)
    x = torch.randn(2, 3, 10, 16)
    cos, sin = rope(torch.rand(2, 10, 2))
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_neighbor_attention_with_full_table_equals_full_attention():
    b, h, n, hd = 2, 3, 7, 8
    q, k, v = (torch.randn(b, h, n, hd) for _ in range(3))
    nbr, nbr_mask = full_table(b, n)
    out = neighbor_attention(q, k, v, nbr, nbr_mask)
    ref = attention(q, k, v, None).transpose(1, 2)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_neighbor_attention_masked_slots_are_ignored():
    b, h, n, hd = 1, 2, 5, 4
    q, k, v = (torch.randn(b, h, n, hd) for _ in range(3))
    nbr = torch.tensor([[[0, 1, 2]] * n])
    out = neighbor_attention(q, k, v, nbr, torch.tensor([[[True, True, False]] * n]))
    # Same result when the masked slot points somewhere else entirely.
    nbr2 = nbr.clone()
    nbr2[..., 2] = 4
    out2 = neighbor_attention(q, k, v, nbr2, torch.tensor([[[True, True, False]] * n]))
    torch.testing.assert_close(out, out2)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("has_sdpa", [True, False])
def test_full_attention_key_mask(monkeypatch, has_sdpa):
    """Fused and fallback paths agree, and masked keys have no influence."""
    if has_sdpa and not T.HAS_SDPA:
        pytest.skip("torch without scaled_dot_product_attention")
    monkeypatch.setattr(T, "HAS_SDPA", has_sdpa)
    q, k, v = (torch.randn(1, 2, 6, 8) for _ in range(3))
    mask = torch.tensor([True] * 4 + [False] * 2)[None, None, None, :]
    out = attention(q, k, v, mask)
    ref = attention(q[..., :4, :], k[..., :4, :], v[..., :4, :], None)
    torch.testing.assert_close(out[..., :4, :], ref, rtol=1e-5, atol=1e-5)
    k2, v2 = k.clone(), v.clone()
    k2[..., 4:, :] = 100.0
    v2[..., 4:, :] = -100.0
    torch.testing.assert_close(attention(q, k2, v2, mask), out, rtol=1e-5, atol=1e-5)


def test_invalid_config():
    with pytest.raises(ValueError, match="attention must be"):
        MeshTransformer(targets=[["p", 1]], attention="local")
    with pytest.raises(ValueError, match="ndim must be"):
        MeshTransformer(targets=[["p", 1]], ndim=4)
    for targets in (None, [], [["p", 0]]):
        with pytest.raises(ValueError, match="targets must be"):
            MeshTransformer(targets=targets)


def test_mesh_attention_requires_neighbor_table(data_root, small_model_kwargs):
    ds = SteadyDataset(data_root)
    b = collate([ds[0]])
    model = model_for(ds, **small_model_kwargs)
    with pytest.raises(ValueError, match="neighbour table"):
        model(b["pos"], b["node_type"], b["geometry"])


def test_model_needs_its_geometry_features(data_root, small_model_kwargs):
    ds = SteadyDataset(data_root)
    b = collate([ds[0]])
    model = model_for(ds, **small_model_kwargs)
    with pytest.raises(ValueError, match="needs geometry"):
        model(b["pos"], b["node_type"], None, b["mask"], b["nbr"], b["nbr_mask"])
    with pytest.raises(ValueError, match="needs geometry"):
        model(b["pos"], b["node_type"], b["geometry"][..., :2], b["mask"], b["nbr"], b["nbr_mask"])


@pytest.mark.parametrize("attn", ["mesh", "full"])
def test_forward_shape_and_zero_init(data_root, small_model_kwargs, attn):
    ds = SteadyDataset(data_root)
    b = collate([ds[0], ds[1]])
    model = model_for(ds, attention=attn, **small_model_kwargs)
    model.set_stats({"field_mean": torch.tensor([1.0, 2.0, 3.0])})
    out = model(*inputs(b))
    assert out.shape == (2, 35, ds.channels) and out.dtype == torch.float32
    # Zero-initialized decoder: the untrained model predicts the mean.
    assert (out == 0).all()
    pred = model.predict(*inputs(b))
    torch.testing.assert_close(pred, torch.tensor([1.0, 2.0, 3.0]).expand_as(pred))


def test_predict_denormalizes(data_root, small_model_kwargs):
    ds = SteadyDataset(data_root)
    b = collate([ds[0]])
    model = randomize(model_for(ds, **small_model_kwargs))
    model.set_stats({"field_mean": torch.tensor([0.1, -0.2, 0.3]),
                     "field_std": torch.tensor([2.0, 3.0, 4.0])})  # fmt: skip
    out = model(*inputs(b))
    expected = out * torch.tensor([2.0, 3.0, 4.0]) + torch.tensor([0.1, -0.2, 0.3])
    torch.testing.assert_close(model.predict(*inputs(b)), expected)


def test_parameter_count():
    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    assert n(MeshTransformer(depth=8, targets=[["p", 4]])) == pytest.approx(6.5, abs=0.3)


def test_mesh_with_full_table_equals_full_attention(sample_dir, small_model_kwargs):
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    mesh = randomize(model_for(ds, attention="mesh", **small_model_kwargs))
    full = model_for(ds, attention="full", **small_model_kwargs)
    full.load_state_dict(mesh.state_dict())
    b["nbr"], b["nbr_mask"] = full_table(1, b["pos"].shape[1])
    torch.testing.assert_close(mesh(*inputs(b)), full(*inputs(b)), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("depth", [1, 2])
def test_mesh_attention_receptive_field_is_depth_hops(sample_dir, depth):
    """With mesh attention, a perturbation travels exactly one mesh hop per block."""
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    model = randomize(model_for(ds, dim=32, depth=depth, n_heads=2))
    out = model(*inputs(b))
    j = 9  # an interior node of the 6 x 4 grid
    b2 = dict(b)
    b2["geometry"] = b["geometry"].clone()
    b2["geometry"][0, j] += 1.0
    changed = (model(*inputs(b2)) - out).abs().amax(-1)[0] > 1e-6

    nbr, nbr_mask = b["nbr"][0], b["nbr_mask"][0]
    reach = torch.zeros(len(nbr), dtype=torch.bool)
    reach[j] = True
    for _ in range(depth):  # nodes whose neighbour slots include a reached node
        reach = (reach[nbr] & nbr_mask).any(-1)
    assert torch.equal(changed, reach)
    assert reach.sum() < len(reach)  # meaningful: not every node is reached


@pytest.mark.parametrize("attn", ["mesh", "full"])
def test_padding_does_not_change_predictions(data_root, small_model_kwargs, attn):
    ds = SteadyDataset(data_root)
    small, large = ds[0], ds[1]
    model = randomize(model_for(ds, attention=attn, **small_model_kwargs)).eval()
    padded = model(*inputs(collate([small, large])))
    alone_small = model(*inputs(collate([small])))
    alone_large = model(*inputs(collate([large])))
    n = len(small["pos"])
    torch.testing.assert_close(padded[0, :n], alone_small[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(padded[1], alone_large[0], rtol=1e-4, atol=1e-4)


def test_set_stats_ignores_unknown_keys_and_is_saved():
    model = MeshTransformer(dim=32, depth=1, n_heads=2, targets=[["v", 2]])
    model.set_stats({"field_mean": torch.tensor([1.0, 2.0]), "unrelated": torch.ones(2)})
    assert model.field_mean.tolist() == [1.0, 2.0]
    assert "field_mean" in model.state_dict()


def test_config_round_trip(data_root, small_model_kwargs):
    ds = SteadyDataset(data_root)
    model = randomize(model_for(ds, **small_model_kwargs))
    copy = MeshTransformer(**model.config)
    copy.load_state_dict(model.state_dict())
    b = collate([ds[0]])
    torch.testing.assert_close(copy(*inputs(b)), model(*inputs(b)))


def test_gradient_checkpointing_matches(sample_dir, small_model_kwargs):
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    ref = randomize(model_for(ds, **small_model_kwargs)).train()
    ckp = model_for(ds, grad_checkpoint=True, **small_model_kwargs).train()
    ckp.load_state_dict(ref.state_dict())
    out_ref, out_ckp = ref(*inputs(b)), ckp(*inputs(b))
    torch.testing.assert_close(out_ckp, out_ref)
    out_ref.square().sum().backward()
    out_ckp.square().sum().backward()
    for (name, p1), p2 in zip(ref.named_parameters(), ckp.parameters()):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_encoder_input_width():
    model = MeshTransformer(dim=32, depth=1, n_heads=2, targets=[["p", 1]], geometry=["a", "b"])
    assert model.encoder[0].in_features == NUM_NODE_TYPES + 2 + 2
    m3 = MeshTransformer(dim=32, depth=1, n_heads=2, targets=[["p", 1]], ndim=3)
    assert m3.encoder[0].in_features == NUM_NODE_TYPES + 3


@pytest.mark.parametrize("attn", ["mesh", "full"])
def test_3d_forward(data_root_3d, small_model_kwargs, attn):
    ds = SteadyDataset(data_root_3d)
    b = collate([ds[0], ds[1]])
    model = randomize(model_for(ds, attention=attn, **small_model_kwargs))
    out = model(*inputs(b))
    assert out.shape == b["target"].shape and torch.isfinite(out).all()


@pytest.mark.skipif(not hasattr(torch, "autocast"), reason="torch.autocast missing")
def test_bf16_autocast_on_cpu(sample_dir, small_model_kwargs):
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    model = randomize(model_for(ds, **small_model_kwargs))
    ref = model(*inputs(b))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(*inputs(b))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    # bf16 has ~3 significant digits; check agreement relative to the output scale.
    assert (out - ref).abs().max() <= 0.1 * ref.abs().max()


# ------------------------------------------------------- global slice blocks


def test_block_layout():
    kinds = lambda m: "".join("G" if isinstance(b, T.SliceBlock) else "L" for b in m.blocks)
    assert kinds(MeshTransformer(depth=6, global_every=2, targets=[["p", 1]])) == "LLGLLGLLG"
    assert kinds(MeshTransformer(depth=3, global_every=0, targets=[["p", 1]])) == "LLL"
    assert kinds(MeshTransformer(depth=5, global_every=2, targets=[["p", 1]])) == "LLGLLGL"
    with pytest.raises(ValueError, match="global_every"):
        MeshTransformer(global_every=-1, targets=[["p", 1]])
    with pytest.raises(ValueError, match="n_slices"):
        MeshTransformer(global_every=1, n_slices=0, targets=[["p", 1]])


def test_slice_weights_are_a_partition_on_real_nodes():
    attn = randomize(T.SliceAttention(16, 2, 5))
    x = torch.randn(2, 7, 16)
    mask = torch.tensor([[True] * 7, [True] * 4 + [False] * 3])
    w = attn.slice_weights(x, mask)
    assert w.shape == (2, 2, 7, 5) and w.dtype == torch.float32
    torch.testing.assert_close(w[0].sum(-1), torch.ones(2, 7))
    torch.testing.assert_close(w[1, :, :4].sum(-1), torch.ones(2, 4))
    assert (w[1, :, 4:] == 0).all()


def test_slice_attention_ignores_padding_values():
    attn = randomize(T.SliceAttention(16, 2, 5))
    x = torch.randn(1, 7, 16)
    mask = torch.tensor([[True] * 4 + [False] * 3])
    y = x.clone()
    y[0, 4:] = 100.0  # garbage in the padding
    torch.testing.assert_close(attn(x, mask)[0, :4], attn(y, mask)[0, :4])
    torch.testing.assert_close(attn(x, mask)[0, :4], attn(x[:, :4])[0])


def test_slice_attention_is_permutation_equivariant():
    attn = randomize(T.SliceAttention(16, 2, 5))
    x = torch.randn(1, 9, 16)
    perm = torch.randperm(9)
    torch.testing.assert_close(attn(x)[:, perm], attn(x[:, perm]), rtol=1e-5, atol=1e-5)


def test_temperature_is_not_weight_decayed():
    from nest.training import train
    import argparse

    m = MeshTransformer(dim=32, depth=1, n_heads=2, global_every=1, targets=[["p", 1]])
    args = argparse.Namespace(lr=1e-3, weight_decay=0.05)
    decay, no_decay = train.make_optimizer(m, args).param_groups
    temps = [b.attn.log_temperature for b in m.blocks if isinstance(b, T.SliceBlock)]
    assert all(any(t is p for p in no_decay["params"]) for t in temps)


def test_one_global_block_reaches_every_node(sample_dir):
    """Unlike the mesh attention (one hop per block), a slice block lets a
    perturbation of one node change every node."""
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    model = randomize(model_for(ds, dim=32, depth=1, n_heads=2, global_every=1, n_slices=4))
    out = model(*inputs(b))
    b2 = dict(b)
    b2["geometry"] = b["geometry"].clone()
    b2["geometry"][0, 9] += 1.0
    changed = (model(*inputs(b2)) - out).abs().amax(-1)[0] > 1e-6
    assert changed.all()


@pytest.mark.parametrize("attn", ["mesh", "full"])
def test_padding_does_not_change_hybrid_predictions(data_root, small_model_kwargs, attn):
    ds = SteadyDataset(data_root)
    small, large = ds[0], ds[1]
    model = randomize(
        model_for(ds, attention=attn, global_every=1, n_slices=4, **small_model_kwargs)
    ).eval()
    padded = model(*inputs(collate([small, large])))
    alone_small = model(*inputs(collate([small])))
    n = len(small["pos"])
    torch.testing.assert_close(padded[0, :n], alone_small[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(padded[1], model(*inputs(collate([large])))[0], rtol=1e-4, atol=1e-4)


def test_hybrid_config_round_trip_and_checkpointing(data_root, small_model_kwargs):
    ds = SteadyDataset(data_root)
    ref = randomize(model_for(ds, global_every=1, n_slices=4, **small_model_kwargs)).train()
    assert ref.config["global_every"] == 1 and ref.config["n_slices"] == 4
    ckp = MeshTransformer(**{**ref.config}, grad_checkpoint=True).train()
    ckp.load_state_dict(ref.state_dict())
    b = collate([ds[0], ds[1]])
    out_ref, out_ckp = ref(*inputs(b)), ckp(*inputs(b))
    torch.testing.assert_close(out_ckp, out_ref)
    out_ref.square().sum().backward()
    out_ckp.square().sum().backward()
    for (name, p1), p2 in zip(ref.named_parameters(), ckp.parameters()):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_hybrid_bf16_autocast_on_cpu(sample_dir, small_model_kwargs):
    ds = SteadyDataset(sample_dir)
    b = collate([ds[0]])
    model = randomize(model_for(ds, global_every=1, n_slices=4, **small_model_kwargs))
    ref = model(*inputs(b))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(*inputs(b))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert (out - ref).abs().max() <= 0.1 * ref.abs().max()
