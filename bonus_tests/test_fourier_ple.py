import torch

from fourier_ple import FourierPLEPack
from train_tabpack import make_pack_configs


def test_fourier_uses_ple_hyperparameters():
    x = torch.randn(256, 4, generator=torch.Generator().manual_seed(7))
    _, reference = make_pack_configs(x, "ple", 64, 0)
    shared, fourier = make_pack_configs(x, "fourier", 64, 0)
    assert shared["type"] is FourierPLEPack
    # Includes the optimizer, MLP settings, widths, and all per-member edges.
    torch.testing.assert_close(fourier, reference, rtol=0, atol=0)


def test_fourier_selection_mask_and_removal():
    torch.manual_seed(4)
    edges = [torch.tensor([-2.0, 0.0, 1.0])] * 3
    layer = FourierPLEPack(
        3, [4, 6, 5], pack_size=3, bin_edges=[edges] * 3, max_bins=2
    ).eval()
    with torch.no_grad():
        layer.encoding_weight.normal_()
        layer.amp.normal_()
    x = torch.randn(3, 5, 3, requires_grad=True)
    full = layer(x)
    assert full.shape == (3, 5, 3, 6)
    assert full[0, :, :, 4:].count_nonzero() == 0
    full.square().mean().backward()
    assert x.grad.isfinite().all()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in layer.parameters()
    )
    ids = torch.tensor([2, 0, 2])
    torch.testing.assert_close(layer(x[ids], ids), full[ids])
    layer.remove(pack_idx=torch.tensor([1]))
    keep = torch.tensor([0, 2])
    torch.testing.assert_close(layer(x[keep]), full[keep])


def test_each_feature_is_independent():
    torch.manual_seed(7)
    edges = [torch.tensor([-2.0, 0.0, 1.0])] * 4
    layer = FourierPLEPack(4, 8, pack_size=2, bin_edges=[edges] * 2, max_bins=2).eval()
    with torch.no_grad():
        layer.encoding_weight.normal_()
        layer.amp.normal_()
    x = torch.randn(2, 6, 4)
    baseline = layer(x)
    for i in range(4):
        changed = torch.randn_like(x)
        changed[..., i] = x[..., i]
        torch.testing.assert_close(layer(changed)[:, :, i], baseline[:, :, i])
