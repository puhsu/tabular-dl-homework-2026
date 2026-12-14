import torch

from paired_ple import PairedPLEPack
from train_tabpack import make_pack_configs


def test_paired_uses_ple_hyperparameters():
    x = torch.randn(256, 4, generator=torch.Generator().manual_seed(7))
    x[:, 2] = -x[:, 0]
    _, reference = make_pack_configs(x, "ple", 64, 0)
    shared, paired = make_pack_configs(x, "paired", 64, 0)
    assert shared["type"] is PairedPLEPack
    assert set(shared["pair"]) == {0, 2}
    # Includes the optimizer, MLP settings, widths, and all per-member edges.
    torch.testing.assert_close(paired, reference, rtol=0, atol=0)


def test_paired_selection_mask_and_removal():
    torch.manual_seed(4)
    edges = [torch.tensor([-2.0, 0.0, 1.0])] * 3
    layer = PairedPLEPack(
        3, [4, 6, 5], pack_size=3, bin_edges=[edges] * 3, max_bins=2, pair=[1, 2]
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
