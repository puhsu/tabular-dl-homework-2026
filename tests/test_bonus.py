import torch
from tabpackage.nn import CosineEmbeddingsPack

from bonus import SplineCosineEmbeddingsPack, supervised_edges
from ple_reference import reference_piecewise_linear_encoding


def test_supervised_edges():
    x = torch.arange(64.0).flip(0)
    columns = torch.stack((x, torch.ones_like(x)), dim=1)
    for y in [(x >= 20).float(), (x >= 20).long()]:
        edges, constant = supervised_edges(columns, y, 2)
        torch.testing.assert_close(edges, torch.tensor([0.0, 19.5, 63.0]))
        torch.testing.assert_close(constant, torch.tensor([1.0, 2.0]))


def test_spline_cosine():
    edges = [torch.tensor([0.0, 2.0]), torch.tensor([0.0, 1.0, 4.0])]
    layer = SplineCosineEmbeddingsPack(
        n_features=2,
        d_embedding=[2, 3, 2],
        init_scale=1.0,
        pack_size=3,
        bin_edges=edges,
        max_bins=4,
        spline_scale=[0.1, 1.0, 0.3],
    )
    ids = torch.tensor([1, 0, 1])
    rows = torch.tensor([[-1.0, -2.0], [1.0, 2.0], [3.0, 5.0]])
    x = rows.repeat(len(ids), 1, 1)
    cosine = CosineEmbeddingsPack.forward(layer, x, ids)
    torch.testing.assert_close(layer(x, ids), cosine)

    with torch.no_grad():
        layer.spline_projection.copy_(torch.arange(4.0)[:, None] + 1)
    basis = reference_piecewise_linear_encoding(rows, edges, max_bins=4)
    residual = basis @ torch.arange(1.0, 5.0)
    scales = torch.tensor([[1.0, 1.0, 1.0], [0.1, 0.1, 0.0], [1.0, 1.0, 1.0]])
    expected = cosine + residual[..., None] * scales[:, None, None]
    torch.testing.assert_close(layer(x, ids), expected)
