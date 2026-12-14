import torch
from tabpackage.nn import BufferPack, ParameterPack

from tabpack import PiecewiseLinearEmbeddingsPack, piecewise_linear_encoding


class PairedPLEPack(PiecewiseLinearEmbeddingsPack):
    """Normalized interval embeddings with joint Fourier terms for a feature pair."""

    @staticmethod
    def fit_config(train_x, configs):
        corr = torch.corrcoef(train_x.T).abs().nan_to_num().fill_diagonal_(0)
        pair = torch.unravel_index(corr.argmax(), corr.shape)
        # Keep the same width during refit. Only redundant padding is removed.
        width = max(
            len(edges) - 1
            for model in configs
            for edges in model["model"]["numerical_embeddings"]["bin_edges"]
        )
        return dict(pair=[int(i) for i in pair], max_bins=width)

    def __init__(self, n_features, d_embedding, *, pair, **kwargs):
        super().__init__(n_features, d_embedding, **kwargs)
        k, _, d = self.linear_weight.shape
        self.pair = BufferPack(torch.tensor(pair).repeat(k, 1))
        # Joint random Fourier basis for the most strongly correlated pair.
        scale = torch.logspace(0.2, 2.4, d).repeat(2)
        self.freq = BufferPack(torch.randn(k, 2, 2 * d) * scale)
        self.phase = BufferPack(torch.rand(k, 1, 2 * d) * 6.283185)
        self.amp = ParameterPack(torch.zeros(k, 2, d))

    def forward(self, x, pack_idx=None):
        idx = slice(None) if pack_idx is None else pack_idx
        encoded = piecewise_linear_encoding(
            x, self.w[idx], self.b[idx], self.single_bin_mask[idx]
        )
        # Normalize the vector of interval fractions jointly across the row.
        norm = encoded.square().sum((-1, -2), keepdim=True).clamp_min(1).rsqrt()
        corr = torch.einsum("kbft,kftd->kbfd", encoded, self.encoding_weight[idx])
        out = torch.addcmul(
            self.linear_bias[idx][:, None],
            x[..., None],
            self.linear_weight[idx][:, None],
        )
        out = out + corr * norm * (x.size(-1) ** 0.5)
        waves = (
            x.index_select(-1, self.pair[0]) @ self.freq[idx] + self.phase[idx]
        ).cos()
        pair = waves.unflatten(-1, (2, -1)) * self.amp[idx][:, None]
        out.index_add_(2, self.pair[0], pair)
        return torch.nn.functional.dropout(
            out * self.output_mask[idx][:, None, None], 0.15, self.training
        )
