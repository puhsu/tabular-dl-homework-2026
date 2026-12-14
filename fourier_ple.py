import torch
from tabpackage.nn import BufferPack, ParameterPack

from tabpack import PiecewiseLinearEmbeddingsPack, piecewise_linear_encoding


class FourierPLEPack(PiecewiseLinearEmbeddingsPack):
    """PLE with a separate multiscale cosine expansion for each input."""

    @staticmethod
    def fit_config(configs):
        # Keep the same width during refit. Only redundant padding is removed.
        width = max(
            len(edges) - 1
            for model in configs
            for edges in model["model"]["numerical_embeddings"]["bin_edges"]
        )
        return dict(max_bins=width)

    def __init__(self, n_features, d_embedding, **kwargs):
        super().__init__(n_features, d_embedding, **kwargs)
        shape = self.linear_weight.shape
        # Fewer distinct quantile intervals call for a smoother expansion.
        bins = self.w.count_nonzero(-1).float().unsqueeze(-1)
        self.freq = BufferPack(torch.exp(torch.rand(shape) * (2 * bins).log()))
        self.phase = BufferPack(torch.rand(shape) * (2 * torch.pi))
        self.amp = ParameterPack(torch.zeros(shape))
        self.gain = BufferPack(((bins - 1) / 7).clamp_max(1))

    def forward(self, x, pack_idx=None):
        idx = slice(None) if pack_idx is None else pack_idx
        encoded = piecewise_linear_encoding(
            x, self.w[idx], self.b[idx], self.single_bin_mask[idx]
        )
        norm = encoded.square().sum(-1, keepdim=True).clamp_min(1).rsqrt()
        corr = torch.einsum("kbft,kftd->kbfd", encoded, self.encoding_weight[idx])
        strength = self.gain[idx][:, None]
        value = x[..., None]
        value = value * (strength + (1 - strength) * (0.5 * value.abs()))
        out = torch.addcmul(
            self.linear_bias[idx][:, None],
            value,
            self.linear_weight[idx][:, None],
        )
        out = out + corr * torch.lerp(torch.ones_like(norm), norm, strength)
        waves = torch.addcmul(
            self.phase[idx][:, None], x[..., None], self.freq[idx][:, None]
        ).cos()
        out = torch.addcmul(out, waves, (self.amp[idx] * self.gain[idx])[:, None])
        return torch.nn.functional.dropout(
            out * self.output_mask[idx][:, None, None], 0.10, self.training
        )
