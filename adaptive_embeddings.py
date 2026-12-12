import random

import torch

from tabpackage.nn import (
    BufferPack,
    ParameterPack,
    CosineEmbeddingsPack,
)

from tabpack import (
    encoding_coefficients,
    piecewise_linear_encoding,
)

from target_warp import (
    TargetWarpCosineEmbeddingsPack,
    make_target_warp_configs,
)


def compute_feature_gate(train_x):

    x = train_x.detach().cpu()

    gates = []

    for f in range(x.shape[1]):

        _, counts = torch.unique(
            x[:, f],
            return_counts=True
        )

        p = counts.max().item() / len(x)

        gate = max(
            0.0,
            min(1.0, (p - 0.1) / 0.2)
        )

        gates.append(gate)

    return torch.tensor(
        gates,
        dtype=torch.float32
    )


class AdaptiveEmbeddingsPack(
    TargetWarpCosineEmbeddingsPack
):

    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        init_scale,
        pack_size,
        bin_edges,
        max_bins,
        ple_bin_edges,
        ple_max_bins,
        feature_gate,
    ):

        super().__init__(
            n_features=n_features,
            d_embedding=d_embedding,
            max_d_embedding=max_d_embedding,
            init_scale=init_scale,
            pack_size=pack_size,
            bin_edges=bin_edges,
            max_bins=max_bins,
        )

        self.feature_gate = BufferPack(
            torch.stack([
                torch.as_tensor(g)
                for g in feature_gate
            ])
        )

        w_list = []
        b_list = []
        mask_list = []

        for edges in ple_bin_edges:

            w, b, mask = encoding_coefficients(
                edges,
                ple_max_bins
            )

            w_list.append(w)
            b_list.append(b)
            mask_list.append(mask)

        self.ple_w = BufferPack(
            torch.stack(w_list)
        )

        self.ple_b = BufferPack(
            torch.stack(b_list)
        )

        self.ple_single_bin_mask = BufferPack(
            torch.stack(mask_list)
        )

        self.ple_weight = ParameterPack(
            torch.zeros(
                pack_size,
                n_features,
                ple_max_bins,
                self.max_d_embedding
            )
        )

    def reset_parameters(self, *, pack_idx=None):

        super().reset_parameters(
            pack_idx=pack_idx
        )

        if hasattr(self, "ple_weight"):

            with torch.no_grad():

                if pack_idx is None:
                    self.ple_weight.zero_()
                else:
                    self.ple_weight[pack_idx] = 0.0

    def forward(self, x, pack_idx=None):

        # Original Cosine embedding
        raw = CosineEmbeddingsPack.forward(
            self,
            x,
            pack_idx=pack_idx
        )

        # Target Warp embedding
        warped_x = self.warp(
            x,
            pack_idx=pack_idx
        )

        warped = CosineEmbeddingsPack.forward(
            self,
            warped_x,
            pack_idx=pack_idx
        )

        channels = torch.arange(
            raw.shape[-1],
            device=x.device
        )

        use_warp = (
            (channels > 0)
            & (channels % 2 == 0)
        )

        warp_embedding = torch.where(
            use_warp,
            warped,
            raw
        )

        # PLE parameters
        w = self.ple_w
        b = self.ple_b
        mask = self.ple_single_bin_mask
        weight = self.ple_weight
        gate = self.feature_gate
        dims = self.d_embedding

        if pack_idx is not None:

            w = w[pack_idx]
            b = b[pack_idx]
            mask = mask[pack_idx]
            weight = weight[pack_idx]
            gate = gate[pack_idx]

            if dims is not None:
                dims = dims[pack_idx]

        encoding = piecewise_linear_encoding(
            x, w, b, mask
        )

        ple = torch.einsum(
            "kbft,kftd->kbfd",
            encoding,
            weight
        )

        hybrid_embedding = raw + ple

        # [K, F] -> [K, 1, F, 1]
        gate = gate[:, None, :, None]

        result = torch.lerp(
            warp_embedding,
            hybrid_embedding,
            gate
        )

        # Mask inactive embedding channels
        if dims is not None:

            output_mask = (
                channels[None, :]
                < dims[:, None]
            )

            result = (
                result
                * output_mask[:, None, None, :]
            )

        return result


def make_adaptive_configs(
    train_x,
    train_y,
    task_type,
    n_models,
    seed,
    base_factory,
    quantile_factory,
):

    shared, configs = make_target_warp_configs(
        train_x=train_x,
        train_y=train_y,
        task_type=task_type,
        n_models=n_models,
        seed=seed,
        base_factory=base_factory,
    )

    gate = compute_feature_gate(train_x)

    print(
        "Pure Target Warp features:",
        (gate == 0).sum().item(),
        flush=True
    )

    print(
        "Pure Hybrid features:",
        (gate == 1).sum().item(),
        flush=True
    )

    print(
        "Mixed features:",
        ((gate > 0) & (gate < 1)).sum().item(),
        flush=True
    )

    print(
        "Mean feature gate:",
        gate.mean().item(),
        flush=True
    )

    # Same PLE binning search as Hybrid Additive
    rng = random.Random(seed + 1)

    counts = rng.choices(
        [8, 16, 32, 64, 128],
        k=n_models
    )

    edges_cache = {}

    for n_bins in sorted(set(counts)):

        edges_cache[n_bins] = [
            e.cpu()
            for e in quantile_factory(
                train_x,
                n_bins
            )
        ]

    shared["type"] = AdaptiveEmbeddingsPack
    shared["ple_max_bins"] = max(counts)

    for i, config in enumerate(configs):

        embedding = config["model"][
            "numerical_embeddings"
        ]

        embedding["ple_bin_edges"] = (
            edges_cache[counts[i]]
        )

        embedding["feature_gate"] = gate.clone()

    return shared, configs
