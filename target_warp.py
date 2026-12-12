import random
import math

import numpy as np
import torch

from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import DecisionTreeClassifier

from tabpackage.nn import (
    BufferPack,
    CosineEmbeddingsPack,
)

from tabpack import (
    encoding_coefficients,
    piecewise_linear_encoding,
)


def compute_target_edges(
    train_x,
    train_y,
    n_bins,
    task_type,
    seed=0,
):
    x = train_x.detach().cpu().numpy()
    y = train_y.detach().cpu().numpy().reshape(-1)

    edges = []

    min_leaf = max(
        16,
        math.ceil(0.002 * len(x))
    )

    for f in range(x.shape[1]):

        values = x[:, f]
        lo = values.min()
        hi = values.max()

        # Constant feature
        if lo == hi:
            delta = max(1.0, abs(float(lo)) * 0.001)

            edges.append(
                torch.tensor(
                    [lo - delta, hi + delta],
                    dtype=torch.float32,
                )
            )
            continue

        # Select tree according to the prediction task
        if task_type == "regression":
            tree = DecisionTreeRegressor(
                max_leaf_nodes=n_bins,
                min_samples_leaf=min_leaf,
                random_state=seed,
            )
        else:
            tree = DecisionTreeClassifier(
                max_leaf_nodes=n_bins,
                min_samples_leaf=min_leaf,
                random_state=seed,
            )

        tree.fit(values.reshape(-1, 1), y)

        thresholds = tree.tree_.threshold[
            tree.tree_.feature >= 0
        ]

        thresholds = thresholds[
            (thresholds > lo) & (thresholds < hi)
        ]

        feature_edges = np.concatenate(
            [[lo], thresholds, [hi]]
        )

        feature_edges = torch.tensor(
            feature_edges,
            dtype=torch.float32,
        ).unique(sorted=True)

        edges.append(feature_edges)

    return edges


class TargetWarpCosineEmbeddingsPack(CosineEmbeddingsPack):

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
    ):
        super().__init__(
            n_features=n_features,
            d_embedding=d_embedding,
            max_d_embedding=max_d_embedding,
            init_scale=init_scale,
            pack_size=pack_size,
        )

        w_list = []
        b_list = []
        mask_list = []
        counts_list = []

        for model_edges in bin_edges:

            w, b, mask = encoding_coefficients(
                model_edges,
                max_bins
            )

            w_list.append(w)
            b_list.append(b)
            mask_list.append(mask)

            counts_list.append(
                torch.tensor(
                    [len(e) - 1 for e in model_edges]
                )
            )

        self.warp_w = BufferPack(
            torch.stack(w_list)
        )

        self.warp_b = BufferPack(
            torch.stack(b_list)
        )

        self.warp_single_bin_mask = BufferPack(
            torch.stack(mask_list)
        )

        self.warp_counts = BufferPack(
            torch.stack(counts_list)
        )

    def warp(self, x, pack_idx=None):

        w = self.warp_w
        b = self.warp_b
        mask = self.warp_single_bin_mask
        counts = self.warp_counts

        if pack_idx is not None:

            w = w[pack_idx]
            b = b[pack_idx]
            mask = mask[pack_idx]
            counts = counts[pack_idx]

        encoding = piecewise_linear_encoding(
            x, w, b, mask
        )

        u = (
            encoding.clamp(0, 1).sum(dim=-1)
            / counts.unsqueeze(1)
        )

        return math.sqrt(3) * (2 * u - 1)

    def forward(self, x, pack_idx=None):

        raw = super().forward(
            x,
            pack_idx=pack_idx,
        )

        warped_x = self.warp(
            x,
            pack_idx=pack_idx,
        )

        warped = super().forward(
            warped_x,
            pack_idx=pack_idx,
        )

        channels = torch.arange(
            raw.shape[-1],
            device=x.device,
        )

        # Keep raw x in channel 0.
        # Alternate raw and warped cosine channels.
        use_warp = (
            (channels > 0)
            & (channels % 2 == 0)
        )

        return torch.where(
            use_warp,
            warped,
            raw,
        )


def make_target_warp_configs(
    train_x,
    train_y,
    task_type,
    n_models,
    seed,
    base_factory,
):
    # Reuse the original Cosine hyperparameter search.
    shared, configs = base_factory(
        train_x,
        "cosine",
        n_models,
        seed,
    )

    rng = random.Random(seed + 1)

    counts = rng.choices(
        [8, 16, 32],
        k=n_models,
    )

    shared["type"] = TargetWarpCosineEmbeddingsPack
    shared["max_bins"] = max(counts)

    # Compute each binning variant only once.
    edges_cache = {}

    for n_bins in sorted(set(counts)):

        print(
            "Computing target-aware edges:",
            n_bins,
            flush=True,
        )

        edges_cache[n_bins] = compute_target_edges(
            train_x,
            train_y,
            n_bins,
            task_type,
            seed,
        )

    for i, config in enumerate(configs):

        embedding = config["model"]["numerical_embeddings"]

        embedding["bin_edges"] = edges_cache[counts[i]]

    return shared, configs
