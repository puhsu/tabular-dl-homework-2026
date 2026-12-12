import argparse
import heapq
from pathlib import Path

import torch
from tabpackage.nn import BufferPack, CosineEmbeddingsPack, ParameterPack
from torch.nn import functional as F

from lib import experiment


def supervised_edges(x, y, max_bins):
    x, y = x.cpu(), y.cpu()
    targets = y[:, None] if y.is_floating_point() else F.one_hot(y).float()
    min_leaf = max(16, len(y) // 1024)
    edges = []
    for column in x.T:
        values, order = column.sort()
        if values[0] == values[-1]:
            edges.append(torch.stack((values[0], values[0] + 1)))
            continue

        prefix = F.pad(targets[order].cumsum(0), (0, 0, 1, 0))
        candidates = (values[1:] > values[:-1]).nonzero().flatten() + 1
        queue = []

        def add_split(start, stop):
            cuts = candidates[
                (candidates >= start + min_leaf) & (candidates <= stop - min_leaf)
            ]
            if not len(cuts):
                return
            sums = prefix[cuts] - prefix[start]
            total = prefix[stop] - prefix[start]
            gain = sums.square().sum(-1) / (cuts - start)
            gain += (total - sums).square().sum(-1) / (stop - cuts)
            best = gain.argmax()
            improvement = float(gain[best] - total.square().sum() / (stop - start))
            if improvement > 0:
                heapq.heappush(queue, (-improvement, start, stop, int(cuts[best])))

        add_split(0, len(values))
        cuts = []
        while queue and len(cuts) < max_bins - 1:
            _, start, stop, cut = heapq.heappop(queue)
            cuts.append(cut)
            add_split(start, cut)
            add_split(cut, stop)

        indices = torch.tensor(sorted(cuts), dtype=torch.long)
        thresholds = values[indices - 1].lerp(values[indices], 0.5)
        edges.append(
            torch.cat((values[:1], thresholds, values[-1:])).unique_consecutive()
        )
    return edges


class SplineCosineEmbeddingsPack(CosineEmbeddingsPack):
    def __init__(self, *, bin_edges, max_bins, pack_size, spline_scale=1.0, **kwargs):
        super().__init__(pack_size=pack_size, **kwargs)
        slope = bin_edges[0].new_zeros(len(bin_edges), max_bins)
        offset = torch.zeros_like(slope)
        lower = torch.zeros_like(slope)
        upper = torch.ones_like(slope)
        for i, edges in enumerate(bin_edges):
            bins = [*range(len(edges) - 2), -1]
            slope[i, bins] = 1 / edges.diff()
            offset[i, bins] = -edges[:-1] * slope[i, bins]
            lower[i, bins[0]] = -torch.inf
            upper[i, bins[-1]] = torch.inf

        self.slope = BufferPack(slope.repeat(pack_size, 1, 1))
        self.offset = BufferPack(offset.repeat(pack_size, 1, 1))
        self.lower = BufferPack(lower.repeat(pack_size, 1, 1))
        self.upper = BufferPack(upper.repeat(pack_size, 1, 1))
        scale = torch.as_tensor(spline_scale, dtype=slope.dtype, device=slope.device)
        self.spline_scale = BufferPack(scale.expand(pack_size).clone())
        self.spline_projection = ParameterPack(
            slope.new_zeros(pack_size, len(bin_edges), max_bins, self.max_d_embedding)
        )

    def forward(self, x, pack_idx=None):
        members = slice(None) if pack_idx is None else pack_idx
        encoded = torch.addcmul(
            self.offset[members, None], x[..., None], self.slope[members, None]
        )
        encoded = encoded.clamp(self.lower[members, None], self.upper[members, None])
        weights = self.spline_projection[members]
        residual = (encoded.transpose(1, 2) @ weights).transpose(1, 2)
        if self.d_embedding is not None:
            channels = torch.arange(self.max_d_embedding, device=x.device)
            residual = residual * (
                channels < self.d_embedding[members, None, None, None]
            )
        return (
            super().forward(x, pack_idx)
            + residual * self.spline_scale[members, None, None, None]
        )


def main():
    from train_tabpack import train

    presets = {
        "default": {},
        "scaled": {"ensemble_limit": 24},
        "wide": {"n_models": 96, "ensemble_limit": 32},
        "large": {"n_models": 128, "ensemble_limit": 40},
    }
    device = torch.accelerator.current_accelerator(check_available=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["california", "otto"])
    parser.add_argument("--device", default=str(device or "cpu"))
    parser.add_argument("--preset", choices=presets, default="large")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path("experiments") / args.dataset
    config = experiment.load_config(root / "tabpack-cosine")
    config.update(embedding="spline-cosine", device=args.device)
    variant = "tabpack-spline-cosine"
    if args.preset != "default":
        variant += f"-{args.preset}"
        config.update(spline_scales=[0.03, 0.1, 0.3, 1.0], **presets[args.preset])
    path = root / variant
    if (path / "config.json").exists():
        if experiment.load_config(path)["device"] != args.device:
            path = root / f"{variant}-{args.device}"
    experiment.create(path, config)
    if experiment.start(path, force=args.force):
        report = train(config)
        report["device"] = args.device
        experiment.finish(path, report)
        print(report["metrics"])


if __name__ == "__main__":
    main()
