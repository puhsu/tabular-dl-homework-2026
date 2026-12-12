import torch

from adaptive_embeddings import (
    AdaptiveEmbeddingsPack,
    compute_feature_gate,
    make_adaptive_configs,
)

from target_warp import (
    TargetWarpCosineEmbeddingsPack,
)

from tabpack import (
    piecewise_linear_encoding,
)

from train_tabpack import (
    make_pack_configs,
    compute_bin_edges,
)

from tabpackage.nn import CosineEmbeddingsPack

torch.manual_seed(0)

K = 3
B = 16
F = 3
D = 16

dims = [8, 12, 16]

# Continuous, sparse and intermediate features
train_x = torch.randn(1000, F)

train_x[:800, 1] = 0
train_x[:200, 2] = 0

train_y = (
    train_x[:, 0]
    + train_x[:, 1].square()
)

gate = compute_feature_gate(train_x)

torch.testing.assert_close(
    gate,
    torch.tensor([0.0, 1.0, 0.5])
)

print("1. Feature gate: PASSED")

edges = [
    torch.linspace(-3, 3, 9)
    for _ in range(F)
]

model = AdaptiveEmbeddingsPack(
    n_features=F,
    d_embedding=dims,
    init_scale=[0.1, 0.5, 1.0],
    pack_size=K,
    bin_edges=[edges] * K,
    max_bins=8,
    ple_bin_edges=[edges] * K,
    ple_max_bins=8,
    feature_gate=[gate] * K,
)

with torch.no_grad():

    model.elementwise_affine_weight.fill_(1.0)

    model.ple_weight.normal_(0, 0.1)

x = torch.randn(K, B, F)

out = model(x)

assert out.shape == (K, B, F, D)
assert torch.isfinite(out).all()

print("2. Output shape: PASSED")

# Pure Target Warp reference
warp = TargetWarpCosineEmbeddingsPack.forward(
    model, x
)

# Pure Hybrid reference
raw = CosineEmbeddingsPack.forward(
    model, x
)

encoding = piecewise_linear_encoding(
    x,
    model.ple_w,
    model.ple_b,
    model.ple_single_bin_mask
)

ple = torch.einsum(
    "kbft,kftd->kbfd",
    encoding,
    model.ple_weight
)

hybrid = raw + ple

for k, d in enumerate(dims):

    hybrid[k, :, :, d:] = 0

    # Feature 0: Target Warp
    torch.testing.assert_close(
        out[k, :, 0],
        warp[k, :, 0]
    )

    # Feature 1: Hybrid
    torch.testing.assert_close(
        out[k, :, 1],
        hybrid[k, :, 1]
    )

    # Feature 2: 50/50 mixture
    torch.testing.assert_close(
        out[k, :, 2],
        0.5 * warp[k, :, 2]
        + 0.5 * hybrid[k, :, 2]
    )

print("3. Branch equivalence: PASSED")

# Padding
for k, d in enumerate(dims):

    assert (
        out[k, :, :, d:] == 0
    ).all()

print("4. Padding: PASSED")

# Pack indexing
idx = torch.tensor([0, 2])

torch.testing.assert_close(
    out[idx],
    model(x[idx], pack_idx=idx)
)

print("5. Pack indexing: PASSED")

# Gradients
loss = (out - 1).square().mean()
loss.backward()

assert torch.isfinite(
    model.ple_weight.grad
).all()

assert (
    model.ple_weight.grad[:, 0] == 0
).all()

assert (
    model.ple_weight.grad[:, 1].abs().sum() > 0
)

print("6. Gradient routing: PASSED")

# Partial reset
saved = model.ple_weight[1].detach().clone()

model.reset_parameters(
    pack_idx=torch.tensor([0, 2])
)

assert (
    model.ple_weight[0] == 0
).all()

assert (
    model.ple_weight[2] == 0
).all()

torch.testing.assert_close(
    model.ple_weight[1],
    saved
)

print("7. Reset: PASSED")

# Configuration factory
shared, configs = make_adaptive_configs(
    train_x=train_x,
    train_y=train_y,
    task_type="regression",
    n_models=4,
    seed=0,
    base_factory=make_pack_configs,
    quantile_factory=compute_bin_edges,
)

assert shared["type"] == AdaptiveEmbeddingsPack
assert len(configs) == 4

print("8. Configuration factory: PASSED")

# GPU
if torch.cuda.is_available():

    model = model.cuda()
    x = x.cuda()

    out = model(x)

    assert torch.isfinite(out).all()

    print("9. CUDA: PASSED")

print("\nALL TESTS PASSED")
