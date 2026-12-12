import torch

from target_warp import (
    TargetWarpCosineEmbeddingsPack,
    compute_target_edges,
    make_target_warp_configs,
)

from train_tabpack import make_pack_configs
from tabpackage.nn import CosineEmbeddingsPack

torch.manual_seed(0)

K = 3
B = 16
F = 4
D = 16

dims = [8, 11, 16]

train_x = torch.randn(1000, F)

train_y = (
    train_x[:, 0].square()
    + train_x[:, 1]
)

edges = compute_target_edges(
    train_x,
    train_y,
    n_bins=16,
    task_type="regression",
)

# 1. Проверка границ интервалов
for e in edges:
    assert len(e) >= 2
    assert torch.all(e[1:] > e[:-1])

print("1. Bin edges: PASSED")

model = TargetWarpCosineEmbeddingsPack(
    n_features=F,
    d_embedding=dims,
    init_scale=[0.1, 0.5, 1.0],
    pack_size=K,
    bin_edges=[edges] * K,
    max_bins=16,
)

x = torch.randn(K, B, F)

# 2. Проверка преобразования координат
z = model.warp(x)

assert z.shape == x.shape
assert torch.isfinite(z).all()
assert z.abs().max() < 1.733

print("2. Warp: PASSED")

# 3. Монотонность преобразования
ordered_x = torch.linspace(-5, 5, 100)
ordered_x = ordered_x[None, :, None].expand(K, 100, F)

z_ordered = model.warp(ordered_x)

assert (
    z_ordered[:, 1:] - z_ordered[:, :-1]
).min() >= -1e-5

print("3. Monotonicity: PASSED")

# Делаем affine weights ненулевыми для проверки
with torch.no_grad():
    model.elementwise_affine_weight.fill_(1.0)

out = model(x)

# 4. Размерность результата
assert out.shape == (K, B, F, D)
assert torch.isfinite(out).all()

print("4. Output shape: PASSED")

# 5. Проверка padding
for k, d in enumerate(dims):
    assert torch.all(out[k, :, :, d:] == 0)

print("5. Padding: PASSED")

# 6. Проверка исходных Cosine-каналов
raw = CosineEmbeddingsPack.forward(model, x)

torch.testing.assert_close(
    out[..., 0],
    raw[..., 0],
)

torch.testing.assert_close(
    out[..., 1::2],
    raw[..., 1::2],
)

print("6. Raw channels: PASSED")

# 7. Проверка преобразованных каналов
warped = CosineEmbeddingsPack.forward(
    model,
    model.warp(x),
)

torch.testing.assert_close(
    out[..., 2::2],
    warped[..., 2::2],
)

print("7. Warped channels: PASSED")

# 8. Проверка pack indexing
idx = torch.tensor([0, 2])

torch.testing.assert_close(
    out[idx],
    model(x[idx], pack_idx=idx),
)

print("8. Pack indexing: PASSED")

# 9. Проверка градиентов
loss = (out - 1).square().mean()
loss.backward()

assert model.weight.grad is not None
assert torch.isfinite(model.weight.grad).all()
assert model.weight.grad.abs().sum() > 0

print("9. Gradients: PASSED")

# 10. Проверка конфигураций для обеих задач
labels = (train_y > train_y.median()).long()

for task_type, target in [
    ("regression", train_y),
    ("classification", labels),
]:

    shared, configs = make_target_warp_configs(
        train_x=train_x,
        train_y=target,
        task_type=task_type,
        n_models=4,
        seed=0,
        base_factory=make_pack_configs,
    )

    assert shared["type"] == TargetWarpCosineEmbeddingsPack
    assert len(configs) == 4

    for config in configs:
        emb = config["model"]["numerical_embeddings"]

        assert "bin_edges" in emb
        assert "init_scale" in emb
        assert "d_embedding" in emb
        assert len(emb["bin_edges"]) == F

print("10. Configuration factory: PASSED")

# 11. Проверка GPU
if torch.cuda.is_available():

    model = model.cuda()
    x = x.cuda()

    out = model(x)

    assert out.shape == (K, B, F, D)
    assert torch.isfinite(out).all()

    print("11. CUDA: PASSED")

print("\nALL TESTS PASSED")
