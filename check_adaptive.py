import json

from pathlib import Path

from lib.data import build_data
from adaptive_embeddings import compute_feature_gate

for dataset in ["california", "otto"]:

    config = json.loads(
        Path(
            f"experiments/{dataset}/tabpack-adaptive/config.json"
        ).read_text()
    )

    data = build_data(
        **config["data"],
        device="cpu",
        seed=config["seed"]
    )

    x = data["x_num"]["train"]

    gate = compute_feature_gate(x)

    print("\nDATASET:", dataset)
    print("Train shape:", x.shape)
    print("Features:", len(gate))
    print("Target Warp:", (gate == 0).sum().item())
    print("Hybrid:", (gate == 1).sum().item())
    print(
        "Mixed:",
        ((gate > 0) & (gate < 1)).sum().item()
    )
    print("Mean gate:", gate.mean().item())
