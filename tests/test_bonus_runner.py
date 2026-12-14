"""Bonus experiments are opt-in and use the standard TabPack trainer."""

import pytest

from lib import experiment, run


@pytest.mark.parametrize("model", ["tabpack-fourier", "tabpack-paired"])
def test_bonus_runner(monkeypatch, tmp_path, model):
    monkeypatch.chdir(tmp_path)
    assert model not in run.MODELS
    path = experiment.create(
        tmp_path / "experiments" / "california" / model,
        {"device": "cpu", "embedding": model.removeprefix("tabpack-")},
    )
    calls = []

    def train(config):
        calls.append(config["embedding"])
        return {
            "time": 1.0,
            "metrics": {split: {"rmse": 0.4} for split in ("val", "test")},
        }

    monkeypatch.setattr(run.train_tabpack, "train", train)
    run.main(path)
    run.main(path)
    assert experiment.is_completed(path)
    assert calls == [model.removeprefix("tabpack-")]
