import copy

import pytest

from fraud.train import load_config, run_training


@pytest.fixture(scope="session")
def small_run(tmp_path_factory):
    """Train a tiny model once for all tests (≈ 30-60 s)."""
    tmp = tmp_path_factory.mktemp("run")
    cfg = load_config("configs/config.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["data"].update(n_cards=500, n_days=100)
    cfg["model"].update(n_estimators=40, backend="auto")
    cfg["paths"].update(artifacts=str(tmp / "artifacts"), reports=str(tmp / "reports"))
    meta = run_training(cfg, quiet_plots=True)
    return cfg, meta, tmp / "artifacts"
