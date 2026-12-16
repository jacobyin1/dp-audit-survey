"""Every config option composes and maps to a registered audit / bound; a run writes results."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_module

from dp_audit_survey.audits.registry import AUDITS
from dp_audit_survey.bounds.registry import BOUNDS
from dp_audit_survey.training.dp_sgd import MODELS
from dp_audit_survey.training.engines import ENGINES

HAS_DATA = (Path(__file__).parents[1] / "data" / "FashionMNIST").exists()


def _dp(d, *overrides):
    return subprocess.run([sys.executable, "-m", "dp_audit_survey.cli", f"hydra.run.dir={d}", *overrides],
                          check=True, capture_output=True, text=True)

CONF = Path(__file__).parents[1] / "src" / "dp_audit_survey" / "conf"


@pytest.mark.parametrize("audit", [p.stem for p in (CONF / "audit").glob("*.yaml")])
def test_audit_configs_are_registered(audit):
    with initialize_config_module("dp_audit_survey.conf", version_base=None):
        cfg = compose("config", overrides=[f"audit={audit}"])
    assert cfg.audit.name == audit and audit in AUDITS
    assert cfg.audit.kind in ("multi", "one")
    assert set(cfg.audit.engines) <= set(ENGINES)


@pytest.mark.parametrize("engine", [p.stem for p in (CONF / "engine").glob("*.yaml")])
def test_engine_configs(engine):
    with initialize_config_module("dp_audit_survey.conf", version_base=None):
        cfg = compose("config", overrides=[f"engine={engine}"])
    assert cfg.engine.name == engine and (engine == "auto" or engine in ENGINES)
    assert cfg.model.name in MODELS


def test_bound_configs_are_registered():
    names = [p.stem for p in (CONF / "bound").glob("*.yaml")]
    with initialize_config_module("dp_audit_survey.conf", version_base=None):
        cfg = compose("config", overrides=[f"bound=[{','.join(names)}]"])
    assert set(cfg.bound) == set(names)                  # each file keeps its own key
    assert all(b.fn in BOUNDS for b in cfg.bound.values())


def test_run_writes_result_and_rescoring_reuses_scores(tmp_path):
    run = _dp
    run(tmp_path / "a", "audit=sim_gaussian", "audit.n=4000", "bound=[e1,e3]")
    r = json.loads((tmp_path / "a" / "result.json").read_text())
    assert 0 < r["bounds"]["e1"] < r["claim"]["eps"] and r["bounds"]["e3"] is None   # e3 needs one-run
    run(tmp_path / "b", f"scores_from={tmp_path / 'a'}", "bound=[e2_gdp]")
    r2 = json.loads((tmp_path / "b" / "result.json").read_text())
    assert r2["audit"] == "sim_gaussian" and r2["bounds"]["e2_gdp"] > r["bounds"]["e1"]


def test_audit_refuses_an_unsupported_engine(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as e:
        _dp(tmp_path, "audit=blackbox", "engine=lightning")
    assert "supports engines" in e.value.stderr


@pytest.mark.skipif(not HAS_DATA, reason="needs FashionMNIST in ./data")
def test_train_task_with_lightning(tmp_path):
    _dp(tmp_path, "task=train", "engine=lightning", "train.epochs=1")
    r = json.loads((tmp_path / "result.json").read_text())
    assert r["task"] == "train" and r["engine"] == "lightning" and r["val_acc"] > 0.6
    assert (tmp_path / "model.pt").exists() and (tmp_path / "lightning").is_dir()


@pytest.mark.parametrize("overrides, prefix", [
    (["task=train"], "outputs/train/lightning/"),
    (["task=train", "engine=plain"], "outputs/train/plain/"),
    (["audit=blackbox_onerun"], "outputs/audit/blackbox_onerun/"),
    (["scores_from=somewhere"], "outputs/audit/rescored/"),
])
def test_run_directory_names(overrides, prefix):
    import dp_audit_survey.cli  # noqa: F401  (registers the run_name resolver)
    with initialize_config_module("dp_audit_survey.conf", version_base=None):
        cfg = compose("config", overrides=overrides, return_hydra_config=True)
    assert cfg.hydra.run.dir.startswith(prefix)
