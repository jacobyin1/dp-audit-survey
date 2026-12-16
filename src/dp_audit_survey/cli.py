"""`dp`: the single entry point (Hydra). See conf/config.yaml for examples.

    uv run dp task=train [engine=lightning|plain|batched] [train.eps=2]
    uv run dp [audit=...] [bound=[...]] [engine=...]          (task=audit is the default)
    uv run dp -m seed=0,1,2 train.eps=2,8                     (sweep)
    uv run dp summary [--group] [--csv f.csv]                 (plain argparse, no Hydra)

Each run directory holds result.json (task, claim, results, seed, git commit),
.hydra/ (the full config and the overrides) and, per task:
  train: model.pt (and Lightning's CSV log for engine=lightning)
  audit: scores.npz (raw scores; `scores_from=<dir>` recomputes bounds without training)
"""
import json
import logging
import subprocess
import sys
import zlib
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from dp_audit_survey.training import engines
from dp_audit_survey.audits.registry import AUDITS, AuditOutput, Context
from dp_audit_survey.bounds.registry import Claim, compute, needs

log = logging.getLogger(__name__)


def _run_name(task, audit, engine, scores_from):
    """Run directory under outputs/ or multirun/: train/<engine>, audit/<audit>, audit/rescored."""
    if task == "train":
        return f"train/{engines.resolve(engine, 'train', [])}"
    return "audit/rescored" if scores_from else f"audit/{audit}"


OmegaConf.register_new_resolver("run_name", _run_name, replace=True)


def git_commit():
    try:
        run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain", "--untracked-files=no") else "")
    except OSError:
        return "unknown"


def _context(cfg, engine, out_dir):
    return Context(train=cfg.train, delta=cfg.delta, seed=cfg.seed, init_seed=cfg.init_seed,
                   engine=engine, engine_cfg=cfg.engine, model=cfg.model.name, out_dir=str(out_dir))


def _common(cfg, ctx):
    return dict(engine=ctx.engine, model=ctx.model, seed=cfg.seed, init_seed=cfg.init_seed,
                overrides=list(HydraConfig.get().overrides.task), git_commit=git_commit())


def _claim_line(c):
    extra = f" (q={c.q:.4g}, T={c.T}, sigma={c.sigma:.3f})" if c.q else ""
    return f"claimed eps {c.eps:.3f} at delta {c.delta:g}{extra}"


# ---------- task=train ----------
def run_train(cfg, out_dir):
    import torch
    from dp_audit_survey.training.dp_sgd import accuracy

    ctx = _context(cfg, engines.resolve(cfg.engine.name, "train", []), out_dir)
    hp, claim = ctx.dpsgd
    log.info(f"training: {ctx.label()}\n{_claim_line(claim)}")
    model, secs = engines.fit(ctx.engine, ctx.model, ctx.data, hp, seed=cfg.seed,
                              init_seed=cfg.init_seed, sampler=cfg.train.sampler, out_dir=str(out_dir),
                              validate=True, progress_bar=cfg.engine.get("progress_bar", False))
    dev = engines.device()
    acc = accuracy(model.to(dev), *ctx.data.on(dev)[2:])
    torch.save(model.state_dict(), out_dir / "model.pt")
    result = dict(task="train", label=ctx.label(), claim=claim.asdict(), val_acc=acc,
                  train_secs=round(secs, 1), **_common(cfg, ctx))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    log.info(f"val acc {acc:.4f} ({secs:.1f}s)\nsaved to {out_dir}")


# ---------- task=audit ----------
def _load(run_dir):
    run_dir = Path(hydra.utils.to_absolute_path(run_dir))
    old = json.loads((run_dir / "result.json").read_text())
    with np.load(run_dir / "scores.npz") as z:
        scores = {k: z[k] for k in z.files}
    return old, AuditOutput(old["kind"], scores, Claim(**old["claim"]), old["label"], old.get("info", {}))


def run_audit(cfg, out_dir):
    if cfg.scores_from:
        old, res = _load(cfg.scores_from)
        audit_name, ctx = old["audit"], _context(cfg, old.get("engine", "batched"), out_dir)
        log.info(f"reusing scores from {cfg.scores_from}")
    else:
        audit_name = cfg.audit.name
        ctx = _context(cfg, engines.resolve(cfg.engine.name, "audit", list(cfg.audit.engines)), out_dir)
        res = AUDITS[audit_name](cfg.audit, ctx)
    np.savez(out_dir / "scores.npz", **res.scores)       # saved before the bounds, in case one fails

    bounds = {}
    for key, b in (cfg.bound or {}).items():
        params = {k: v for k, v in OmegaConf.to_container(b).items() if k != "fn"}
        if needs(b.fn) != res.kind:
            log.warning(f"skipping {key}: it needs {needs(b.fn)}-run scores, this audit gives {res.kind}")
            bounds[key] = None
            continue
        rng = np.random.default_rng([cfg.seed, zlib.crc32(key.encode())])   # own split per bound
        bounds[key] = compute(b.fn, params, res.scores, res.claim, rng)

    result = dict(task="audit", audit=audit_name, kind=res.kind, label=res.label,
                  claim=res.claim.asdict(), bounds=bounds, bound_params=OmegaConf.to_container(cfg.bound),
                  info=res.info, scores_from=cfg.scores_from, **_common(cfg, ctx))
    if cfg.scores_from:                                   # the scores' seed, not this run's
        result.update(seed=old["seed"], bound_seed=cfg.seed, engine=old.get("engine"))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))

    lines = [f"{audit_name}: {res.label}", _claim_line(res.claim)]
    lines += [f"  {k:12s} eps >= " + ("skipped" if v is None else f"{v:.3f}") for k, v in bounds.items()]
    lines.append(f"saved to {out_dir}")
    log.info("\n" + "\n".join(lines))


@hydra.main(config_path="conf", config_name="config", version_base=None)
def _hydra_main(cfg: DictConfig):
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    tasks = {"train": run_train, "audit": run_audit}
    if cfg.task not in tasks:
        raise ValueError(f"task must be one of {list(tasks)}, got {cfg.task!r}")
    tasks[cfg.task](cfg, out_dir)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        from dp_audit_survey.summarize import main as summary
        return summary(sys.argv[2:])
    _hydra_main()


if __name__ == "__main__":
    main()
