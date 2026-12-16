# DP auditing survey: context for Claude Code

A 15-page conference-style write-up comparing differential privacy (DP) auditing
methods, part theory and part experiments. Plan, outline, reading list and
workflow live in a Claude Doc: https://claude.ai/artifact/7VZFomjGB92fK7ZNjcro3j

Owner: Jacob. Platform: Linux; files use LF line endings.
Package manager: uv. Python >= 3.13.

## Methods compared

| Id | Method | Runs | Tests against | Source |
|---|---|---|---|---|
| E1 | FPR/FNR + Clopper-Pearson -> (eps, delta) | many | (eps, delta) lines | Jagielski et al. 2020; Nasr et al. 2023 Eq. 9 |
| E2 | mu-GDP fit, or the accountant's own f-DP curve | many | Gaussian curve / PLD curve | Nasr et al. 2023 (Eq. 12, Cor. 5, Alg. 4) |
| E3 | Steinke one-run (binomial + delta term, Cor. 5.4) | one | (eps, delta) | Steinke, Nasr & Jagielski 2023 |
| E4 | Tight Privacy Audit in One Run (order statistics) | one | a null family (eps_delta or gaussian) | Xiang et al., IEEE S&P 2027 |
| B1 | Shuffling likelihood-ratio audit | - | bug detection | Annamalai et al., NDSS 2026 |
| B2 | Re:cord-play grey-box audit | - | bug detection | Cebere et al. 2026 |

Framing for the paper: E1-E4 form a 2x2 table: (many runs vs one run) x
((eps, delta) lines vs a curve family). The curve-family column is tighter only
because it uses more information about the mechanism; its eps estimate is valid
only if the true mechanism belongs to the family. Its yes/no "is the claim
violated" test is valid for any mechanism.

Threat-model grid: model visibility (intermediate models vs final model) x
canary type (gradient vs sample). White-box gradient canary is near-tautological
for correct code (a unit test of the implementation); the interesting science is
in sample canaries, subsampling, shuffling and final-model-only access.

Mechanism ladder: (1) Gaussian mechanism + randomized response (exact eps known);
(2) subsampled Gaussian over many steps, Poisson and shuffled; (3) DP-SGD,
Poisson, linear model on FashionMNIST (full grid), small CNN on CIFAR-10 at
eps = 8 (one-run methods); (4, optional) shuffling / balls-and-bins.
Fixed: zero-out adjacency (= add/remove for DP-SGD), delta = 1e-5, PLD accountant, eps in {2, 8}.

## Repository layout

```
src/dp_audit_survey/
  cli.py           `dp`, the single entry point (Hydra): task=train | task=audit;
                   `dp summary` hands off to summarize.py (argparse)
  summarize.py     every result.json in tables: training runs, then audits (--group)
  conf/            Hydra configs: config.yaml, train/, model/, engine/, audit/,
                   bound/ (multi-select)
  accounting.py    dpsgd_pld, epsilon, calibrate_sigma, dpsgd_schedule (q, T, sigma);
                   shared by training and bounds (PLD family)
  training/        everything that trains a model
    dp_sgd.py      per_example_grads (vmap), clip_and_sum, dp_sgd_step (canary= hook,
                   returns the privatized SUM), dp_sgd_loop (slow reference),
                   train_dpsgd (plain loop, exactly T steps, n_base for extras), MODELS
    sampling.py    poisson_batches, shuffled_batches (bug variant), PoissonBatchSampler
    data.py        load_fashion_mnist_tensors (fixed train/val split), MEAN, STD,
                   Data (tensors loaded once on the CPU, cached per device)
    engines.py     fit(engine, model, data, hp, extra=...), resolve(), new_model()
    batched.py     the batched engine: train_linear_runs, linear_dp_grads (closed-form
                   linear DP-SGD, many runs and per-run canary subsets at once),
                   GradientCanaries (Dirac gradients added before the noise),
                   step_hook (white-box view: weights + privatized sums every step)
    lightning.py   the lightning engine: DPModule, TensorDataModule (D + extra examples,
                   Poisson or shuffle), fit_lightning. The only module importing Lightning.
  audits/          canaries and scores: what to train, what to measure
    registry.py    AUDITS by name -> AuditOutput(kind multi|one, scores, Claim, label);
                   Context (configs, engine, lazily loaded data, hp + claim)
                   blackbox (multi-run, batched only), blackbox_onerun (E3/E4, any
                   engine), blackbox_gradient (+ _onerun; batched only), whitebox,
                   whitebox_onerun, whitebox_gradient, whitebox_gradient_onerun (the same
                   functions with view="steps"; batched only), sim_gaussian, sim_rr
                   (known true eps, sanity checks)
    runs.py        drivers shared by the batched audits: multi_run (in/out chunks),
                   one_run (bits S, reference runs, calibration); fixed seeding;
                   step_llr (white-box per-step likelihood ratio)
    audit_sample.py  sample canaries (pc / mislabel / ood), phi_from_logits,
                   multi_run_sample, one_run_sample; view "final" (phi of the final
                   model) or "steps" (white-box: noisy sum projected on the canary's own
                   gradient each step, summed LLR)
    audit_gradient.py  GRADIENT canaries: Dirac gradient of norm C on a dedicated or
                   real coordinate; view "final" (how far the coordinate moved, in noise
                   units) or "steps" (exact per-step LLR); multi_run_gradient, one_run_gradient
  bounds/          the statistics: scores -> eps lower bounds
    registry.py    BOUNDS by name (e1, e2_gdp, e2_pld, e3, e4), Claim, which kind each needs
    shared.py      cp_upper, error_rates, _split, valid_cuts, tau_at, rates_at
    multi_bound.py E1 (e1_eps), E2-GDP (e2_mu, e2_eps, gdp_eps)
    mf_bound.py    ClaimedCurve, violates, CurveFamily (eps_lower, eps_lower_fine, refine),
                   e2_curve_eps, dpsgd_family, gdp_family
    one_bound.py   E3: e3_eps, e3_eps_split, e3_eps_preset, guesses_from_scores
    e4.py          E4 wrapper around the authors' `onerun` library (_import_onerun)
tests/             test_training.py, test_audits.py (sanity checks, known true eps),
                   test_blackbox.py (batched trainer == dp_sgd_step + SGD),
                   test_engines.py (all engines give identical weights at q=1, sigma=0),
                   test_hydra.py (configs compose, run dirs, end-to-end train + audit),
                   test_gradient.py, test_whitebox.py (step_hook, exact LLR statistics)
outputs/, multirun/  Hydra run directories: train/<engine>/..., audit/<audit>/...,
                   audit/rescored/... (git-ignored)
external/          clone of github.com/zihangxiang/tight-privacy-audit-in-one-run
                   (git-ignored; no license file, so never commit its code)
```

## Commands

```
uv sync                      # uv.lock may be stale; pyproject overrides typing-extensions
uv run pytest                # 65 tests, ~35 s (one trains 1 epoch on FashionMNIST if ./data has it)
uv run dp task=train                                 # one model, Lightning (engine=auto), val acc
uv run dp task=train engine=plain train.eps=2
uv run dp train.eps=2 bound=[e1,e2_pld]              # audit (default task): multi-run black-box
uv run dp audit=blackbox_onerun audit.m=700 bound=[e3,e4]          # one run, batched, ~20 s
uv run dp audit=blackbox_onerun engine=lightning audit.ref_runs=2  # same audit via Lightning
uv run dp audit=blackbox_gradient_onerun audit.coord=real bound=[e3,e4]   # gradient canaries, ~3 s
uv run dp audit=whitebox_onerun bound=[e3,e4]        # white-box: every step's noisy sum, ~10 s
uv run dp audit=sim_gaussian audit.kind=one bound=[e3,e4,e4_gaussian]
uv run dp -m seed=0,1,2,3,4 train.eps=2,8            # sweep -> multirun/
uv run dp scores_from=outputs/audit/blackbox/<run> bound=[e2_gdp]  # rescore, no training
uv run dp summary [--group] [--csv f.csv]
```

Sweeping `audit=` together with an audit-specific key (`-m audit=a,b audit.m=500`) fails:
Hydra checks the key against the default audit. Run one command per audit.

Engines: `auto` = lightning for task=train, else the audit's first supported engine.
An audit lists the engines it supports (`engines:` in its yaml); others are refused.
All engines start from the same weights (init_seed) and run the same DP-SGD; plain and
batched even draw the same random numbers for a given seed (identical results).

Adding an audit: a function (audit_cfg, ctx) in audits/registry.py + conf/audit/<name>.yaml
(`name`, `kind`, `engines`). Adding a model: MODELS in training/dp_sgd.py + conf/model/<name>.yaml
(then the plain and lightning engines work; batched is linear only).
Adding a bound: a function in bounds/registry.py + conf/bound/<key>.yaml with the
content under `<key>:` and `fn:` naming the function (several keys may share one fn,
e.g. e4 and e4_gaussian). Each bound gets its own rng (seed, key) for its split.

`onerun` is found by `_import_onerun()` in bounds/e4.py: already importable, else
`external/tight-privacy-audit-in-one-run` is added to sys.path; otherwise ImportError,
and the E4 tests skip.

Hydra run directories are named to the microsecond (`%f`): parallel launches in the
same second used to share a sweep directory and overwrite each other's results.

## Rules that keep the bounds valid (do not undo)

- Thresholds (E1, E2) are chosen on half A of the runs and evaluated on half B.
  Choosing on the same data made E2 overshoot the truth in 11/40 seeds.
- Each Clopper-Pearson bound uses alpha/2, so the joint guarantee is 1 - alpha.
- `valid_cuts`: never place a threshold inside a run of tied scores (broke E1 on
  randomized response: 0.19 instead of ~1.0).
- E2 with a curve family: the cut is chosen on half A by its eps re-ranked on 32 finer
  noise levels (eps_lower_fine), not by the grid-rounded eps (many cuts tie on the grid
  and argmax picked an arbitrary one). Selection stays on half A.
- E3: never pick k after seeing results. Use e3_eps_split (choose k on half the
  canaries) or e3_eps_preset (k fixed in advance, beta / len(ks) each).
- E3 delta term grows with the TOTAL number of canaries m (abstentions included):
  keep 2*m*delta well below 1 (m <= a few thousand at delta = 1e-5).
- E2-GDP and E4 "gaussian" are only trustworthy when the mechanism is Gaussian
  (canary in every step, no subsampling). On randomized response both raise false
  alarms. For subsampled DP-SGD use E2 with dpsgd_family, and E4 with "eps_delta".
- E4 counts: guess "in" above the center, confidence = distance from it; default
  center is the MEAN of all scores (the median lands on a value for discrete scores).
- Training: Poisson sampling, divide by the expected batch size q*N, exactly T
  steps, sigma from calibrate_sigma for the same q and T. Shuffled batches with the
  Poisson eps is a deliberate BUG variant, not the baseline.
- Save raw scores, config, seed and git commit for every audit run (cli.py does this).

## Known issues

- onerun bug: for the eps_delta family, eps_from_delta can return 200 because
  delta(theta) rounds a few ulps above delta. e4.py uses theta directly. Worth
  reporting upstream. onerun's bisection also returns the interval midpoint, not
  the rejected end (negligible after 40 iterations).
- E4 theory assumes independent canaries and an ideal (likelihood-ratio) guesser.
  Real one-run DP-SGD canaries share one model; check validity empirically with
  repeated seeds and read the paper's main theorem.
- Gradient canaries: real gradients also touch the canary's coordinate. This adds
  noise (looser, never invalid).
- Hyperparameters (sweep of 216 configs per eps, plain engine, then 5 seeds): batch 1024,
  20 epochs, C 1, lr 3 gives val acc 84.3% (eps 2) and 84.8% (eps 8), +0.5-0.6 points over
  batch 256 / 10 epochs / lr 1. Once every example is clipped only lr*C matters. Batch 4096
  is clearly worse. Lightning matches (84.1% / 84.7%; ~3 s per run with the tensor
  DataModule, was ~53 s with per-image torchvision transforms). The val split is used
  for tuning, so report test accuracy separately.
- Black-box canaries (multi-run, 300 runs/world, seed 0; separation = mean difference /
  pooled sd, s.e. ~0.08): eps 8: pc 0.77, mislabel 0.28, ood 0.18; eps 2: pc 0.33,
  mislabel 0.12, ood 0.12. Bounds at 300/world: only pc at eps 8 is non-zero (E1 0.67).
  A mislabeled or all-white image is undone by the rest of the data; the `pc` canary
  (least-used input direction, scaled to the median image norm) is not. pc's ~0.8-0.95
  is close to the ~0.87 of an ideal gradient canary read from the final weights
  (qT / (sigma sqrt(T))).
- Black-box GRADIENT canaries (final model only): the final weight is a sum over steps,
  so the view is a binomial mixture of Gaussians vs N(0, 1); ideal shift q sqrt(T)/sigma
  (0.87 at eps 8, 0.43 at eps 2); exact eps of this view 4.09 (claimed 8) and 1.75
  (claimed 2). No final-model curve family is implemented (deliberately); for the CNN no
  exact final-model curve exists. Treat E2-GDP and E4-gaussian on these audits as
  possibly faulty (not Gaussian); E2-PLD is a valid but loose lower bound on DP-SGD's eps;
  E4 eps_delta is exact for dedicated coordinates (independent canaries).
  Multi-run, dedicated, 1000/world, seed 0 (~5 min each): eps 8: separation 0.83, E1 0.77,
  E2-GDP 2.98, E2-PLD 2.48 (3.32 with the old grid-only cut choice; exact view eps 4.09);
  eps 2: 0.38, E1 0.25, GDP 0.73, PLD 0.96 (old 0.88; exact 1.75).
- White-box multi-run, eps 8, 1000/world, seed 0: dedicated gradient E1 1.90, E2-GDP 4.76,
  E2-PLD 5.57 (old cut choice 6.10); pc sample canary E1 2.15, GDP 5.31, PLD 6.70 (old 6.14).
  Why not ~8: the claimed eps lives at FPR ~1e-5..1e-7; with 500 evaluation runs per world
  (half B) the best possible E1 is 1.92 and E2-PLD ~5.9 even if the rates come out exactly
  at their expected values (E1 +1 per 10x runs; E2-PLD 7.3 at 5k, 7.8 at 50k).
  Simulated exact white-box scores, 1000/world, 20 seeds: E2-PLD 5.53 +- 0.87 (old cut
  choice) vs 5.59 +- 0.68 (new); 5000/world, 10 seeds: 6.56 +- 0.48 vs 6.85 +- 0.31; never
  above the claim.
  One run, eps 8, m=1000, seed 0: dedicated separation 0.93 raw (0.88 with 16 references,
  which only add noise there), E3 0.98, E4 1.37; real coordinates 0.59 raw, 0.93 after
  reference calibration, E3 1.06, E4 1.37.
- White-box (every step's noisy sum), eps 8, one run: gradient canaries (dedicated) and
  pc sample canaries are equally strong (AUC 0.815 vs 0.815-0.827): pc canaries are
  always clipped (mu_t = 1/sigma) and the data barely touches their direction. m=500,
  seeds 0-3, mean E3 / E4: gradient 1.75 / 1.82, pc 1.88 / 1.91 (E3 ranges 1.2-2.6 by
  seed). m=1000 seed 0: dedicated E3 1.68, E4 1.84 (E4-gaussian 4.55, not trustworthy);
  real coordinates E3 1.64, E4 1.60 (separation 0.60 raw, 1.11 with 16 references).
- One-run black-box (eps 8, seed 0): pc canaries are the m least-used orthogonal directions;
  m=700 gives E3 0.91, E4 0.97 (m=100: 0, m=300: 0.25 / 0.62). Separation 0.6-0.76 per
  canary; subtracting the mean score of 16 reference runs (D alone) helps at large m
  (0.56 -> 0.76). Mislabeled canaries: separation ~0 at every m, bounds 0.

## Results so far (simulations, 40 seeds unless noted, delta = 1e-5)

| Setting | True / claimed eps | E1 | E2 | Notes |
|---|---|---|---|---|
| Gaussian, mu = 1, 20k runs per world | 4.38 | 2.09 (0/40 over) | 4.02 (0/40 over) | |
| Randomized response, eps = 1 | 1.00 | 0.97 (1/40 over) | 5.33 (40/40 over) | E2-GDP false alarm |
| Subsampled Gaussian q=0.1, sigma=1, T=10 | 2.85 | 0.89 | GDP 1.35, PLD 2.09 | all 0/40 over |
| One run, Gaussian, n=10k, r=2.5k | 4.38 | | | E4 gaussian 4.03, E4 eps_delta 1.63, E3 1.63 |
| One run, randomized response, n=10k | 1.00 | | | E4 eps_delta 0.96, E4 gaussian 5.31 (false alarm) |

E3 with 1000 guesses / 730 correct: eps 0.876 at delta = 0, but adding abstained
canaries collapses it at delta = 1e-5 (0 at m = 10^6).

## Next steps (week 2)

1. Gate 1: train on real FashionMNIST, check accuracy and that eps matches the
   accountant; time one run (sets the multi-run budget: 2 worlds x N runs x time).
2. Gate 2: sanity suite at 40 seeds for all methods; E3/E4 eps vs number of canaries.
3. Done: white-box audits (whitebox*, audits/audit_sample.py and audit_gradient.py,
   view "steps"); every cell of {black, white} x {sample, gradient} x {multi, one run}
   exists for the linear model.
4. Black-box sample canaries (e.g. mislabeled images); optional checkpoint variant:
   pretrain without canaries, then train T' steps with them, score =
   loss(checkpoint) - loss(final), audit against the T'-step claim.
5. Pilot at eps = 8 for every cell, then the main grid; write paper sections 2-3.
