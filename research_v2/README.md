# Research v2: preliminary cohort-vintage stress test

Run from this directory. This branch supplements rather than replaces the legacy PoC.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --seeds 20 --seed-start 42 --T 1200 --workers 4 --output results/benchmark_all.csv
python summarize.py results/benchmark_all.csv
python compare_architectures.py
python maturity_diagnostic.py
python audit_data.py tests/fixtures/visits_synthetic.csv --cutoff '2026-01-01T12:00:00+07:00' --out results/audit_fixture
```

Locally tested with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, sklearn 1.8.0. Six automated tests passed. All data are synthetic. The attached research package delivered in chat contains per-seed outputs and expanded research protocol, novelty matrix, data-request specification and report. No real terminal extract is present. Do not commit raw terminal data.

## Decision

GO for problem-driven applied-CS methodology, subject to committee approval and preliminary real-data feasibility; HOLD for final defence approval. Do not require a novel general ML architecture. Do not claim an original deconvolution or guarantee of lag recovery.

200 simulated systems, ten scenarios, 20 seeds each, 1200 hours, 1200 method rows. Primary A→B only, common operational covariates and B/C cohort features. Gate-out+active MAE 8.236 min and correct raw lag 1/80; partial-cohort MAE 7.040 and 79/80; conditional AFT+cohort 7.048 and 80/80 (four single-direct-link scenarios). Neither AFT nor independent-visit approximate uncertainty is a consistent forecast improvement. 0/20 nonempty lag sets in null scenario for every method (not proof of nominal FPR). In persistent scenario only 3/20 cohort runs have singleton lag sets. Redundant sources often have ambiguous or absent incremental evidence; common latent drivers can produce predictive gain without causal edges. Retrospective oracle differs in information availability. The block bootstrap reports plausible maximizers, not all active lags, and is conditional on fitted models.

Secondary maturity-safe two-stage comparison: single-regime DGP overall MAE 6.089 vs unrestricted 6.537, high-regime 8.682 vs 9.934; two-stage worse overall in continuous, persistent, nonlinear interaction and null scenarios. Fixed settings; no nested tuning. Keep as optional estimator.

## Next gate

Run owner-approved audit for 4–8 overlapping weeks, then establish final horizon, resolution, case-mix controls, maturity gap and power. Formalise paired operational and retrospective lag-profile contrasts and abstention. Validate multiple lags separately, all six edges and inferential calibration in final study. Full-text Hu et al. (2026) and complete novelty mapping still outstanding. See decision note.
