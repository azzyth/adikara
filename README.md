# ADIKARA 2026: tweet likes prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-0B6B3A)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-yellow)](https://catboost.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Competition link: https://dm.helloprodigi.pro

This project predicts how many likes an Indonesian tweet will receive from six predictors (`username`, `post_date`, `text`, `media_type`, `client_device`) on 26,163 cleaned training rows and 5,969 test rows. Because the evaluation metric is RMSLE, the target is modeled in `log1p` space and every decision is evaluated there.

> Result: 20th out of 55 · CV RMSLE 1.3295 (5-fold, device-free NNLS blend) vs 2.3359 for the best constant baseline.

## The problem

Likes on X/Twitter are heavy-tailed and zero-inflated: median 156, max 47,952, skew 42, and 25.7% of tweets have zero likes. RMSLE scores order-of-magnitude error, so the optimal constant baseline is the mean of `log1p(likes)` rather than the raw mean or median:

| Baseline | CV RMSLE |
|---|---|
| mean in raw scale (175.1) | 2.65145 |
| median in raw scale (156) | 2.59908 |
| `expm1(mean log1p) = 49.23` | 2.33586 |

## What I shipped

A five-model stack blended with non-negative least squares, predicting in `log1p` space, clipped to `[0, 47952]`, and inverted with `expm1`:

| Model | CV RMSLE (5-fold) |
|---|---|
| Ridge α=5 on TF-IDF word 1-2gram + char 2-5gram + tabular | 1.4993 |
| LightGBM (3 seeds) | 1.3386 |
| CatBoost | 1.3393 |
| Hurdle LightGBM (`P(y>0) × E[log1p y \| y>0]`, 3 seeds) | 1.3342 |
| NNLS nested blend (no intercept) | 1.3295 |

Every experiment reuses the same frozen 5-fold split (`qcut(rank, 10)` bins into `StratifiedKFold(5, seed=42)`). Label-derived features (username target encoding, neighbor-in-time averages, and text scores) are computed per outer fold from training rows only and verified with a perturbation test so validation labels never leak into features. Because `log1p(0) = 0`, the hurdle identity `E[log1p y | x] = P(y>0|x) · E[log1p y | y>0, x]` holds exactly; 55% of squared error came from zero-like tweets, so splitting zero vs positive prediction helped directly. Changes only ship if the mean per-fold gain exceeds the standard deviation of per-fold differences, at least 4 of 5 folds improve, and no single fold drives the delta.

## The device leak in test

`client_device` looks strong in training (iOS tweets average `log1p` 4.72 vs Android 3.35), but it is shuffled independently of user and likes in the test set:

| Check | Train | Test |
|---|---|---|
| iOS share per user (same 11 accounts) | 0.18 to 0.45, varied | 0.19 to 0.21, uniform |
| Correlation of per-user shares train vs test | n/a | -0.123 |
| `@streamflixid` iOS share | 43.7% | 20.7% |
| `media_type` correlation train vs test (kept) | n/a | +0.932 |

Models that kept `client_device` looked 0.015 to 0.03 better on CV and dropped on the leaderboard. Removing `client_device` from every feature path brought CV in line with public LB (constant blend: LB 2.32966 vs CV 2.33586), while `media_type` remained consistent and stayed in.

I also tested and rejected device sample weights, adversarial weights, GroupKFold, three LightGBM tuning passes, 1h to 30h causal label windows, exact/near text-match features, and IndoBERTweet (text-only CV 1.5632).

## Reproduce

The pipeline runs end to end in `notebooks/adikara_likes_v5_device.ipynb` across phases FASE 0 to 10.

```bash
pip install -r requirements.txt
```

On Kaggle, attach the competition dataset via Add Input (the notebook locates `train.csv` under `/kaggle/input`) and run all cells (`RUN_TRANSFORMER=True` requires a GPU for the optional IndoBERTweet path). Locally, place `train.csv`, `test.csv`, and `sample_submission.csv` in the working directory (`DATA_DIR = "."`).

Raw competition data is excluded. `artifacts/metrics_summary_v5_device.csv` stores the per-experiment CV log, and `artifacts/decision_log_v3.md` documents data cleaning (3 mixed date formats, `Andorid`/`foto`/`vidio` typos, case-variant usernames like `@AuraMobileID`/`@AURAMOBILEID`, and adversarial AUC 0.637).

## Layout

```
adikara/
├─ notebooks/
│  └─ adikara_likes_v5_device.ipynb   # full pipeline (FASE 0-10)
├─ scripts/
│  └─ common.py                       # shared loading, cleaning, RMSLE
├─ artifacts/
│  ├─ metrics_summary_v5_device.csv   # CV log per experiment
│  └─ decision_log_v3.md              # decisions, evidence, rejected ideas
└─ assets/                            # EDA figures
```
