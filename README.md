# ADIKARA 2026 — Tweet Likes Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-0B6B3A)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-yellow)](https://catboost.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

competition link: https://dm.helloprodigi.pro

Predicting how many **likes** an Indonesian tweet will collect from six predictors (`username`, `post_date`, `text`, `media_type`, `client_device`) — 26,163 training rows after cleaning, 5,969 test rows. Metric: **RMSLE**, so the target is modelled in `log1p` space and every decision is judged there.

> **Result:** **20th out of 55** · CV RMSLE **1.3295** (5-fold, device-free NNLS blend) vs **2.3359** for the best constant baseline.

## The problem

Likes on X/Twitter are a heavy-tailed, zero-inflated count: median 156, max 47,952, skew 42, and **25.7% of tweets have exactly zero likes**. RMSLE rewards getting the *order of magnitude* right, which changes everything downstream — the optimal constant is not the mean or median of likes, it is the mean of `log1p(likes)`:

| Baseline | CV RMSLE |
|---|---|
| mean in raw scale (175.1) | 2.65145 |
| median in raw scale (156) | 2.59908 |
| **`expm1(mean log1p) = 49.23`** | **2.33586** ← the number to beat |

## What I shipped

A five-model stack blended with non-negative least squares, predicting in `log1p` space, clipped back to `[0, 47952]` and inverted with `expm1`:

| Model | CV RMSLE (5-fold) |
|---|---|
| Ridge α=5 on TF-IDF word 1–2gram + char 2–5gram + tabular | 1.4993 |
| LightGBM (3 seeds) | 1.3386 |
| CatBoost | 1.3393 |
| Hurdle LightGBM — `P(y>0) × E[log1p y \| y>0]` (3 seeds) | 1.3342 |
| **NNLS nested blend (no intercept)** | **1.3295** |

- **Folds frozen once** (`qcut(rank, 10)` bins → `StratifiedKFold(5, seed=42)`) and reused by every experiment, so no result is an accident of the split.
- **Leak-free label features**: username target encoding, neighbour-in-time and text scores are all computed per outer fold from the training folds only, and pass a perturbation test (changing validation-fold labels leaves the features bit-identical).
- **Hurdle model**: because `log1p(0) = 0`, `E[log1p y | x] = P(y>0|x) · E[log1p y | y>0, x]` holds exactly; 55% of the squared error came from the zero rows, so splitting the problem was worth it.
- **Decision rule**: an experiment only *wins* if the mean per-fold gain exceeds the std of the per-fold differences, ≥4/5 folds improve, and the gain does not come from a single fold. Otherwise it is a tie and the simpler model ships.

## The part that actually mattered

`client_device` is a strong signal in training (iOS tweets average `log1p` 4.72 vs Android 3.35) — and it is **shuffled in the test set**, independently of user and of likes:

| Check | Train | Test |
|---|---|---|
| iOS share per user (same 11 accounts) | 0.18–0.45, varied | **0.19–0.21, uniform** |
| Correlation of per-user shares train↔test | — | **−0.123** |
| `@streamflixid` iOS share | 43.7% | 20.7% |
| `media_type` correlation train↔test (kept) | — | **+0.932** |

Models that used device looked 0.015–0.03 better on CV and then lost it on the leaderboard. Dropping `client_device` from every feature path makes the device-free CV an exact proxy for the LB — confirmed by two submissions (constant blend: LB 2.32966 vs CV 2.33586). `media_type`, by contrast, is genuine and stays.

Tried and rejected along the way: device sample weights and adversarial weights, GroupKFold, three LightGBM tunings, 1h–30h causal label windows, exact/near text-match features, and IndoBERTweet (text-only CV 1.5632, far behind the tabular stack).

## Reproduce

The pipeline is one notebook, `notebooks/adikara_likes_v5_device.ipynb`, whose cells map to phases FASE 0–10 and run in order.

```bash
pip install -r requirements.txt
```

- On Kaggle: add the competition dataset via **Add Input** (the notebook finds `train.csv` under `/kaggle/input`) and **Run All**. `RUN_TRANSFORMER=True` needs a GPU for the optional IndoBERTweet path.
- Locally: put `train.csv`, `test.csv` and `sample_submission.csv` in the working directory (`DATA_DIR = "."`).

Raw competition data is not included here. `artifacts/metrics_summary_v5_device.csv` holds the per-experiment CV log and `artifacts/decision_log_v3.md` the full audit trail (target cleaning, 3 mixed date formats, `Andorid`/`foto`/`vidio` type variants, case-variant usernames such as `@AuraMobileID` / `@AURAMOBILEID`, adversarial AUC 0.637).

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
