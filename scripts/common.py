"""Shared data loading, cleaning and metric utilities for the ADIKARA 2026 likes prediction.

Target metric: RMSLE  ->  train on log1p(y), invert with expm1, clip to [0, ...].
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUB_PATH = "sample_submission.csv"

FEATURES = ["username", "post_date", "text", "media_type", "client_device"]

MEDIA_MAP = {
    "foto": "photo",
    "vidio": "video",
    "carousell": "carousel",
    "tex only": "text_only",
}
DEVICE_MAP = {
    "andorid": "android",
    "web-app": "web app",
}

# target values below this are treated as sentinel / invalid
TARGET_MIN_VALID = 0


def rmsle(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


_WS_RE = re.compile(r"[\s\u00a0\u2000-\u200b\ufeff]+")


def _ws(s: pd.Series) -> pd.Series:
    """Collapse every unicode whitespace variant (nbsp, tab, newline) and trim."""
    lowered = s.fillna("").astype(str).str.lower()
    return lowered.map(lambda v: _WS_RE.sub(" ", v).strip())


def clean_target(raw: pd.Series) -> pd.Series:
    """'126 likes' / '0 score' / '140 pts' -> 126 / 0 / 140. Negative sentinels -> NaN."""
    num = raw.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0]
    y = pd.to_numeric(num, errors="coerce")
    y = y.where(y >= TARGET_MIN_VALID, np.nan)
    return y


_NONALNUM_RE = re.compile(r"[\W_]+")


def _norm_cat(raw: pd.Series) -> pd.Series:
    s = _ws(raw)
    s = s.map(lambda v: _NONALNUM_RE.sub(" ", v).strip())
    return s


def clean_media(raw: pd.Series) -> pd.Series:
    s = _norm_cat(raw)
    s = s.map(lambda v: MEDIA_MAP.get(v, v))
    return s.replace({"": "missing"})


def clean_device(raw: pd.Series) -> pd.Series:
    s = _norm_cat(raw)
    s = s.map(lambda v: DEVICE_MAP.get(v, v))
    return s.replace({"": "missing"})


def parse_dates(raw: pd.Series) -> tuple[pd.Series, dict]:
    """Three coexisting formats: ISO+tz, DD/MM/YYYY HH:MM:SS, unix epoch seconds."""
    s = raw.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    iso = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+\d{2}:\d{2}$")
    out.loc[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d %H:%M:%S%z", utc=True).dt.tz_localize(None)

    epoch = s.str.match(r"^\d{9,11}$")
    out.loc[epoch] = pd.to_datetime(s[epoch].astype("int64"), unit="s", utc=True).dt.tz_localize(None)

    slash = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}$")
    slash_vals = s[slash]
    first = slash_vals.str.slice(0, 2).astype(int)
    second = slash_vals.str.slice(3, 5).astype(int)
    # evidence for DD/MM: some rows have first component > 12
    dayfirst = bool((first > 12).any() or (second > 12).sum() == 0)
    out.loc[slash] = pd.to_datetime(
        slash_vals, format="%d/%m/%Y %H:%M:%S" if dayfirst else "%m/%d/%Y %H:%M:%S"
    )

    info = {
        "n_iso": int(iso.sum()),
        "n_epoch": int(epoch.sum()),
        "n_slash": int(slash.sum()),
        "slash_first_gt12": int((first > 12).sum()),
        "slash_second_gt12": int((second > 12).sum()),
        "dayfirst_used": dayfirst,
        "n_unparsed": int(out.isna().sum()),
    }
    return out, info


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH, dtype=str)
    test = pd.read_csv(TEST_PATH, dtype=str)
    sub = pd.read_csv(SUB_PATH)
    return train, test, sub


def load_clean(verbose: bool = True):
    train_raw, test_raw, sub = load_raw()

    parts = []
    for name, df in [("train", train_raw), ("test", test_raw)]:
        d = pd.DataFrame({"id": df["id"].astype(int)})
        d["username"] = df["username"].fillna("").astype(str).str.strip()
        d["post_date_raw"] = df["post_date"]
        d["post_date"], dinfo = parse_dates(df["post_date"])
        d["text"] = df["text"].fillna("").astype(str)
        d["media_type"] = clean_media(df["media_type"])
        d["client_device"] = clean_device(df["client_device"])
        if verbose:
            print(f"[{name}] date parse:", dinfo)
            print(f"[{name}] media_type:", d["media_type"].value_counts().to_dict())
            print(f"[{name}] client_device:", d["client_device"].value_counts().to_dict())
        parts.append(d)

    train, test = parts
    raw_y = clean_target(train_raw["likes"])
    train["target"] = raw_y
    return train, test, sub, train_raw, test_raw
