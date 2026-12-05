"""Strictly causal feature engineering and next-session label construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_2",
    "ret_5",
    "ret_10",
    "ret_20",
    "intraday_ret",
    "hl_range",
    "close_pos",
    "gap_open",
    "vol_5",
    "vol_20",
    "sma_ratio_5",
    "sma_ratio_20",
    "vol_ratio_5_20",
    "volume_log_ratio",
    "up_frac_20",
    "up_frac_60",
)

MIN_WARMUP_BARS: int = 21


@dataclass(frozen=True)
class FeatureFrameResult:
    """Prepared causal features and optional next-session labels."""

    dates: list[str]
    label_dates: list[str | None]
    X: pd.DataFrame
    y: pd.Series
    latest_feature_row: pd.DataFrame | None
    latest_date: str | None
    trained_through_max: str | None


def build_causal_features(bars: Sequence[Mapping[str, Any]]) -> FeatureFrameResult:
    """Build strictly causal features at each session t and next-session label y_t.

    For row t:
    - Features use only OHLCV observations from <= t.
    - Target y_t is 1.0 if close[t+1] > close[t], 0.0 if close[t+1] <= close[t],
      and NaN for the final visible bar t = N - 1.
    - label_date[t] is date[t+1] (the session when y_t becomes observable).
    """
    if not bars:
        empty_x = pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=float)
        empty_y = pd.Series(dtype=float)
        return FeatureFrameResult(
            dates=[],
            label_dates=[],
            X=empty_x,
            y=empty_y,
            latest_feature_row=None,
            latest_date=None,
            trained_through_max=None,
        )

    df = pd.DataFrame([dict(b) for b in bars]).sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    close = df["close"]
    prev_close = close.shift(1)
    log_close = np.log(close)
    ret_1 = log_close - log_close.shift(1)

    features = pd.DataFrame(index=df.index)
    features["ret_1"] = ret_1
    features["ret_2"] = log_close - log_close.shift(2)
    features["ret_5"] = log_close - log_close.shift(5)
    features["ret_10"] = log_close - log_close.shift(10)
    features["ret_20"] = log_close - log_close.shift(20)
    features["intraday_ret"] = (close - df["open"]) / df["open"]
    features["hl_range"] = (df["high"] - df["low"]) / close
    hl_span = (df["high"] - df["low"]).clip(lower=1e-8)
    features["close_pos"] = (close - df["low"]) / hl_span
    features["gap_open"] = (df["open"] - prev_close) / prev_close

    features["vol_5"] = ret_1.rolling(window=5, min_periods=5).std(ddof=0)
    features["vol_20"] = ret_1.rolling(window=20, min_periods=20).std(ddof=0)

    sma_5 = close.rolling(window=5, min_periods=5).mean()
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    features["sma_ratio_5"] = (close / sma_5) - 1.0
    features["sma_ratio_20"] = (close / sma_20) - 1.0

    vol_mean_5 = df["volume"].rolling(window=5, min_periods=5).mean()
    vol_mean_20 = df["volume"].rolling(window=20, min_periods=20).mean()
    features["vol_ratio_5_20"] = (vol_mean_5 + 1.0) / (vol_mean_20 + 1.0)
    features["volume_log_ratio"] = np.log((df["volume"] + 1.0) / (vol_mean_20 + 1.0))

    # Realized UP transitions up through session t (strictly <= t)
    realized_up = (close > prev_close).astype(float)
    realized_up.iloc[0] = np.nan
    features["up_frac_20"] = realized_up.rolling(window=20, min_periods=10).mean()
    features["up_frac_60"] = realized_up.rolling(window=60, min_periods=10).mean()

    # Next-session label: NaN on the final visible bar
    next_close = close.shift(-1)
    y = pd.Series(np.where(next_close.notna(), (next_close > close).astype(float), np.nan), index=df.index)
    next_dates = df["date"].shift(-1)

    valid_feature_mask = features[list(FEATURE_COLUMNS)].notna().all(axis=1)
    latest_idx = len(df) - 1
    latest_feature_row = (
        features.loc[[latest_idx], list(FEATURE_COLUMNS)].copy()
        if bool(valid_feature_mask.iloc[latest_idx])
        else None
    )

    labeled_mask = valid_feature_mask & y.notna()
    X_labeled = features.loc[labeled_mask, list(FEATURE_COLUMNS)].reset_index(drop=True)
    y_labeled = y.loc[labeled_mask].astype(int).reset_index(drop=True)
    dates_labeled = df.loc[labeled_mask, "date"].astype(str).tolist()
    label_dates_labeled = next_dates.loc[labeled_mask].astype(str).tolist()
    trained_through_max = label_dates_labeled[-1] if label_dates_labeled else None

    return FeatureFrameResult(
        dates=dates_labeled,
        label_dates=label_dates_labeled,
        X=X_labeled,
        y=y_labeled,
        latest_feature_row=latest_feature_row,
        latest_date=str(df.loc[latest_idx, "date"]),
        trained_through_max=trained_through_max,
    )


def compute_causal_baseline_probs(
    bars: Sequence[Mapping[str, Any]],
    window: int = 60,
    clip_low: float = 0.05,
    clip_high: float = 0.95,
) -> pd.Series:
    """Compute the causal historical UP fraction over up to `window` prior transitions.

    At row t, only transitions close[s] > close[s-1] for s <= t are visible.
    """
    if not bars:
        return pd.Series(dtype=float)
    df = pd.DataFrame([dict(b) for b in bars]).sort_values("date").reset_index(drop=True)
    close = df["close"].astype(float)
    realized_up = (close > close.shift(1)).astype(float)
    realized_up.iloc[0] = np.nan
    hist_up = realized_up.rolling(window=window, min_periods=1).mean().fillna(0.5)
    return hist_up.clip(lower=clip_low, upper=clip_high)
