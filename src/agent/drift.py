"""Distribution drift (PSI / volatility ratio) and matured-label bias detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.config import FROZEN_POLICY, FrozenPolicy


@dataclass(frozen=True)
class DriftReport:
    """Measured data-distribution and matured-outcome drift assessment."""

    drift_detected: bool
    reason: str
    statistic: float
    threshold: float
    psi_return: float
    psi_volume: float
    volatility_ratio: float
    matured_count: int
    matured_brier: float | None
    signed_bias: float | None
    details: dict[str, Any]


def compute_psi(
    reference: np.ndarray,
    recent: np.ndarray,
    *,
    n_bins: int = 5,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index using quantile edges from reference only."""
    ref = reference[np.isfinite(reference)]
    rec = recent[np.isfinite(recent)]
    if ref.size < 10 or rec.size < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    rec_counts, _ = np.histogram(rec, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref.size, 1), eps, None)
    rec_pct = np.clip(rec_counts / max(rec.size, 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    rec_pct = rec_pct / rec_pct.sum()

    psi = float(np.sum((rec_pct - ref_pct) * np.log(rec_pct / ref_pct)))
    return max(0.0, psi)


def evaluate_drift(
    valid_bars: Sequence[Mapping[str, Any]],
    *,
    matured_outcomes: Sequence[Mapping[str, Any]] = (),
    policy: FrozenPolicy = FROZEN_POLICY,
) -> DriftReport:
    """Evaluate feature distribution drift and matured prediction bias on clean bars."""
    ordered = sorted((dict(b) for b in valid_bars), key=lambda b: b["date"])
    recent_w = policy.drift_recent_window
    ref_w = policy.drift_reference_window

    psi_ret = 0.0
    psi_vol = 0.0
    vol_ratio = 1.0

    if len(ordered) >= recent_w + 20:
        closes = np.asarray([float(b["close"]) for b in ordered], dtype=float)
        volumes = np.asarray([float(b["volume"]) for b in ordered], dtype=float)
        log_rets = np.diff(np.log(closes))
        log_vols = np.log1p(volumes[1:])

        recent_rets = log_rets[-recent_w:]
        ref_rets = log_rets[max(0, len(log_rets) - recent_w - ref_w) : -recent_w]

        recent_vols = log_vols[-recent_w:]
        ref_vols = log_vols[max(0, len(log_vols) - recent_w - ref_w) : -recent_w]

        psi_ret = compute_psi(ref_rets, recent_rets)
        psi_vol = compute_psi(ref_vols, recent_vols)

        ref_std = float(np.std(ref_rets))
        rec_std = float(np.std(recent_rets))
        if ref_std > 1e-8 and rec_std > 1e-8:
            vol_ratio = float(max(rec_std / ref_std, ref_std / rec_std))
        elif rec_std > 1e-8:
            vol_ratio = policy.vol_ratio_threshold

    matured_list = list(matured_outcomes)[-policy.drift_recent_window :]
    matured_count = len(matured_list)
    matured_brier: float | None = None
    signed_bias: float | None = None
    if matured_count >= policy.bias_min_matured:
        probs = np.asarray([float(m["probability_up"]) for m in matured_list], dtype=float)
        actuals = np.asarray([float(m["actual_up"]) for m in matured_list], dtype=float)
        matured_brier = float(np.mean((probs - actuals) ** 2))
        signed_bias = float(np.mean(probs - actuals))

    dist_psi_max = max(psi_ret, psi_vol)
    reasons: list[str] = []
    if dist_psi_max >= policy.psi_threshold:
        reasons.append(f"distribution_psi={dist_psi_max:.4f}>={policy.psi_threshold}")
    if vol_ratio >= policy.vol_ratio_threshold:
        reasons.append(f"volatility_ratio={vol_ratio:.4f}>={policy.vol_ratio_threshold}")
    if matured_brier is not None and matured_brier >= policy.bias_brier_threshold:
        reasons.append(
            f"matured_brier={matured_brier:.4f}>={policy.bias_brier_threshold}"
        )
    if signed_bias is not None and abs(signed_bias) >= policy.bias_abs_error_threshold:
        reasons.append(
            f"abs_bias={abs(signed_bias):.4f}>={policy.bias_abs_error_threshold}"
        )

    drift_detected = len(reasons) > 0
    statistic = max(dist_psi_max, (vol_ratio - 1.0) * 0.25)
    if matured_brier is not None:
        statistic = max(statistic, matured_brier)

    details = {
        "psi_return": round(psi_ret, 6),
        "psi_volume": round(psi_vol, 6),
        "psi_threshold": policy.psi_threshold,
        "volatility_ratio": round(vol_ratio, 6),
        "vol_ratio_threshold": policy.vol_ratio_threshold,
        "recent_window": recent_w,
        "reference_window": ref_w,
        "clean_bar_count": len(ordered),
        "matured_count": matured_count,
        "matured_brier": round(matured_brier, 6) if matured_brier is not None else None,
        "signed_bias": round(signed_bias, 6) if signed_bias is not None else None,
        "bias_brier_threshold": policy.bias_brier_threshold,
        "bias_abs_error_threshold": policy.bias_abs_error_threshold,
        "triggers": reasons,
    }

    return DriftReport(
        drift_detected=drift_detected,
        reason="; ".join(reasons) if reasons else "within_thresholds",
        statistic=round(float(statistic), 6),
        threshold=policy.psi_threshold,
        psi_return=round(psi_ret, 6),
        psi_volume=round(psi_vol, 6),
        volatility_ratio=round(vol_ratio, 6),
        matured_count=matured_count,
        matured_brier=round(matured_brier, 6) if matured_brier is not None else None,
        signed_bias=round(signed_bias, 6) if signed_bias is not None else None,
        details=details,
    )
