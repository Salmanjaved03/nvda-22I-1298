"""Out-of-sample evaluation metrics and fixed promotion/rejection gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from src.config import FROZEN_POLICY, FrozenPolicy


@dataclass(frozen=True)
class EvaluationMetrics:
    """Out-of-sample binary classification and calibration metrics."""

    n_samples: int
    brier_score: float
    baseline_brier_score: float
    brier_skill_score: float
    accuracy: float
    balanced_accuracy: float
    log_loss_value: float
    prob_mean: float
    prob_std: float
    positive_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "brier_score": round(self.brier_score, 6),
            "baseline_brier_score": round(self.baseline_brier_score, 6),
            "brier_skill_score": round(self.brier_skill_score, 6),
            "accuracy": round(self.accuracy, 6),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "log_loss": round(self.log_loss_value, 6),
            "prob_mean": round(self.prob_mean, 6),
            "prob_std": round(self.prob_std, 6),
            "positive_rate": round(self.positive_rate, 6),
        }


@dataclass(frozen=True)
class PromotionDecision:
    """Result of evaluating a candidate model against fixed quality gates."""

    approved: bool
    reason: str
    checks: dict[str, bool]


def compute_evaluation_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    baseline_prob: Sequence[float] | np.ndarray | None = None,
) -> EvaluationMetrics:
    """Compute Brier, skill vs causal baseline, accuracy, balanced accuracy, and log loss."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if y_arr.size == 0 or y_arr.size != p_arr.size:
        raise ValueError("y_true and y_prob must be non-empty and equal length.")
    if not np.all(np.isfinite(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("Predicted probabilities must be finite and in [0, 1].")

    brier = float(brier_score_loss(y_arr, p_arr))
    if baseline_prob is not None:
        base_arr = np.asarray(baseline_prob, dtype=float)
        baseline_brier = float(brier_score_loss(y_arr, base_arr))
    else:
        prior = float(np.clip(np.mean(y_arr), 0.05, 0.95))
        baseline_brier = float(brier_score_loss(y_arr, np.full_like(p_arr, prior)))

    if baseline_brier > 0:
        skill = float(1.0 - (brier / baseline_brier))
    else:
        skill = 1.0 if brier == 0.0 else 0.0

    y_pred = (p_arr > 0.5).astype(int)
    acc = float(accuracy_score(y_arr, y_pred))
    unique_classes = np.unique(y_arr)
    if len(unique_classes) >= 2:
        bal_acc = float(balanced_accuracy_score(y_arr, y_pred))
        ll = float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    else:
        bal_acc = acc
        ll = float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    return EvaluationMetrics(
        n_samples=int(y_arr.size),
        brier_score=brier,
        baseline_brier_score=baseline_brier,
        brier_skill_score=skill,
        accuracy=acc,
        balanced_accuracy=bal_acc,
        log_loss_value=ll,
        prob_mean=float(np.mean(p_arr)),
        prob_std=float(np.std(p_arr)),
        positive_rate=float(np.mean(y_arr)),
    )


def evaluate_promotion_gate(
    candidate_metrics: Mapping[str, Any],
    *,
    incumbent_metrics: Mapping[str, Any] | None = None,
    policy: FrozenPolicy = FROZEN_POLICY,
) -> PromotionDecision:
    """Decide whether a trained candidate model passes frozen quality gates."""
    n_samples = int(candidate_metrics.get("n_samples", 0))
    cand_brier = float(candidate_metrics.get("brier_score", 1.0))
    base_brier = float(candidate_metrics.get("baseline_brier_score", 1.0))
    prob_std = float(candidate_metrics.get("prob_std", 0.0))

    checks = {
        "sufficient_validation_samples": n_samples >= policy.min_validation_rows,
        "finite_brier": np.isfinite(cand_brier) and (0.0 <= cand_brier < 0.30),
        "non_degenerate_probabilities": np.isfinite(prob_std) and (prob_std >= policy.min_prob_std),
    }

    if incumbent_metrics is not None:
        inc_brier = float(incumbent_metrics.get("brier_score", 1.0))
        checks["beats_or_matches_incumbent"] = cand_brier <= inc_brier
        # Allow promotion when replacing a drift-degraded incumbent as long as candidate
        # does not regress beyond the looser of baseline or incumbent + margin.
        reference_ceiling = max(base_brier, inc_brier) + policy.max_brier_degradation
        checks["within_reference_ceiling"] = cand_brier <= reference_ceiling
    else:
        checks["within_baseline_margin"] = cand_brier <= (
            base_brier + policy.max_brier_degradation
        )

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        return PromotionDecision(
            approved=False,
            reason=f"Candidate rejected by gate checks: {', '.join(failed)}",
            checks=checks,
        )

    return PromotionDecision(
        approved=True,
        reason="Candidate passed all frozen calibration, non-degeneracy, and Brier quality checks.",
        checks=checks,
    )
