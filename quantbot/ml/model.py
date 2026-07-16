"""ML trade filter with honest validation.

The model is a FILTER, never a signal source: strategies decide, the model
may only veto. Validation is strict walk-forward — train on the past, test
on the strictly-later future, with an embargo gap of `horizon` bars so
overlapping labels can't leak between train and test.

If walk-forward AUC isn't meaningfully above coin-flip, the report says
"no reliable edge" and the filter should stay disabled. Memorizing history
is easy; predicting is not, and this module refuses to blur the two.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.ml.features import FEATURE_COLUMNS, build_dataset

log = logging.getLogger(__name__)

MODELS_DIR = Path("models")


@dataclass
class WalkForwardReport:
    folds: list[dict] = field(default_factory=list)
    mean_test_auc: float = float("nan")
    mean_test_accuracy: float = float("nan")
    mean_train_accuracy: float = float("nan")
    overfit_gap: float = float("nan")
    warnings: list[str] = field(default_factory=list)
    usable: bool = False

    def to_dict(self) -> dict:
        return {
            "folds": self.folds,
            "mean_test_auc": None if np.isnan(self.mean_test_auc) else round(self.mean_test_auc, 4),
            "mean_test_accuracy": None if np.isnan(self.mean_test_accuracy) else round(self.mean_test_accuracy, 4),
            "mean_train_accuracy": None if np.isnan(self.mean_train_accuracy) else round(self.mean_train_accuracy, 4),
            "overfit_gap": None if np.isnan(self.overfit_gap) else round(self.overfit_gap, 4),
            "warnings": self.warnings,
            "usable": self.usable,
        }


def _make_estimator(model_type: str):
    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is not installed; the ML module is optional — "
            "install it with: pip install scikit-learn") from exc
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42)
    # Shallow, heavily-regularized forest: the point is generalization.
    return RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=50,
        max_features="sqrt", random_state=42, n_jobs=-1)


class TradeFilterModel:
    def __init__(self, model_type: str = "random_forest",
                 threshold: float = 0.55, horizon: int = 12):
        self.model_type = model_type
        self.threshold = threshold
        self.horizon = horizon
        self.estimator = None
        self.version = "unfitted"

    # ------------------------------------------------------------------ #
    def walk_forward_validate(
        self, df: pd.DataFrame, n_folds: int = 5, min_train: int = 1000
    ) -> WalkForwardReport:
        from sklearn.metrics import accuracy_score, roc_auc_score

        X, y = build_dataset(df, horizon=self.horizon)
        report = WalkForwardReport()
        n = len(X)
        fold_size = (n - min_train) // n_folds if n > min_train else 0
        if fold_size < 100:
            report.warnings.append(
                f"Not enough data for walk-forward validation "
                f"({n} usable rows; need >= {min_train + 5 * 100}).")
            return report

        for k in range(n_folds):
            test_start = min_train + k * fold_size
            test_end = min(test_start + fold_size, n)
            # Embargo: drop `horizon` rows before the test block so
            # overlapping forward-return labels cannot leak into training.
            train_end = max(0, test_start - self.horizon)
            X_tr, y_tr = X.iloc[:train_end], y.iloc[:train_end]
            X_te, y_te = X.iloc[test_start:test_end], y.iloc[test_start:test_end]
            if y_tr.nunique() < 2 or y_te.nunique() < 2:
                continue

            est = _make_estimator(self.model_type)
            est.fit(X_tr, y_tr)
            train_acc = accuracy_score(y_tr, est.predict(X_tr))
            test_pred = est.predict(X_te)
            test_prob = est.predict_proba(X_te)[:, 1]
            fold = {
                "fold": k + 1,
                "train_rows": len(X_tr),
                "test_rows": len(X_te),
                "test_start": str(X_te.index[0]),
                "train_accuracy": round(float(train_acc), 4),
                "test_accuracy": round(float(accuracy_score(y_te, test_pred)), 4),
                "test_auc": round(float(roc_auc_score(y_te, test_prob)), 4),
            }
            report.folds.append(fold)

        if not report.folds:
            report.warnings.append("No valid folds produced.")
            return report

        report.mean_test_auc = float(np.mean([f["test_auc"] for f in report.folds]))
        report.mean_test_accuracy = float(np.mean([f["test_accuracy"] for f in report.folds]))
        report.mean_train_accuracy = float(np.mean([f["train_accuracy"] for f in report.folds]))
        report.overfit_gap = report.mean_train_accuracy - report.mean_test_accuracy

        if report.overfit_gap > 0.15:
            report.warnings.append(
                f"OVERFITTING: train accuracy exceeds out-of-sample accuracy by "
                f"{report.overfit_gap:.1%}. Do not trust this model.")
        if report.mean_test_auc < 0.53:
            report.warnings.append(
                f"NO RELIABLE EDGE: mean out-of-sample AUC {report.mean_test_auc:.3f} "
                f"is barely above coin-flip. Keep the ML filter disabled.")
        report.usable = report.mean_test_auc >= 0.53 and report.overfit_gap <= 0.15
        return report

    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> None:
        X, y = build_dataset(df, horizon=self.horizon)
        if len(X) < 500:
            raise ValueError(f"Not enough rows to fit ({len(X)}); need >= 500")
        self.estimator = _make_estimator(self.model_type)
        self.estimator.fit(X, y)
        self.version = f"{self.model_type}-h{self.horizon}-{len(X)}rows"

    def predict_long_proba(self, df: pd.DataFrame) -> float:
        """P(long profits net of costs over the horizon) for the latest bar."""
        if self.estimator is None:
            raise RuntimeError("Model not fitted/loaded")
        X, _ = build_dataset(df, horizon=self.horizon)
        if X.empty:
            raise ValueError("No valid feature row for the latest bar")
        return float(self.estimator.predict_proba(X.tail(1)[FEATURE_COLUMNS])[:, 1][0])

    def allows(self, df: pd.DataFrame, direction: int) -> tuple[bool, float]:
        """Veto check: longs need p >= threshold, shorts need p <= 1 - threshold."""
        p = self.predict_long_proba(df)
        ok = p >= self.threshold if direction == 1 else p <= 1.0 - self.threshold
        return ok, p

    # ------------------------------------------------------------------ #
    def save(self, symbol: str) -> Path:
        MODELS_DIR.mkdir(exist_ok=True)
        path = MODELS_DIR / f"filter_{symbol}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"estimator": self.estimator, "version": self.version,
                         "threshold": self.threshold, "horizon": self.horizon,
                         "model_type": self.model_type}, f)
        return path

    @classmethod
    def load(cls, symbol: str) -> "TradeFilterModel | None":
        path = MODELS_DIR / f"filter_{symbol}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            blob = pickle.load(f)
        model = cls(blob["model_type"], blob["threshold"], blob["horizon"])
        model.estimator = blob["estimator"]
        model.version = blob["version"]
        return model
