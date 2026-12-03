"""Reusable estimators that can be safely loaded by the prediction API."""

try:
    from xgboost import XGBClassifier as _XGBClassifier

    class BalancedXGBClassifier(_XGBClassifier):
        """Apply balanced sample weights for each fit, including CV folds."""
        def fit(self, X, y, **kwargs):
            from sklearn.utils.class_weight import compute_sample_weight
            kwargs.setdefault("sample_weight", compute_sample_weight("balanced", y))
            return super().fit(X, y, **kwargs)
except ImportError:
    BalancedXGBClassifier = None
