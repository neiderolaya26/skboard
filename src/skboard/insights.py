"""DataRobot-style insights for fitted binary classifiers and regressors with a scikit-learn API.

Convention: pos_idx is the positive-class column of predict_proba for binary models and None
for regression (then predictions come from model.predict).

All outputs are plain JSON-serializable dicts/lists, shaped like DataRobot's API
so the viewer can render them the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, log_loss, mean_absolute_error, r2_score, roc_auc_score,
                             roc_curve)

MISSING = "=Missing="
OTHER = "=Otros="


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def positive_index(model, pos_label) -> int:
    classes = list(getattr(model, "classes_", [0, 1]))
    if pos_label not in classes:
        raise ValueError(f"pos_label={pos_label!r} is not in model.classes_={classes}")
    return classes.index(pos_label)


def predict_pos(model, X, pos_idx: int | None) -> np.ndarray:
    if pos_idx is None:
        return np.asarray(model.predict(X), dtype=float).ravel()
    return np.asarray(model.predict_proba(X))[:, pos_idx]


def _rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# ------------------------------------------------------------------ metrics / ROC / lift


def roc_points(y: np.ndarray, p: np.ndarray, n: int = 120) -> list[dict]:
    """Confusion-matrix stats at ~n thresholds (quantiles of the predictions)."""
    ths = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, n)), [0.0, 1.0 + 1e-9]]))
    P, N = y.sum(), len(y) - y.sum()
    out = []
    for t in ths:
        pred = p >= t
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn, tn = P - tp, N - fp
        tpr = tp / P if P else 0.0
        fpr = fp / N if N else 0.0
        ppv = tp / (tp + fp) if tp + fp else None
        npv = tn / (tn + fn) if tn + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / den if den else 0.0
        out.append({
            "threshold": float(t), "true_positive_score": tp, "false_positive_score": fp,
            "true_negative_score": float(tn), "false_negative_score": float(fn),
            "true_positive_rate": tpr, "false_positive_rate": fpr, "true_negative_rate": 1 - fpr,
            "positive_predictive_value": ppv, "negative_predictive_value": npv,
            "f1_score": f1, "accuracy": (tp + tn) / len(y), "matthews_correlation_coefficient": float(mcc),
            "fraction_predicted_as_positive": float(pred.mean()),
            "lift_positive": (ppv / (P / len(y))) if ppv is not None and P else None,
        })
    return out


def metrics(y: np.ndarray, p: np.ndarray, points: list[dict]) -> dict:
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    ll = log_loss(y, pc, labels=[0, 1])
    base = np.clip(y.mean(), 1e-15, 1 - 1e-15)
    ll0 = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return {
        "AUC": _f(auc), "Gini Norm": _f(2 * auc - 1), "Kolmogorov-Smirnov": _f(np.max(tpr - fpr)),
        "LogLoss": _f(ll), "RMSE": _f(np.sqrt(np.mean((y - p) ** 2))),
        "Area Under PR Curve": _f(average_precision_score(y, p)),
        "FVE Binomial": _f(1 - ll / ll0) if ll0 else None,
        "Max MCC": _f(max(pt["matthews_correlation_coefficient"] for pt in points)),
        "Rate@Top10%": _f(_top_rate(y, p, 0.10)),
    }


def _sorted_tie_averaged(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by prediction and give every row of a tie group the group's mean actual.

    Without this, rows with the same prediction are split across bins in their original order
    (e.g. a dataset concatenated positives-then-negatives), and a model with few distinct scores
    shows a fake slope.
    """
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], np.asarray(y, dtype=float)[order]
    _, inv, counts = np.unique(ps, return_inverse=True, return_counts=True)
    ys = (np.bincount(inv, weights=ys) / counts)[inv]
    return ps, ys


def _top_rate(y: np.ndarray, p: np.ndarray, frac: float) -> float:
    """Mean actual in exactly ceil(frac * n) rows with the highest predictions (ties averaged)."""
    ps, ys = _sorted_tie_averaged(y, p)
    k = max(1, int(np.ceil(frac * len(ys))))
    return float(ys[-k:].mean())


def lift_bins(y: np.ndarray, p: np.ndarray, n: int = 60) -> list[dict]:
    ps, ys = _sorted_tie_averaged(y, np.asarray(p, dtype=float))
    out = []
    for idx in np.array_split(np.arange(len(ps)), min(n, len(ps))):
        if len(idx):
            out.append({"actual": float(ys[idx].mean()), "predicted": float(ps[idx].mean()),
                        "bin_weight": float(len(idx))})
    return out


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    nz = y != 0
    out = {
        "RMSE": _f(_rmse(y, p)), "MAE": _f(mean_absolute_error(y, p)), "R Squared": _f(r2_score(y, p)),
        "MAPE": _f(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100) if nz.any() else None,
        "RMSLE": _f(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.clip(p, 0, None))) ** 2))) if (y >= 0).all() else None,
    }
    return out


def regression_partition_insights(y, p, max_points: int = 3000, max_dist: int = 5000, seed: int = 0) -> dict:
    """Metrics, lift (actual vs predicted by prediction bins) and samples for residual/distribution charts."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    pts = rng.choice(len(y), max_points, replace=False) if len(y) > max_points else np.arange(len(y))
    dist = rng.choice(len(y), max_dist, replace=False) if len(y) > max_dist else np.arange(len(y))
    return {
        "n": int(len(y)), "mean_target": float(y.mean()), "metrics": regression_metrics(y, p),
        "lift": lift_bins(y, p),
        "residuals": {"predicted": p[pts].tolist(), "actual": y[pts].tolist()},
        "distribution": {"predicted": p[dist].tolist(), "actual": y[dist].tolist()},
    }


def partition_insights(y, p, max_dist: int = 5000, seed: int = 0) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pts = roc_points(y, p)
    m = metrics(y, p, pts)
    rng = np.random.default_rng(seed)

    def sample(a):
        return [float(v) for v in (rng.choice(a, max_dist, replace=False) if len(a) > max_dist else a)]

    return {
        "n": int(len(y)), "positive_rate": float(y.mean()), "metrics": m,
        "roc": {"auc": m["AUC"], "ks": m["Kolmogorov-Smirnov"], "points": pts,
                "pos": sample(p[y == 1]), "neg": sample(p[y == 0])},
        "lift": lift_bins(y, p),
    }


# ------------------------------------------------------------------ feature impact


def permutation_impact(model, X: pd.DataFrame, y, pos_idx: int | None, n_repeats: int = 3,
                       max_rows: int = 5000, seed: int = 0) -> list[dict]:
    """DataRobot-style Feature Impact: loss of accuracy when one column is shuffled
    (AUC drop for binary, RMSE increase for regression)."""
    rng = np.random.default_rng(seed)
    regression = pos_idx is None
    y = np.asarray(y, dtype=float) if regression else np.asarray(y).astype(int)

    def loss(pred):  # higher = worse
        return _rmse(y, pred) if regression else -roc_auc_score(y, pred)

    if len(X) > max_rows:
        idx = rng.choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    X = X.reset_index(drop=True)
    base = loss(predict_pos(model, X, pos_idx))
    rows = []
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = X[col].sample(frac=1.0, random_state=int(rng.integers(1e9))).to_numpy()
            drops.append(loss(predict_pos(model, Xp, pos_idx)) - base)
        rows.append({"featureName": col, "impactUnnormalized": float(np.mean(drops)),
                     "impactStd": float(np.std(drops))})
    top = max((r["impactUnnormalized"] for r in rows), default=0.0)
    for r in rows:  # if no feature helps (top <= 0), nothing is "100 %"
        r["impactNormalized"] = r["impactUnnormalized"] / top if top > 0 else 0.0
    return sorted(rows, key=lambda r: -r["impactUnnormalized"])


def shap_impact(model, X: pd.DataFrame, pos_idx: int | None, max_rows: int = 2000, seed: int = 0) -> dict | None:
    """Mean |SHAP| per feature, on the raw columns. Native contributions for LightGBM/XGBoost,
    `shap` (if installed) for tree models; None when not possible (e.g. pipelines with encoders)."""
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    contrib = None
    try:
        if hasattr(model, "booster_"):  # LightGBM sklearn API
            contrib = np.asarray(model.predict(X, pred_contrib=True))[:, :-1]
        elif hasattr(model, "get_booster"):  # XGBoost sklearn API
            import xgboost as xgb

            contrib = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]
    except Exception:
        contrib = None
    if contrib is None:
        try:
            import shap  # optional extra

            sv = shap.TreeExplainer(model)(X)
            vals = sv.values
            contrib = vals[:, :, pos_idx] if vals.ndim == 3 and pos_idx is not None else vals
        except Exception:
            return None
    if contrib.shape[1] != X.shape[1]:
        return None
    imp = np.abs(contrib).mean(axis=0)
    top = imp.max() or 1.0
    rows = [{"feature_name": c, "impact_unnormalized": float(v), "impact_normalized": float(v / top)}
            for c, v in zip(X.columns, imp)]
    return {"rows": sorted(rows, key=lambda r: -r["impact_unnormalized"]), "n_rows": int(len(X))}


# ------------------------------------------------------------------ feature effects


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def feature_effects(model, X: pd.DataFrame, y, pos_idx: int | None, features: list[str], impact: dict[str, float],
                    n_grid: int = 20, pdp_rows: int = 1000, seed: int = 0) -> list[dict]:
    """Partial dependence + predicted vs actual per bin, in DataRobot's feature_effects shape."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    pred = pd.Series(predict_pos(model, X, pos_idx), index=X.index)
    sample = X.sample(min(pdp_rows, len(X)), random_state=seed)
    out = []
    for col in features:
        s = X[col]
        numeric = _is_numeric(s)
        if numeric:
            valid = s.dropna()
            if valid.nunique() <= n_grid:
                bins = s.astype("object").where(s.notna(), MISSING)
                grid = sorted(valid.unique().tolist())
            else:
                q = pd.qcut(valid, n_grid, duplicates="drop")
                med = valid.groupby(q, observed=True).median()
                bins = pd.Series(MISSING, index=s.index, dtype="object")
                bins[valid.index] = q.map(med).astype(float)
                grid = med.tolist()
        else:
            ss = s.astype("object").where(s.notna(), MISSING)
            top = ss.value_counts().index[:n_grid].tolist()
            bins = ss.where(ss.isin(top), OTHER)
            grid = [v for v in top if v != MISSING]
        pva = []
        for label, idx in bins.groupby(bins, sort=False).groups.items():
            pva.append({"label": str(label), "predicted": float(pred[idx].mean()),
                        "actual": float(y[idx].mean()), "row_count": int(len(idx))})
        pdp = []
        targets = list(grid) + ([np.nan] if s.isna().any() else [])
        for v in targets:
            Xs = sample.copy()
            Xs[col] = v
            try:
                pdp.append({"label": MISSING if (isinstance(v, float) and np.isnan(v)) else str(v),
                            "dependence": float(predict_pos(model, Xs, pos_idx).mean())})
            except Exception:
                continue  # e.g. value the model cannot take (NaN without imputer)
        out.append({"feature_name": col, "feature_type": "numeric" if numeric else "categorical",
                    "feature_impact_score": impact.get(col, 0.0),
                    "partial_dependence": {"data": pdp}, "predicted_vs_actual": {"data": pva}})
    return out
