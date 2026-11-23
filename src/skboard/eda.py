"""DataRobot-style automatic EDA ("Data" tab): per-feature profile, univariate importance and data-quality flags.

Everything returned is JSON-serializable. Large datasets are sampled (DataRobot profiles a sample too).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MISSING = "=Missing="
OTHER = "=Otros="
DISGUISED = (-999999, -99999, -9999, -999, -99, -1, 999, 9999, 99999, 999999)


def _f(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def var_type(s: pd.Series) -> str:
    """Numeric, Categorical, Boolean, Date or Text (DataRobot's variable types)."""
    nn = s.dropna()
    if pd.api.types.is_bool_dtype(s) or (len(nn) and nn.nunique() == 2 and set(map(str, nn.unique())) <= {
            "True", "False", "true", "false", "0", "1", "0.0", "1.0", "S", "N", "Si", "No", "Y"}):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "Date"
    if pd.api.types.is_numeric_dtype(s):
        return "Numeric"
    sample = nn.astype(str).head(200)
    if len(sample) and pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9 \
            and sample.str.contains(r"[-/:]").mean() > 0.9:
        return "Date"
    if len(sample) and sample.str.len().mean() > 40 and sample.str.contains(" ").mean() > 0.5:
        return "Text"
    return "Categorical"


def _bins(s: pd.Series, kind: str, n_bins: int = 20, top: int = 20) -> tuple[pd.Series, list]:
    """Bin labels per row (missing -> MISSING) and the ordered list of labels."""
    if kind == "Numeric":
        x = pd.to_numeric(s, errors="coerce")
        valid = x.dropna()
        labels = pd.Series(MISSING, index=s.index, dtype="object")
        if valid.nunique() <= n_bins:
            labels[valid.index] = valid.map(lambda v: f"{v:g}")
            order = [f"{v:g}" for v in sorted(valid.unique())]
        else:
            q = pd.qcut(valid, n_bins, duplicates="drop")
            names = {iv: f"{iv.left:.4g} – {iv.right:.4g}" for iv in q.cat.categories}
            labels[valid.index] = q.map(names).astype(str)
            order = [names[iv] for iv in q.cat.categories]
    else:
        txt = s.astype("object").where(s.notna(), MISSING).astype(str)
        if kind == "Date":
            d = pd.to_datetime(s, errors="coerce", format="mixed")
            txt = d.dt.to_period("M").astype(str).where(d.notna(), MISSING)
        counts = txt[txt != MISSING].value_counts()
        keep = list(counts.index[:top])
        labels = txt.where(txt.isin(keep) | (txt == MISSING), OTHER)
        order = sorted(keep) if kind == "Date" else keep
        if (labels == OTHER).any():
            order.append(OTHER)
    if (labels == MISSING).any():
        order.append(MISSING)
    return labels, order


def _importance(labels: pd.Series, y: np.ndarray, task: str, seed: int = 0) -> float | None:
    """Univariate predictive power with 2-fold cross-fitting (bin means learned on one half, scored on the
    other), so high-cardinality columns are not rewarded for memorising. Binary: |Gini|; regression: R²."""
    if y is None or len(y) < 40:
        return None
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, len(y))
    lab = labels.to_numpy()
    scores, truth = np.empty(len(y)), y.astype(float)
    prior = truth.mean()
    for k in (0, 1):
        tr, te = fold != k, fold == k
        means = pd.Series(truth[tr]).groupby(lab[tr]).mean()
        scores[te] = pd.Series(lab[te]).map(means).fillna(prior).to_numpy()
    if task == "Binary":
        if truth.min() == truth.max():
            return None
        return float(abs(2 * roc_auc_score(truth, scores) - 1))
    ss_tot = ((truth - prior) ** 2).sum()
    return float(max(0.0, 1 - ((truth - scores) ** 2).sum() / ss_tot)) if ss_tot > 0 else None


def _flags(s: pd.Series, kind: str, importance: float | None, n: int) -> list[str]:
    out = []
    miss = s.isna().mean()
    nn = s.dropna()
    if importance is not None and importance >= 0.95:
        out.append("Posible fuga de target")
    if miss >= 0.5:
        out.append(f"Muchos faltantes ({miss:.0%})")
    if nn.nunique() <= 1 or (len(nn) and nn.value_counts(normalize=True).iloc[0] >= 0.995):
        out.append("Constante o casi constante")
    if kind == "Numeric" and len(nn):
        x = pd.to_numeric(nn, errors="coerce").dropna()
        disg = [v for v in DISGUISED if (x == v).mean() >= 0.01]
        if disg:
            out.append("Faltantes disfrazados (" + ", ".join(f"{v:g}" for v in disg) + ")")
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0 and ((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).mean() >= 0.01:
            out.append("Outliers")
        if (x == 0).mean() >= 0.5 and x.nunique() > 2:
            out.append(f"Exceso de ceros ({(x == 0).mean():.0%})")
        if pd.api.types.is_integer_dtype(nn) and nn.nunique() >= 0.95 * n and n > 100:
            out.append("Parece un ID")
    if kind in ("Categorical", "Text") and len(nn) and nn.nunique() >= 0.9 * len(nn) and len(nn) > 100:
        out.append("Parece un ID (casi todos los valores son únicos)")
    return out


def profile(df: pd.DataFrame, target: str | None = None, task: str | None = None, pos_label=None,
            max_rows: int = 100_000, seed: int = 0) -> dict:
    """Profile every column (EDA1) and, when the target is present, its univariate importance (EDA2)."""
    n_total = len(df)
    if n_total > max_rows:
        df = df.sample(max_rows, random_state=seed)
    df = df.reset_index(drop=True)
    y = None
    if target is not None and target in df.columns:
        ys = df[target]
        keep = ys.notna()
        df, ys = df[keep.to_numpy()].reset_index(drop=True), ys[keep].reset_index(drop=True)
        if task is None:
            task = "Binary" if ys.nunique() <= 2 else "Regression"
        pos = None
        if task == "Binary":
            pos = pos_label if pos_label is not None else sorted(ys.unique(), key=str)[-1]
            y = (ys.astype(str).str.strip() == str(pos).strip()).to_numpy().astype(float)
            if pd.api.types.is_numeric_dtype(ys) and isinstance(pos, (int, float, np.number)):
                y = (pd.to_numeric(ys) == float(pos)).to_numpy().astype(float)
        else:
            y = pd.to_numeric(ys, errors="coerce").to_numpy(dtype=float)
    n = len(df)
    feats = []
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        kind = var_type(s)
        labels, order = _bins(s, kind)
        imp = _importance(labels, y, task, seed) if y is not None and kind != "Text" else None
        row = {"feature": col, "type": kind, "unique": int(s.nunique(dropna=True)),
               "missing": int(s.isna().sum()), "missing_pct": float(s.isna().mean()), "importance": imp}
        if kind == "Numeric":
            x = pd.to_numeric(s, errors="coerce")
            row.update(mean=_f(x.mean()), std=_f(x.std()), median=_f(x.median()), min=_f(x.min()), max=_f(x.max()))
        else:
            vc = s.dropna().astype(str).value_counts()
            row.update(top=vc.index[0] if len(vc) else None, top_pct=_f(vc.iloc[0] / n) if len(vc) else None)
        grp = pd.DataFrame({"bin": labels, "t": y if y is not None else np.nan})
        agg = grp.groupby("bin", sort=False).agg(rows=("bin", "size"), target=("t", "mean"))
        row["histogram"] = [{"label": b, "rows": int(agg.loc[b, "rows"]),
                             "target": _f(agg.loc[b, "target"]) if y is not None else None}
                            for b in order if b in agg.index]
        row["flags"] = _flags(s, kind, imp, n)
        feats.append(row)
    top_imp = max((f["importance"] or 0 for f in feats), default=0)
    for f in feats:  # DataRobot shows importance relative to the strongest feature
        f["importance_norm"] = (f["importance"] / top_imp) if f["importance"] is not None and top_imp > 0 else None
    target_info = None
    if y is not None:
        target_info = {"name": target, "task": task, "rows": int(len(y))}
        if task == "Binary":
            target_info.update(positive_class=pos, positive_rate=_f(y.mean()))
        else:
            counts, edges = np.histogram(y[np.isfinite(y)], bins=30)
            target_info.update(mean=_f(np.nanmean(y)), std=_f(np.nanstd(y)), min=_f(np.nanmin(y)),
                               max=_f(np.nanmax(y)),
                               histogram=[{"label": f"{lo:.4g} – {hi:.4g}", "rows": int(c)}
                                          for c, lo, hi in zip(counts, edges[:-1], edges[1:])])
    return {"rows_total": int(n_total), "rows_profiled": int(n), "columns": int(len(feats)),
            "sampled": n_total > max_rows, "target": target_info, "features": feats}
