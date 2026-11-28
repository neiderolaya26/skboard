"""skboard — DataRobot-style leaderboard and insights for your own scikit-learn models.

    import skboard
    skboard.log_model("mi proyecto", "LGBM base", model,
                      X_valid=Xv, y_valid=yv, X_train=Xt, y_train=yt, pos_label=1)

Then: `uv run streamlit run app.py` in the skboard folder.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import pathlib
import re
import shutil
import time
import unicodedata
import uuid

import numpy as np
import pandas as pd

from . import eda as E
from . import insights as I

__all__ = ["log_model", "add_dataset", "add_backtest", "remove_backtest", "store_dir", "list_projects", "delete_model",
           "delete_project", "set_project_option"]

BACKTEST_PREFIX = "backtest:"
TASKS = {"binary": "Binary", "regression": "Regression"}
METRICS = {"Binary": ["AUC", "Gini Norm", "Kolmogorov-Smirnov", "LogLoss", "RMSE", "Area Under PR Curve",
                      "FVE Binomial", "Max MCC", "Rate@Top10%"],
           "Regression": ["RMSE", "MAE", "R Squared", "MAPE", "RMSLE"]}

# Same default for the logger (any project/venv) and the viewer, so both always meet.
DEFAULT_STORE = pathlib.Path.home() / ".skboard" / "store"


def store_dir(store: str | os.PathLike | None = None) -> pathlib.Path:
    return pathlib.Path(store or os.environ.get("SKBOARD_STORE") or DEFAULT_STORE)


def _slug(s: str) -> str:
    ascii_ = unicodedata.normalize("NFKD", s.strip()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", ascii_).strip("-").lower() or "proyecto"


def _project_dir(project: str, store=None, create: bool = False) -> pathlib.Path:
    """Folder of the project with exactly this name. Never reuses another project's folder:
    names that slugify alike (or to nothing, e.g. non-Latin) get a short hash suffix."""
    base = store_dir(store)
    if base.exists():
        for pj in base.glob("*/project.json"):
            try:
                if json.loads(pj.read_text(encoding="utf-8")).get("name") == project:
                    return pj.parent
            except (OSError, ValueError):
                continue
    if not create:
        raise ValueError(f"Project '{project}' not found in {base}")
    slug = _slug(project)
    if (base / slug).exists() or slug == "proyecto":
        slug = f"{slug}-{hashlib.sha1(project.encode('utf-8')).hexdigest()[:6]}"
    return base / slug


def _dump(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def _log(msg: str) -> None:
    """Print progress without failing on consoles that cannot encode the text (Windows cp1252)."""
    import sys

    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(msg.encode(enc, errors="replace").decode(enc, errors="replace"))


def _plain(v):
    """JSON-friendly hyperparameter value: scalars as-is, anything else as a short repr."""
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return repr(v)  # nan/inf: valid JSON and comparable with the default
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return repr(v)[:160]


def _hyperparams(model) -> dict:
    """Hyperparameters of the final estimator (what DataRobot's Advanced Tuning shows), its class defaults
    and the preprocessing steps of a Pipeline."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    out = {"estimator": type(est).__name__, "values": {}, "defaults": {}, "steps": []}
    try:
        out["values"] = {k: _plain(v) for k, v in est.get_params(deep=False).items()}
    except Exception:
        pass
    try:
        out["defaults"] = {k: _plain(v) for k, v in type(est)().get_params(deep=False).items()}
    except Exception:
        pass
    for name, step in (model.steps[:-1] if hasattr(model, "steps") else []):
        try:
            changed = {k: _plain(v) for k, v in step.get_params(deep=False).items()
                       if _plain(v) != _plain(type(step)().get_params(deep=False).get(k))}
        except Exception:
            changed = {}
        out["steps"].append({"name": name, "type": type(step).__name__,
                             "changed": {k: v for k, v in changed.items() if not hasattr(v, "fit")}})
    return out


def _model_type(model) -> str:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    return type(est).__name__


def _match_label(y, label) -> np.ndarray:
    """True where y equals `label`, tolerant to '1' vs 1 vs 1.0 and 'True' vs True (case-sensitive text)."""
    y = pd.Series(y).reset_index(drop=True)
    if isinstance(label, (bool, np.bool_)):
        txt = y.astype(str).str.strip().str.lower()
        return txt.isin(["true", "1", "1.0"] if label else ["false", "0", "0.0"]).to_numpy()
    if isinstance(label, (int, float, np.number)):
        return (pd.to_numeric(y, errors="coerce") == float(label)).to_numpy()
    return (y.astype(str).str.strip() == str(label).strip()).to_numpy()


def _binary_labels(y, pos_label, neg_label) -> tuple[np.ndarray, np.ndarray]:
    """(y01, recognized mask). Values that are neither class are NOT silently counted as negatives."""
    pos = _match_label(y, pos_label)
    neg = _match_label(y, neg_label) & ~pos
    return pos.astype(int), pos | neg


def _negative_class(model, pos_label):
    classes = list(getattr(model, "classes_", [0, 1]))  # same default as insights.positive_index
    others = [c for c in classes if str(c) != str(pos_label)]
    return others[0] if others else None


def _labeled(X: pd.DataFrame, y, task: str, pos_label=None, neg_label=None, what: str = "y"):
    """Drop rows without target (reported), reset indexes, map binary labels. Returns (X, y, n_dropped)."""
    X = X.reset_index(drop=True)
    ys = pd.Series(np.asarray(y)).reset_index(drop=True)
    if len(ys) != len(X):
        raise ValueError(f"{what} has {len(ys)} rows but its X has {len(X)}.")
    keep = ys.notna() & (ys.astype(str).str.strip() != "")
    if task == "Regression":
        num = pd.to_numeric(ys, errors="coerce")
        keep &= num.notna()
        return X[keep.to_numpy()].reset_index(drop=True), num[keep].to_numpy(dtype=float), int((~keep).sum())
    y01, known = _binary_labels(ys[keep], pos_label, neg_label)
    if not known.all():
        bad = sorted(map(str, ys[keep][~known].unique()))[:5]
        raise ValueError(f"{what} has values that are neither class {pos_label!r} nor {neg_label!r}: {bad}")
    if y01.min() == y01.max():
        raise ValueError(f"{what} needs both classes to evaluate a binary model; it only has {y01[0]!r}.")
    return X[keep.to_numpy()].reset_index(drop=True), y01, int((~keep).sum())


def _task_of(model, y) -> str:
    """Binary when the model has predict_proba and the target has two values; otherwise Regression."""
    vals = pd.Series(y).dropna().unique()
    if hasattr(model, "predict_proba"):
        n_classes = len(getattr(model, "classes_", vals))
        if n_classes <= 2 and len(vals) <= 2:
            return "Binary"
        raise ValueError(f"Multiclass models ({n_classes} classes) are not supported yet; only binary and regression.")
    from sklearn.base import is_classifier

    if is_classifier(model) or hasattr(model, "classes_"):
        raise ValueError(f"{_model_type(model)} is a classifier without predict_proba; skboard needs probabilities "
                         "(e.g. SVC(probability=True) or CalibratedClassifierCV). Pass task='Regression' only if "
                         "it really is a regressor.")
    if not pd.api.types.is_numeric_dtype(pd.Series(y).dropna()):
        raise ValueError("Only binary classification and numeric regression targets are supported.")
    return "Regression"


def _part(task: str, y, p, seed: int) -> dict:
    return (I.partition_insights(y, p, seed=seed) if task == "Binary"
            else I.regression_partition_insights(y, p, seed=seed))


def _effects_and_impact(model, X, y01, pos_idx, *, feature_impact=True, shap=True, effects_top=25, seed=0):
    cols = list(X.columns)
    fi = I.permutation_impact(model, X, y01, pos_idx, seed=seed) if feature_impact else None
    sh = I.shap_impact(model, X, pos_idx, seed=seed) if shap else None
    impact = {r["featureName"]: r["impactNormalized"] for r in fi} if fi else {}
    order = sorted(cols, key=lambda c: -impact.get(c, 0))[:effects_top]
    fe = I.feature_effects(model, X, y01, pos_idx, order, impact, seed=seed) if effects_top else []
    return fi, sh, fe


def _model_dir(project: str, model_ref: str, store=None) -> pathlib.Path:
    """Resolve a model by id, by number ('M3' or 3) or by its exact name."""
    models = _project_dir(project, store) / "models"
    ref_dir = models / str(model_ref)
    if str(model_ref).strip() and ref_dir.is_dir() and (ref_dir / "meta.json").exists() \
            and ref_dir.resolve().parent == models.resolve():
        return ref_dir
    ref = str(model_ref).strip()
    num = ref[1:] if ref[:1] in "mM" and ref[1:].isdigit() else ref
    for mj in models.glob("*/meta.json"):
        m = json.loads(mj.read_text(encoding="utf-8"))
        if str(m.get("number")) == num or m.get("name") == ref:
            return mj.parent
    raise ValueError(f"Model '{model_ref}' not found in project '{project}'")


def add_backtest(
    project: str,
    model_ref: str,
    data: pd.DataFrame,
    *,
    estimator=None,
    target: str = "Target",
    name: str = "Backtest OOT",
    feature_impact: bool = True,
    shap: bool = True,
    effects_top: int = 25,
    store=None,
    seed: int = 0,
) -> dict:
    """Score an external / out-of-time dataset with actuals and store every insight for it.

    Like DataRobot's external test: `data` must contain the model's features plus a target column
    (`target`, matched case-insensitively). Rows without a target are excluded. The fitted model is
    `estimator`, or the model.joblib saved with log_model(save_model=True). The result shows up as
    its own partition (metrics, ROC, lift, distribution, feature impact, feature effects).
    Re-using a name replaces that backtest. Returns a summary dict.
    """
    t0 = time.time()
    mdir = _model_dir(project, model_ref, store)
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    pinfo = json.loads((mdir.parents[1] / "project.json").read_text(encoding="utf-8"))
    cols = {c.lower(): c for c in data.columns}
    tcol = cols.get(target.lower())
    if tcol is None:
        raise ValueError(f"The dataset has no '{target}' column; it is required to evaluate the backtest.")
    missing = [f for f in meta["features"] if f not in data.columns]
    if missing:
        raise ValueError(f"The dataset is missing {len(missing)} model feature(s): {', '.join(missing[:15])}"
                         + (" …" if len(missing) > 15 else ""))
    task = pinfo.get("target_type", "Binary")
    if estimator is None:
        path = mdir / "model.joblib"
        if not path.exists():
            raise ValueError("This model was logged without save_model=True, so it cannot be reloaded. "
                             "Pass estimator=<fitted model> or log it again with save_model=True.")
        import joblib

        estimator = joblib.load(path)  # only load models you logged yourself (pickle)
    data = data.reset_index(drop=True)
    ys = data[tcol]
    present = ys.notna() & (ys.astype(str).str.strip() != "")
    unrecognized: list[str] = []
    if task == "Regression":
        num = pd.to_numeric(ys, errors="coerce")
        bad = present & num.isna()
        unrecognized = sorted(map(str, ys[bad].unique()))[:5]
        keep = present & num.notna()
        y01 = num[keep].to_numpy(dtype=float)
        if keep.sum() < 20:
            raise ValueError(f"The backtest needs at least 20 rows with a numeric '{tcol}'; got {int(keep.sum())}.")
    else:
        pos_label = pinfo["positive_class"]
        neg_label = pinfo.get("negative_class", _negative_class(estimator, pos_label))
        y_pos, known = _binary_labels(ys[present], pos_label, neg_label)
        unrecognized = sorted(map(str, ys[present][~known].unique()))[:5]
        keep = present.copy()
        keep[present] = known
        y01 = y_pos[known]
        if keep.sum() < 20 or y01.min() == y01.max():
            raise ValueError(f"The backtest needs both classes in '{tcol}' ({pos_label!r} and {neg_label!r}); "
                             f"got {int(y01.sum())} positives in {int(keep.sum())} recognized rows"
                             + (f" (unrecognized values: {unrecognized})" if unrecognized else "") + ".")
    dropped = int((~present).sum())
    n_unrecognized = int((present & ~keep).sum())
    X = data.loc[keep.to_numpy(), meta["features"]].reset_index(drop=True)
    pos_idx = I.positive_index(estimator, pinfo["positive_class"]) if task == "Binary" else None
    part = _part(task, y01, I.predict_pos(estimator, X, pos_idx), seed)
    fi, sh, fe = _effects_and_impact(estimator, X, y01, pos_idx, feature_impact=feature_impact, shap=shap,
                                     effects_top=effects_top, seed=seed)

    key = BACKTEST_PREFIX + name.strip()
    ins_path = mdir / "insights.json"
    ins = json.loads(ins_path.read_text(encoding="utf-8"))
    ins["partitions"][key] = part
    ins.setdefault("by_partition", {})[key] = {"feature_impact": fi, "shap_impact": sh, "feature_effects": fe}
    _dump(ins_path, ins)
    for m, v in part["metrics"].items():
        meta["metrics"].setdefault(m, {})[key] = v
    meta["rows"][key] = part["n"]
    info = {"name": name.strip(), "key": key, "rows": part["n"], "dropped_without_target": dropped,
            "dropped_unrecognized": n_unrecognized, "unrecognized_values": unrecognized,
            "positive_rate": part.get("positive_rate", part.get("mean_target")), "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1)}
    meta["backtests"] = [b for b in meta.get("backtests", []) if b["key"] != key] + [info]
    _dump(mdir / "meta.json", meta)
    m0 = "AUC" if task == "Binary" else "RMSE"
    _log(f"[skboard] {project} / {meta['name']} · {name}: {m0}={part['metrics'][m0]:.4f} "
          f"({part['n']:,} filas, {dropped:,} sin target"
          + (f", {n_unrecognized:,} con valores no reconocidos {unrecognized}" if n_unrecognized else "")
          + f") en {info['seconds']}s")
    return info


def remove_backtest(project: str, model_ref: str, name: str, store=None) -> None:
    mdir = _model_dir(project, model_ref, store)
    key = BACKTEST_PREFIX + name.strip()
    ins = json.loads((mdir / "insights.json").read_text(encoding="utf-8"))
    ins["partitions"].pop(key, None)
    ins.get("by_partition", {}).pop(key, None)
    _dump(mdir / "insights.json", ins)
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    for parts in meta["metrics"].values():
        parts.pop(key, None)
    meta["rows"].pop(key, None)
    meta["backtests"] = [b for b in meta.get("backtests", []) if b["key"] != key]
    _dump(mdir / "meta.json", meta)


def list_projects(store=None) -> list[str]:
    """Names of the projects in the store, as accepted by every other function (not their folder slugs)."""
    names = []
    for pj in store_dir(store).glob("*/project.json"):
        try:
            names.append(json.loads(pj.read_text(encoding="utf-8"))["name"])
        except (OSError, ValueError, KeyError):
            continue
    return sorted(names)


def add_dataset(project: str, data: pd.DataFrame, *, target: str | None = None, name: str = "Training",
                store=None, max_rows: int = 100_000) -> dict:
    """Automatic EDA of a dataset (DataRobot's "Data" tab) stored with the project.

    `target` defaults to the project's target; when the column is absent the profile has no importance
    (like DataRobot's EDA1). Re-using a name replaces that profile. Returns a small summary.
    """
    pdir = _project_dir(project, store)
    pinfo = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
    lower = {c.lower(): c for c in data.columns}
    if target:  # an explicit target is used as given (case-insensitive) or not at all: never another column
        tcol = target if target in data.columns else lower.get(str(target).lower())
    else:
        tcol = pinfo.get("target")
        tcol = tcol if tcol in data.columns else lower.get(str(tcol).lower()) or lower.get("target")
    prof = E.profile(data, tcol, pinfo.get("target_type"), pinfo.get("positive_class"), max_rows=max_rows)
    prof.update(name=name.strip(), created=_dt.datetime.now().isoformat(timespec="seconds"))
    (pdir / "eda").mkdir(exist_ok=True)
    fname = (_slug(name) or "dataset") + "-" + hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:6] + ".json"
    _dump(pdir / "eda" / fname, prof)
    return {"name": prof["name"], "rows": prof["rows_total"], "columns": prof["columns"],
            "with_target": prof["target"] is not None}


def set_project_option(project: str, *, high_is_bad: bool, store=None) -> None:
    """Which direction is 'worse' for decile ordering (decile 1 = worst).

    Binary: True when the positive class is the bad outcome (default, e.g. 'moroso', fraud);
    False when it is the good one (e.g. 'Pagado'). Regression: True when a high target is worse.
    """
    pj = _project_dir(project, store) / "project.json"
    pinfo = json.loads(pj.read_text(encoding="utf-8"))
    pinfo["high_is_bad"] = bool(high_is_bad)
    _dump(pj, pinfo)


def delete_project(project: str, store=None) -> bool:
    """Delete a whole project by its exact name. Returns False if it does not exist."""
    try:
        pdir = _project_dir(project, store)
    except ValueError:
        return False
    if pdir.resolve().parent != store_dir(store).resolve() or not (pdir / "project.json").exists():
        raise ValueError(f"Refusing to delete {pdir}: not a project folder of the store")
    shutil.rmtree(pdir)
    return True


def delete_model(project: str, model_ref: str, store=None) -> None:
    """Delete one model (by id, 'M3' or exact name). Refuses anything that is not a model folder."""
    if not str(model_ref).strip():
        raise ValueError("model_ref is empty")
    mdir = _model_dir(project, model_ref, store)
    if not (mdir / "meta.json").exists() or mdir.parent.name != "models":
        raise ValueError(f"'{model_ref}' is not a model of project '{project}'")
    shutil.rmtree(mdir)


def log_model(
    project: str,
    name: str,
    model,
    *,
    X_valid: pd.DataFrame,
    y_valid,
    X_train: pd.DataFrame | None = None,
    y_train=None,
    X_holdout: pd.DataFrame | None = None,
    y_holdout=None,
    cv: int | None = None,
    pos_label=1,
    featurelist: str | None = None,
    description: str = "",
    tags: dict | None = None,
    fit: bool = False,
    feature_impact: bool = True,
    shap: bool = True,
    effects_top: int = 25,
    save_model: bool = False,
    store=None,
    project_metric: str = "AUC",
    seed: int = 0,
    backtest: pd.DataFrame | None = None,
    backtest_target: str = "Target",
    backtest_name: str = "Backtest OOT",
    task: str | None = None,
    high_is_bad: bool | None = None,
) -> str:
    """Compute DataRobot-style insights for a binary classifier or a regressor and save them. Returns model_id.

    Classifiers must expose predict_proba/classes_ and regressors predict (sklearn, Pipeline, LightGBM,
    XGBoost...); the task is detected from the model and the target, or forced with task=.
    With fit=True it is fitted on X_train/y_train first. cv=k adds out-of-fold
    "Cross Validation" metrics computed on X_train with cloned models (k extra fits).
    Feature impact and feature effects are computed on the validation partition.
    backtest=<DataFrame with features + a Target column> also evaluates an out-of-time set
    (see add_backtest). save_model=True lets you add more backtests later from the viewer.
    """
    t0 = time.time()
    if task is not None:
        if str(task).lower() not in TASKS:
            raise ValueError(f"task must be 'Binary' or 'Regression', got {task!r}")
        task = TASKS[str(task).lower()]
    if fit:
        if X_train is None:
            raise ValueError("fit=True needs X_train/y_train")
        model.fit(X_train, y_train)
    task = task or _task_of(model, y_valid)
    if task == "Regression":
        pos_label = neg_label = None
        if project_metric == "AUC":
            project_metric = "RMSE"
        pos_idx = None
    else:
        pos_idx = I.positive_index(model, pos_label)
        neg_label = _negative_class(model, pos_label)
    if project_metric not in METRICS[task]:
        raise ValueError(f"project_metric must be one of {METRICS[task]} for {task}, got {project_metric!r}")

    existing = None
    try:
        existing = _project_dir(project, store)
    except ValueError:
        pass
    proj_dir = existing or _project_dir(project, store, create=True)
    pj = proj_dir / "project.json"
    target = getattr(y_valid, "name", None) or "target"
    if pj.exists():
        pinfo = json.loads(pj.read_text(encoding="utf-8"))
        if pinfo.get("target_type", "Binary") != task:
            raise ValueError(f"Project '{project}' is {pinfo.get('target_type', 'Binary')}, this model is {task}")
        if task == "Binary" and str(pinfo.get("positive_class")) != str(pos_label):
            raise ValueError(f"Project '{project}' uses positive class {pinfo['positive_class']!r}, got {pos_label!r}")
    else:
        pinfo = {"name": project, "slug": proj_dir.name, "target": target, "positive_class": pos_label,
                 "negative_class": neg_label, "target_type": task, "metric": project_metric,
                 "high_is_bad": (task == "Binary") if high_is_bad is None else bool(high_is_bad),
                 "created": _dt.datetime.now().isoformat(timespec="seconds")}

    # --- compute everything first; nothing is written until it all succeeded
    parts, dropped = {}, {}
    Xv, yv, dropped["validation"] = _labeled(X_valid, y_valid, task, pos_label, neg_label, "y_valid")
    cols = list(Xv.columns)
    parts["validation"] = _part(task, yv, I.predict_pos(model, Xv, pos_idx), seed)
    Xt = None
    if X_train is not None:
        Xt, yt, dropped["training"] = _labeled(X_train, y_train, task, pos_label, neg_label, "y_train")
        parts["training"] = _part(task, yt, I.predict_pos(model, Xt, pos_idx), seed)
        if cv:
            from sklearn.base import clone
            from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

            if task == "Binary":
                oof = cross_val_predict(clone(model), Xt, np.where(yt == 1, pos_label, neg_label),
                                        method="predict_proba",
                                        cv=StratifiedKFold(cv, shuffle=True, random_state=seed))[:, pos_idx]
            else:
                oof = cross_val_predict(clone(model), Xt, yt, cv=KFold(cv, shuffle=True, random_state=seed))
            parts["crossValidation"] = _part(task, yt, oof, seed)
    Xh = None
    if X_holdout is not None:
        Xh, yh, dropped["holdout"] = _labeled(X_holdout, y_holdout, task, pos_label, neg_label, "y_holdout")
        parts["holdout"] = _part(task, yh, I.predict_pos(model, Xh, pos_idx), seed)

    fi, sh, fe = _effects_and_impact(model, Xv, yv, pos_idx, feature_impact=feature_impact, shap=shap,
                                     effects_top=effects_top, seed=seed)
    try:
        params = {k: repr(v)[:200] for k, v in model.get_params(deep=False).items()}
    except Exception:
        params = {}
    hyperparams = _hyperparams(model)
    try:
        from sklearn.utils import estimator_html_repr

        blueprint = estimator_html_repr(model)
    except Exception:
        blueprint = None

    # --- write
    (proj_dir / "models").mkdir(parents=True, exist_ok=True)
    numbers = []
    for mj in (proj_dir / "models").glob("*/meta.json"):
        try:
            numbers.append(int(json.loads(mj.read_text(encoding="utf-8")).get("number", 0)))
        except (OSError, ValueError, TypeError):
            continue
    mid = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    mdir = proj_dir / "models" / mid
    n_train = len(Xt) if Xt is not None else None
    n_total = sum(len(x) for x in (Xt, Xv, Xh) if x is not None)
    meta = {
        # numbers are never reused, even after deleting the last model: 'M3' keeps meaning one model
        "model_id": mid, "number": max(numbers + [int(pinfo.get("last_number") or 0)], default=0) + 1, "name": name, "model_type": _model_type(model),
        "description": description, "tags": tags or {}, "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "featurelist": featurelist or f"Todas ({len(cols)})", "features": cols,
        "rows": {k: v["n"] for k, v in parts.items()},
        "dropped_without_target": {k: v for k, v in dropped.items() if v},
        "sample_pct": round(100 * n_train / n_total, 2) if n_train else None,
        "metrics": {m: {p_: parts[p_]["metrics"][m] for p_ in parts} for m in parts["validation"]["metrics"]},
        "params": params, "hyperparams": hyperparams, "seconds": None,
    }
    mdir.mkdir(parents=True)
    try:
        _dump(mdir / "insights.json", {"partitions": parts, "feature_impact": fi, "shap_impact": sh,
                                        "feature_effects": fe})
        if blueprint:
            (mdir / "blueprint.html").write_text(blueprint, encoding="utf-8")
        if save_model:
            import joblib

            joblib.dump(model, mdir / "model.joblib")
        meta["seconds"] = round(time.time() - t0, 1)
        _dump(mdir / "meta.json", meta)
        if pj.exists():  # re-read: the viewer may have changed an option meanwhile
            pinfo = json.loads(pj.read_text(encoding="utf-8"))
        pinfo["last_number"] = meta["number"]
        _dump(pj, pinfo)
    except BaseException:
        shutil.rmtree(mdir, ignore_errors=True)  # no half-written model folders
        raise
    m0 = "AUC" if task == "Binary" else "RMSE"
    v0 = meta["metrics"][m0]["validation"]
    lost = sum(dropped.values())
    _log(f"[skboard] {project} / {name}: {m0} val={'n/a' if v0 is None else f'{v0:.4f}'} "
          f"({meta['seconds']}s)" + (f", {lost:,} filas sin target excluidas" if lost else "") + f" -> {mid}")
    if not (proj_dir / "eda").exists():  # first model of the project: profile its training data
        try:
            src_X, src_y = (Xt, yt) if Xt is not None else (Xv, yv)
            raw_y = (np.where(src_y == 1, pos_label, neg_label) if task == "Binary" else src_y)
            add_dataset(project, src_X.assign(**{pinfo["target"]: raw_y}), target=pinfo["target"],
                        name="Training" if Xt is not None else "Validation", store=store)
        except Exception as e:  # the EDA is a convenience; never fail a model log because of it
            _log(f"[skboard] EDA no calculado: {e}")
    if backtest is not None:
        add_backtest(project, mid, backtest, estimator=model, target=backtest_target, name=backtest_name,
                     feature_impact=feature_impact, shap=shap, effects_top=effects_top, store=store, seed=seed)
    return mid
