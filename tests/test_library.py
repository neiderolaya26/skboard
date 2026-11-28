"""Library behaviour: metrics, labels, project/model housekeeping and EDA (regressions found in the audit)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import skboard
from skboard import eda as E
from skboard import insights as I

rng = np.random.default_rng(0)
N = 2000
X = pd.DataFrame({"x1": rng.normal(size=N), "x2": rng.normal(size=N)})
Y = pd.Series((rng.random(N) < 1 / (1 + np.exp(-X.x1))).astype(int), name="malo")
MODEL = LogisticRegression().fit(X, Y)


def test_metrics_match_sklearn():
    p = MODEL.predict_proba(X)[:, 1]
    part = I.partition_insights(Y.to_numpy(), p)
    assert part["metrics"]["AUC"] == pytest.approx(roc_auc_score(Y, p), abs=1e-12)
    assert part["metrics"]["Gini Norm"] == pytest.approx(2 * roc_auc_score(Y, p) - 1, abs=1e-12)


def test_lift_with_ties_is_order_independent():
    y = np.r_[np.zeros(700), np.ones(300)]
    flat = [b["actual"] for b in I.lift_bins(y, np.full(1000, 0.2), n=10)]
    assert np.allclose(flat, 0.3)
    p4 = np.repeat([0.1, 0.3, 0.5, 0.7], 250)
    yy = (rng.random(1000) < p4).astype(float)
    order = np.argsort(yy, kind="mergesort")
    assert np.allclose([b["actual"] for b in I.lift_bins(yy[order], p4[order], 10)],
                       [b["actual"] for b in I.lift_bins(yy, p4, 10)])


def test_feature_impact_never_normalizes_by_negative_max():
    class Const:
        classes_ = np.array([0, 1])

        def predict_proba(self, X_):
            q = np.full(len(X_), 0.5) + 1e-9 * np.arange(len(X_))
            return np.c_[1 - q, q]

    fi = I.permutation_impact(Const(), X.head(500), Y.head(500).to_numpy(), 1, n_repeats=2)
    assert all(r["impactNormalized"] <= 1 for r in fi)


def test_missing_targets_excluded_and_reported(tmp_path):
    yv = Y.astype(float).copy()
    yv.iloc[:300] = np.nan
    skboard.log_model("p", "lr", MODEL, X_valid=X, y_valid=yv, store=tmp_path)
    meta = json.loads(next(tmp_path.glob("*/models/*/meta.json")).read_text(encoding="utf-8"))
    assert meta["rows"]["validation"] == 1700
    assert meta["dropped_without_target"] == {"validation": 300}


def test_backtest_unrecognized_labels_are_excluded(tmp_path):
    mid = skboard.log_model("p", "lr", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    bt = X.assign(Target=Y.astype(object))
    bt.loc[:499, "Target"] = "pendiente"
    info = skboard.add_backtest("p", mid, bt, estimator=MODEL, name="oot", store=tmp_path)
    assert info["rows"] == 1500 and info["dropped_unrecognized"] == 500
    assert info["positive_rate"] == pytest.approx(Y.iloc[500:].mean())


def test_validation_errors(tmp_path):
    y3 = pd.Series(rng.integers(0, 3, N))
    with pytest.raises(ValueError, match="Multiclass"):
        skboard.log_model("m", "x", LogisticRegression().fit(X, y3), X_valid=X, y_valid=y3, store=tmp_path)
    with pytest.raises(ValueError, match="project_metric"):
        skboard.log_model("m", "x", MODEL, X_valid=X, y_valid=Y, project_metric="KS", store=tmp_path)
    with pytest.raises(ValueError, match="both classes"):
        skboard.log_model("m", "x", MODEL, X_valid=X, y_valid=pd.Series(np.zeros(N, int)), store=tmp_path)
    assert not any(tmp_path.glob("*/project.json"))  # nothing half-written


def test_numbering_slugs_and_safe_delete(tmp_path):
    for i in range(3):
        skboard.log_model("p", f"m{i}", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    skboard.delete_model("p", "M2", store=tmp_path)
    skboard.log_model("p", "m3", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    nums = sorted(json.loads(f.read_text())["number"] for f in tmp_path.glob("p/models/*/meta.json"))
    assert nums == [1, 3, 4]
    for bad in ("", ".."):
        with pytest.raises(ValueError):
            skboard.delete_model("p", bad, store=tmp_path)
    for name in ("riesgo año", "riesgo a o", "信用", "风险"):
        skboard.log_model(name, "x", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    dirs = {json.loads(p.read_text(encoding="utf-8"))["name"]: p.parent.name for p in tmp_path.glob("*/project.json")}
    assert len({dirs[n] for n in ("riesgo año", "riesgo a o", "信用", "风险")}) == 4


def test_unpicklable_model_leaves_no_half_written_folder(tmp_path):
    class Unpicklable(DecisionTreeClassifier):
        def __reduce__(self):
            raise TypeError("cannot pickle")

    skboard.log_model("p", "ok", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    with pytest.raises(TypeError):
        skboard.log_model("p", "bad", Unpicklable(max_depth=2).fit(X, Y), X_valid=X, y_valid=Y,
                          save_model=True, store=tmp_path)
    assert len(list((tmp_path / "p" / "models").iterdir())) == 1


def test_hyperparams_are_the_estimator_ones(tmp_path):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    m = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(learning_rate=0.05)).fit(X, Y)
    hp = skboard._hyperparams(m)
    assert hp["estimator"] == "HistGradientBoostingClassifier"
    assert hp["values"]["learning_rate"] == 0.05 and hp["defaults"]["learning_rate"] == 0.1
    assert hp["steps"] == [{"name": "simpleimputer", "type": "SimpleImputer", "changed": {"strategy": "median"}}]


def test_eda_flags_and_importance():
    df = X.assign(Target=Y)
    df["id_cliente"] = np.arange(N) + 100_000
    df["fuga"] = Y * 10 + rng.normal(0, 0.1, N)
    df["codigo"] = np.where(rng.random(N) < 0.05, -999, rng.normal(50, 5, N))
    prof = E.profile(df, "Target", "Binary", 1)
    feats = {f["feature"]: f for f in prof["features"]}
    assert "Posible fuga de target" in feats["fuga"]["flags"]
    assert "Parece un ID" in feats["id_cliente"]["flags"]
    assert any("-999" in fl for fl in feats["codigo"]["flags"])
    assert feats["x1"]["importance"] > feats["x2"]["importance"]
    assert prof["target"]["positive_rate"] == pytest.approx(Y.mean())


def test_semicolon_csv_keeps_dot_or_comma_decimals():
    import io

    from skboard.tables import csv_format, read_table

    dot = io.BytesIO("x1;x2;Target\n1.5;-0.25;1\n2.75;3.0;0\n".encode("utf-8"))
    dot.name = "oot.csv"
    df = read_table(dot)
    assert df["x1"].tolist() == [1.5, 2.75] and df["x2"].tolist() == [-0.25, 3.0]
    comma = io.BytesIO("x1;x2;Target\n1,5;-0,25;1\n1.234,5;3,0;0\n".encode("utf-8"))
    comma.name = "oot.csv"
    assert read_table(comma)["x2"].tolist() == [-0.25, 3.0]
    assert csv_format("a,b\n1.5,2\n") == (",", ".")


def test_list_projects_returns_names_usable_by_the_api(tmp_path):
    for name in ("Riesgo de crédito", "p"):
        skboard.log_model(name, "lr", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    assert skboard.list_projects(tmp_path) == ["Riesgo de crédito", "p"]
    assert skboard.delete_project(skboard.list_projects(tmp_path)[0], store=tmp_path)
    assert skboard.list_projects(tmp_path) == ["p"]


def test_classifier_without_predict_proba_is_rejected(tmp_path):
    from sklearn.svm import LinearSVC

    with pytest.raises(ValueError, match="without predict_proba"):
        skboard.log_model("svm", "x", LinearSVC().fit(X, Y), X_valid=X, y_valid=Y, store=tmp_path)
    assert not any(tmp_path.glob("*/project.json"))


def test_model_without_classes_attribute_uses_0_1(tmp_path):
    class Bare:  # predict_proba only, like a hand-written wrapper
        def predict_proba(self, X_):
            return MODEL.predict_proba(X_)

    mid = skboard.log_model("bare", "x", Bare(), X_valid=X, y_valid=Y, store=tmp_path, shap=False)
    pinfo = json.loads(next(tmp_path.glob("*/project.json")).read_text(encoding="utf-8"))
    assert mid and pinfo["negative_class"] == 0


def test_numbers_are_not_reused_after_deleting_the_last_model(tmp_path):
    for i in range(3):
        skboard.log_model("p", f"m{i}", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    skboard.delete_model("p", "M3", store=tmp_path)
    skboard.log_model("p", "nuevo", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    nums = sorted(json.loads(f.read_text(encoding="utf-8"))["number"] for f in tmp_path.glob("p/models/*/meta.json"))
    assert nums == [1, 2, 4]


def test_add_dataset_explicit_target_never_falls_back(tmp_path):
    skboard.log_model("p", "lr", MODEL, X_valid=X, y_valid=Y, store=tmp_path)
    df = X.assign(target=Y)
    assert skboard.add_dataset("p", df, target="no_existe", name="a", store=tmp_path)["with_target"] is False
    assert skboard.add_dataset("p", df, target="TARGET", name="b", store=tmp_path)["with_target"] is True
    assert skboard.add_dataset("p", df, name="c", store=tmp_path)["with_target"] is True  # project default
