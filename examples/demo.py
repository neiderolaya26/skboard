"""Demo: synthetic credit-like data, 4 sklearn models logged into project 'demo crédito'.

Each model is saved (save_model=True) and evaluated on an out-of-time backtest with a "Target"
column. It also writes examples/oot_demo.csv to try the "Backtest OOT" upload in the viewer.
Re-running replaces the demo project.

    uv run python examples/demo.py
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import skboard



def make_data(n: int, seed: int, score_shift: float = 0.0) -> tuple[pd.DataFrame, pd.Series]:
    """score_shift < 0 simulates an out-of-time population with weaker bureau scores (drift)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "edad": rng.integers(18, 70, n),
        "ingreso": np.round(rng.lognormal(14.2, 0.5, n), -3),
        "deuda_total": np.round(rng.lognormal(14.5, 1.0, n), -3),
        "n_obligaciones": rng.poisson(3, n),
        "score_buro": (rng.normal(650, 90, n) + score_shift).round(),
        "dias_mora_max_12m": rng.choice([0, 0, 0, 5, 15, 30, 60, 90], n),
        "ciudad": rng.choice(["Bogotá", "Medellín", "Cali", "Barranquilla", "Otra"], n, p=[.35, .2, .15, .1, .2]),
        "tipo_empleo": rng.choice(["Empleado", "Independiente", "Pensionado"], n, p=[.6, .3, .1]),
    })
    X.loc[rng.random(n) < 0.06, "ingreso"] = np.nan
    X.loc[rng.random(n) < 0.10, "score_buro"] = np.nan
    logit = (-0.9 - 0.012 * (X["score_buro"].fillna(560) - 650)
             + 0.9 * np.log1p(X["deuda_total"] / X["ingreso"].fillna(1.5e6))
             + 0.02 * X["dias_mora_max_12m"] - 0.015 * (X["edad"] - 40) + 0.4 * (X["tipo_empleo"] == "Independiente")
             + 0.25 * (X["ciudad"] == "Barranquilla"))
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="moroso")
    return X, y


X, y = make_data(20_000, seed=42)
X_oot, y_oot = make_data(6_000, seed=7, score_shift=-25)
oot = X_oot.assign(Target=y_oot)
oot.loc[oot.sample(frac=0.03, random_state=1).index, "Target"] = np.nan  # some rows not yet matured
oot.to_csv(pathlib.Path(__file__).with_name("oot_demo.csv"), index=False)

skboard.delete_project("demo crédito")  # re-running replaces the demo

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
X_va, X_ho, y_va, y_ho = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=0)

num = ["edad", "ingreso", "deuda_total", "n_obligaciones", "score_buro", "dias_mora_max_12m"]
cat = ["ciudad", "tipo_empleo"]

logreg = Pipeline([
    ("prep", ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                                ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])),
    ("model", LogisticRegression(max_iter=1000)),
])
ordinal = ColumnTransformer([("num", "passthrough", num),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
rf = Pipeline([("prep", ordinal), ("impute", SimpleImputer(strategy="median")),
               ("model", RandomForestClassifier(300, min_samples_leaf=50, n_jobs=-1, random_state=0))])
hgb = Pipeline([("prep", ordinal),
                ("model", HistGradientBoostingClassifier(categorical_features=[6, 7], learning_rate=0.05,
                                                         max_iter=300, random_state=0))])

common = dict(X_train=X_tr, y_train=y_tr, X_valid=X_va, y_valid=y_va, X_holdout=X_ho, y_holdout=y_ho,
              pos_label=1, fit=True, save_model=True, backtest=oot, backtest_name="OOT 2026")
skboard.log_model("demo crédito", "Regresión logística", logreg, cv=5, tags={"autor": "demo"}, **common)
skboard.log_model("demo crédito", "Random Forest", rf, **common)
skboard.log_model("demo crédito", "HistGB", hgb, cv=5, **common)

top = ["score_buro", "deuda_total", "ingreso", "dias_mora_max_12m"]
hgb_small = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=0)
skboard.log_model("demo crédito", "HistGB top 4", hgb_small, featurelist="Top 4",
                  X_train=X_tr[top], y_train=y_tr, X_valid=X_va[top], y_valid=y_va,
                  X_holdout=X_ho[top], y_holdout=y_ho, pos_label=1, fit=True, description="Solo 4 variables",
                  save_model=True, backtest=oot, backtest_name="OOT 2026")

# ------------------------------------------------------------------ regression demo: income estimator
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

skboard.delete_project("demo ingreso")
feats = ["edad", "deuda_total", "n_obligaciones", "score_buro", "dias_mora_max_12m", "ciudad", "tipo_empleo"]
num_r = ["edad", "deuda_total", "n_obligaciones", "score_buro", "dias_mora_max_12m"]


def income_target(X: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    base = (1.2e6 + 9e3 * (X["edad"] - 18) + 0.08 * X["deuda_total"] + 2.5e3 * (X["score_buro"].fillna(600) - 600)
            + 6e5 * (X["ciudad"] == "Bogotá") + 3e5 * (X["tipo_empleo"] == "Independiente"))
    return pd.Series(np.round(np.clip(base * rng.lognormal(0, 0.25, len(X)), 9e5, None), -3), name="ingreso")


Xr, Xr_oot = X[feats], X_oot[feats]
yr, yr_oot = income_target(Xr, 11), income_target(Xr_oot, 12)
Xr_tr, Xr_tmp, yr_tr, yr_tmp = train_test_split(Xr, yr, test_size=0.4, random_state=0)
Xr_va, Xr_ho, yr_va, yr_ho = train_test_split(Xr_tmp, yr_tmp, test_size=0.5, random_state=0)
oot_r = Xr_oot.assign(Target=yr_oot)
oot_r.to_csv(pathlib.Path(__file__).with_name("oot_demo_ingreso.csv"), index=False)

prep_r = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_r),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
ord_r = ColumnTransformer([("num", "passthrough", num_r),
                           ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
reg_common = dict(X_train=Xr_tr, y_train=yr_tr, X_valid=Xr_va, y_valid=yr_va, X_holdout=Xr_ho, y_holdout=yr_ho,
                  fit=True, save_model=True, backtest=oot_r, backtest_name="OOT 2026")
skboard.log_model("demo ingreso", "Ridge", Pipeline([("prep", prep_r), ("model", Ridge(1.0))]), cv=5, **reg_common)
skboard.log_model("demo ingreso", "Random Forest", Pipeline([
    ("prep", ord_r), ("impute", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(200, min_samples_leaf=30, n_jobs=-1, random_state=0))]), **reg_common)
skboard.log_model("demo ingreso", "HistGB", Pipeline([
    ("prep", ord_r), ("model", HistGradientBoostingRegressor(categorical_features=[5, 6], random_state=0))]),
    cv=5, **reg_common)
