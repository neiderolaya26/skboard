"""Viewer smoke tests with Streamlit's AppTest over the demo projects (binary and regression)."""

import json
import logging

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

APP = str(ROOT / "app.py")
logging.getLogger("streamlit").setLevel(logging.ERROR)


def render(project, page, **state):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["project"] = project
    at.session_state["page"] = page
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


def problems(at):
    return [str(e.value) for e in at.exception] + [e.value for e in at.error]


def projects(store):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(store.glob("*/project.json"))]


@pytest.mark.parametrize("page", ["Proyectos", "Data", "Leaderboard", "Comparar", "Featurelists"])
@pytest.mark.parametrize("holdout", [False, True])
def test_pages_render(demo_store, page, holdout):
    for p in projects(demo_store):
        assert not problems(render(p["name"], page, show_holdout=holdout)), (p["name"], page)


def test_every_model_and_partition_renders(demo_store):
    failures = []
    for p in projects(demo_store):
        binary = p["target_type"] == "Binary"
        for mj in (demo_store / p["slug"] / "models").glob("*/meta.json"):
            mid = json.loads(mj.read_text(encoding="utf-8"))["model_id"]
            parts = json.loads(mj.with_name("insights.json").read_text(encoding="utf-8"))["partitions"]
            for src in parts:
                at = render(p["name"], "Modelo", mid=mid, show_holdout=True, **{f"src_{mid}": src})
                failures += [(p["name"], mid, src, e) for e in problems(at)]
            if binary:
                for kind in ["Precision-Recall", "Cumulative Gain", "Cumulative Lift", "Profit Curve"]:
                    at = render(p["name"], "Modelo", mid=mid, curve_kind=kind)
                    failures += [(p["name"], mid, kind, e) for e in problems(at)]
    assert not failures, failures[:3]


def test_threshold_is_shared_and_survives_navigation(demo_store):
    name = next(p["name"] for p in projects(demo_store) if p["target_type"] == "Binary")
    at = render(name, "Modelo")
    mid = at.session_state["mid"]
    th, thd, thr = (f"{k}_{mid}_validation" for k in ("th", "thd", "thr"))
    at.select_slider(key=thd).set_value(25).run()
    assert at.session_state[th] == at.session_state[thr] == 25
    at.select_slider(key=th).set_value(80).run()
    assert at.session_state[thd] == at.session_state[thr] == 80
    at.button(key="sk_nav_Data").click().run()
    del at.session_state[th]  # the browser can resend a slider whose key Streamlit already dropped
    at.button(key="sk_nav_Modelo").click().run()
    assert not problems(at) and at.session_state[thr] == 80


def test_lift_deciles_worst_first(demo_store):
    name = next(p["name"] for p in projects(demo_store) if p["target_type"] == "Binary")
    at = render(name, "Modelo")
    worst = next(m for m in at.metric if m.label == "Real en el bin 1 (peor)").value
    best = next(m for m in at.metric if m.label.startswith("Real en el bin 10")).value
    assert float(worst.rstrip("%")) > float(best.rstrip("%"))


def test_broken_files_brackets_and_featurelist_variants(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    import skboard

    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400), "c": rng.normal(size=400)})
    y = pd.Series((X.a + rng.normal(size=400) > 0).astype(int), name="malo")
    for cols in (["a", "b"], ["a", "c"]):  # two default featurelists named 'Todas (2)'
        m = LogisticRegression().fit(X[cols], y)
        skboard.log_model("rotos", f"lr {cols}", m, X_valid=X[cols], y_valid=y, tags={"v]1": "x[y]"},
                          store=tmp_path)
    bad = next(tmp_path.glob("*/models")) / "roto"
    bad.mkdir()
    (bad / "meta.json").write_text("{no es json", encoding="utf-8")
    monkeypatch.setenv("SKBOARD_STORE", str(tmp_path))
    import streamlit as st

    st.cache_data.clear()  # projects() is cached per process, not per store
    for page in ("Leaderboard", "Modelo", "Featurelists"):
        at = render("rotos", page)
        assert not problems(at), page
    at = render("rotos", "Featurelists")
    names = at.dataframe[0].value["featurelist"].tolist()
    assert sorted(names) == ["Todas (2)", "Todas (2) · variante 2"]
    assert any("no se pudieron leer" in e.label for e in at.sidebar.expander)
