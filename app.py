"""skboard viewer — DataRobot-style views of locally logged sklearn models. Run: uv run streamlit run app.py"""

from __future__ import annotations

import html
import json
import math
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import skboard
import ui_theme
from help_texts import h, param_help, tuning_for
from skboard import BACKTEST_PREFIX as BT, store_dir
from skboard.tables import read_table

st.set_page_config(page_title="skboard", page_icon=":material/query_stats:", layout="wide")

STORE = store_dir()
PARTS = ["validation", "crossValidation", "holdout", "training"]
LABEL = {"validation": "Validation", "crossValidation": "Cross Validation", "holdout": "Holdout",
         "training": "Training"}
SHORT = {"validation": "Validation", "crossValidation": "CV", "holdout": "Holdout", "training": "Training"}
# Active theme, resolved once per run. The hidden watcher that reports theme changes lives in the sidebar.
with st.sidebar:
    SCHEME = ui_theme.active_scheme()
DARK = SCHEME == "dark"
T = ui_theme.palette(SCHEME)
SERIES = T["series"]  # categorical palette in fixed order; dark mode uses the dark steps of the same hues
BLUE, ORANGE, AQUA = SERIES[:3]
GOOD, WARNING, CRITICAL = T["good"], T["warning"], T["critical"]
MUTED = T["reference"]
DOT = dict(width=2, color=T["surface"])  # ring that lifts a highlighted marker off the line under it
CHART_FONT = "Segoe UI Variable Text, Segoe UI, -apple-system, BlinkMacSystemFont, system-ui, sans-serif"
HIGHER = ("auc", "gini", "kolmogorov", "pr curve", "fve", "mcc", "rate@", "r squared")
PAGES = {"Proyectos": ":material/folder_open:", "Data": ":material/dataset:", "Leaderboard": ":material/leaderboard:",
         "Modelo": ":material/insights:", "Comparar": ":material/compare_arrows:",
         "Featurelists": ":material/list_alt:"}
KPIS = {"Binary": [("AUC", 4), ("Kolmogorov-Smirnov", 4), ("Gini Norm", 4), ("LogLoss", 4), ("Rate@Top10%", 3)],
        "Regression": [("RMSE", 2), ("MAE", 2), ("R Squared", 4), ("MAPE", 2), ("RMSLE", 4)]}
SHORT_METRIC = {"Kolmogorov-Smirnov": "KS", "R Squared": "R²", "Rate@Top10%": "Tasa top 10%"}

st.markdown(f"<style>{(pathlib.Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers


def plabel(p: str) -> str:
    """Partition name; backtests are shown by the name given when they were added."""
    return LABEL.get(p) or (p[len(BT):] if p.startswith(BT) else p)


def pshort(p: str) -> str:
    return SHORT.get(p) or plabel(p)


def backtest_keys(keys) -> list[str]:
    return sorted(k for k in keys if str(k).startswith(BT))


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:,.{nd}f}" if abs(x) >= 1000 else f"{x:.{nd}f}"


def higher_is_better(metric: str) -> bool:
    return any(w in metric.lower() for w in HIGHER)


def label(text: str):
    """Bold chart or table title."""
    st.markdown(f"**{text}**")


def tint(color: str, light: float, dark: float) -> str:
    """Translucent fill of a series colour; a dark surface needs a little more opacity to read the same."""
    return ui_theme.rgba(color, dark if DARK else light)


def style(fig: go.Figure, height: int = 420, legend: bool = True, **kw) -> go.Figure:
    """One look for every chart, in the active theme: the surface, ink, grid and hover label are all explicit,
    so a figure is always readable on its own; recessive grid, legend on top."""
    ink_ = dict(color=T["chart_ink"])
    fig.update_layout(
        height=height, margin=dict(t=40 if legend else 14, r=16, b=14, l=14),
        paper_bgcolor=T["surface"], plot_bgcolor=T["surface"],
        font=dict(family=CHART_FONT, size=13, color=T["chart_ink"]),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None, font=ink_,
                    bgcolor="rgba(0,0,0,0)"),
        showlegend=legend,
        hoverlabel=dict(font=dict(size=12, color=T["text"]), bgcolor=T["hover_bg"], bordercolor=T["hover_border"]),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=T["muted"], activecolor=T["text"]))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=T["chart_axis"], ticks="outside",
                     tickcolor=T["chart_axis"], tickfont=ink_, title_font=ink_)
    fig.update_yaxes(gridcolor=T["chart_grid"], zeroline=False, tickfont=ink_, title_font=ink_)
    fig.update_layout(**kw)
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


STATUS_INK = T["status_ink"]


def status_md(text: str) -> str:
    color = {"Ok": "green", "Vigilar": "orange", "Sobreajuste": "red"}.get(text)
    return f":{color}[**{text}**]" if color else text


def ink(col: pd.Series) -> list[str]:
    """Styler: colour status words with their semantic ink (text keeps the meaning, colour reinforces)."""
    return [f"color: {STATUS_INK[v]}; font-weight: 600" if v in STATUS_INK else "" for v in col]


# ------------------------------------------------------------------ data (reads JSON only)


BROKEN: dict[str, str] = {}


def read_json(path: pathlib.Path) -> dict | None:
    """A store file, or None when it is unreadable (half-copied, edited by hand): one bad file never
    takes the whole viewer down; it is listed in the sidebar instead."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        BROKEN[str(path)] = type(e).__name__
        return None


def badge(text) -> str:
    """Text safe inside a :color-badge[...] directive (a ']' would close it early)."""
    return str(text).replace("[", "(").replace("]", ")")


@st.cache_data(ttl=30)
def projects() -> tuple[pd.DataFrame, dict[str, str]]:
    rows = []
    BROKEN.clear()
    if STORE.exists():
        for pj in STORE.glob("*/project.json"):
            p = read_json(pj)
            if not p or "name" not in p:
                continue
            p.setdefault("target_type", "Binary")
            p.setdefault("slug", pj.parent.name)
            metas = [m for m in map(read_json, (pj.parent / "models").glob("*/meta.json")) if m]
            p["modelos"] = len(metas)
            vals = [m["metrics"].get(p["metric"], {}).get("validation") for m in metas]
            vals = [v for v in vals if v is not None]
            p["mejor"] = (max(vals) if higher_is_better(p["metric"]) else min(vals)) if vals else None
            p["actualizado"] = max((m["created"] for m in metas), default=p["created"])
            rows.append(p)
    df = pd.DataFrame(rows)
    df = df.sort_values("actualizado", ascending=False).reset_index(drop=True) if len(df) else df
    return df, dict(BROKEN)


@st.cache_data(ttl=30)
def leaderboard(slug: str) -> tuple[pd.DataFrame, list[str]]:
    rows, metrics = [], []
    for mj in (STORE / slug / "models").glob("*/meta.json"):
        m = read_json(mj)
        if not m:
            continue
        row = {"model_id": m["model_id"], "#": m["number"], "nombre": m["name"], "modelo": m["model_type"],
               "featurelist": m["featurelist"], "n vars": len(m["features"]), "muestra %": m.get("sample_pct"),
               "creado": pd.to_datetime(m["created"]), "segundos": m.get("seconds"),
               "descripción": m.get("description", ""),
               "tags": ", ".join(f"{k}={v}" for k, v in (m.get("tags") or {}).items())}
        for metric, parts in m["metrics"].items():
            if metric not in metrics:
                metrics.append(metric)
            for part, val in parts.items():
                row[f"{metric}|{part}"] = val
        rows.append(row)
    return pd.DataFrame(rows), metrics


@st.cache_data(ttl=300)
def meta(slug: str, mid: str) -> dict:
    return json.loads((STORE / slug / "models" / mid / "meta.json").read_text(encoding="utf-8"))


@st.cache_data(ttl=300)
def insights(slug: str, mid: str) -> dict:
    return json.loads((STORE / slug / "models" / mid / "insights.json").read_text(encoding="utf-8"))


@st.cache_data(ttl=300, show_spinner=False)
def density(values: tuple[float, ...], bounds: tuple[float | None, float | None] = (0.0, 1.0),
            n_grid: int = 240) -> tuple[list[float], list[float]]:
    """Smooth density (Gaussian KDE, Silverman bandwidth), reflected at the known bounds.

    Probabilities live in [0, 1] (and amounts are >= 0); reflecting the sample at those edges keeps
    the curve from leaking mass outside the range and dipping artificially at the border.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [], []
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    spread = min(sd, iqr / 1.34) if iqr > 0 else sd
    h_ = max(0.9 * (spread or 1.0) * len(x) ** -0.2, 1e-9)
    lo_b, hi_b = bounds
    lo = x.min() - 3 * h_ if lo_b is None else max(lo_b, x.min() - 3 * h_)
    hi = x.max() + 3 * h_ if hi_b is None else min(hi_b, x.max() + 3 * h_)
    grid = np.linspace(lo, hi, n_grid)
    mirrored = [x]
    if lo_b is not None:
        mirrored.append(2 * lo_b - x)
    if hi_b is not None:
        mirrored.append(2 * hi_b - x)
    mirrored = np.concatenate(mirrored)
    dens = np.zeros(n_grid)
    for chunk in np.array_split(mirrored, max(1, len(mirrored) // 4000)):  # bounded memory
        dens += np.exp(-0.5 * ((grid[:, None] - chunk[None, :]) / h_) ** 2).sum(axis=1)
    dens /= len(x) * h_ * np.sqrt(2 * np.pi)
    return grid.tolist(), dens.tolist()


def regroup(bins: list[dict], n: int) -> pd.DataFrame:
    total = sum(b["bin_weight"] for b in bins)
    groups, acc = [[] for _ in range(n)], 0.0
    for b in bins:
        groups[min(int((acc + b["bin_weight"] / 2) / total * n), n - 1)].append(b)
        acc += b["bin_weight"]
    out = []
    for i, g in enumerate(groups):
        w = sum(b["bin_weight"] for b in g)
        if w:
            out.append({"bin": i + 1, "real": sum(b["actual"] * b["bin_weight"] for b in g) / w,
                        "predicho": sum(b["predicted"] * b["bin_weight"] for b in g) / w, "filas": int(w)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ navigation state

ss = st.session_state
ss.setdefault("page", "Leaderboard")


def go_to(page: str, **state):
    ss.update(state)
    ss.page = page


# Streamlit forgets a widget's value when the widget is not drawn in a run (e.g. after visiting another
# view). Re-assigning these keys makes them plain session state, so the chosen model, partition,
# threshold, chart and payoff survive navigation.
_KEEP = ("mid", "show_holdout", "cmp_src", "curve_kind", "fi_kind", "lift_n")
for _k in list(ss.keys()):
    if _k in _KEEP or str(_k).startswith(("thr_", "src_", "fe_var_", "pay_")):
        ss[_k] = ss[_k]
ss.setdefault("curve_kind", "Precision-Recall")
ss.setdefault("lift_n", 10)
for _k, _v in (("pay_tp", 1.0), ("pay_fp", -1.0), ("pay_tn", 0.0), ("pay_fn", 0.0)):
    ss.setdefault(_k, _v)


# ------------------------------------------------------------------ sidebar

projs, broken = projects()
BRAND = """<div class="sk-brand">
<svg viewBox="0 0 30 30" role="img" aria-label="skboard"><rect class="sk-mark-bg" width="30" height="30" rx="7"/>
<rect class="sk-mark-fg" x="7" y="16" width="4" height="7" rx="1"/>
<rect class="sk-mark-fg" x="13" y="11" width="4" height="12" rx="1"/>
<rect class="sk-mark-fg" x="19" y="7" width="4" height="16" rx="1"/></svg>
<div><div class="sk-brand-name">skboard</div>
<div class="sk-brand-sub">Leaderboard e insights de tus modelos</div></div></div>"""

with st.sidebar:
    st.markdown(BRAND, unsafe_allow_html=True)
    if len(projs):
        pnames = list(projs["name"])
        if ss.get("project") not in pnames:
            ss.project = pnames[0]
        st.selectbox("Proyecto", pnames, key="project")
        if ss.page not in PAGES:
            ss.page = "Leaderboard"
        with st.container(key="sk_nav"):  # the current page takes the key that theme.css highlights
            for page_, icon_ in PAGES.items():
                st.button(page_, key="sk_nav_on" if page_ == ss.page else f"sk_nav_{page_}", icon=icon_,
                          type="tertiary", width="stretch", on_click=go_to, args=(page_,))
        st.divider()
        st.toggle("Mostrar holdout", key="show_holdout")
        if st.button("Recargar datos", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            ss.reloaded = True
            st.rerun()
    if ss.pop("reloaded", False):
        st.toast("Datos recargados desde el store", icon=":material/check_circle:")
    if broken:
        with st.expander(f"{len(broken)} archivo(s) del store no se pudieron leer", icon=":material/warning:"):
            st.caption("Se omiten hasta que se reparen o se borren (p. ej. volviendo a registrar el modelo).")
            for path_, err_ in broken.items():
                st.code(f"{path_}  ({err_})", language=None)
    with st.container(key="sk_foot"):
        st.caption(f":material/{'dark_mode' if DARK else 'light_mode'}: Tema {T['name']} · cámbialo en el menú ⋮ "
                   "(arriba a la derecha): System, Light o Dark")
        st.caption(f"Store: `{STORE}`")

if not len(projs):
    st.title("Bienvenido a skboard")
    st.write("Aún no hay modelos registrados. Registra el primero desde tu script o notebook:")
    st.code('''import skboard
skboard.log_model("Mi proyecto", "LGBM base", model,
                  X_train=Xt, y_train=yt, X_valid=Xv, y_valid=yv, pos_label=1)''', language="python")
    st.write("O corre el demo: `uv run python examples/demo.py` y presiona **Recargar datos**.")
    st.stop()

pinfo = projs.set_index("name").loc[ss.project].copy()
slug = pinfo["slug"]
pinfo["name"] = ss.project
TASK = pinfo.get("target_type") or "Binary"
BINARY = TASK == "Binary"
POS = str(pinfo.get("positive_class"))
parts_visible = [p for p in PARTS if ss.get("show_holdout") or p != "holdout"]
metric0 = pinfo["metric"]  # validated by log_model; older/edited stores fall back below
Y_NAME = f"P({POS})" if BINARY else str(pinfo["target"])
RATE_NAME = f"Tasa de {POS}" if BINARY else f"Media de {pinfo['target']}"
_hib = pinfo.get("high_is_bad")
HIGH_BAD = BINARY if _hib is None or pd.isna(_hib) else bool(_hib)  # older projects: positive = bad


def worst_first(df: pd.DataFrame) -> pd.DataFrame:
    """Bins come ordered by prediction (low -> high). Re-number them so bin 1 is the WORST group:
    the highest prediction when a high value is bad (positive = 'moroso'), the lowest otherwise."""
    out = df.iloc[::-1] if HIGH_BAD else df
    return out.reset_index(drop=True).assign(bin=lambda d: range(1, len(d) + 1))


def bins_axis(n: int) -> str:
    return f"{'Decil' if n == 10 else 'Bin'} (1 = peor · {n} = mejor)"


def save_direction():
    value = ss.get(f"hib_{slug}")
    if isinstance(value, bool):  # the toggle's key can be missing if the browser resends it after a view change
        skboard.set_project_option(pinfo["name"], high_is_bad=value, store=STORE)
        st.cache_data.clear()


def nav_path(*items: tuple[str, str | None]):
    """Breadcrumb as real navigation: every ancestor is a button back to that view."""
    with st.container(horizontal=True, gap="small", vertical_alignment="center", key="sk_path"):
        for i, (text, target) in enumerate(items):
            if i:
                st.markdown("<span class='sk-sep'>/</span>", unsafe_allow_html=True)
            if target:
                st.button(text, key=f"path_{i}", type="tertiary", on_click=go_to, args=(target,))
            else:
                st.markdown(f"<span class='sk-here'>{html.escape(str(text))}</span>", unsafe_allow_html=True)


def header(title: str, sub: str | None = None, path: tuple = ()):
    if path:
        nav_path(*path)
    st.title(title)
    if sub:
        st.markdown(f"<div class='sk-sub'>{sub}</div>", unsafe_allow_html=True)


def backtest_panel(m: dict, mid: str):
    """DataRobot-style external test: upload an out-of-time set with a Target column and compute everything."""
    bts = m.get("backtests") or []
    title = f"Backtest OOT ({len(bts)})" if bts else "Backtest OOT"
    with st.expander(title, icon=":material/upload_file:"):
        st.markdown("Evalúa este modelo en un dataset externo.")
        has_model = (STORE / slug / "models" / mid / "model.joblib").exists()
        if not has_model:
            st.info("Para calcular backtests desde aquí, registra el modelo con `save_model=True`. "
                    "También puedes hacerlo desde tu script:\n\n"
                    f"`skboard.add_backtest(\"{pinfo['name']}\", \"M{m['number']}\", df_oot, estimator=model)`")
        else:
            charts_ = "ROC, Lift, distribución" if BINARY else "Lift, residuos, distribución"
            st.caption(f"Sube un dataset con las variables del modelo y la columna **Target**. Se calculan métricas, "
                       f"{charts_}, Feature Impact y Feature Effects. Las filas sin Target se excluyen.")
            up = st.file_uploader("Dataset (CSV, XLSX o Parquet)", type=["csv", "xlsx", "xls", "parquet"],
                                  key=f"bt_file_{mid}")
            c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
            default = pathlib.Path(up.name).stem if up else "Backtest OOT"
            name = c1.text_input("Nombre del backtest", value=default, key=f"bt_name_{mid}_{default}")
            target = c2.text_input("Columna objetivo", value="Target", key=f"bt_target_{mid}")
            go_ = c3.button("Calcular backtest", type="primary", icon=":material/play_arrow:", disabled=up is None,
                            width="stretch", key=f"bt_go_{mid}")
            if go_ and up is not None:
                try:
                    with st.spinner("Calculando métricas, Feature Impact y Feature Effects…"):
                        info = skboard.add_backtest(pinfo["name"], mid, read_table(up), target=target,
                                                    name=name, store=STORE)
                except Exception as e:  # shown to the user as-is: it names the missing column/feature
                    st.error(f"No se pudo calcular el backtest: {e}")
                else:
                    st.cache_data.clear()
                    ss.pending_src = (mid, info["key"])
                    st.toast(f"Backtest '{info['name']}' listo: {info['rows']:,} filas"
                             + (f", {info['dropped_without_target']:,} sin Target excluidas"
                                if info["dropped_without_target"] else ""), icon=":material/check_circle:")
                    st.rerun()
        if bts:
            st.markdown("**Backtests de este modelo**")
            st.dataframe(pd.DataFrame(bts)[["name", "rows", "dropped_without_target", "positive_rate", "created"]],
                         hide_index=True, width="stretch",
                         column_config={"name": "Nombre", "rows": st.column_config.NumberColumn("Filas", format="%d"),
                                        "dropped_without_target": st.column_config.NumberColumn(
                                            "Sin Target (excluidas)", format="%d"),
                                        "positive_rate": st.column_config.NumberColumn(
                                            RATE_NAME, format="%.3f" if BINARY else "%.2f"),
                                        "created": "Calculado"})
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            victim = c1.selectbox("Eliminar backtest", [b["name"] for b in bts], key=f"bt_del_{mid}")
            with c2.popover("Eliminar", icon=":material/delete:", width="stretch"):
                st.markdown(f"¿Eliminar los resultados de `{victim}`? El archivo original no se toca.")
                if st.button("Sí, eliminar", type="primary", key=f"bt_del_go_{mid}", width="stretch"):
                    skboard.remove_backtest(pinfo["name"], mid, victim, store=STORE)
                    st.cache_data.clear()
                    st.toast(f"Backtest '{victim}' eliminado", icon=":material/delete:")
                    st.rerun()


# ------------------------------------------------------------------ Proyectos

if ss.page == "Proyectos":
    header("Proyectos", f"{len(projs)} proyecto(s) en <code>{html.escape(str(STORE))}</code>")
    tbl = projs[["name", "target_type", "target", "positive_class", "metric", "modelos", "mejor",
                 "actualizado"]].assign(actualizado=pd.to_datetime(projs["actualizado"]))
    ev = st.dataframe(tbl, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={
                          "name": st.column_config.TextColumn("Proyecto", width="large"),
                          "target_type": "Tipo", "target": "Target", "positive_class": "Clase positiva",
                          "metric": "Métrica",
                          "modelos": st.column_config.NumberColumn("Modelos", format="%d"),
                          "mejor": st.column_config.NumberColumn("Mejor (Validation)", format="%.4f"),
                          "actualizado": st.column_config.DatetimeColumn("Último registro",
                                                                         format="YYYY-MM-DD HH:mm")})
    if ev.selection.rows:
        name = tbl.iloc[ev.selection.rows[0]]["name"]
        st.button(f"Abrir {name}", type="primary", icon=":material/arrow_forward:",
                  on_click=go_to, args=("Leaderboard",), kwargs={"project": name})
    else:
        st.caption("Selecciona un proyecto para abrir su leaderboard.")
    st.stop()


# ------------------------------------------------------------------ Data (automatic EDA, like DataRobot)


@st.cache_data(ttl=30)
def eda_profiles(slug_: str) -> dict[str, dict]:
    out = {}
    for f in sorted((STORE / slug_ / "eda").glob("*.json"), key=lambda p_: p_.stat().st_mtime, reverse=True):
        try:
            prof = json.loads(f.read_text(encoding="utf-8"))
            out[prof.get("name", f.stem)] = prof
        except (OSError, ValueError):
            continue
    return out


if ss.page == "Data":
    header("Data", path=(("Proyectos", "Proyectos"), (pinfo["name"], None)))
    profs = eda_profiles(slug)
    with st.expander("Cargar un dataset para perfilar", icon=":material/upload_file:", expanded=not profs):
        st.caption("CSV, XLSX o Parquet. Si trae la columna del target se calcula también la importancia de cada "
                   "variable; si no, solo el perfil (como el EDA1 de DataRobot). Se perfilan hasta 100.000 filas.")
        up = st.file_uploader("Dataset", type=["csv", "xlsx", "xls", "parquet"], key="eda_file")
        c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        dname = c1.text_input("Nombre", value=pathlib.Path(up.name).stem if up else "Dataset", key="eda_name")
        dtarget = c2.text_input("Columna objetivo", value=str(pinfo["target"]), key="eda_target")
        if c3.button("Perfilar", type="primary", icon=":material/play_arrow:", disabled=up is None, width="stretch"):
            try:
                with st.spinner("Perfilando el dataset…"):
                    # the default box (project target) lets the library also find a 'Target' column
                    tgt = None if dtarget == str(pinfo["target"]) else dtarget
                    info = skboard.add_dataset(pinfo["name"], read_table(up), target=tgt, name=dname, store=STORE)
            except Exception as e:
                st.error(f"No se pudo perfilar el dataset: {e}")
            else:
                st.cache_data.clear()
                ss.eda_sel = info["name"]
                st.toast(f"Dataset '{info['name']}' perfilado: {info['rows']:,} filas, {info['columns']} columnas",
                         icon=":material/check_circle:")
                st.rerun()
    if not profs:
        st.info("Este proyecto aún no tiene EDA. Se calcula solo al registrar el primer modelo, o carga un dataset "
                "arriba (también con `skboard.add_dataset(...)`).")
        st.stop()
    names_ = list(profs)
    if ss.get("eda_sel") not in names_:
        ss.eda_sel = names_[0]
    if len(names_) > 1:
        st.segmented_control("Dataset", names_, key="eda_sel")
    prof = profs[ss.eda_sel]
    feats = pd.DataFrame(prof["features"])
    tinfo = prof.get("target")

    k = st.columns(4)
    k[0].metric("Filas", f"{prof['rows_total']:,}",
                help="Filas del dataset" + (f"; se perfilaron {prof['rows_profiled']:,} (muestra)."
                                            if prof.get("sampled") else "."))
    k[1].metric("Variables", f"{prof['columns']:,}", help="Columnas del dataset sin contar el target.")
    if tinfo and tinfo.get("task") == "Binary":
        k[2].metric(f"Tasa de {tinfo.get('positive_class')}", f"{tinfo['positive_rate']:.1%}",
                    help="Proporción de la clase positiva del target en el dataset.")
    elif tinfo:
        k[2].metric(f"Media de {tinfo['name']}", fmt(tinfo["mean"], 2), help="Promedio del target en el dataset.")
    else:
        k[2].metric("Target", "no incluido", help="El dataset no traía la columna objetivo: no hay importancia.")
    n_flag = int((feats["flags"].map(len) > 0).sum())
    k[3].metric("Variables con alertas", n_flag, help="Variables con al menos una alerta de calidad de datos.")

    leak = feats[feats["flags"].map(lambda fl: any("fuga" in x for x in fl))]
    if len(leak):
        st.warning("Posible fuga de target en: " + ", ".join(f"`{v}`" for v in leak["feature"]) + ". Una variable "
                   "que predice el target casi perfecto suele contener información del resultado (posterior a la "
                   "decisión). Revísala antes de entrenar.", icon=":material/warning:")
    st.caption(f"Perfil «{prof['name']}» calculado {prof.get('created', '').replace('T', ' ')}. "
               "Selecciona una variable para ver su distribución.")

    order_col = "importance_norm" if feats["importance_norm"].notna().any() else "missing_pct"
    feats = feats.sort_values(order_col, ascending=order_col == "missing_pct", na_position="last").reset_index(drop=True)
    tbl = feats[["feature", "type", "importance_norm", "unique", "missing_pct", "mean", "std", "median", "min", "max"]
                if "mean" in feats else ["feature", "type", "importance_norm", "unique", "missing_pct"]].copy()
    tbl["Calidad"] = feats["flags"].map(lambda fl: " · ".join(fl) if fl else "")
    ev = st.dataframe(
        tbl, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        height=min(38 * (len(tbl) + 1) + 3, 560),
        column_config={
            "feature": st.column_config.TextColumn("Variable", width="medium"),
            "type": st.column_config.TextColumn("Tipo"),
            "importance_norm": st.column_config.ProgressColumn(
                "Importancia", format="percent", min_value=0.0, max_value=1.0,
                help="Poder predictivo de la variable por sí sola frente al target, relativo a la más fuerte "
                     "(100 %). Binario: Gini univariado; regresión: R² de las medias por tramo. Se calcula con "
                     "validación en dos mitades para no premiar variables tipo ID."),
            "unique": st.column_config.NumberColumn("Únicos", format="%d"),
            "missing_pct": st.column_config.ProgressColumn("Faltantes", format="percent", min_value=0.0, max_value=1.0),
            **{c_: st.column_config.NumberColumn(t_, format="%.4g") for c_, t_ in
               (("mean", "Media"), ("std", "Desv. est."), ("median", "Mediana"), ("min", "Mín"), ("max", "Máx"))},
            "Calidad": st.column_config.TextColumn("Calidad de datos", width="large"),
        })
    fi_ = ev.selection.rows[0] if ev.selection.rows else 0
    f = feats.iloc[fi_]
    st.subheader(f["feature"])
    q = st.columns(5)
    q[0].metric("Tipo", f["type"])
    q[1].metric("Únicos", f"{int(f['unique']):,}")
    q[2].metric("Faltantes", f"{f['missing_pct']:.1%}", help="Porcentaje de filas sin valor en esta variable.")
    q[3].metric("Importancia", "—" if pd.isna(f["importance_norm"]) else f"{f['importance_norm']:.0%}",
                help="Poder predictivo univariado relativo a la variable más fuerte (100 %).")
    if f["type"] == "Numeric":
        q[4].metric("Media", fmt(f["mean"], 4), help="Promedio de la variable (sin faltantes).")
    else:
        q[4].metric("Valor más frecuente", str(f.get("top")), f"{f.get('top_pct') or 0:.1%} de las filas",
                    delta_color="off")
    hist = pd.DataFrame(f["histogram"])
    label("Distribución")
    fig = go.Figure(go.Bar(x=hist["label"], y=hist["rows"], marker=dict(color=BLUE, cornerradius=4),
                           hovertemplate="%{x}<br>%{y:,} filas<extra></extra>"))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(hist["label"]))
    chart(style(fig, 300, legend=False, yaxis_title="Filas", bargap=0.15))
    if hist["target"].notna().any() and tinfo:
        base_t = tinfo.get("positive_rate") if tinfo.get("task") == "Binary" else tinfo.get("mean")
        label(f"{'Tasa de ' + str(tinfo.get('positive_class')) if tinfo.get('task') == 'Binary' else 'Media de ' + tinfo['name']} por tramo")
        fig = go.Figure()
        fig.add_scatter(x=hist["label"], y=hist["target"], mode="lines+markers", name="Target promedio",
                        line=dict(color=ORANGE, width=2), marker=dict(size=8),
                        customdata=hist["rows"], hovertemplate="%{x}<br>%{y:,.3f} · %{customdata:,} filas<extra></extra>")
        fig.add_scatter(x=[hist["label"].iloc[0], hist["label"].iloc[-1]], y=[base_t, base_t], mode="lines",
                        name=f"Promedio general {fmt(base_t, 3)}", line=dict(dash="dot", color=MUTED, width=1.5),
                        hoverinfo="skip")
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(hist["label"]))
        chart(style(fig, 300, yaxis_title="Target promedio", hovermode="x unified"))
    if f["flags"]:
        st.markdown("**Alertas de calidad:** " + " · ".join(f["flags"]))
    if tinfo and tinfo.get("task") == "Regression" and tinfo.get("histogram"):
        with st.expander(f"Distribución del target ({tinfo['name']})"):
            th_ = pd.DataFrame(tinfo["histogram"])
            fig = go.Figure(go.Bar(x=th_["label"], y=th_["rows"], marker=dict(color=AQUA, cornerradius=4)))
            fig.update_xaxes(type="category")
            chart(style(fig, 280, legend=False, yaxis_title="Filas", bargap=0.1))
    st.stop()

lb, metrics = leaderboard(slug)
if not len(lb):
    header(pinfo["name"], path=(("Proyectos", "Proyectos"), (pinfo["name"], None)))
    st.info("Este proyecto aún no tiene modelos.")
    st.stop()
if f"{metric0}|validation" not in lb:
    metric0 = next((m_ for m_ in metrics if f"{m_}|validation" in lb), metrics[0])
asc0 = not higher_is_better(metric0)
lb = lb.sort_values(f"{metric0}|validation", ascending=asc0).reset_index(drop=True)
if f"{metric0}|training" in lb:
    raw_gap = (lb[f"{metric0}|validation"] - lb[f"{metric0}|training"]) * (1 if asc0 else -1)  # > 0: val worse
    lb["brecha"] = raw_gap if BINARY else raw_gap / lb[f"{metric0}|validation"].abs()
else:
    lb["brecha"] = None
GAP_CUTS = (0.02, 0.05) if BINARY else (0.05, 0.10)


def gap_status(gap) -> str:
    if gap is None or pd.isna(gap):
        return "—"
    return "Ok" if gap < GAP_CUTS[0] else "Vigilar" if gap < GAP_CUTS[1] else "Sobreajuste"


def gap_fmt(gap) -> str:
    return "—" if gap is None or pd.isna(gap) else (f"{gap:.3f}" if BINARY else f"{gap:.1%}")


best = lb.iloc[0]
ids = list(lb["model_id"])
if ss.get("mid") not in ids:
    ss.mid = ids[0]


def model_label(mid: str) -> str:
    r = lb.set_index("model_id").loc[mid]
    tag = "  · mejor" if mid == best["model_id"] else ""
    return f"M{r['#']} · {r['nombre']}  ({fmt(r[f'{metric0}|validation'], 4 if BINARY else 2)}){tag}"


sub = (f":blue-badge[target: {badge(pinfo['target'])}] "
       + (f":gray-badge[clase positiva: {badge(POS)}] " if BINARY else ":gray-badge[regresión] ")
       + f":gray-badge[métrica: {metric0}] :gray-badge[{len(lb)} modelos]")

# ------------------------------------------------------------------ Leaderboard

if ss.page == "Leaderboard":
    header(pinfo["name"], path=(("Proyectos", "Proyectos"), ("Leaderboard", None)))
    st.markdown(sub)
    st.markdown(
        f"Mejor modelo: **M{best['#']} · {best['nombre']}** ({best['modelo']}) — {metric0} en Validation "
        f"**{fmt(best[f'{metric0}|validation'])}**, brecha train-val {gap_fmt(best['brecha'])} "
        f"{status_md(gap_status(best['brecha']))} · {lb['featurelist'].nunique()} featurelist(s)")

    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Métrica", metrics, index=metrics.index(metric0) if metric0 in metrics else 0)
    fls = c2.pills("Featurelist", sorted(lb["featurelist"].unique()), selection_mode="multi")
    view = lb[lb["featurelist"].isin(fls)] if fls else lb
    asc = not higher_is_better(metric)
    view = view.sort_values(f"{metric}|validation", ascending=asc, na_position="last").reset_index(drop=True)
    bts = backtest_keys({c.split("|", 1)[1] for c in view.columns if c.startswith(f"{metric}|")})
    cols = [f"{metric}|{p}" for p in [*parts_visible, *bts] if f"{metric}|{p}" in view]
    show = view[["#", "nombre", "modelo", "featurelist", "n vars", *cols, "brecha", "creado"]].copy()
    show.insert(0, "", ["Mejor" if m == best["model_id"] else "" for m in view["model_id"]])
    show["sobreajuste"] = show["brecha"].map(gap_status)
    show = show.style.apply(ink, subset=["", "sobreajuste"])
    vals = view[f"{metric}|validation"].dropna()
    nd = "%.4f" if BINARY else "%.2f"
    cfg = {f"{metric}|{p}": st.column_config.NumberColumn(plabel(p), format=nd)
           for p in parts_visible}
    cfg.update({f"{metric}|{b}": st.column_config.NumberColumn(plabel(b), format=nd)
                for b in bts})
    if not asc:  # the bar is fullest for the best model only when higher is better (AUC, R²...)
        cfg[f"{metric}|validation"] = st.column_config.ProgressColumn(
            "Validation", format=nd, min_value=float(vals.min()) - 1e-9 if len(vals) else 0,
            max_value=float(vals.max()) if len(vals) else 1)
    cfg.update({"brecha": st.column_config.NumberColumn("Brecha train-val", format="%.3f" if BINARY else "percent"),
                "creado": st.column_config.DatetimeColumn("Creado", format="YYYY-MM-DD HH:mm"),
                "#": st.column_config.NumberColumn("M", format="%d"),
                "": st.column_config.TextColumn(width=60),
                "nombre": "Nombre",
                "modelo": "Modelo",
                "featurelist": "Featurelist",
                "n vars": st.column_config.NumberColumn("Vars", format="%d"),
                "sobreajuste": "Sobreajuste"})
    ev = st.dataframe(show, hide_index=True, width="stretch", column_config=cfg, on_select="rerun",
                      selection_mode="single-row", height=min(38 * (len(view) + 1) + 3, 600))
    cut_txt = (f"Ok < {GAP_CUTS[0]} · Vigilar < {GAP_CUTS[1]}" if BINARY
               else f"Ok < {GAP_CUTS[0]:.0%} · Vigilar < {GAP_CUTS[1]:.0%} (error relativo)")
    st.caption(f"Selecciona una fila para abrir el modelo · brecha = diferencia Training vs Validation: {cut_txt}")
    if ev.selection.rows:
        mid = view.iloc[ev.selection.rows[0]]["model_id"]
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"Seleccionado: **{model_label(mid)}**")
        c2.button("Abrir modelo", type="primary", icon=":material/arrow_forward:", width="stretch",
                  on_click=go_to, args=("Modelo",), kwargs={"mid": mid})

# ------------------------------------------------------------------ Modelo

elif ss.page == "Modelo":
    c1, c2 = st.columns([3, 1])
    c1.selectbox("Modelo", ids, key="mid", format_func=model_label)
    mid = ss.mid
    m, ins = meta(slug, mid), insights(slug, mid)
    avail = [p for p in parts_visible if p in ins["partitions"]] + backtest_keys(ins["partitions"])
    pending = ss.pop("pending_src", None)
    if pending and pending[0] == mid and pending[1] in avail:
        ss[f"src_{mid}"] = pending[1]
    if ss.get(f"src_{mid}") not in avail:
        ss[f"src_{mid}"] = avail[0]
    src = c2.segmented_control("Partición", avail, format_func=pshort, key=f"src_{mid}") or avail[0]
    part = ins["partitions"][src]
    nav_path(("Proyectos", "Proyectos"), (pinfo["name"], "Leaderboard"), (f"M{m['number']}", None))
    st.title(m["name"])
    tags = " ".join(f":gray-badge[{badge(k)}={badge(v)}]" for k, v in (m.get("tags") or {}).items())
    st.markdown(f":blue-badge[{m['model_type']}] :violet-badge[{badge(m['featurelist'])} · {len(m['features'])} vars] "
                f":gray-badge[{part['n']:,} filas en {plabel(src)}] {tags}")
    if m.get("description"):
        st.caption(m["description"])
    backtest_panel(m, mid)

    pm, bm = part["metrics"], best
    k = st.columns(5)
    for col, (name, nd_) in zip(k, KPIS[TASK]):
        val = pm.get(name)
        ref = bm.get(f"{name}|{src}")
        delta = None if mid == bm["model_id"] or ref is None or pd.isna(ref) or val is None else val - ref
        col.metric(SHORT_METRIC.get(name, name), fmt(val, nd_),
                   None if delta is None else f"{delta:+,.{nd_}f} vs mejor",
                   delta_color="normal" if higher_is_better(name) else "inverse", help=h(name))

    own = (ins.get("by_partition") or {}).get(src)
    fx = own or ins
    calc_on = plabel(src) if own else "Validation"

    if BINARY:
        tab_names = [":material/show_chart: ROC y umbral", ":material/stacked_line_chart: Curvas",
                     ":material/bar_chart: Lift", ":material/area_chart: Distribución",
                     ":material/star: Feature Impact", ":material/timeline: Feature Effects",
                     ":material/table_chart: Métricas", ":material/account_tree: Blueprint",
                     ":material/tune: Advanced Tuning"]
    else:
        tab_names = [":material/bar_chart: Lift", ":material/scatter_plot: Residuals",
                     ":material/area_chart: Distribución", ":material/star: Feature Impact",
                     ":material/timeline: Feature Effects", ":material/table_chart: Métricas",
                     ":material/account_tree: Blueprint", ":material/tune: Advanced Tuning"]
    tabs = dict(zip(["roc", "curves", "lift", "dist", "fi", "fe", "metrics", "bp", "tune"] if BINARY
                    else ["lift", "resid", "dist", "fi", "fe", "metrics", "bp", "tune"], st.tabs(tab_names)))

    # ---------------- binary: ROC, threshold, confusion matrix, extra curves
    if BINARY:
        r = part["roc"]
        pts = sorted(r["points"], key=lambda p: p["threshold"])
        best_i = max(range(len(pts)), key=lambda i: pts[i].get("f1_score") or 0)
        # One threshold per model + partition. Its value lives in a plain session key (`thr_…`, never owned by a
        # widget, so Streamlit never drops it); the two sliders (ROC and Distribución) are views of it: they are
        # loaded from it before drawing and write back through a callback that tolerates a missing widget key
        # (the browser can resend a slider whose key Streamlit already discarded, e.g. after changing view).
        thr_key, th_key, thd_key = f"thr_{mid}_{src}", f"th_{mid}_{src}", f"thd_{mid}_{src}"
        if not isinstance(ss.get(thr_key), int) or not 0 <= ss[thr_key] < len(pts):
            ss[thr_key] = best_i  # index into pts; the value shown is the threshold itself
        ss[th_key] = ss[thd_key] = ss[thr_key]

        def th_fmt(i: int) -> str:
            t_ = pts[i]["threshold"]
            return f"{t_:.4f}" if t_ >= 1e-3 else f"{t_:.2e}"

        def sync_threshold(widget_key: str, store_key: str):
            v = ss.get(widget_key)
            if isinstance(v, int):
                ss[store_key] = v

        def threshold_metrics(pt: dict, counts: bool = False):
            """Metrics at the chosen threshold; recomputed on every slider move."""
            if counts:
                q = st.columns(4)
                for col, (abbr_, key_, tip) in zip(q, (("TP", "true_positive_score", "tp"),
                                                         ("FN", "false_negative_score", "fn"),
                                                         ("FP", "false_positive_score", "fp"),
                                                         ("TN", "true_negative_score", "tn"))):
                    col.metric(abbr_, f"{pt[key_]:,.0f}", help=h(tip))
            q = st.columns(3)
            q[0].metric("Precisión", fmt(pt["positive_predictive_value"], 3), help=h("precision"))
            q[1].metric("Recall", fmt(pt["true_positive_rate"], 3), help=h("recall"))
            q[2].metric("F1", fmt(pt["f1_score"], 3), help=h("f1"))
            q = st.columns(3)
            q[0].metric("Especificidad", fmt(pt["true_negative_rate"], 3), help=h("specificity"))
            q[1].metric("% marcado +", f"{pt['fraction_predicted_as_positive']:.1%}", help=h("flagged"))
            q[2].metric("Lift +", fmt(pt.get("lift_positive"), 2), help=h("lift_pos"))

        with tabs["roc"]:
            st.select_slider("Umbral de predicción", options=list(range(len(pts))), key=th_key, format_func=th_fmt,
                             on_change=sync_threshold, args=(th_key, thr_key))
            th_i = ss[thr_key]
            pt, th = pts[th_i], th_fmt(th_i)
            g1, g2 = st.columns([1.15, 1])
            with g1:
                label("Curva ROC")
                fig = go.Figure()
                fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar",
                                line=dict(dash="dot", color=MUTED, width=1), hoverinfo="skip")
                fig.add_scatter(x=[p["false_positive_rate"] for p in pts], y=[p["true_positive_rate"] for p in pts],
                                mode="lines", name=f"ROC (AUC {fmt(r['auc'], 3)})", line=dict(color=BLUE, width=2),
                                fill="tonexty", fillcolor=tint(BLUE, 0.08, 0.14),
                                customdata=[p["threshold"] for p in pts],
                                hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<br>umbral %{customdata:.3f}<extra></extra>")
                fig.add_scatter(x=[pt["false_positive_rate"]], y=[pt["true_positive_rate"]], mode="markers",
                                name=f"Umbral {th}",
                                marker=dict(size=12, color=ORANGE, line=DOT))
                chart(style(fig, 430, xaxis_title="Tasa de falsos positivos (FPR)",
                            yaxis_title="Tasa de verdaderos positivos (TPR)", hovermode="closest"))
            with g2:
                # DataRobot layout: rows = Actual (left), columns = Predicted (top), positive class first.
                neg = "0" if POS in ("1", "True", "1.0") else f"no {POS}"
                z = [[pt["true_positive_score"], pt["false_negative_score"]],
                     [pt["false_positive_score"], pt["true_negative_score"]]]
                abbr = [["TP", "FN"], ["FP", "TN"]]
                names = [["Verdaderos positivos", "Falsos negativos"], ["Falsos positivos", "Verdaderos negativos"]]
                tot = sum(map(sum, z)) or 1
                zmax = max(map(max, z)) or 1
                cls = [POS, neg]
                hm = go.Figure(go.Heatmap(
                    z=z, x=cls, y=cls, showscale=False, xgap=4, ygap=4,
                    colorscale=[[0, T["heat"][0]], [1, T["heat"][1]]], zmin=0, zmax=zmax,
                    customdata=[[f"{names[i][j]} ({abbr[i][j]})" for j in range(2)] for i in range(2)],
                    hovertemplate="Actual %{y} · Predicted %{x}<br>%{customdata}: %{z:,.0f}<extra></extra>"))
                for i in range(2):
                    for j in range(2):
                        v = z[i][j]
                        hm.add_annotation(
                            x=cls[j], y=cls[i], showarrow=False,
                            text=f"<b>{v:,.0f}</b> ({abbr[i][j]})<br><span style='font-size:11px'>{v / tot:.1%}</span>",
                            font=dict(size=15, color=T["heat_ink"]))
                style(hm, 290, legend=False, margin=dict(t=48, r=12, b=12, l=12))
                hm.update_xaxes(side="top", title=dict(text="<b>Predicted</b>", standoff=6), type="category",
                                ticks="", showline=False)
                hm.update_yaxes(autorange="reversed", title=dict(text="<b>Actual</b>", standoff=6), type="category",
                                showgrid=False, ticks="")
                label("Matriz de confusión")
                chart(hm)
                threshold_metrics(pt)

        with tabs["curves"]:
            th_i = ss[thr_key]
            pt, th = pts[th_i], th_fmt(th_i)
            kinds = ["Precision-Recall", "Cumulative Gain", "Cumulative Lift", "Profit Curve"]
            kind = st.segmented_control("Gráfico", kinds, key="curve_kind") or kinds[0]
            frac = [p["fraction_predicted_as_positive"] for p in pts]
            if kind == "Precision-Recall":
                label("Precision-Recall")
                pr = [(p["true_positive_rate"], p["positive_predictive_value"]) for p in pts
                      if p["positive_predictive_value"] is not None]
                fig = go.Figure()
                fig.add_scatter(x=[0, 1], y=[part["positive_rate"]] * 2, mode="lines",
                                name=f"Azar (tasa {part['positive_rate']:.3f})",
                                line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
                fig.add_scatter(x=[a for a, _ in pr], y=[b for _, b in pr], mode="lines",
                                name=f"PR (área {fmt(part['metrics'].get('Area Under PR Curve'), 3)})",
                                line=dict(color=BLUE, width=2),
                                hovertemplate="Recall %{x:.3f}<br>Precisión %{y:.3f}<extra></extra>")
                if pt["positive_predictive_value"] is not None:
                    fig.add_scatter(x=[pt["true_positive_rate"]], y=[pt["positive_predictive_value"]],
                                    mode="markers", name=f"Umbral {th}",
                                    marker=dict(size=12, color=ORANGE, line=DOT))
                chart(style(fig, 440, xaxis_title="Recall (TPR)", yaxis_title="Precisión (PPV)",
                            hovermode="closest", yaxis_range=[0, 1.02]))
            elif kind == "Cumulative Gain":
                label("Cumulative Gain")
                fig = go.Figure()
                fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar",
                                line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
                rate = part["positive_rate"] or 1
                fig.add_scatter(x=[0, rate, 1], y=[0, 1, 1], mode="lines", name="Ideal",
                                line=dict(dash="dash", color=AQUA, width=1.5), hoverinfo="skip")
                fig.add_scatter(x=frac, y=[p["true_positive_rate"] for p in pts], mode="lines", name="Modelo",
                                line=dict(color=BLUE, width=2),
                                hovertemplate="Revisando el %{x:.1%}<br>encuentras el %{y:.1%} de positivos"
                                              "<extra></extra>")
                fig.add_scatter(x=[pt["fraction_predicted_as_positive"]], y=[pt["true_positive_rate"]],
                                mode="markers", name=f"Umbral {th}",
                                marker=dict(size=12, color=ORANGE, line=DOT))
                chart(style(fig, 440, xaxis_title="% de la población (de mayor a menor puntaje)",
                            yaxis_title="% de positivos encontrados", hovermode="closest",
                            xaxis_tickformat=".0%", yaxis_tickformat=".0%"))
            elif kind == "Cumulative Lift":
                label("Cumulative Lift")
                cl = [(p["fraction_predicted_as_positive"], p["lift_positive"]) for p in pts
                      if p.get("lift_positive") is not None and p["fraction_predicted_as_positive"] > 0]
                fig = go.Figure()
                fig.add_scatter(x=[0, 1], y=[1, 1], mode="lines", name="Azar (1×)",
                                line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
                fig.add_scatter(x=[a for a, _ in cl], y=[b for _, b in cl], mode="lines", name="Modelo",
                                line=dict(color=BLUE, width=2),
                                hovertemplate="Top %{x:.1%}: %{y:.2f}× el azar<extra></extra>")
                if pt.get("lift_positive") is not None:
                    fig.add_scatter(x=[pt["fraction_predicted_as_positive"]], y=[pt["lift_positive"]],
                                    mode="markers", name=f"Umbral {th}",
                                    marker=dict(size=12, color=ORANGE, line=DOT))
                chart(style(fig, 440, xaxis_title="% de la población (de mayor a menor puntaje)",
                            yaxis_title="Lift acumulado (× azar)", hovermode="closest", xaxis_tickformat=".0%"))
            else:
                label("Profit Curve")
                st.markdown("**Matriz de pagos** (valor de cada resultado)")
                p1, p2, p3, p4 = st.columns(4)
                v_tp = p1.number_input("TP", key="pay_tp")
                v_fp = p2.number_input("FP", key="pay_fp")
                v_tn = p3.number_input("TN", key="pay_tn")
                v_fn = p4.number_input("FN", key="pay_fn")
                profit = [v_tp * p["true_positive_score"] + v_fp * p["false_positive_score"]
                          + v_tn * p["true_negative_score"] + v_fn * p["false_negative_score"] for p in pts]
                bi = int(np.argmax(profit))
                fig = go.Figure()
                fig.add_scatter(x=[p["threshold"] for p in pts], y=profit, mode="lines", name="Ganancia",
                                line=dict(color=BLUE, width=2),
                                hovertemplate="Umbral %{x:.3f}<br>Ganancia %{y:,.0f}<extra></extra>")
                fig.add_scatter(x=[pts[bi]["threshold"]], y=[profit[bi]], mode="markers",
                                name=f"Máxima ganancia (umbral {pts[bi]['threshold']:.3f})",
                                marker=dict(size=12, color=GOOD, line=DOT))
                fig.add_scatter(x=[pt["threshold"]], y=[profit[th_i]], mode="markers", name=f"Umbral actual {th}",
                                marker=dict(size=12, color=ORANGE, line=DOT))
                chart(style(fig, 420, xaxis_title=f"Umbral de {Y_NAME}", yaxis_title="Ganancia total",
                            hovermode="closest"))
                c = st.columns(3)
                c[0].metric("Máxima ganancia", f"{profit[bi]:,.0f}", help=h("profit_max"))
                c[1].metric("Umbral óptimo", f"{pts[bi]['threshold']:.3f}", help=h("profit_threshold"))
                c[2].metric("Ganancia en el umbral actual", f"{profit[th_i]:,.0f}", help=h("profit_current"))

        with tabs["dist"]:
            st.select_slider("Umbral de predicción", options=list(range(len(pts))), key=thd_key, format_func=th_fmt,
                             on_change=sync_threshold, args=(thd_key, thr_key))
            th_i = ss[thr_key]
            th = th_fmt(th_i)
            label("Distribución de predicciones")
            fig = go.Figure()
            curves = ((r["neg"], "Clase negativa", BLUE, tint(BLUE, 0.22, 0.30)),
                      (r["pos"], f"Clase positiva ({POS})", ORANGE, tint(ORANGE, 0.22, 0.30)))
            ymax = 0.0
            for vals, name, line, fill in curves:
                gx, gy = density(tuple(vals))
                ymax = max(ymax, max(gy or [0]))
                fig.add_scatter(x=gx, y=gy, name=f"{name} · {len(vals):,} filas", mode="lines", fill="tozeroy",
                                fillcolor=fill, line=dict(color=line, width=2, shape="spline", smoothing=0.6),
                                hovertemplate="P = %{x:.3f}<br>densidad %{y:.2f}<extra>" + name + "</extra>")
            fig.add_scatter(x=[pts[th_i]["threshold"]] * 2, y=[0, ymax * 1.05], mode="lines", name=f"Umbral {th}",
                            line=dict(dash="dash", color=MUTED, width=1.5), hoverinfo="skip")
            fig.update_yaxes(rangemode="tozero")
            chart(style(fig, 420, xaxis_title=Y_NAME, yaxis_title="Densidad", hovermode="x unified"))
            label(f"Métricas con umbral {th}")
            threshold_metrics(pts[th_i], counts=True)
            st.caption("Es el mismo umbral de la pestaña ROC: si lo mueves aquí, también cambia allá.")

    # ---------------- regression: residuals and predicted vs actual distribution
    else:
        res = part["residuals"]
        rp, ra = np.asarray(res["predicted"]), np.asarray(res["actual"])
        resid = ra - rp
        with tabs["resid"]:
            c = st.columns(3)
            c[0].metric("Residuo medio", fmt(float(resid.mean()), 2), help=h("resid_mean"))
            c[1].metric("Desv. estándar del residuo", fmt(float(resid.std()), 2), help=h("resid_std"))
            c[2].metric("Filas graficadas", f"{len(rp):,} de {part['n']:,}",
                        help=h("resid_rows"))
            g1, g2 = st.columns(2)
            with g1:
                label("Predicho vs real")
                lo_, hi_ = float(min(rp.min(), ra.min())), float(max(rp.max(), ra.max()))
                fig = go.Figure()
                fig.add_scattergl(x=ra, y=rp, mode="markers", name="Filas",
                                  marker=dict(size=5, color=BLUE, opacity=0.35),
                                  hovertemplate="Real %{x:,.2f}<br>Predicho %{y:,.2f}<extra></extra>")
                fig.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="Predicción perfecta",
                                line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
                chart(style(fig, 420, xaxis_title=f"Real ({pinfo['target']})",
                            yaxis_title=f"Predicho ({pinfo['target']})", hovermode="closest"))
            with g2:
                label("Residuo vs predicho")
                fig = go.Figure()
                fig.add_scattergl(x=rp, y=resid, mode="markers", name="Filas",
                                  marker=dict(size=5, color=ORANGE, opacity=0.35),
                                  hovertemplate="Predicho %{x:,.2f}<br>Residuo %{y:,.2f}<extra></extra>")
                fig.add_scatter(x=[float(rp.min()), float(rp.max())], y=[0, 0], mode="lines", name="Residuo 0",
                                line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
                chart(style(fig, 420, xaxis_title="Predicho", yaxis_title="Residuo (real − predicho)",
                            hovermode="closest"))
            label("Distribución de residuos")
            gx, gy = density(tuple(resid.tolist()), bounds=(None, None))
            fig = go.Figure()
            fig.add_scatter(x=gx, y=gy, mode="lines", fill="tozeroy", name="Residuos",
                            fillcolor=tint(BLUE, 0.22, 0.30), line=dict(color=BLUE, width=2, shape="spline"),
                            hovertemplate="Residuo %{x:,.2f}<br>densidad %{y:.3g}<extra></extra>")
            fig.add_scatter(x=[0, 0], y=[0, max(gy or [0]) * 1.05], mode="lines", name="Residuo 0",
                            line=dict(dash="dash", color=MUTED, width=1.5), hoverinfo="skip")
            chart(style(fig, 300, xaxis_title="Residuo (real − predicho)", yaxis_title="Densidad"))

        with tabs["dist"]:
            label("Distribución: predicho vs real")
            dist = part["distribution"]
            nonneg = min(min(dist["actual"]), min(dist["predicted"])) >= 0
            fig = go.Figure()
            for vals, name, line, fill in ((dist["actual"], "Real", BLUE, tint(BLUE, 0.22, 0.30)),
                                           (dist["predicted"], "Predicho", ORANGE, tint(ORANGE, 0.22, 0.30))):
                gx, gy = density(tuple(vals), bounds=(0.0 if nonneg else None, None))
                fig.add_scatter(x=gx, y=gy, name=f"{name} · {len(vals):,} filas", mode="lines", fill="tozeroy",
                                fillcolor=fill, line=dict(color=line, width=2, shape="spline", smoothing=0.6),
                                hovertemplate="%{x:,.2f}<br>densidad %{y:.3g}<extra>" + name + "</extra>")
            fig.update_yaxes(rangemode="tozero")
            chart(style(fig, 420, xaxis_title=str(pinfo["target"]), yaxis_title="Densidad", hovermode="x unified"))

    # ---------------- lift (both)
    with tabs["lift"]:
        c1, c2 = st.columns([1, 1], vertical_alignment="bottom")
        n = c1.segmented_control("Bins", [10, 15, 20, 30, 60], key="lift_n") or 10
        c2.toggle(f"«{POS}» es el resultado malo" if BINARY else f"Un {pinfo['target']} alto es peor",
                  value=HIGH_BAD, key=f"hib_{slug}", on_change=save_direction,
                  help="Define qué es 'peor' para ordenar los deciles (decil 1 = peor). Se guarda en el proyecto.")
        df = worst_first(regroup(part["lift"], n))
        base = part["positive_rate"] if BINARY else part["mean_target"]
        label("Lift Chart")
        fig = go.Figure()
        fig.add_bar(x=df["bin"], y=df["real"], name="Real", marker=dict(color=BLUE, cornerradius=4),
                    customdata=df["filas"],
                    hovertemplate="Bin %{x}<br>Real %{y:,.3f}<br>%{customdata:,} filas<extra></extra>")
        fig.add_scatter(x=df["bin"], y=df["predicho"], name="Predicho", mode="lines+markers",
                        line=dict(color=ORANGE, width=2), marker=dict(size=8),
                        hovertemplate="Bin %{x}<br>Predicho %{y:,.3f}<extra></extra>")
        base_name = f"Tasa base {base:.3f}" if BINARY else f"Media {fmt(base, 2)}"
        fig.add_scatter(x=[0.5, len(df) + 0.5], y=[base, base], mode="lines", name=base_name,
                        line=dict(dash="dot", color=MUTED, width=1.5), hoverinfo="skip")
        fig.update_xaxes(range=[0.5, len(df) + 0.5])
        chart(style(fig, 420, bargap=0.15, xaxis_title=bins_axis(n), yaxis_title=RATE_NAME, hovermode="x unified"))
        worst, bestv = df.iloc[0]["real"], df.iloc[-1]["real"]
        pairs = list(zip(df["real"], df["real"][1:]))
        mono = all(a >= b for a, b in pairs) if HIGH_BAD else all(a <= b for a, b in pairs)
        show_v = (lambda v: f"{v:.1%}") if BINARY else (lambda v: fmt(v, 2))
        c = st.columns(3)
        c[0].metric("Real en el bin 1 (peor)", show_v(worst), f"{worst / base:.2f}× la media" if base else None,
                    delta_color="off", help=h("lift_top"))
        c[1].metric(f"Real en el bin {len(df)} (mejor)", show_v(bestv),
                    f"{bestv / base:.2f}× la media" if base else None, delta_color="off", help=h("lift_bottom"))
        c[2].metric("Monotonía", "Ordena" if mono else "Pierde monotonía", help=h("monotony"))
        with st.expander("Ver tabla"):
            st.dataframe(df.assign(lift=df["real"] / base if base else None), hide_index=True, width="stretch",
                         column_config={c_: st.column_config.NumberColumn(format="%.4f")
                                        for c_ in ("real", "predicho", "lift")})

    # ---------------- feature impact (both)
    with tabs["fi"]:
        kinds = [k_ for k_, v in (("Permutación", fx.get("feature_impact")), ("SHAP", fx.get("shap_impact"))) if v]
        if not kinds:
            st.info("Sin Feature Impact para este modelo (se registró con feature_impact=False).")
        else:
            c1, c2 = st.columns([1, 2])
            if ss.get("fi_kind") not in kinds:
                ss.fi_kind = kinds[0]
            kind = c1.segmented_control("Tipo", kinds, key="fi_kind", help=h("fi_kind")) or kinds[0]
            loss_name = "caída de AUC" if BINARY else "aumento de RMSE"
            if kind == "Permutación":
                fi = pd.DataFrame(fx["feature_impact"]).rename(columns={
                    "featureName": "variable", "impactNormalized": "impacto", "impactUnnormalized": loss_name,
                    "impactStd": "desv. est."})
                note = (f"{loss_name.capitalize()} en {calc_on} al permutar cada variable (3 repeticiones). "
                        "≤ 0 = no aporta.")
            else:
                fi = pd.DataFrame(fx["shap_impact"]["rows"]).rename(columns={
                    "feature_name": "variable", "impact_normalized": "impacto", "impact_unnormalized": "media |SHAP|"})
                note = f"Media de |SHAP| sobre {fx['shap_impact']['n_rows']:,} filas de {calc_on}."
            top = len(fi) if len(fi) <= 5 else c2.slider("Variables a mostrar", 5, len(fi), min(20, len(fi)))
            d = fi.head(top).iloc[::-1]
            label("Feature Impact")
            fig = go.Figure(go.Bar(
                x=d["impacto"], y=d["variable"], orientation="h", text=[f"{v:.0%}" for v in d["impacto"]],
                textposition="outside", cliponaxis=False,
                marker=dict(color=[BLUE if v > 0 else CRITICAL for v in d["impacto"]], cornerradius=4),
                hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            lo = min(0.0, float(d["impacto"].min()) * 1.25)
            fig.update_xaxes(range=[lo, 1.15], tickformat=".0%")
            chart(style(fig, max(320, 26 * top), legend=False, xaxis_title="Impacto normalizado (máx = 100%)",
                        bargap=0.25))
            st.caption(note + (" Barras rojas = la variable empeora el modelo." if (fi["impacto"] <= 0).any() else ""))
            with st.expander("Ver tabla"):
                st.dataframe(fi, hide_index=True, width="stretch")

    # ---------------- feature effects (both)
    with tabs["fe"]:
        fe = fx.get("feature_effects") or []
        if not fe:
            st.info("Sin Feature Effects (effects_top=0).")
        else:
            name = st.selectbox("Variable (ordenadas por impacto)", [f["feature_name"] for f in fe],
                                key=f"fe_var_{mid}")
            f = next(x for x in fe if x["feature_name"] == name)

            def key(lbl):
                try:
                    return (0, float(lbl))
                except (TypeError, ValueError):
                    return (1, 0.0)

            pva = pd.DataFrame(f["predicted_vs_actual"]["data"])
            pdp = pd.DataFrame(f["partial_dependence"]["data"])
            if f["feature_type"] == "numeric":
                pva = pva.iloc[sorted(range(len(pva)), key=lambda i: key(pva["label"].iloc[i]))]
                if len(pdp):
                    pdp = pdp.iloc[sorted(range(len(pdp)), key=lambda i: key(pdp["label"].iloc[i]))]
            else:
                pva = pva.sort_values("row_count", ascending=False)
            order = list(pva["label"])
            label(f"Feature Effects · {name}")
            fig = go.Figure()
            fig.add_scatter(x=pva["label"], y=pva["actual"], name="Real", mode="lines+markers",
                            line=dict(color=BLUE, width=2), marker=dict(size=8))
            fig.add_scatter(x=pva["label"], y=pva["predicted"], name="Predicho", mode="lines+markers",
                            line=dict(color=ORANGE, width=2), marker=dict(size=8))
            if len(pdp):
                fig.add_scatter(x=pdp["label"], y=pdp["dependence"], name="Dependencia parcial", mode="lines+markers",
                                line=dict(color=AQUA, width=2, dash="dash"), marker=dict(size=8))
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=order)
            chart(style(fig, 400, yaxis_title=Y_NAME, hovermode="x unified"))
            label("Filas por tramo")
            cnt = go.Figure(go.Bar(x=pva["label"], y=pva["row_count"], marker=dict(color=MUTED, cornerradius=4),
                                   hovertemplate="%{x}: %{y:,} filas<extra></extra>"))
            cnt.update_xaxes(type="category", categoryorder="array", categoryarray=order, title=name)
            chart(style(cnt, 170, legend=False, yaxis_title="Filas", bargap=0.2))
            st.caption(f"Calculado en {calc_on} · dependencia parcial sobre 1.000 filas. Si Predicho se aleja de "
                       "Real, el modelo está mal calibrado en ese tramo.")

    # ---------------- metrics table and blueprint (both)
    with tabs["metrics"]:
        label("Métricas por partición")
        mt = pd.DataFrame({plabel(p): ins["partitions"][p]["metrics"] for p in avail})
        st.dataframe(mt, width="stretch", column_config={c_: st.column_config.NumberColumn(format="%.4f") for c_ in mt})
        c1, _ = st.columns([1, 2.4])
        with c1:
            label("Filas por partición")
            st.dataframe(pd.Series(m["rows"], name="filas").rename(index=plabel), width="stretch")

    # ---------------- Advanced Tuning: the algorithm's hyperparameters, as DataRobot shows them
    with tabs["tune"]:
        hp = m.get("hyperparams")
        if not hp or not hp.get("values"):
            st.info("Este modelo se registró con una versión anterior de skboard, que solo guardaba los parámetros "
                    "del pipeline. Vuelve a registrarlo para ver los hiperparámetros del algoritmo.")
            st.dataframe(pd.Series(m.get("params") or {}, name="valor"), width="stretch")
        else:
            vals, defs = hp["values"], hp.get("defaults") or {}

            def show(v) -> str:
                if isinstance(v, float):
                    return f"{v:.6g}"
                return "None" if v is None else str(v)

            def is_changed(p_: str) -> bool:
                return p_ in defs and vals.get(p_) != defs.get(p_)

            catalog = [(p_, rng) for p_, rng in tuning_for(hp["estimator"]) if p_ in vals]
            tuned = {p_ for p_, _ in catalog}
            n_changed = sum(is_changed(p_) for p_ in vals)
            st.markdown(f"**{hp['estimator']}** · {len(catalog)} hiperparámetros ajustables · "
                        f"{n_changed} distinto(s) del valor por defecto", help=h("params"))
            if catalog:
                tbl = pd.DataFrame([{"Parámetro": p_, "Valor": show(vals[p_]), "Por defecto": show(defs.get(p_)),
                                     "Rango / valores": rng, "Qué es": param_help(p_),
                                     "_changed": is_changed(p_)} for p_, rng in catalog])
                tbl = tbl.sort_values("_changed", ascending=False, kind="stable").reset_index(drop=True)
                ink_ = T["accent_ink"]
                styled = tbl.drop(columns="_changed").style.apply(
                    lambda col: [f"color: {ink_}; font-weight: 600" if c_ else "" for c_ in tbl["_changed"]],
                    subset=["Parámetro", "Valor"])
                st.dataframe(styled, hide_index=True, width="stretch",
                             column_config={"Qué es": st.column_config.TextColumn(width="large"),
                                            "Rango / valores": st.column_config.TextColumn(width="medium")})
                st.caption("En color, los hiperparámetros que se cambiaron respecto al valor por defecto del algoritmo. "
                           "El rango es el habitual de búsqueda (como en Advanced Tuning de DataRobot).")
            else:
                st.caption(f"{hp['estimator']} no está en el catálogo de Advanced Tuning; se muestran todos sus "
                           "parámetros abajo.")
            rest = [p_ for p_ in vals if p_ not in tuned]
            with st.expander(f"Otros parámetros del algoritmo ({len(rest)})", expanded=not catalog):
                st.dataframe(pd.DataFrame([{"Parámetro": p_, "Valor": show(vals[p_]),
                                            "Por defecto": show(defs.get(p_)), "Qué es": param_help(p_)}
                                           for p_ in rest]),
                             hide_index=True, width="stretch",
                             column_config={"Qué es": st.column_config.TextColumn(width="large")})
            if hp.get("steps"):
                label("Preprocesamiento del pipeline")
                st.dataframe(pd.DataFrame([{"Paso": s_["name"], "Tipo": s_["type"],
                                            "Configuración distinta del default": ", ".join(
                                                f"{k_}={show(v_)}" for k_, v_ in s_["changed"].items()) or "—"}
                                           for s_ in hp["steps"]]),
                             hide_index=True, width="stretch")

    with tabs["bp"]:
        label("Blueprint (pipeline)")
        bp = STORE / slug / "models" / mid / "blueprint.html"
        if bp.exists():
            # HTML generated by sklearn.estimator_html_repr at log time. It chooses its light or dark colours
            # from the text colour around it, so it is framed with the active theme's surface and ink.
            frame = (f"<style>html{{color-scheme:{SCHEME};background:{T['surface']}}}"
                     f"body{{color:{T['text']};margin:12px}}</style>")
            st.iframe(frame + bp.read_text(encoding="utf-8"), height=380)
        label(f"Variables usadas ({len(m['features'])})")
        st.markdown(" ".join(f":gray-badge[{badge(v)}]" for v in m["features"]))
        st.caption(f"model_id `{mid}` · registrado {m['created'].replace('T', ' ')} en {m.get('seconds')} s")

# ------------------------------------------------------------------ Comparar

elif ss.page == "Comparar":
    header("Comparar modelos",
           path=(("Proyectos", "Proyectos"), (pinfo["name"], "Leaderboard"), ("Comparar", None)))
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect("Modelos (hasta 6)", ids, default=ids[:3], max_selections=6, format_func=model_label)
    cmp_parts = parts_visible + backtest_keys({c.split("|", 1)[1] for c in lb.columns if "|" in c})
    if ss.get("cmp_src") not in cmp_parts:
        ss.cmp_src = "validation"
    src = c2.segmented_control("Partición", cmp_parts, format_func=pshort, key="cmp_src") or "validation"
    if not chosen:
        st.info("Elige al menos un modelo.")
        st.stop()
    main = "AUC" if BINARY else "RMSE"
    table_metrics = (("AUC", "Kolmogorov-Smirnov", "LogLoss", "Rate@Top10%") if BINARY
                     else ("RMSE", "MAE", "R Squared", "MAPE"))
    summ, curvef, liftf = [], go.Figure(), go.Figure()
    for i, mid in enumerate(chosen):
        ins = insights(slug, mid)
        if src not in ins["partitions"]:
            continue
        col, part = SERIES[i], ins["partitions"][src]
        r_ = lb.set_index("model_id").loc[mid]
        lab = f"M{r_['#']} · {r_['nombre']}"
        if BINARY:
            pts = sorted(part["roc"]["points"], key=lambda p: p["threshold"])
            curvef.add_scatter(x=[p["false_positive_rate"] for p in pts], y=[p["true_positive_rate"] for p in pts],
                               mode="lines", name=lab, line=dict(color=col, width=2))
        else:
            res = part["residuals"]
            curvef.add_scattergl(x=res["actual"], y=res["predicted"], mode="markers", name=lab,
                                 marker=dict(size=4, color=col, opacity=0.3))
        df = worst_first(regroup(part["lift"], 10))
        liftf.add_scatter(x=df["bin"], y=df["real"], mode="lines+markers", name=lab, line=dict(color=col, width=2),
                          marker=dict(size=8))
        summ.append({"modelo": lab, "color": col, **{k_: part["metrics"].get(k_) for k_ in table_metrics}})
    if not summ:
        st.info(f"Ninguno de los modelos elegidos tiene la partición {plabel(src)}.")
        st.stop()
    s = pd.DataFrame(summ)
    nd = 4 if BINARY else 2
    bar = go.Figure(go.Bar(x=s[main], y=s["modelo"], orientation="h", marker=dict(color=s["color"], cornerradius=4),
                           text=[fmt(v, nd) for v in s[main]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,.4f}<extra></extra>"))
    span = max(s[main].max() - s[main].min(), 0.02 if BINARY else abs(s[main].max()) * 0.05)
    lo_x = max(0.0, s[main].min() - span)
    bar.update_xaxes(range=[lo_x, s[main].max() + span * 0.6])
    bar.update_yaxes(autorange="reversed")
    label(f"{main} en {plabel(src)}")
    chart(style(bar, 70 + 44 * len(s), legend=False, bargap=0.35))
    g1, g2 = st.columns(2)
    with g1:
        if BINARY:
            label("ROC")
            curvef.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar",
                               line=dict(dash="dot", color=MUTED, width=1), hoverinfo="skip")
            chart(style(curvef, 440, xaxis_title="FPR", yaxis_title="TPR"))
        else:
            label("Predicho vs real")
            chart(style(curvef, 440, xaxis_title="Real", yaxis_title="Predicho", hovermode="closest"))
    with g2:
        label("Lift (valor real por decil de predicción)")
        chart(style(liftf, 440, xaxis_title=bins_axis(10), yaxis_title=RATE_NAME,
                    hovermode="x unified"))
    st.dataframe(s.drop(columns="color"), hide_index=True, width="stretch",
                 column_config={c_: st.column_config.NumberColumn(SHORT_METRIC.get(c_, c_), format="%.4f", help=h(c_))
                                for c_ in table_metrics})

# ------------------------------------------------------------------ Featurelists

elif ss.page == "Featurelists":
    header("Featurelists",
           path=(("Proyectos", "Proyectos"), (pinfo["name"], "Leaderboard"), ("Featurelists", None)))
    groups, by_name = {}, {}
    for mid in ids:
        mm = meta(slug, mid)
        feats_ = tuple(mm["features"])
        variants = by_name.setdefault(mm["featurelist"], [])
        if feats_ not in variants:  # same name, different variables (e.g. two 'Todas (12)'): keep both apart
            variants.append(feats_)
        i_ = variants.index(feats_)
        key_ = mm["featurelist"] if i_ == 0 else f"{mm['featurelist']} · variante {i_ + 1}"
        g = groups.setdefault(key_, {"features": mm["features"], "models": []})
        g["models"].append((mid, mm["metrics"].get(metric0, {}).get("validation")))
    pick = max if higher_is_better(metric0) else min
    fl = pd.DataFrame([{"featurelist": k_, "variables": len(g["features"]), "modelos": len(g["models"]),
                        "mejor": pick((v for _, v in g["models"] if v is not None), default=None)}
                       for k_, g in groups.items()]).sort_values("mejor", ascending=not higher_is_better(metric0))
    ev = st.dataframe(fl, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={"featurelist": st.column_config.TextColumn("Featurelist", width="large"),
                                     "variables": st.column_config.NumberColumn("Variables", format="%d"),
                                     "modelos": st.column_config.NumberColumn("Modelos", format="%d"),
                                     "mejor": st.column_config.NumberColumn(f"Mejor {metric0}", format="%.4f")})
    name = fl.iloc[ev.selection.rows[0]]["featurelist"] if ev.selection.rows else fl.iloc[0]["featurelist"]
    g = groups[name]
    st.subheader(name)
    st.markdown(" ".join(f":gray-badge[{badge(v)}]" for v in g["features"]))
    st.caption("Modelos con esta lista: " + ", ".join(model_label(mid) for mid, _ in g["models"]))
