# skboard — visuales tipo DataRobot para tus modelos scikit-learn

Leaderboard, insights y EDA al estilo de DataRobot para los modelos que entrenas tú mismo en Python, sin subir
nada a ningún servicio: una librería que registra cada modelo (`skboard.log_model`) y una app local en Streamlit
para explorarlos. Versión **0.1.0** · cambios en [CHANGELOG.md](CHANGELOG.md).

## 0. Instalación (una vez)
1. Instala uv: `winget install --id=astral-sh.uv -e` (o https://docs.astral.sh/uv/).
2. `git clone https://github.com/neiderolaya26/skboard.git && cd skboard`
3. `uv sync` (descarga Python 3.12 y dependencias en `.venv`, no toca tu Python).
4. Prueba: `uv run python examples/demo.py` y luego `iniciar.bat` (o `uv run streamlit run app.py`).

## 1. Registrar un modelo (desde cualquier script o notebook)
```python
import skboard
skboard.log_model(
    "Riesgo de crédito",            # proyecto (agrupa modelos, como en DataRobot)
    "LGBM base",                    # nombre del modelo en el leaderboard
    model,                          # ya entrenado (o fit=True con X_train/y_train)
    X_train=Xt, y_train=yt,         # opcional: métricas de training (brecha de sobreajuste) y EDA
    X_valid=Xv, y_valid=yv,         # obligatorio: aquí se calculan Feature Impact y Effects
    X_holdout=Xh, y_holdout=yh,     # opcional (oculto por defecto en la app)
    cv=5,                           # opcional: métricas out-of-fold (re-entrena k clones)
    pos_label=1, featurelist="Variables base", tags={"target": "default_30d"},
    save_model=True,                # permite cargar backtests luego desde la app
)
```
Sirve con clasificadores binarios (`predict_proba`) y regresores (`predict`) de sklearn, Pipelines, LightGBM o
XGBoost. El tipo se detecta solo: binario → ROC, curvas, matriz de confusión; regresión → Lift, residuos,
RMSE/MAE/R². Las filas sin target se excluyen e informan; los multiclase todavía no están soportados.

Desde otro proyecto uv sin tocar su pyproject (ruta = donde clonaste este repo):
`uv run --with-editable <ruta>/skboard python mi_script.py`

### Data (EDA automático, como la pestaña Data de DataRobot)
Al registrar el primer modelo de un proyecto se perfilan sus datos de training: tipo de variable, únicos,
faltantes, estadísticos, importancia univariada frente al target y alertas de calidad (posible fuga de target,
faltantes disfrazados como -999, tipo ID, outliers, exceso de ceros, constantes). También se puede perfilar
cualquier dataset desde la vista Data o con:
```python
skboard.add_dataset("Riesgo de crédito", df, target="Target", name="Base completa")
```

### Backtest OOT (como el external test de DataRobot)
Con un dataset que tenga las variables del modelo y la columna `Target` se calcula todo para ese periodo:
```python
skboard.log_model(..., save_model=True, backtest=df_oot, backtest_name="OOT trimestre 1")  # al registrar
skboard.add_backtest("Riesgo de crédito", "LGBM base", df_oot, name="OOT trimestre 2")  # después
```
También se puede cargar el archivo (CSV/XLSX/Parquet) desde la vista Modelo → "Backtest OOT" si el modelo
se registró con `save_model=True`. Las filas sin Target, o con valores que no son ninguna de las dos clases,
se excluyen y se informan.

## 2. Ver
Doble clic en `iniciar.bat` → http://localhost:8502

| Vista | Qué muestra |
|---|---|
| Proyectos | Todos los proyectos del store |
| Data | EDA automático: perfil, importancia y calidad de cada variable, distribución y target por tramo |
| Leaderboard | Todas las métricas × partición (Training, Validation, CV, Holdout, backtests) y brecha de sobreajuste |
| Modelo | Métricas · ROC + umbral + matriz de confusión · Precision-Recall, Cumulative Gain/Lift, Profit · Lift por deciles (1 = peor) · distribución con umbral y métricas en vivo · residuos (regresión) · Feature Impact (permutación / SHAP) · Feature Effects · Blueprint · Advanced Tuning |
| Comparar | Hasta 6 modelos: métrica principal, ROC o predicho vs real, Lift |
| Featurelists | Conjuntos de variables y su mejor resultado |

Los (?) se reservan para las métricas, los hiperparámetros (columna «Qué es») y el tipo de Feature Impact
(textos en `help_texts.py`). En Lift, el decil 1 es el peor; qué es «peor» se define por proyecto con el
interruptor de la pestaña o `skboard.set_project_option(proyecto, high_is_bad=...)`.

## Notas
- Todo queda en `~/.skboard/store/<proyecto>/` (JSON; `model.joblib` solo con `save_model=True`). Otra ruta: `SKBOARD_STORE`.
- La app solo lee JSON para los gráficos; cargar backtests desde la app sí recarga el modelo (`joblib`), así que
  solo abre stores propios.
- SHAP: nativo en LightGBM/XGBoost; para otros árboles instala el extra `shap`. Con pipelines que codifican variables se omite (usa Feature Impact).
- Demo: `uv run python examples/demo.py` (proyecto binario + regresión, con backtest OOT y CSVs de ejemplo en `examples/`).
- Si cambias módulos auxiliares (`help_texts.py`, `ui_theme.py`, `src/`) con la app abierta, reiníciala.

## Tests
```
uv sync --group dev
uv run pytest
```
Generan los proyectos demo en un store temporal y prueban la librería (métricas, etiquetas, backtests, EDA,
casos de la auditoría) y todas las vistas de la app con `streamlit.testing`. Corren en GitHub Actions en cada push y PR.

## Diseño
La interfaz tiene dos paletas de primera clase, clara y oscura; se cambia en el menú ⋮ de Streamlit (System, Light o Dark). `.streamlit/config.toml` define ambas para los widgets, `theme.css` usa `light-dark()` (sigue el tema activo al instante) y `ui_theme.py` da a las gráficas de Plotly la superficie, la tinta y los tonos de cada modo; un componente invisible avisa del cambio de tema para redibujarlas. Los colores de las gráficas usan una paleta validada para daltonismo, y se respetan `prefers-reduced-motion` y `prefers-contrast`.
