# skboard — visuales tipo DataRobot para tus modelos scikit-learn (MVP local)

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
    X_train=Xt, y_train=yt,         # opcional: métricas de training (brecha de sobreajuste)
    X_valid=Xv, y_valid=yv,         # obligatorio: aquí se calculan Feature Impact y Effects
    X_holdout=Xh, y_holdout=yh,     # opcional (oculto por defecto en la app)
    cv=5,                           # opcional: AUC out-of-fold (re-entrena k clones)
    pos_label=1, featurelist="Variables base", tags={"target": "default_30d"},
)
```
Sirve con clasificadores binarios (`predict_proba`) y regresores (`predict`) de sklearn, Pipelines, LightGBM o
XGBoost. El tipo se detecta solo: binario → ROC, curvas, matriz de confusión; regresión → Lift, residuos, RMSE/MAE/R².

### Data (EDA automático, como la pestaña Data de DataRobot)
Al registrar el primer modelo de un proyecto se perfilan sus datos de training: tipo de variable, únicos,
faltantes, estadísticos, importancia univariada frente al target y alertas de calidad (posible fuga de target,
faltantes disfrazados como -999, tipo ID, outliers, exceso de ceros, constantes). También se puede perfilar
cualquier dataset desde la vista Data o con:
```python
skboard.add_dataset("Riesgo de crédito", df, target="Target", name="Base completa 2026")
```

### Backtest OOT (como el external test de DataRobot)
Con un dataset que tenga las variables del modelo y la columna `Target` se calcula todo para ese periodo:
```python
skboard.log_model(..., save_model=True, backtest=df_oot, backtest_name="OOT trimestre 1")  # al registrar
skboard.add_backtest("Riesgo de crédito", "LGBM base", df_oot, name="OOT trimestre 2")  # después
```
También se puede cargar el archivo (CSV/XLSX/Parquet) desde la vista Modelo → "Backtest OOT" si el modelo
se registró con `save_model=True`. Las filas sin Target se excluyen.
Desde otro proyecto uv sin tocar su pyproject (ruta = donde clonaste este repo):
`uv run --with-editable <ruta>/skboard python mi_script.py`

## 2. Ver
Doble clic en `iniciar.bat` → http://localhost:8502

Los (?) se reservan para lo que más lo necesita: las métricas, los hiperparámetros (con una columna «Qué es» por parámetro) y el tipo de Feature Impact (textos en `help_texts.py`).

Vistas: Proyectos · Leaderboard (todas las métricas × partición + brecha train-val) · Modelo (métricas,
ROC + umbral + matriz de confusión, Lift 10–60 bins, distribución, Feature Impact por permutación / SHAP,
Feature Effects = dependencia parcial + predicho vs real, Blueprint = pipeline) · Comparar · Featurelists.

## Notas
- Todo queda en `~/.skboard/store/<proyecto>/models/<id>/` (JSON; `model.joblib` solo con `save_model=True`). Otra ruta: `SKBOARD_STORE`.
- La app solo lee JSON: no depende de la versión de sklearn con la que entrenas.
- SHAP: nativo en LightGBM/XGBoost; para otros árboles instala el extra `shap`. Con pipelines que codifican variables se omite (usa Feature Impact).
- Demo: `uv run python examples/demo.py` (proyecto binario + regresión, con backtest OOT y CSVs de ejemplo en `examples/`).

## Diseño
La interfaz tiene dos paletas de primera clase, clara y oscura; se cambia en el menú ⋮ de Streamlit (System, Light o Dark). `.streamlit/config.toml` define ambas para los widgets, `theme.css` usa `light-dark()` (sigue el tema activo al instante) y `ui_theme.py` da a las gráficas de Plotly la superficie, la tinta y los tonos de cada modo; un componente invisible avisa del cambio de tema para redibujarlas. Los colores de las gráficas usan una paleta validada para daltonismo, y se respetan `prefers-reduced-motion` y `prefers-contrast`.
