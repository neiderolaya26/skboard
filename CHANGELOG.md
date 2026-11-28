# Changelog

## 0.1.1 — 2026-11-27

### Corregido
- App: un CSV separado por `;` con decimales con punto (p. ej. `to_csv(sep=';')`) ya no se lee como texto; la
  marca decimal se detecta del contenido (`skboard.tables.read_table`).
- `list_projects()` devuelve los nombres de los proyectos (los que aceptan las demás funciones), no sus carpetas.
- `log_model` rechaza con un mensaje claro un clasificador sin `predict_proba` (p. ej. `LinearSVC`) en vez de
  registrarlo como regresión.
- Un modelo sin `classes_` usa las clases `[0, 1]` de forma coherente (antes fallaba con un error confuso).
- Los números de modelo (M1, M2…) no se reutilizan aunque se borre el último.
- `add_dataset(target=...)` ya no cambia en silencio a otra columna si la indicada no existe.
- App: un `project.json` o `meta.json` dañado ya no tumba el visor; se omite y se lista en la barra lateral.
- App: featurelists con el mismo nombre pero distintas variables se muestran por separado («variante 2»).
- App: la barra de progreso del leaderboard solo aparece en métricas donde mayor es mejor.
- App: tags, featurelists o variables con `[` `]` ya no rompen las insignias, y los nombres en avisos se
  muestran tal cual (sin `&amp;`).

### Mantenimiento
- CI con `actions/checkout@v5` y `setup-uv@v7` (Node 24). Docstrings actualizados.

## 0.1.0 — 2026-11-23

Primera versión completa.

### Librería (`skboard`)
- `log_model`: registra clasificadores binarios y regresores (sklearn, Pipelines, LightGBM, XGBoost) con métricas
  por partición (Training, Validation, Cross Validation out-of-fold, Holdout), puntos ROC, Lift, distribución de
  predicciones, residuos, Feature Impact por permutación, SHAP (nativo en LightGBM/XGBoost), Feature Effects
  (dependencia parcial + predicho vs real), blueprint del pipeline e hiperparámetros del algoritmo con sus defaults.
- `add_backtest` / `remove_backtest`: evaluación fuera de tiempo con columna `Target`, como el external test de DataRobot.
- `add_dataset` y `skboard.eda`: EDA automático por variable (tipo, faltantes, estadísticos, importancia univariada
  con validación cruzada en dos mitades, alertas de calidad). El primer modelo de cada proyecto perfila su training.
- `set_project_option(high_is_bad=...)`, `delete_model`, `delete_project`.
- Robustez (auditoría): Lift y tasa top 10 % sin sesgo por empates; filas sin target o con etiquetas no reconocidas
  se excluyen e informan; multiclase rechazado; `task` y métrica validados; numeración, nombres de proyecto y
  borrado seguros; nada queda escrito a medias si un registro falla.

### App (Streamlit)
- Vistas Proyectos, Data, Leaderboard, Modelo, Comparar y Featurelists, con navegación por ruta.
- Modelo: ROC con umbral y matriz de confusión estilo DataRobot; Precision-Recall, Cumulative Gain, Cumulative
  Lift y Profit Curve; Lift por deciles (decil 1 = peor); distribución KDE con su propio umbral y métricas en
  vivo; residuos para regresión; Feature Impact y Feature Effects; Blueprint; Advanced Tuning con catálogo de
  rangos para 24 tipos de modelo; panel de backtest OOT (CSV/XLSX/Parquet).
- Paletas clara y oscura, gráficas tematizadas, tooltips en métricas e hiperparámetros.
- El modelo, la partición y el umbral elegidos se conservan al cambiar de vista.

### Calidad
- Tests con pytest (librería + todas las vistas con `streamlit.testing`) y CI en GitHub Actions.
