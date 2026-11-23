"""Glossary for the (?) tooltips. Plain language for someone who has never used DataRobot.

Tooltips are kept only where they earn their place: metrics, hyperparameters and the Feature Impact type.
Edit the wording here; app.py only references the keys.
"""

H: dict[str, str] = {
    # ------------------------------------------------------------ binary metrics
    "AUC": "Área bajo la curva ROC. Probabilidad de que el modelo le dé más puntaje a un caso positivo que a uno "
           "negativo elegidos al azar. 0,5 = azar, 1 = perfecto.",
    "Kolmogorov-Smirnov": "KS: máxima separación entre la distribución de puntajes de positivos y negativos. "
                          "Más alto = separa mejor. Muy usado en riesgo de crédito.",
    "Gini Norm": "Gini = 2 × AUC − 1. Misma información que el AUC, en escala de 0 (azar) a 1 (perfecto).",
    "LogLoss": "Error de las probabilidades: castiga fuerte cuando el modelo está muy seguro y se equivoca. "
               "Más bajo es mejor.",
    "RMSE": "Raíz del error cuadrático medio. En binario mide qué tan lejos está la probabilidad del resultado "
            "real (0/1); en regresión, el error típico en las unidades del target. Más bajo es mejor.",
    "Rate@Top10%": "Tasa real de la clase positiva en el 10 % de filas con la predicción más alta.",

    # ------------------------------------------------------------ regression metrics
    "MAE": "Error absoluto medio, en las unidades del target. Más bajo es mejor; menos sensible a valores "
           "extremos que el RMSE.",
    "R Squared": "R²: proporción de la variación del target que explica el modelo. 1 = perfecto, 0 = igual que "
                 "predecir siempre el promedio, negativo = peor que eso.",
    "MAPE": "Error porcentual absoluto medio. Error promedio como % del valor real (excluye targets en 0).",
    "RMSLE": "RMSE sobre el logaritmo: mide errores relativos, útil cuando el target varía en órdenes de magnitud "
             "(ingresos, montos). Solo para targets ≥ 0.",

    # ------------------------------------------------------------ threshold metrics (binary)
    "tp": "Verdaderos positivos: casos positivos reales que quedan por encima del umbral (bien detectados).",
    "fn": "Falsos negativos: casos positivos reales que quedan por debajo del umbral (se escapan).",
    "fp": "Falsos positivos: casos negativos reales que quedan por encima del umbral (falsas alarmas).",
    "tn": "Verdaderos negativos: casos negativos reales que quedan por debajo del umbral (bien descartados).",
    "precision": "De los casos que el modelo marca como positivos, qué fracción lo es realmente (PPV).",
    "recall": "De todos los positivos reales, qué fracción encuentra el modelo (TPR, sensibilidad).",
    "f1": "Media armónica de precisión y recall: equilibrio entre ambas.",
    "specificity": "De todos los negativos reales, qué fracción el modelo deja correctamente como negativos (TNR).",
    "flagged": "Porcentaje de filas que quedan por encima del umbral (marcadas como positivas).",
    "lift_pos": "Cuántas veces más positivos hay entre los marcados que en la población total.",

    # ------------------------------------------------------------ profit metrics (binary)
    "profit_max": "Mayor ganancia total alcanzable entre todos los umbrales, con la matriz de pagos indicada.",
    "profit_threshold": "Umbral de probabilidad en el que se obtiene la máxima ganancia.",
    "profit_current": "Ganancia total si se usa el umbral elegido en la pestaña ROC.",

    # ------------------------------------------------------------ lift metrics
    "lift_top": "Valor real promedio en el bin 1, el grupo que el modelo considera peor, comparado con el "
                "promedio general.",
    "lift_bottom": "Valor real promedio en el último bin, el grupo que el modelo considera mejor, comparado con el "
                   "promedio general.",
    "monotony": "Si el valor real empeora de forma consistente desde el mejor bin hasta el bin 1 (peor), el modelo "
                "'ordena'. Si algún bin rompe ese orden, pierde monotonía en ese tramo.",

    # ------------------------------------------------------------ residual metrics (regression)
    "resid_mean": "Promedio de real − predicho. Positivo = el modelo subestima; negativo = sobreestima.",
    "resid_std": "Dispersión típica de los errores.",
    "resid_rows": "Para que el gráfico sea fluido se dibuja una muestra aleatoria de filas.",

    # ------------------------------------------------------------ feature impact and hyperparameters
    "fi_kind": "**Permutación**: cuánto empeora el modelo al desordenar una variable (lo que hace DataRobot).\n\n"
               "**SHAP**: cuánto mueve cada variable las predicciones en promedio (solo en algunos modelos).",
    "params": "Hiperparámetros con los que se configuró el modelo. La columna «Qué es» explica los más comunes.",
}

# One short sentence per common hyperparameter (sklearn, LightGBM, XGBoost). Keys are the bare names,
# without pipeline prefixes such as "model__".
PARAMS: dict[str, str] = {
    # linear models
    "C": "Inverso de la regularización: valores bajos regularizan más (modelo más simple).",
    "penalty": "Tipo de regularización que castiga coeficientes grandes (l1, l2, elasticnet o ninguna).",
    "l1_ratio": "Mezcla entre L1 y L2 en elasticnet: 0 = solo L2, 1 = solo L1.",
    "alpha": "Fuerza de la regularización: valores altos simplifican más el modelo.",
    "solver": "Algoritmo de optimización que ajusta los coeficientes.",
    "max_iter": "Máximo de iteraciones del entrenamiento (en boosting de sklearn, número de árboles).",
    "tol": "Tolerancia para detener el entrenamiento cuando la mejora es menor que este valor.",
    "fit_intercept": "Si el modelo ajusta un término independiente (intercepto).",
    "intercept_scaling": "Escala del intercepto; solo afecta al solver liblinear.",
    "class_weight": "Peso de cada clase; 'balanced' da más peso a la clase menos frecuente.",
    "dual": "Formulación del problema de optimización (dual o primal).",
    "multi_class": "Estrategia para problemas con más de dos clases.",
    "warm_start": "Reutiliza la solución del ajuste anterior como punto de partida.",
    "positive": "Obliga a que todos los coeficientes sean positivos.",
    # trees and ensembles
    "n_estimators": "Número de árboles del modelo.",
    "max_depth": "Profundidad máxima de cada árbol; más profundidad = más complejidad y riesgo de sobreajuste.",
    "min_samples_leaf": "Mínimo de filas que debe tener cada hoja; valores altos suavizan el modelo.",
    "min_samples_split": "Mínimo de filas que debe tener un nodo para poder dividirse.",
    "min_weight_fraction_leaf": "Fracción mínima del peso total que debe quedar en cada hoja.",
    "max_features": "Cuántas variables se evalúan al buscar cada división.",
    "max_leaf_nodes": "Máximo de hojas por árbol; limita su complejidad.",
    "criterion": "Función que mide la calidad de cada división del árbol.",
    "bootstrap": "Si cada árbol se entrena con una muestra con reemplazo de las filas.",
    "oob_score": "Si se estima el rendimiento con las filas que cada árbol no usó.",
    "max_samples": "Fracción o número de filas que usa cada árbol.",
    "ccp_alpha": "Fuerza de la poda del árbol: valores altos eliminan más ramas.",
    "min_impurity_decrease": "Mejora mínima que debe aportar una división para hacerse.",
    # boosting
    "learning_rate": "Cuánto corrige cada árbol al anterior; valores bajos aprenden más lento pero generalizan mejor.",
    "l2_regularization": "Regularización L2 sobre los valores de las hojas; reduce el sobreajuste.",
    "max_bins": "Número de tramos en que se agrupa cada variable numérica antes de entrenar.",
    "early_stopping": "Detiene el entrenamiento cuando la validación interna deja de mejorar.",
    "validation_fraction": "Fracción de los datos reservada para el early stopping.",
    "n_iter_no_change": "Iteraciones sin mejora que se toleran antes de detener el entrenamiento.",
    "loss": "Función de pérdida que el modelo minimiza.",
    "quantile": "Cuantil que se predice cuando la pérdida es 'quantile'.",
    "scoring": "Métrica usada para decidir el early stopping.",
    "categorical_features": "Variables que el modelo trata como categóricas.",
    "monotonic_cst": "Restricciones de monotonía: obliga a que la predicción suba o baje con una variable.",
    "interaction_cst": "Restringe qué variables pueden interactuar dentro de un mismo árbol.",
    "num_leaves": "Máximo de hojas por árbol en LightGBM; principal control de complejidad.",
    "min_child_samples": "Mínimo de filas por hoja en LightGBM.",
    "min_child_weight": "Peso mínimo (suma de hessianos) que debe tener una hoja.",
    "min_split_gain": "Ganancia mínima para hacer una división (LightGBM).",
    "gamma": "Ganancia mínima para hacer una división (XGBoost).",
    "subsample": "Fracción de filas que usa cada árbol; menor que 1 reduce el sobreajuste.",
    "subsample_for_bin": "Filas usadas para construir los tramos de las variables (LightGBM).",
    "subsample_freq": "Cada cuántas iteraciones se vuelve a muestrear las filas.",
    "colsample_bytree": "Fracción de variables que usa cada árbol.",
    "colsample_bylevel": "Fracción de variables que se usa en cada nivel del árbol.",
    "colsample_bynode": "Fracción de variables que se usa en cada división.",
    "reg_alpha": "Regularización L1 sobre los pesos de las hojas.",
    "reg_lambda": "Regularización L2 sobre los pesos de las hojas.",
    "scale_pos_weight": "Peso extra para la clase positiva cuando está desbalanceada.",
    "boosting_type": "Variante de boosting de LightGBM (gbdt, dart, goss).",
    "booster": "Tipo de modelo base de XGBoost (gbtree, gblinear, dart).",
    "tree_method": "Algoritmo con el que XGBoost construye los árboles.",
    "objective": "Función objetivo que optimiza el modelo (por ejemplo binary o regression).",
    "eval_metric": "Métrica con la que se evalúa durante el entrenamiento.",
    "importance_type": "Cómo se calcula la importancia nativa de las variables (split o gain).",
    "early_stopping_rounds": "Rondas sin mejora que se toleran antes de detener el entrenamiento.",
    # neighbours, SVM, networks
    "n_neighbors": "Número de vecinos que se consultan para predecir.",
    "weights": "Cómo se ponderan los vecinos (todos igual o por distancia).",
    "kernel": "Función que transforma los datos en una SVM.",
    "degree": "Grado del polinomio (kernel polinómico o variables polinómicas).",
    "probability": "Si la SVM calcula probabilidades además de la clase.",
    "hidden_layer_sizes": "Número de neuronas en cada capa oculta de la red.",
    "activation": "Función de activación de las capas ocultas.",
    "batch_size": "Filas que se procesan en cada paso del entrenamiento.",
    # preprocessing and pipeline
    "steps": "Pasos del pipeline, en orden: preprocesamiento y modelo final.",
    "memory": "Carpeta para guardar en caché los pasos ya ajustados del pipeline.",
    "transform_input": "Entradas adicionales que también pasan por los pasos de transformación.",
    "transformers": "Transformaciones que se aplican a cada grupo de columnas.",
    "remainder": "Qué se hace con las columnas que no tienen transformación asignada.",
    "sparse_threshold": "Densidad por debajo de la cual el resultado se guarda como matriz dispersa.",
    "transformer_weights": "Peso multiplicativo para la salida de cada transformador.",
    "verbose_feature_names_out": "Si los nombres de salida llevan el prefijo del transformador.",
    "force_int_remainder_cols": "Opción interna de compatibilidad para las columnas restantes.",
    "strategy": "Con qué valor se rellenan los datos faltantes (media, mediana, más frecuente o constante).",
    "fill_value": "Valor con el que se rellenan los faltantes cuando la estrategia es constante.",
    "missing_values": "Qué valor se considera dato faltante.",
    "add_indicator": "Agrega una columna que marca dónde había datos faltantes.",
    "keep_empty_features": "Conserva las columnas que solo tenían datos faltantes.",
    "with_mean": "Si se centra cada variable restando su media.",
    "with_std": "Si se escala cada variable dividiendo por su desviación estándar.",
    "handle_unknown": "Qué hacer con categorías que no aparecieron en el entrenamiento.",
    "categories": "Categorías esperadas de cada variable ('auto' las toma de los datos).",
    "drop": "Categoría que se descarta al codificar para evitar columnas redundantes.",
    "sparse_output": "Si el resultado se devuelve como matriz dispersa.",
    "min_frequency": "Frecuencia mínima para que una categoría tenga columna propia.",
    "max_categories": "Máximo de categorías por variable; las menos frecuentes se agrupan.",
    "unknown_value": "Valor que se asigna a las categorías desconocidas.",
    "encoded_missing_value": "Valor con el que se codifican los datos faltantes.",
    "dtype": "Tipo de dato del resultado.",
    "copy": "Si se trabaja sobre una copia de los datos en lugar de modificarlos.",
    "feature_name_combiner": "Cómo se forman los nombres de las columnas codificadas.",
    # general
    "random_state": "Semilla aleatoria: fija el resultado para que sea reproducible.",
    "seed": "Semilla aleatoria: fija el resultado para que sea reproducible.",
    "n_jobs": "Núcleos de CPU usados en paralelo (-1 = todos).",
    "n_threads": "Hilos de CPU usados en paralelo.",
    "verbose": "Nivel de detalle de los mensajes durante el entrenamiento.",
    "verbosity": "Nivel de detalle de los mensajes durante el entrenamiento.",
    "device": "Dispositivo de cómputo (cpu o gpu).",
}


def h(key: str) -> str | None:
    """Tooltip text, or None so Streamlit just omits the (?) for unknown keys."""
    return H.get(key)


def param_help(name: str) -> str:
    """Description of a hyperparameter; pipeline prefixes ("model__", "prep__num__") are stripped.

    Unknown parameters get an empty description.
    """
    return PARAMS.get(str(name).rsplit("__", 1)[-1], "")


# ---------------------------------------------------------------- Advanced Tuning catalog
# Tunable hyperparameters per model type, with the usual search range or accepted values, mirroring what
# DataRobot's Advanced Tuning exposes for the equivalent blueprint. Ranges are typical tuning ranges,
# not hard library limits.
PARAMS.update({
    "p": "Potencia de la distancia de Minkowski: 1 = Manhattan, 2 = Euclídea.",
    "metric": "Medida de distancia entre filas para buscar vecinos.",
    "max_delta_step": "Límite al cambio de cada hoja por iteración; ayuda con clases muy desbalanceadas.",
    "eta0": "Tasa de aprendizaje inicial del descenso de gradiente estocástico.",
    "epsilon": "Margen de error dentro del cual no se penaliza la predicción (SVR).",
})

_LINEAR_REG = [("alpha", "0.0001 – 1000 (escala log)"), ("fit_intercept", "True, False"),
               ("solver", "auto, svd, cholesky, lsqr, sag, saga"), ("max_iter", "100 – 10 000"), ("tol", "1e-6 – 1e-2")]
_RF = [("n_estimators", "50 – 1 000"), ("max_depth", "None o 2 – 50"),
       ("max_features", "sqrt, log2 o 0.1 – 1.0"), ("min_samples_leaf", "1 – 200"),
       ("min_samples_split", "2 – 200"), ("max_leaf_nodes", "None o 8 – 1 024"), ("bootstrap", "True, False"),
       ("max_samples", "None o 0.1 – 1.0"), ("criterion", "gini, entropy, log_loss · squared_error, absolute_error"),
       ("ccp_alpha", "0 – 0.05"), ("class_weight", "None, balanced, balanced_subsample")]
_HGB = [("learning_rate", "0.01 – 0.3"), ("max_iter", "50 – 1 000"), ("max_leaf_nodes", "8 – 256"),
        ("max_depth", "None o 2 – 20"), ("min_samples_leaf", "5 – 200"), ("l2_regularization", "0 – 10"),
        ("max_features", "0.1 – 1.0"), ("max_bins", "32 – 255"), ("early_stopping", "auto, True, False"),
        ("validation_fraction", "0.05 – 0.3"), ("n_iter_no_change", "5 – 50"), ("class_weight", "None, balanced"),
        ("loss", "log_loss · squared_error, absolute_error, poisson, gamma, quantile")]
_GB = [("learning_rate", "0.01 – 0.3"), ("n_estimators", "50 – 1 000"), ("max_depth", "2 – 10"),
       ("subsample", "0.5 – 1.0"), ("min_samples_leaf", "1 – 200"), ("min_samples_split", "2 – 200"),
       ("max_features", "None, sqrt, log2 o 0.1 – 1.0"), ("max_leaf_nodes", "None o 8 – 256"),
       ("loss", "log_loss, exponential · squared_error, absolute_error, huber, quantile")]
_LGBM = [("learning_rate", "0.01 – 0.3"), ("n_estimators", "50 – 2 000"), ("num_leaves", "8 – 256"),
         ("max_depth", "-1 (sin límite) o 3 – 15"), ("min_child_samples", "5 – 200"),
         ("min_child_weight", "1e-3 – 10"), ("min_split_gain", "0 – 1"), ("subsample", "0.5 – 1.0"),
         ("subsample_freq", "0 – 10"), ("colsample_bytree", "0.3 – 1.0"), ("reg_alpha", "0 – 10"),
         ("reg_lambda", "0 – 10"), ("boosting_type", "gbdt, dart, rf"), ("class_weight", "None, balanced"),
         ("scale_pos_weight", "1 – negativos/positivos")]
_XGB = [("learning_rate", "0.01 – 0.3"), ("n_estimators", "50 – 2 000"), ("max_depth", "3 – 12"),
        ("min_child_weight", "1 – 20"), ("gamma", "0 – 5"), ("subsample", "0.5 – 1.0"),
        ("colsample_bytree", "0.3 – 1.0"), ("colsample_bylevel", "0.3 – 1.0"), ("reg_alpha", "0 – 10"),
        ("reg_lambda", "0 – 10"), ("max_delta_step", "0 – 10"), ("scale_pos_weight", "1 – negativos/positivos"),
        ("tree_method", "hist, approx, exact"), ("booster", "gbtree, dart, gblinear")]
_TREE = [("max_depth", "None o 2 – 30"), ("min_samples_leaf", "1 – 200"), ("min_samples_split", "2 – 200"),
         ("max_features", "None, sqrt, log2 o 0.1 – 1.0"), ("max_leaf_nodes", "None o 8 – 1 024"),
         ("criterion", "gini, entropy, log_loss · squared_error, absolute_error"), ("ccp_alpha", "0 – 0.05"),
         ("class_weight", "None, balanced")]

TUNING: dict[str, list[tuple[str, str]]] = {
    "LogisticRegression": [("C", "0.0001 – 1000 (escala log)"), ("penalty", "l1, l2, elasticnet, None"),
                           ("l1_ratio", "0 – 1 (solo elasticnet)"), ("solver", "lbfgs, liblinear, newton-cg, saga"),
                           ("max_iter", "100 – 10 000"), ("class_weight", "None, balanced"), ("tol", "1e-6 – 1e-2"),
                           ("fit_intercept", "True, False")],
    "Ridge": _LINEAR_REG, "RidgeClassifier": _LINEAR_REG,
    "Lasso": [("alpha", "0.0001 – 100 (escala log)"), ("max_iter", "1 000 – 50 000"), ("tol", "1e-6 – 1e-2"),
              ("fit_intercept", "True, False")],
    "ElasticNet": [("alpha", "0.0001 – 100 (escala log)"), ("l1_ratio", "0 – 1"), ("max_iter", "1 000 – 50 000"),
                   ("tol", "1e-6 – 1e-2"), ("fit_intercept", "True, False")],
    "SGDClassifier": [("loss", "log_loss, hinge, modified_huber"), ("penalty", "l1, l2, elasticnet"),
                      ("alpha", "1e-6 – 1e-1"), ("l1_ratio", "0 – 1"), ("learning_rate", "optimal, constant, adaptive"),
                      ("eta0", "1e-4 – 1"), ("max_iter", "100 – 10 000"), ("class_weight", "None, balanced")],
    "RandomForestClassifier": _RF, "RandomForestRegressor": _RF,
    "ExtraTreesClassifier": _RF, "ExtraTreesRegressor": _RF,
    "HistGradientBoostingClassifier": _HGB, "HistGradientBoostingRegressor": _HGB,
    "GradientBoostingClassifier": _GB, "GradientBoostingRegressor": _GB,
    "LGBMClassifier": _LGBM, "LGBMRegressor": _LGBM,
    "XGBClassifier": _XGB, "XGBRegressor": _XGB,
    "DecisionTreeClassifier": _TREE, "DecisionTreeRegressor": _TREE,
    "KNeighborsClassifier": [("n_neighbors", "1 – 100"), ("weights", "uniform, distance"), ("p", "1, 2"),
                             ("metric", "minkowski, euclidean, manhattan")],
    "KNeighborsRegressor": [("n_neighbors", "1 – 100"), ("weights", "uniform, distance"), ("p", "1, 2"),
                            ("metric", "minkowski, euclidean, manhattan")],
    "SVC": [("C", "0.001 – 1000 (escala log)"), ("kernel", "rbf, linear, poly, sigmoid"),
            ("gamma", "scale, auto o 1e-4 – 10"), ("degree", "2 – 5 (solo poly)"), ("class_weight", "None, balanced")],
    "SVR": [("C", "0.001 – 1000 (escala log)"), ("kernel", "rbf, linear, poly, sigmoid"),
            ("gamma", "scale, auto o 1e-4 – 10"), ("epsilon", "0.01 – 1")],
}


def tuning_for(estimator: str) -> list[tuple[str, str]]:
    """Tunable hyperparameters and their usual range for a model type ([] if not catalogued)."""
    return TUNING.get(estimator, [])
