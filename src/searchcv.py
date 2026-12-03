"""Búsqueda de hiperparámetros por pozo con GridSearchCV y RandomizedSearchCV."""

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV

from src.modelos import armar_xy, atributos_gr

GRID_LINEAR = {
    "fit_intercept": [True, False],
    "positive": [False, True],
}

# Aunque probablemente vamos a usar Ridge con StandardScaler en un Pipe
# en ese caso añadir *paso__* a los params de abajo.
GRID_RIDGE = {
    "alpha": np.logspace(-3, 3, 13),
    "fit_intercept": [True, False],
}

def convertir_param_grid(step : str, param_grid : dict):
    """
    Convierte un param grid normal a un param grid listo para un pipe
    de sklearn
    
    Parámetros
    ----------
    step: String
        Indica el paso del pipeline a convertir.
        Es lo que reemplaza "paso" en "paso__" .
    param_grid: dict
        Grid a convertir.

    Regresa
    -------
    nuevo_param_grid: dict
        Un nuevo grid de parámetros con los pasos convertidos.
    """
    nuevo_param_grid = {}
    for key, value in param_grid.items():
        nuevo_param_grid[f'{step}__{key}'] = value

    return nuevo_param_grid

def grid_search_por_pozo(modelo, param_grid, pozos, atributos=atributos_gr,
                         paso=1, k=5, n_jobs=None):
    """``GridSearchCV`` con folds agrupados por pozo y RMSE como métrica.

    Para comparar con las líneas base, reevalúa el mejor modelo con
    ``cv_por_pozo(pozos, ajustar_sklearn(busqueda.best_estimator_))``.

    Parámetros
    ----------
    modelo : estimador de sklearn
        Regresor o ``Pipeline``. En un ``Pipeline`` los parámetros se escriben
        como ``"paso__param"``.
    param_grid : dict o list[dict]
        Combinaciones a probar.
    pozos : dict[str, pd.DataFrame]
        Pozos de entrenamiento.
    atributos : callable, opcional
        Por defecto, ``atributos_gr``.
    paso : int, opcional
        Toma uno de cada ``paso`` renglones por pozo.
    k : int, opcional
        Número de folds. Por defecto, 5.
    n_jobs : int, opcional
        Procesos en paralelo.

    Regresa
    -------
    GridSearchCV
        Ya ajustado: ``best_params_``, ``best_score_`` (RMSE negativo),
        ``cv_results_`` y ``best_estimator_``.
    """
    X, y, grupos = armar_xy(pozos, atributos, paso)
    busqueda = GridSearchCV(modelo, param_grid, cv=GroupKFold(n_splits=k),
                            scoring="neg_root_mean_squared_error", n_jobs=n_jobs)
    return busqueda.fit(X, y, groups=grupos)


def random_search_por_pozo(modelo, param_distributions, pozos, n_iter=20,
                           atributos=atributos_gr, paso=1, k=5,
                           random_state=0, n_jobs=None):
    """``RandomizedSearchCV`` con folds agrupados por pozo y RMSE como métrica.

    Igual que ``grid_search_por_pozo``, pero muestrea ``n_iter`` combinaciones
    de ``param_distributions`` con una semilla fija para que sea reproducible.

    Parámetros
    ----------
    modelo : estimador de sklearn
        Regresor o ``Pipeline``.
    param_distributions : dict
        Listas de valores o distribuciones (por ejemplo, de ``scipy.stats``).
    pozos : dict[str, pd.DataFrame]
        Pozos de entrenamiento.
    n_iter : int, opcional
        Combinaciones a muestrear. Por defecto, 20.
    atributos, paso, k, n_jobs
        Igual que en ``grid_search_por_pozo``.
    random_state : int, opcional
        Semilla del muestreo. Por defecto, 0.

    Regresa
    -------
    RandomizedSearchCV
        Ya ajustado.
    """
    X, y, grupos = armar_xy(pozos, atributos, paso)
    busqueda = RandomizedSearchCV(modelo, param_distributions, n_iter=n_iter,
                                  cv=GroupKFold(n_splits=k),
                                  scoring="neg_root_mean_squared_error",
                                  random_state=random_state, n_jobs=n_jobs)
    return busqueda.fit(X, y, groups=grupos)

