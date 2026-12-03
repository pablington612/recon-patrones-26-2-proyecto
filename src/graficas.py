"""Gráficas reutilizables para comparar experimentos (modelos lineales y de árbol/ensamble)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.bitacora import RAIZ
from src.validacion import zona_eval

sns.set_theme(style="whitegrid", context="notebook")

###########################
# TODO Gráficas libreta 1 #
###########################

######################
# Gráficas libreta 3 #
######################

def _ejes(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def comparar_experimentos(ids=None, referencia="B01", ruta=None, ax=None):
    """Barras horizontales de ``rmse_cv`` por experimento de la bitácora.

    La barra de error es ``rmse_folds_std``. ``referencia`` (id de una línea
    base) se dibuja como línea vertical. ``ids`` filtra experimentos; por
    defecto, todos. ``ruta`` permite usar otro ``experimentos.csv``.
    """
    exp = pd.read_csv(ruta or RAIZ / "experimentos.csv", dtype={"id": str})
    ref = exp.loc[exp["id"] == referencia, "rmse_cv"]
    if ids is not None:
        exp = exp[exp["id"].isin(ids)]
    exp = exp.sort_values("id")
    ax = _ejes(ax, (9, 0.45 * len(exp) + 1.5))
    etiquetas = exp["id"] + " " + exp["nombre"]
    ax.barh(etiquetas, exp["rmse_cv"], xerr=exp["rmse_folds_std"], color="#457b9d", capsize=3)
    if len(ref):
        ax.axvline(ref.iloc[0], color="#e63946", linestyle="--",
                   label=f"{referencia} ({ref.iloc[0]:.2f})")
        ax.legend()
    ax.invert_yaxis()
    ax.set_xlabel("RMSE CV (pies)")
    ax.set_title("Comparación de experimentos")
    return ax


def rmse_por_fold(folds, ax=None):
    """RMSE por fold para varios modelos.

    ``folds`` es ``{nombre: tabla_folds}`` con las tablas de ``cv_por_pozo``.
    """
    ax = _ejes(ax, (8, 4.2))
    for nombre, f in folds.items():
        ax.plot(f["fold"], f["rmse"], marker="o", label=nombre)
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE (pies)")
    ax.set_xticks(sorted({i for f in folds.values() for i in f["fold"]}))
    ax.set_title("RMSE por fold")
    ax.legend(fontsize=9)
    return ax


def curva_busqueda(busqueda, param, ax=None):
    """RMSE de validación (± std) contra un hiperparámetro de una búsqueda.

    ``busqueda`` es el objeto ajustado de ``grid_search_por_pozo`` o
    ``random_search_por_pozo``; ``param`` es el nombre del parámetro tal como
    aparece en ``cv_results_`` (sin ``param_``, p. ej. ``"ridge__alpha"``).
    Si hay otros parámetros, se dibuja una línea por cada combinación de
    ellos, tomando el mejor valor para cada punto del eje x.
    """
    r = pd.DataFrame(busqueda.cv_results_)
    col = f"param_{param}"
    r["rmse"] = -r["mean_test_score"]
    r["std"] = r["std_test_score"]
    otros = [c for c in r.columns if c.startswith("param_") and c != col]
    try:
        r[col] = pd.to_numeric(r[col])
    except (ValueError, TypeError):
        pass
    ax = _ejes(ax, (8, 4.2))
    grupos = r.groupby(otros, dropna=False) if otros else [("", r)]
    for clave, g in grupos:
        g = g.sort_values(col)
        ax.errorbar(g[col], g["rmse"], yerr=g["std"], marker="o", capsize=3,
                    label=None if not otros else str(clave))
    x = r[col]
    if pd.api.types.is_numeric_dtype(x) and (x > 0).all() and x.max() / x.min() > 100:
        ax.set_xscale("log")
    ax.set_xlabel(param)
    ax.set_ylabel("RMSE CV (pies)")
    ax.set_title(f"Búsqueda de hiperparámetros: {param}")
    if otros:
        ax.legend(title=", ".join(c[6:] for c in otros), fontsize=8)
    return ax


def importancia_atributos(modelo, ax=None):
    """Coeficientes (lineales) o importancias (árboles/ensambles) de un modelo ajustado.

    Acepta un ``Pipeline`` (usa su último paso). Los coeficientes solo son
    comparables entre atributos si hay un ``StandardScaler`` antes del modelo.
    """
    final = modelo[-1] if hasattr(modelo, "steps") else modelo
    if hasattr(final, "coef_"):
        valores, titulo = np.ravel(final.coef_), "Coeficientes"
    elif hasattr(final, "feature_importances_"):
        valores, titulo = final.feature_importances_, "Importancia de atributos"
    else:
        raise ValueError("El modelo no tiene coef_ ni feature_importances_")
    nombres = getattr(modelo, "feature_names_in_", getattr(final, "feature_names_in_", None))
    if nombres is None:
        nombres = [f"x{i}" for i in range(len(valores))]
    s = pd.Series(valores, index=nombres).sort_values(key=abs)
    ax = _ejes(ax, (7, 0.35 * len(s) + 1.5))
    ax.barh(s.index, s.values, color=np.where(s.values < 0, "#e63946", "#457b9d"))
    ax.set_title(titulo)
    return ax


def perfil_pozo(df, predicciones, ax=None):
    """TVT conocido, real y predicho de un pozo contra MD.

    ``predicciones`` es ``{nombre: arreglo}`` con ``predecir(df)`` de cada
    modelo (un valor por renglón de la zona de evaluación).
    """
    m = zona_eval(df)
    ax = _ejes(ax, (10, 4.5))
    ax.plot(df.loc[~m, "MD"], df.loc[~m, "TVT_input"], color="black", label="TVT conocido")
    if "TVT" in df.columns:
        ax.plot(df.loc[m, "MD"], df.loc[m, "TVT"], color="#1d3557", linewidth=2.2, label="TVT real")
    for nombre, y in predicciones.items():
        ax.plot(df.loc[m, "MD"], y, linestyle="--", label=nombre)
    ax.axvline(df.loc[~m, "MD"].iloc[-1], color="gray", linestyle=":", label="PS")
    ax.invert_yaxis()
    ax.set_xlabel("MD (pies)")
    ax.set_ylabel("TVT (pies)")
    ax.legend(fontsize=9)
    return ax
