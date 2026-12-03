"""Adaptador para usar cualquier modelo de sklearn con ``cv_por_pozo``."""

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.validacion import zona_eval

# Iteración 1
def atributos_basicos(df, n=200):
    """Atributos de geometría y tendencia antes del PS, para la zona de evaluación.

    Todo se mide respecto al PS (el último renglón conocido) y solo usa
    columnas disponibles en prueba (``MD``, ``X``, ``Y``, ``Z``, ``TVT_input``).
    Las pendientes se calculan con los últimos ``n`` renglones conocidos y se
    repiten en todos los renglones del pozo.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal.
    n : int, opcional
        Renglones conocidos antes del PS para calcular las pendientes.

    Regresa
    -------
    pd.DataFrame
        Un renglón por cada renglón de la zona de evaluación, en orden.
    """
    m = zona_eval(df)
    cola = df[~m].tail(n)
    ps = cola.iloc[-1]
    ev = df[m]
    pend_tvt = np.polyfit(cola["MD"], cola["TVT_input"], 1)[0]
    pend_offset = np.polyfit(cola["MD"], cola["TVT_input"] + cola["Z"], 1)[0]
    X = pd.DataFrame({
        "dMD": ev["MD"] - ps["MD"],
        "dX": ev["X"] - ps["X"],
        "dY": ev["Y"] - ps["Y"],
        "dZ": ev["Z"] - ps["Z"],
        "pend_tvt": pend_tvt,
        "pend_offset": pend_offset,
    })
    X["tend_tvt"] = pend_tvt * X["dMD"]
    X["tend_b2"] = pend_offset * X["dMD"] - X["dZ"]
    return X.reset_index(drop=True)

# Iteración 2 (ahora default)
def atributos_gr(df, n=200):
    """``atributos_basicos`` más ``GR`` y ``GR_isna`` de la zona de evaluación.

    Requiere un pozo ya procesado con ``interpolar_gr`` (columna ``GR_isna``).
    Los ``NaN`` de ``GR`` que quedan tras interpolar (huecos largos) se rellenan
    con el ``GR`` medio de los últimos ``n`` renglones conocidos antes del PS;
    ``GR_isna`` le indica al modelo que ese valor no fue medido.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal con ``GR`` y ``GR_isna``.
    n : int, opcional
        Renglones conocidos antes del PS para pendientes y para el ``GR`` medio.

    Regresa
    -------
    pd.DataFrame
        Un renglón por cada renglón de la zona de evaluación, en orden.
    """
    X = atributos_basicos(df, n)
    m = zona_eval(df)
    gr_ref = df.loc[~m, "GR"].tail(n).mean()
    X["GR"] = df.loc[m, "GR"].fillna(gr_ref).to_numpy()
    X["GR_isna"] = df.loc[m, "GR_isna"].to_numpy()
    return X


def armar_xy(pozos, atributos=atributos_gr, paso=1):
    """Construye ``X``, ``y`` y ``grupos`` con la zona de evaluación de cada pozo.

    El objetivo es ``ΔTVT = TVT - TVT_PS``. ``grupos`` guarda el nombre del
    pozo en cada renglón, para que ``GroupKFold`` nunca separe un mismo pozo
    entre entrenamiento y validación.

    Parámetros
    ----------
    pozos : dict[str, pd.DataFrame]
        Pozos de entrenamiento, como los regresa ``cargar_pozos``.
    atributos : callable, opcional
        Recibe un pozo y regresa un DataFrame con un renglón por punto de la
        zona de evaluación. Por defecto, ``atributos_gr``.
    paso : int, opcional
        Toma uno de cada ``paso`` renglones por pozo para ir más rápido.

    Regresa
    -------
    pd.DataFrame, np.ndarray, np.ndarray
        Atributos, objetivo ``ΔTVT`` y nombre del pozo de cada renglón.
    """
    Xs, ys, gs = [], [], []
    for nombre, df in pozos.items():
        m = zona_eval(df)
        tvt_ps = df.loc[~m, "TVT_input"].iloc[-1]
        X = atributos(df).iloc[::paso]
        Xs.append(X)
        ys.append((df.loc[m, "TVT"].to_numpy() - tvt_ps)[::paso])
        gs.append(np.full(len(X), nombre))
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(gs)


def ajustar_sklearn(modelo, atributos=atributos_gr, paso=1):
    """Convierte un modelo de sklearn en una función ``ajustar`` para ``cv_por_pozo``.

    El modelo aprende ``ΔTVT = TVT - TVT_PS`` en la zona de evaluación de los
    pozos de entrenamiento, igual que la situación de prueba. Cada llamada a
    ``ajustar`` entrena una copia nueva del modelo (``clone``), así que los
    folds no comparten estado.

    Parámetros
    ----------
    modelo : estimador de sklearn
        Cualquier regresor o ``Pipeline`` con ``fit`` y ``predict``.
    atributos : callable, opcional
        Recibe un pozo y regresa un DataFrame con un renglón por punto de la
        zona de evaluación. Por defecto, ``atributos_gr``.
    paso : int, opcional
        Toma uno de cada ``paso`` renglones por pozo para entrenar más rápido.

    Regresa
    -------
    callable
        ``ajustar(entrenamiento)``, que regresa ``predecir(df)``.
    """
    def ajustar(entrenamiento):
        X, y, _ = armar_xy(entrenamiento, atributos, paso)
        ajustado = clone(modelo).fit(X, y)

        def predecir(df):
            tvt_ps = df.loc[~zona_eval(df), "TVT_input"].iloc[-1]
            return tvt_ps + ajustado.predict(atributos(df))
        return predecir
    return ajustar
