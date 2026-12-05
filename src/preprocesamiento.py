"""Preprocesamiento de pozos para ROGII: Wellbore Geology Prediction."""

import numpy as np

SOLO_TRAIN = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA", "Geology"]

# Feature Dropping
def quitar_columnas_solo_train(df):
    """Quita las columnas que existen en entrenamiento pero no en prueba.

    Son las seis cimas geológicas del pozo horizontal (``ANCC``, ``ASTNU``,
    ``ASTNL``, ``EGFDU``, ``EGFDL``, ``BUDA``) y ``Geology`` del typewell.
    ``TVT`` no se quita aunque tampoco esté en prueba, porque es la variable
    objetivo. Si una columna no existe (por ejemplo, en prueba) se ignora, así
    que sirve igual para pozos horizontales, typewells, train y test.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo, o varios pozos concatenados.

    Regresa
    -------
    pd.DataFrame
        Una copia sin esas columnas.
    """
    return df.drop(columns=SOLO_TRAIN, errors="ignore")


# Outliers
def recortar_gr(df, min_gr=0.0, max_gr=300.0):
    """Acota ``GR`` al rango ``[min_gr, max_gr]`` sin alterar los ``NaN``.

    Físicamente los rayos gamma no pueden ser negativos (``min_gr=0``) y en la
    exploración el 99 % de las lecturas está debajo de 185 API, con apenas un
    puñado de picos aislados arriba de 300 API (hasta 487 API). Recortarlos
    antes de interpolar evita que un pico distorsione a sus vecinos o a modelos
    sensibles a la escala. Sirve igual para ``horizontal_well`` y ``typewell``.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo (o varios concatenados) con columna ``GR``.
    min_gr : float, opcional
        Cota inferior en unidades API. Por defecto, 0.0.
    max_gr : float, opcional
        Cota superior en unidades API. Por defecto, 300.0.

    Regresa
    -------
    pd.DataFrame
        Una copia con ``GR`` acotado.
    """
    df = df.copy()
    df["GR"] = df["GR"].clip(lower=min_gr, upper=max_gr)
    return df


# Imputation
def interpolar_gr(df, max_hueco=5):
    """Rellena con interpolación lineal solo los huecos cortos de ``GR``.

    Un hueco es una racha de ``NaN`` consecutivos en ``GR``. Solo se rellenan
    los huecos de hasta ``max_hueco`` renglones que tienen medición a ambos
    lados; los huecos más largos y los del inicio o final del pozo se quedan
    en ``NaN``. Como ``MD`` avanza de 1 en 1 pie, interpolar por renglón
    equivale a interpolar por ``MD``.

    Agrega dos banderas binarias (sin colinealidad entre sí):
    - ``GR_isna``: vale 1 donde no había medición original (tanto si se
      interpoló como si no).
    - ``GR_hueco_largo``: vale 1 donde ``GR`` sigue en ``NaN`` tras interpolar
      huecos cortos (huecos ``> max_hueco`` o en los extremos del pozo). Así el
      modelo distingue un dato medido ``(0, 0)``, un hueco corto interpolado
      ``(1, 0)`` y un hueco largo sin señal ``(1, 1)``.

    Se aplica a **un solo pozo**; sobre varios pozos concatenados interpolaría
    entre el final de uno y el inicio del siguiente.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal, con columna ``GR``.
    max_hueco : int, opcional
        Largo máximo (en renglones, es decir, en pies) de un hueco a rellenar.

    Regresa
    -------
    pd.DataFrame
        Una copia con ``GR`` interpolado y las columnas ``GR_isna`` y
        ``GR_hueco_largo``.
    """
    df = df.copy()
    falta = df["GR"].isna()
    df["GR_isna"] = falta.astype(int)
    # Los NaN consecutivos comparten grupo (el cumsum no avanza en ellos),
    # así que la suma por grupo es el largo del hueco al que pertenece cada uno.
    largo = falta.groupby((~falta).cumsum()).transform("sum")
    interp = df["GR"].interpolate(limit_area="inside")
    df["GR"] = df["GR"].where(~(falta & (largo <= max_hueco)), interp)
    df["GR_hueco_largo"] = df["GR"].isna().astype(int)
    return df


def preprocesar_typewell(df, min_gr=0.0, max_gr=300.0):
    """Preprocesa un DataFrame de ``typewell`` (vertical de referencia).

    Quita ``Geology`` (exclusiva de entrenamiento), acota ``GR`` al rango
    ``[min_gr, max_gr]``, elimina posibles filas sin ``TVT`` o ``GR`` y ordena
    por ``TVT``.

    Parámetros
    ----------
    df : pd.DataFrame
        Un ``typewell`` con columnas ``TVT`` y ``GR``.
    min_gr, max_gr : float, opcionales
        Límites de recorte para ``GR`` en API. Por defecto, ``[0.0, 300.0]``.

    Regresa
    -------
    pd.DataFrame
        Copia limpia y ordenada del ``typewell``.
    """
    df = quitar_columnas_solo_train(df)
    df = recortar_gr(df, min_gr=min_gr, max_gr=max_gr)
    return df.dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)


def preprocesar_pozo(df, max_hueco=5, min_gr=0.0, max_gr=300.0):
    """Aplica en orden el preprocesamiento base a un pozo horizontal.

    1. Quita columnas exclusivas de entrenamiento (``quitar_columnas_solo_train``).
    2. Recorta picos extremos de ``GR`` (``recortar_gr``) antes de interpolar.
    3. Interpola huecos cortos y marca ``GR_isna`` y ``GR_hueco_largo``
       (``interpolar_gr``).
    4. Si el pozo trae su ``typewell`` adjunto en ``df.attrs["typewell"]``,
       también recorta su ``GR`` al mismo rango ``[min_gr, max_gr]``.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal.
    max_hueco : int, opcional
        Largo máximo en pies de un hueco a interpolar. Por defecto, 5.
    min_gr, max_gr : float, opcionales
        Límites de recorte para ``GR`` en API. Por defecto, ``[0.0, 300.0]``.

    Regresa
    -------
    pd.DataFrame
        Copia del pozo lista para extracción de atributos.
    """
    tw_orig = df.attrs.get("typewell")
    df = quitar_columnas_solo_train(df)
    df = recortar_gr(df, min_gr=min_gr, max_gr=max_gr)
    df = interpolar_gr(df, max_hueco=max_hueco)
    if tw_orig is not None:
        b_tvt, b_gr = tw_orig
        gr_tw = np.clip(np.frombuffer(b_gr, dtype=np.float64), min_gr, max_gr)
        df.attrs["typewell"] = (b_tvt, np.ascontiguousarray(gr_tw).tobytes())
    return df
