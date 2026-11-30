"""Preprocesamiento de pozos para ROGII: Wellbore Geology Prediction."""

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

# Imputation
def interpolar_gr(df, max_hueco=5):
    """Rellena con interpolación lineal solo los huecos cortos de ``GR``.

    Un hueco es una racha de ``NaN`` consecutivos en ``GR``. Solo se rellenan
    los huecos de hasta ``max_hueco`` renglones que tienen medición a ambos
    lados; los huecos más largos y los del inicio o final del pozo se quedan
    en ``NaN``. Como ``MD`` avanza de 1 en 1 pie, interpolar por renglón
    equivale a interpolar por ``MD``.

    Agrega ``GR_isna``: vale 1 donde no había medición original, aunque luego
    se haya interpolado, para que el modelo distinga lo medido de lo rellenado.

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
        Una copia con ``GR`` interpolado y la columna ``GR_isna``.
    """
    df = df.copy()
    falta = df["GR"].isna()
    df["GR_isna"] = falta.astype(int)
    # Los NaN consecutivos comparten grupo (el cumsum no avanza en ellos),
    # así que la suma por grupo es el largo del hueco al que pertenece cada uno.
    largo = falta.groupby((~falta).cumsum()).transform("sum")
    interp = df["GR"].interpolate(limit_area="inside")
    df["GR"] = df["GR"].where(~(falta & (largo <= max_hueco)), interp)
    return df
