"""Preprocesamiento de pozos para ROGII: Wellbore Geology Prediction."""

SOLO_TRAIN = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA", "Geology"]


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
