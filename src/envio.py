"""Generación y validación del archivo de envío ``submission.csv`` para Kaggle."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.validacion import zona_eval


def validar_envio(sub, sample=None):
    """Verifica que un DataFrame de envío cumpla el formato de Kaggle.

    Revisa columnas, ausencia de ``NaN`` o infinitos, unicidad de ``id`` y,
    si se pasa ``sample_submission``, que las filas y el orden de ``id``
    coincidan exactamente. Lanza ``ValueError`` si algo falla.

    Parámetros
    ----------
    sub : pd.DataFrame
        Tabla de predicciones a validar.
    sample : pd.DataFrame, str o Path, opcional
        ``sample_submission.csv`` (ya cargado o como ruta) para comprobar
        número de filas e ``id`` exactos.
    """
    if list(sub.columns) != ["id", "tvt"]:
        raise ValueError(f"Columnas esperadas ['id', 'tvt'], recibidas {list(sub.columns)}.")
    if len(sub) == 0:
        raise ValueError("El envío está vacío.")
    if sub["id"].isna().any():
        raise ValueError("Hay valores NaN en la columna 'id'.")
    if sub["id"].duplicated().any():
        n_dup = int(sub["id"].duplicated().sum())
        raise ValueError(f"Hay {n_dup} ids duplicados en el envío.")
    tvt = pd.to_numeric(sub["tvt"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(tvt).all():
        n_malos = int((~np.isfinite(tvt)).sum())
        raise ValueError(f"Hay {n_malos} predicciones NaN o infinitas en 'tvt'.")

    if sample is not None:
        if not isinstance(sample, pd.DataFrame):
            sample = pd.read_csv(sample)
        if len(sub) != len(sample):
            raise ValueError(
                f"Número de filas distinto a sample_submission: {len(sub)} vs {len(sample)}."
            )
        if not (sub["id"].to_numpy() == sample["id"].to_numpy()).all():
            faltan = len(set(sample["id"]) - set(sub["id"]))
            sobran = len(set(sub["id"]) - set(sample["id"]))
            raise ValueError(
                f"Los ids no coinciden en contenido u orden con sample_submission "
                f"(faltan {faltan}, sobran {sobran})."
            )


def generar_envio(pozos_test, predecir, ruta_salida=None, ruta_sample=None):
    """Genera, alinea, valida y opcionalmente guarda ``submission.csv``.

    Recorre cada pozo en ``pozos_test``, llama ``predecir(df)`` para obtener
    un valor de ``TVT`` por cada renglón de su zona de evaluación y arma los
    identificadores ``{pozo}_{indice_fila}`` usando el índice original del CSV.

    Parámetros
    ----------
    pozos_test : dict[str, pd.DataFrame]
        Pozos de prueba, como los regresa ``cargar_pozos(RAIZ / "test")``
        (con el mismo preprocesamiento que se usó al entrenar).
    predecir : callable
        Función que recibe el DataFrame de un pozo y regresa un arreglo 1D con
        una predicción por cada renglón donde ``TVT_input`` es ``NaN``.
    ruta_salida : str o Path, opcional
        Si se indica, guarda el archivo CSV en esa ruta (sin columna de índice).
    ruta_sample : str o Path, opcional
        Ruta a ``sample_submission.csv``. Si se indica, valida que no falten ni
        sobren ``id``, alinea el orden exacto de las filas y valida el resultado.

    Regresa
    -------
    pd.DataFrame
        Tabla final validada con columnas ``['id', 'tvt']``.
    """
    partes = []
    for nombre, df in pozos_test.items():
        m = zona_eval(df)
        indices = df.index[m]
        pred = np.asarray(predecir(df), dtype=float).ravel()
        if len(pred) != len(indices):
            raise ValueError(
                f"Pozo {nombre}: se esperaban {len(indices)} predicciones, "
                f"pero predecir() regresó {len(pred)}."
            )
        partes.append(pd.DataFrame({
            "id": [f"{nombre}_{i}" for i in indices],
            "tvt": pred,
        }))

    sub = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=["id", "tvt"])

    sample = None
    if ruta_sample is not None:
        sample = pd.read_csv(ruta_sample)
        faltan = set(sample["id"]) - set(sub["id"])
        sobran = set(sub["id"]) - set(sample["id"])
        if faltan or sobran:
            raise ValueError(
                f"Los ids generados no coinciden con sample_submission "
                f"(faltan {len(faltan)}, sobran {len(sobran)})."
            )
        sub = sample[["id"]].merge(sub, on="id", how="left")

    validar_envio(sub, sample=sample)

    if ruta_salida is not None:
        ruta_salida = Path(ruta_salida)
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(ruta_salida, index=False)

    return sub
