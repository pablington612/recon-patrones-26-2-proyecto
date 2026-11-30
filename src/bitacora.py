"""Bitácora de experimentos: ``experimentos.csv`` y ``experimentos_meta.csv``."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PREFIJOS = {2: "B", 3: "M"}
COLS = ["id", "fecha", "libreta", "nombre", "descripcion", "rmse_cv",
        "rmse_folds_media", "rmse_folds_std", "rmse_publico", "rmse_privado", "notas"]
COLS_META = ["id", "hiperparametros", "atributos", "paso", "k", "semilla",
             "rmse_folds", "duracion_s", "commit"]


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _a_json(x):
    """Convierte arreglos y escalares de numpy (``np.logspace``, ``np.float64``) a JSON."""
    return x.tolist() if hasattr(x, "tolist") else str(x)


def _leer(ruta, cols):
    return pd.read_csv(ruta, dtype={"id": str}) if ruta.exists() else pd.DataFrame(columns=cols)


def registrar(nombre, libreta, rmse_cv, folds, descripcion="",
              hiperparametros=None, atributos="", paso=None, k=5,
              semilla=None, duracion_s=None, rmse_publico=None,
              rmse_privado=None, notas=""):
    """Registra un experimento en ``experimentos.csv`` y ``experimentos_meta.csv``.

    La id lleva el prefijo de la libreta (``B`` para la 2, ``M`` para la 3) y
    un número consecutivo, por ejemplo ``B01`` o ``M03``. Si ya hay un
    experimento con el mismo ``nombre``, se sobrescribe y conserva su id, así
    que re-correr una libreta no duplica renglones. En ese caso, si
    ``rmse_publico``, ``rmse_privado`` o ``notas`` vienen vacíos, se conservan
    los valores anteriores (por ejemplo, puntuaciones capturadas a mano).

    Parámetros
    ----------
    nombre : str
        Nombre único del experimento, por ejemplo ``"B0 persistencia"``.
    libreta : int
        ``2`` (líneas base) o ``3`` (modelos).
    rmse_cv : float
        RMSE global fuera de fold, como lo regresa ``cv_por_pozo``.
    folds : pd.DataFrame
        Tabla por fold de ``cv_por_pozo`` (columna ``rmse``).
    descripcion : str, opcional
        Qué se probó, en una línea.
    hiperparametros : dict, opcional
        Hiperparámetros o grid usados; se guardan como JSON.
    atributos : str, opcional
        Nombre de la función de atributos, por ejemplo ``"atributos_basicos"``.
    paso, k, semilla : int, opcionales
        Submuestreo de renglones, número de folds y semilla.
    duracion_s : float, opcional
        Segundos que tardó la validación (medidos por quien llama).
    rmse_publico, rmse_privado : float, opcionales
        Puntuaciones de Kaggle, si el experimento se envió.
    notas : str, opcional
        Observaciones, por ejemplo por qué no funcionó.

    Regresa
    -------
    str
        La id asignada.
    """
    ruta, ruta_meta = RAIZ / "experimentos.csv", RAIZ / "experimentos_meta.csv"
    exp, meta = _leer(ruta, COLS), _leer(ruta_meta, COLS_META)

    previo = exp[exp["nombre"] == nombre]
    if len(previo):
        id_ = previo["id"].iloc[0]
        anterior = previo.iloc[0]
        rmse_publico = anterior["rmse_publico"] if rmse_publico is None else rmse_publico
        rmse_privado = anterior["rmse_privado"] if rmse_privado is None else rmse_privado
        notas = notas or ("" if pd.isna(anterior["notas"]) else anterior["notas"])
    else:
        prefijo = PREFIJOS[libreta]
        nums = exp["id"].dropna().loc[lambda s: s.str.startswith(prefijo)].str[1:].astype(int)
        id_ = f"{prefijo}{(nums.max() if len(nums) else 0) + 1:02d}"

    rmses = folds["rmse"]

    # Para experimentos.csv
    fila = {"id": id_, "fecha": datetime.now().isoformat(timespec="seconds"),
            "libreta": libreta, "nombre": nombre, "descripcion": descripcion,
            "rmse_cv": rmse_cv, "rmse_folds_media": rmses.mean(),
            "rmse_folds_std": rmses.std(ddof=1), "rmse_publico": rmse_publico,
            "rmse_privado": rmse_privado, "notas": notas}
    
    # Para experimentos_meta.csv
    fila_meta = {"id": id_, "hiperparametros": json.dumps(hiperparametros, default=_a_json),
                 "atributos": atributos, "paso": paso, "k": k, "semilla": semilla,
                 "rmse_folds": json.dumps([round(float(r), 4) for r in rmses]),
                 "duracion_s": duracion_s, "commit": _commit()}

    for df, nueva, r, cols in [(exp, fila, ruta, COLS), (meta, fila_meta, ruta_meta, COLS_META)]:
        df = pd.concat([df[df["id"] != id_], pd.DataFrame([nueva])], ignore_index=True)
        df[cols].sort_values("id").to_csv(r, index=False)
    return id_
