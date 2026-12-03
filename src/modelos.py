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
def _gr_referencia_seguro(df, m, n=200, respaldo_global=86.0):
    """Obtiene un nivel de ``GR`` de referencia sin riesgo de regresar ``NaN``.

    Intenta en orden: (1) los últimos ``n`` pies conocidos antes del PS,
    (2) todo el tramo conocido antes del PS, (3) cualquier medición del pozo,
    y (4) ``respaldo_global`` (mediana típica ~86 API) por si un pozo oculto de
    prueba viniera completamente vacío en ``GR``.
    """
    conocido = df.loc[~m, "GR"]
    for candidato in (conocido.tail(n).mean(), conocido.mean(), df["GR"].mean()):
        if pd.notna(candidato):
            return float(candidato)
    return float(respaldo_global)


def atributos_gr(df, n=200, imputar=True):
    """``atributos_basicos`` más ``GR``, ``GR_isna`` y ``GR_hueco_largo``.

    Requiere un pozo ya procesado con ``interpolar_gr``. Si ``imputar=True``
    (por defecto, para modelos lineales), los ``NaN`` restantes de ``GR``
    (huecos largos) se rellenan con un ``GR`` de referencia seguro calculado
    en cascada antes del PS; si ``imputar=False`` (útil en árboles con soporte
    nativo de ``NaN``), los huecos largos conservan ``NaN``. En ambos casos,
    ``GR_isna`` y ``GR_hueco_largo`` permiten distinguir dato medido, hueco
    corto interpolado y hueco largo sin señal.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal procesado con ``interpolar_gr``.
    n : int, opcional
        Renglones conocidos antes del PS para pendientes y ``GR`` de referencia.
    imputar : bool, opcional
        Si ``True``, rellena los ``NaN`` restantes de ``GR``; si ``False``, los
        deja en ``NaN``. Por defecto, ``True``.

    Regresa
    -------
    pd.DataFrame
        Un renglón por cada renglón de la zona de evaluación, en orden.
    """
    X = atributos_basicos(df, n)
    m = zona_eval(df)
    gr_eval = df.loc[m, "GR"]
    if imputar:
        gr_eval = gr_eval.fillna(_gr_referencia_seguro(df, m, n))
    X["GR"] = gr_eval.to_numpy()
    X["GR_isna"] = df.loc[m, "GR_isna"].to_numpy()
    if "GR_hueco_largo" in df.columns:
        X["GR_hueco_largo"] = df.loc[m, "GR_hueco_largo"].to_numpy()
    return X


# Iteración 3 (comparación de GR contra el typewell)
def _extraer_typewell(df, typewell=None):
    """Obtiene los arreglos ordenados ``(TVT, GR)`` del ``typewell`` de un pozo."""
    if typewell is not None:
        tw = typewell[["TVT", "GR"]].dropna().sort_values("TVT")
        return tw["TVT"].to_numpy(dtype=np.float64), tw["GR"].to_numpy(dtype=np.float64)
    if "typewell" not in df.attrs:
        raise ValueError(
            "El pozo no tiene su typewell adjunto en df.attrs['typewell']. "
            "Cárgalo con cargar_pozos(..., con_typewell=True) o pasa typewell=df_tw."
        )
    b_tvt, b_gr = df.attrs["typewell"]
    return np.frombuffer(b_tvt, dtype=np.float64), np.frombuffer(b_gr, dtype=np.float64)


def _calibrar_gr_typewell(df, m, tw_tvt, tw_gr):
    """Calibra el ``GR`` del pozo al del ``typewell`` usando solo el tramo antes del PS.

    En la exploración se encontró que el ``GR`` horizontal y el del ``typewell``
    correlacionan bien antes del PS (mediana 0.81), pero presentan desfases de
    calibración de hasta ±15 API. Restar la diferencia media medida antes del PS
    alinea ambos registros sin fuga de información.
    """
    pre = df.loc[~m]
    valid = pre["GR"].notna()
    gr_eval = df.loc[m, "GR"].to_numpy(dtype=np.float64)
    if valid.sum() < 10:
        return gr_eval, 0.0, 0.0

    tvt_pre = pre.loc[valid, "TVT_input"].to_numpy(dtype=np.float64)
    gr_hw = pre.loc[valid, "GR"].to_numpy(dtype=np.float64)
    gr_tw = np.interp(tvt_pre, tw_tvt, tw_gr)

    sesgo = float(np.mean(gr_hw - gr_tw))
    std_hw, std_tw = float(np.std(gr_hw)), float(np.std(gr_tw))
    if std_hw > 1e-6 and std_tw > 1e-6:
        corr_pre = float(np.corrcoef(gr_hw, gr_tw)[0, 1])
    else:
        corr_pre = 0.0
    return gr_eval - sesgo, sesgo, corr_pre


def _perfil_referencia(df, m, tw_tvt, tw_gr, sesgo):
    """Combina el ``typewell`` con el ``GR`` calibrado del propio pozo antes del PS.

    El ``GR`` horizontal suele tener mejor resolución que el ``typewell`` en las
    profundidades que el pozo ya atravesó antes del PS; donde hay al menos 3
    lecturas conocidas en un mismo bin de ``TVT``, se mezcla (65 % pozo, 35 %
    ``typewell``) y en el resto se conserva íntegro el ``typewell``.
    """
    pre = df.loc[~m]
    valid = pre["GR"].notna()
    if valid.sum() < 20:
        return tw_gr
    tvt_pre = pre.loc[valid, "TVT_input"].to_numpy(dtype=np.float64)
    gr_pre_cal = pre.loc[valid, "GR"].to_numpy(dtype=np.float64) - sesgo
    idx = np.clip(np.searchsorted(tw_tvt, tvt_pre), 0, len(tw_tvt) - 1)
    sums = np.bincount(idx, weights=gr_pre_cal, minlength=len(tw_tvt))
    cnts = np.bincount(idx, minlength=len(tw_tvt))
    perfil = tw_gr.copy()
    mask = cnts >= 3
    perfil[mask] = 0.65 * (sums[mask] / cnts[mask]) + 0.35 * tw_gr[mask]
    return perfil


def _hmm_typewell(gr_cal, tw_tvt, tw_gr, tvt_ps,
                  rango=50.0, paso_tvt=0.5, paso_md=20,
                  sigma_gr=15.0, sigma_salto=0.35, sigma_prior=20.0,
                  peso_prior=0.005, max_salto=4):
    """Suavizador HMM (Forward-Backward) para estimar ``ΔTVT`` desde el PS.

    Parte de ``ΔTVT = 0`` en el PS y avanza por bloques de ``paso_md`` pies con
    un kernel de transición calibrado al cambio típico de ``TVT`` (~0.017 ft/ft).
    Devuelve la media posterior (óptima bajo RMSE) y la desviación estándar
    posterior (incertidumbre del emparejamiento) para cada pie a evaluar.
    """
    n_eval = len(gr_cal)
    deltas = np.arange(-rango, rango + 1e-9, paso_tvt)
    n_est = len(deltas)
    idx_cero = int(np.argmin(np.abs(deltas)))
    tw_grid = np.interp(tvt_ps + deltas, tw_tvt, tw_gr)

    n_blk = max(1, (n_eval + paso_md - 1) // paso_md)
    pad = n_blk * paso_md - n_eval
    gr_pad = np.pad(gr_cal, (0, pad), constant_values=np.nan).reshape(n_blk, paso_md)
    cnt = np.sum(~np.isnan(gr_pad), axis=1)
    gr_blk = np.where(cnt > 0, np.nansum(gr_pad, axis=1) / np.maximum(cnt, 1), np.nan)
    md_blk = np.minimum(np.arange(n_blk) * paso_md + 0.5 * (paso_md - 1), n_eval - 1)

    inv_2var = 1.0 / (2.0 * sigma_gr ** 2)
    emit = np.ones((n_blk, n_est))
    ok = ~np.isnan(gr_blk)
    if ok.any():
        d2 = (gr_blk[ok, None] - tw_grid[None, :]) ** 2
        emit[ok] = np.exp(-np.minimum(d2 * inv_2var, 3.0))

    prior = np.exp(-peso_prior * (deltas ** 2) / (2.0 * sigma_prior ** 2))
    emit *= prior[None, :]

    ks = np.arange(-max_salto, max_salto + 1)
    kernel = np.exp(-((ks * paso_tvt) ** 2) / (2.0 * sigma_salto ** 2))
    kernel /= kernel.sum()

    alpha = np.empty((n_blk, n_est))
    a = np.zeros(n_est)
    a[idx_cero] = 1.0
    for b in range(n_blk):
        a = np.convolve(a, kernel, mode="same") * emit[b]
        s = a.sum()
        a = a / s if s > 0 else np.full(n_est, 1.0 / n_est)
        alpha[b] = a

    beta = np.ones((n_blk, n_est))
    bt = np.ones(n_est)
    for b in range(n_blk - 2, -1, -1):
        bt = np.convolve(bt * emit[b + 1], kernel, mode="same")
        s = bt.sum()
        bt = bt / s if s > 0 else np.ones(n_est)
        beta[b] = bt

    post = alpha * beta
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-30)

    media_blk = post @ deltas
    std_blk = np.sqrt(np.maximum((post @ (deltas ** 2)) - media_blk ** 2, 0.0))

    xs = np.arange(n_eval)
    return np.interp(xs, md_blk, media_blk), np.interp(xs, md_blk, std_blk)


def atributos_typewell(df, n=200, rango=40.0, imputar=True, typewell=None):
    """``atributos_gr`` más atributos que comparan la señal ``GR`` contra el ``typewell``.

    Requiere un pozo procesado con ``preprocesar_pozo`` (o ``interpolar_gr``) y
    su ``typewell`` disponible en ``df.attrs["typewell"]`` (cargado por defecto
    con ``cargar_pozos``) o pasado explícitamente en ``typewell``.

    Atributos agregados:
    - ``tw_corr_pre``: correlación entre ``GR`` del pozo y del ``typewell`` antes del PS.
    - ``tw_diff_ps`` y ``tw_diff_ps_abs``: diferencia (con signo y absoluta) entre el
      ``GR`` calibrado/suavizado actual y el del ``typewell`` en ``TVT_PS``.
    - ``tw_dtvt_match`` y ``tw_err_match``: desplazamiento ``ΔTVT`` más cercano en
      ``[-rango, +rango]`` que mejor coincide con el ``GR`` actual y su error residual.
    - ``tw_dtvt_soft``: esperanza suave (*soft matching* gaussiano) de ``ΔTVT``
      alrededor de ``TVT_PS``, evitando saltos bruscos ante capas ambiguas.
    - ``tw_dtvt_hmm`` y ``tw_std_hmm``: trayectoria continua de ``ΔTVT`` y su
      incertidumbre estimadas con un suavizador HMM desde el PS.
    - ``tw_mejora_hmm``: reducción local del error de ``GR`` lograda por ``tw_dtvt_hmm``
      frente a mantenerse en ``TVT_PS``.
    - ``tw_ventaja_b2``: reducción local del error de ``GR`` si el pozo siguiera la
      proyección geométrica ``tend_b2`` frente a mantenerse en ``TVT_PS``.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal preprocesado.
    n : int, opcional
        Renglones conocidos antes del PS para pendientes y ``GR`` de referencia.
    rango : float, opcional
        Ventana máxima en pies (``±rango`` alrededor de ``TVT_PS``) para el
        emparejamiento puntual contra el ``typewell``. Por defecto, ``40.0``.
    imputar : bool, opcional
        Se pasa a ``atributos_gr`` para los huecos largos de ``GR``.
    typewell : pd.DataFrame, opcional
        ``typewell`` del pozo si no viene adjunto en ``df.attrs["typewell"]``.

    Regresa
    -------
    pd.DataFrame
        Un renglón por cada renglón de la zona de evaluación, en orden.
    """
    X = atributos_gr(df, n=n, imputar=imputar)
    m = zona_eval(df)
    n_eval = len(X)
    if n_eval == 0:
        for col in (
            "tw_corr_pre", "tw_diff_ps", "tw_diff_ps_abs",
            "tw_dtvt_match", "tw_err_match", "tw_dtvt_soft",
            "tw_dtvt_hmm", "tw_std_hmm", "tw_mejora_hmm", "tw_ventaja_b2",
        ):
            X[col] = np.empty(0, dtype=np.float64)
        return X

    tvt_ps = float(df.loc[~m, "TVT_input"].iloc[-1])
    tw_tvt, tw_gr = _extraer_typewell(df, typewell=typewell)

    gr_cal, sesgo, corr_pre = _calibrar_gr_typewell(df, m, tw_tvt, tw_gr)
    perfil = _perfil_referencia(df, m, tw_tvt, tw_gr, sesgo)

    # Suavizado local del GR calibrado (ventana de 21 pies)
    gr_suave = pd.Series(gr_cal).rolling(21, min_periods=1, center=True).mean().to_numpy()
    falta = np.isnan(gr_suave)
    tw_gr_ps = float(np.interp(tvt_ps, tw_tvt, perfil))
    gr_fill = np.where(falta, tw_gr_ps, gr_suave)

    diff_ps = gr_fill - tw_gr_ps
    err_ps_abs = np.where(falta, 0.0, np.abs(diff_ps))

    # Emparejamiento puntual/suave alrededor de TVT_PS (evaluado cada 10 ft e interpolado)
    idx_sub = np.arange(0, n_eval, 10)
    if idx_sub[-1] != n_eval - 1:
        idx_sub = np.append(idx_sub, n_eval - 1)
    deltas = np.arange(-rango, rango + 1e-9, 0.5)
    tw_win = np.interp(tvt_ps + deltas, tw_tvt, perfil)

    diff_mat = gr_fill[idx_sub, None] - tw_win[None, :]
    err2 = diff_mat ** 2

    costo = err2 + 0.05 * (deltas[None, :] ** 2)
    idx_best = np.argmin(costo, axis=1)
    dtvt_match_sub = deltas[idx_best]
    err_match_sub = np.abs(diff_mat[np.arange(len(idx_sub)), idx_best])

    logw = -err2 / (2.0 * 15.0 ** 2) - (deltas[None, :] ** 2) / (2.0 * 15.0 ** 2)
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    dtvt_soft_sub = w @ deltas

    xs = np.arange(n_eval)
    dtvt_match = np.where(falta, 0.0, np.interp(xs, idx_sub, dtvt_match_sub))
    err_match = np.where(falta, 0.0, np.interp(xs, idx_sub, err_match_sub))
    dtvt_soft = np.where(falta, 0.0, np.interp(xs, idx_sub, dtvt_soft_sub))

    # Alineamiento secuencial HMM desde el PS
    dtvt_hmm, std_hmm = _hmm_typewell(gr_cal, tw_tvt, perfil, tvt_ps)
    tw_en_hmm = np.interp(tvt_ps + dtvt_hmm, tw_tvt, perfil)
    err_hmm = np.where(falta, 0.0, np.abs(gr_fill - tw_en_hmm))
    mejora_hmm = pd.Series(err_ps_abs - err_hmm).rolling(101, min_periods=1, center=True).mean().to_numpy()

    # Contraste entre la proyección geométrica B2 y mantenerse en TVT_PS
    tvt_b2 = tvt_ps + X["tend_b2"].to_numpy()
    err_b2 = np.where(falta, 0.0, np.abs(gr_fill - np.interp(tvt_b2, tw_tvt, perfil)))
    ventaja_b2 = pd.Series(err_ps_abs - err_b2).rolling(101, min_periods=1, center=True).mean().to_numpy()

    X["tw_corr_pre"] = corr_pre
    X["tw_diff_ps"] = diff_ps
    X["tw_diff_ps_abs"] = err_ps_abs
    X["tw_dtvt_match"] = dtvt_match
    X["tw_err_match"] = err_match
    X["tw_dtvt_soft"] = dtvt_soft
    X["tw_dtvt_hmm"] = dtvt_hmm
    X["tw_std_hmm"] = std_hmm
    X["tw_mejora_hmm"] = mejora_hmm
    X["tw_ventaja_b2"] = ventaja_b2
    return X


# Iteración 4 (ventanas multiescala para pendientes pre-PS en tramo horizontal)
def _tramo_horizontal_pre_ps(conocido, umbral_dxy=0.95, min_puntos=30):
    """Devuelve el tramo continuo ya horizontal justo antes del PS.

    En la libreta 2 se comprobó que el pozo lleva una mediana de 829 pies en
    horizontal antes del PS (avance horizontal ``dxy > 0.95`` pies por pie de
    ``MD``). Quedarnos con ese tramo evita que las ventanas largas invadan la
    curva vertical de bajada. Si un pozo aún no aterriza (menos de
    ``min_puntos`` pies horizontales antes del PS, p. ej. ``a959858c``), se
    devuelve ``conocido`` completo como respaldo seguro.
    """
    if len(conocido) <= min_puntos:
        return conocido
    dxy = np.hypot(np.diff(conocido["X"].to_numpy()), np.diff(conocido["Y"].to_numpy()))
    rev = (dxy > umbral_dxy)[::-1]
    k_horiz = int(np.argmax(~rev)) if not rev.all() else len(rev)
    if k_horiz + 1 >= min_puntos:
        return conocido.iloc[-(k_horiz + 1):]
    return conocido


def _pendiente_cola(md, serie, ventana):
    """Pendiente lineal de los últimos ``min(ventana, len)`` puntos (0 si < 2)."""
    k = min(int(ventana), len(md))
    if k < 2:
        return 0.0
    return float(np.polyfit(md[-k:], serie[-k:], 1)[0])


def pendientes_pre_ps_multiescala(df, ventanas=(100, 700), umbral_dxy=0.95, min_puntos=30):
    """Calcula pendientes de ``TVT`` y ``TVT + Z`` en varias ventanas antes del PS.

    Las pendientes se miden únicamente sobre el tramo continuo ya horizontal
    previo al PS (para no mezclar la bajada vertical del pozo) y se calcula
    además el cambio o curvatura entre la ventana más corta y la más larga
    (``corta - larga``), lo que indica si las capas vienen estables o si ya
    empezaban a doblarse/aplanarse justo antes del PS.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal.
    ventanas : tuple[int, ...], opcional
        Tamaños de ventana en pies antes del PS (se ordenan internamente).
        Por defecto, ``(100, 700)``.
    umbral_dxy : float, opcional
        Avance horizontal mínimo por pie de ``MD`` para considerar el tramo
        horizontal. Por defecto, ``0.95``.
    min_puntos : int, opcional
        Mínimo de pies horizontales exigidos antes de recurrir a todo el tramo
        conocido como respaldo. Por defecto, ``30``.

    Regresa
    -------
    dict[str, float]
        Diccionario con ``pend_tvt_{w}`` y ``pend_offset_{w}`` para cada ``w``,
        más ``curv_pend_tvt`` y ``curv_pend_offset`` (corta menos larga).
    """
    m = zona_eval(df)
    tramo = _tramo_horizontal_pre_ps(df[~m], umbral_dxy=umbral_dxy, min_puntos=min_puntos)
    md = tramo["MD"].to_numpy(dtype=np.float64)
    tvt = tramo["TVT_input"].to_numpy(dtype=np.float64)
    offset = tvt + tramo["Z"].to_numpy(dtype=np.float64)

    ventanas_ord = tuple(sorted(ventanas))
    res = {}
    for w in ventanas_ord:
        res[f"pend_tvt_{w}"] = _pendiente_cola(md, tvt, w)
        res[f"pend_offset_{w}"] = _pendiente_cola(md, offset, w)

    w_corta, w_larga = ventanas_ord[0], ventanas_ord[-1]
    res["curv_pend_tvt"] = res[f"pend_tvt_{w_corta}"] - res[f"pend_tvt_{w_larga}"]
    res["curv_pend_offset"] = res[f"pend_offset_{w_corta}"] - res[f"pend_offset_{w_larga}"]
    return res


def atributos_pre_ps_multiescala(df, ventanas=(100, 700), rango=40.0,
                                 imputar=True, typewell=None):
    """``atributos_typewell`` con pendientes pre-PS multiescala en el tramo horizontal.

    Sustituye las pendientes y proyecciones fijas de ``n=200`` (``pend_tvt``,
    ``pend_offset``, ``tend_tvt`` y ``tend_b2``) por las de la ventana más larga
    de ``ventanas`` restringida al tramo ya horizontal antes del PS, y agrega la
    curvatura reciente (``curv_pend_tvt`` y ``curv_pend_offset``, diferencia
    entre la ventana más corta y la más larga) sin extrapolar ventanas cortas
    ruidosas a miles de pies. Si se pasan más de dos ventanas (p. ej.
    ``(100, 200, 400, 700)``), también agrega las pendientes intermedias.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal preprocesado con ``preprocesar_pozo``.
    ventanas : tuple[int, ...], opcional
        Ventanas en pies antes del PS. Por defecto, ``(100, 700)``.
    rango : float, opcional
        Se pasa a ``atributos_typewell``. Por defecto, ``40.0``.
    imputar : bool, opcional
        Se pasa a ``atributos_typewell``. Por defecto, ``True``.
    typewell : pd.DataFrame, opcional
        Se pasa a ``atributos_typewell``.

    Regresa
    -------
    pd.DataFrame
        Un renglón por cada renglón de la zona de evaluación, en orden.
    """
    X = atributos_typewell(df, n=200, rango=rango, imputar=imputar, typewell=typewell)
    if len(X) == 0:
        ventanas_ord = tuple(sorted(ventanas))
        for w in ventanas_ord[1:-1]:
            X[f"pend_tvt_{w}"] = np.empty(0, dtype=np.float64)
            X[f"pend_offset_{w}"] = np.empty(0, dtype=np.float64)
        X["curv_pend_tvt"] = np.empty(0, dtype=np.float64)
        X["curv_pend_offset"] = np.empty(0, dtype=np.float64)
        return X

    ventanas_ord = tuple(sorted(ventanas))
    w_larga = ventanas_ord[-1]
    pends = pendientes_pre_ps_multiescala(df, ventanas=ventanas_ord)

    p_tvt = pends[f"pend_tvt_{w_larga}"]
    p_off = pends[f"pend_offset_{w_larga}"]
    X["pend_tvt"] = p_tvt
    X["pend_offset"] = p_off
    X["tend_tvt"] = p_tvt * X["dMD"]
    X["tend_b2"] = p_off * X["dMD"] - X["dZ"]

    for w in ventanas_ord[1:-1]:
        X[f"pend_tvt_{w}"] = pends[f"pend_tvt_{w}"]
        X[f"pend_offset_{w}"] = pends[f"pend_offset_{w}"]
    X["curv_pend_tvt"] = pends["curv_pend_tvt"]
    X["curv_pend_offset"] = pends["curv_pend_offset"]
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
