"""Mapa 3D de pozos vecinos (offset wells) calculado out-of-fold sin fuga."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import clone

from src.modelos import (
    _calibrar_gr_typewell,
    _extraer_typewell,
    _perfil_referencia,
    atributos_typewell,
)
from src.validacion import zona_eval

# Los 8 atributos que produce MapaVecinos para cada pie de la zona de evaluación:
# - vec_dtvt_grad / vec_dtvt_sup: predicción de ΔTVT por pendiente y por superficie de vecinos
# - vec_pend_offset: pendiente local de la capa (dS/dH) según los vecinos
# - vec_dist_min: distancia (ft) al pozo vecino más cercano
# - vec_g_std / vec_std_sup: qué tanto discrepan los vecinos entre sí
# - vec_err_pre: qué tan bien coincidieron los vecinos con este pozo antes del PS
# - vec_cobertura: cuántos vecinos (y qué tan cerca) cubren cada punto del tramo
COLS_VECINOS = (
    "vec_dtvt_grad",
    "vec_dtvt_sup",
    "vec_pend_offset",
    "vec_dist_min",
    "vec_g_std",
    "vec_std_sup",
    "vec_err_pre",
    "vec_cobertura",
)

# Los 4 atributos que produce el HMM guiado por vecinos (fusión con GR + typewell):
# - hmm_vec_dtvt: trayectoria final ΔTVT = guía de vecinos + ajuste fino por GR
# - hmm_vec_ajuste: cuántos pies (±35 ft) movió el GR respecto a la guía de vecinos
# - hmm_vec_incertidumbre: qué tan seguro está el HMM del ajuste en cada pie
# - hmm_vec_mejora_gr: cuánto mejoró el parecido con el GR del typewell tras ajustar
COLS_FUSION_HMM = (
    "hmm_vec_dtvt",
    "hmm_vec_ajuste",
    "hmm_vec_incertidumbre",
    "hmm_vec_mejora_gr",
)


class MapaVecinos:
    """Estima la superficie geológica ``S = TVT + Z`` a partir de pozos vecinos.

    Se ajusta **únicamente** con los pozos de entrenamiento de cada *fold*
    (``fit``) y al transformar pozos de entrenamiento aplica *leave-one-well-out*
    (``excluir=nombre``) para que ningún pozo se use a sí mismo como vecino.

    Combina dos estimadores complementarios que son invariantes a desfases
    constantes de calibración entre *typewells*:

    1. **Campo de gradiente 2D (``vec_dtvt_grad``):** estima el vector de
       inclinación local de la roca ``(∂S/∂X, ∂S/∂Y)`` mediante mínimos
       cuadrados ponderados por distancia (IDW sobre un ``cKDTree``) y lo
       integra desde el PS a lo largo de la trayectoria del pozo.
    2. **Superficie alineada (``vec_dtvt_sup``):** alinea directamente la curva
       ``S = TVT + Z`` de los pozos vecinos cercanos usando el tramo conocido
       antes del PS y promedia con un kernel gaussiano estricto (con respaldo
       suave al gradiente donde ningún vecino cubre el tramo).

    Parámetros
    ----------
    paso_muestra : int, opcional
        Espaciado en pies para muestrear los pozos en el índice espacial y en
        las consultas (luego se interpola a cada pie). Por defecto, ``25``.
    ventana_grad : int, opcional
        Ventana en pies para suavizar la pendiente direccional ``dS/dH`` de los
        pozos de entrenamiento. Por defecto, ``200``.
    k_grad : int, opcional
        Número de puntos vecinos usados para estimar el gradiente 2D local.
        Por defecto, ``24``.
    d0_grad : float, opcional
        Distancia de suavizado (ft) para la ponderación IDW del gradiente.
        Por defecto, ``300.0``.
    n_pozos_sup : int, opcional
        Número base de pozos candidatos cercanos para la superficie alineada.
        Por defecto, ``8``.
    sigma_sup : float, opcional
        Escala espacial gaussiana (ft) para ponderar pozos en la superficie
        alineada. Por defecto, ``1200.0``.
    """

    def __init__(self, paso_muestra=25, ventana_grad=200, k_grad=24,
                 d0_grad=300.0, n_pozos_sup=8, sigma_sup=1200.0):
        self.paso_muestra = paso_muestra
        self.ventana_grad = ventana_grad
        self.k_grad = k_grad
        self.d0_grad = d0_grad
        self.n_pozos_sup = n_pozos_sup
        self.sigma_sup = sigma_sup

    def fit(self, pozos_train):
        """Construye los índices espaciales usando solo pozos de entrenamiento."""
        # Asignamos un número entero (0, 1, 2, ...) a cada pozo para poder
        # identificarlo y excluirlo después (leave-one-well-out)
        self.nombres_ = sorted(pozos_train)
        self.id_a_idx_ = {n: i for i, n in enumerate(self.nombres_)}

        pts_xy, pts_ux, pts_uy, pts_g, pts_wid = [], [], [], [], []
        self.pozos_sup_ = []
        centros = []

        medio = self.ventana_grad // 2
        for idx_w, nombre in enumerate(self.nombres_):
            df = pozos_train[nombre]
            x = df["X"].to_numpy(dtype=np.float64)
            y = df["Y"].to_numpy(dtype=np.float64)
            z = df["Z"].to_numpy(dtype=np.float64)
            tvt = df["TVT"].to_numpy(dtype=np.float64)
            # S = TVT + Z es la profundidad real de la capa geológica (no depende
            # de si el taladro subió o bajó, sino de cómo se inclina la roca)
            s = tvt + z

            # Filtramos solo el tramo horizontal (avance horizontal > 0.90 ft por
            # cada pie perforado) para no mezclar la parte vertical inicial
            dxy = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
            horiz = np.where(dxy > 0.90)[0]
            if len(horiz) < 20:
                horiz = np.arange(len(df))
            i0, i1 = int(horiz[0]), int(horiz[-1])

            # Muestreamos un punto cada 25 ft (paso_muestra) para que sea rápido
            idx_s = np.arange(i0, i1 + 1, self.paso_muestra)
            if idx_s[-1] != i1:
                idx_s = np.append(idx_s, i1)
            xy_w = np.column_stack([x[idx_s], y[idx_s]])
            s_w = s[idx_s]
            # Guardamos un mini índice espacial (cKDTree) propio de este pozo para
            # consultar rápido qué punto de este pozo queda más cerca de otro
            self.pozos_sup_.append((xy_w, s_w, cKDTree(xy_w)))
            centros.append(xy_w.mean(axis=0))

            # Calculamos la inclinación de la roca (g = ΔS / ΔH) en una ventana de
            # 200 ft (100 atrás y 100 adelante) y el vector dirección (ux, uy) del pozo
            idx_a = np.clip(idx_s - medio, i0, i1)
            idx_b = np.clip(idx_s + medio, i0, i1)
            dx = x[idx_b] - x[idx_a]
            dy = y[idx_b] - y[idx_a]
            dh = np.hypot(dx, dy)
            ok = dh > 20.0
            if ok.any():
                pts_xy.append(xy_w[ok])
                pts_ux.append(dx[ok] / dh[ok])
                pts_uy.append(dy[ok] / dh[ok])
                pts_g.append((s[idx_b[ok]] - s[idx_a[ok]]) / dh[ok])
                # Guardamos a qué pozo (idx_w) pertenece cada punto
                pts_wid.append(np.full(int(ok.sum()), idx_w, dtype=np.int32))

        if not pts_xy:
            raise ValueError("No se encontraron tramos horizontales válidos para ajustar MapaVecinos.")

        # Juntamos todos los pozos de entrenamiento en un solo mapa 2D
        self.xy_ = np.vstack(pts_xy)
        self.ux_ = np.concatenate(pts_ux)
        self.uy_ = np.concatenate(pts_uy)
        self.g_ = np.concatenate(pts_g)
        self.wid_ = np.concatenate(pts_wid)
        # cKDTree es un "directorio telefónico" espacial: permite hallar los k puntos
        # más cercanos en el mapa (X, Y) en milisegundos sin comparar contra todos
        self.tree_ = cKDTree(self.xy_)
        self.tree_centros_ = cKDTree(np.vstack(centros))
        return self

    def _consultar_k_otros(self, xy_q, excluir_idx=-1):
        """Obtiene los ``k_grad`` puntos más cercanos excluyendo ``excluir_idx``."""
        # AQUÍ SE EVITA LA FUGA DE DATOS (leave-one-well-out):
        # Si excluir_idx >= 0 (pozo de entrenamiento), pedimos 60 puntos extra al
        # cKDTree y descartamos todos los que pertenezcan al propio pozo
        n_pts = len(self.xy_)
        k_obj = min(self.k_grad, n_pts)
        k_ask = min(k_obj + (60 if excluir_idx >= 0 else 0), n_pts)
        dists, idxs = self.tree_.query(xy_q, k=k_ask)
        if k_ask == 1:
            dists, idxs = dists[:, None], idxs[:, None]

        # En validación/test (excluir_idx < 0) no hay que filtrar porque el pozo
        # evaluado nunca entró al fit()
        if excluir_idx < 0:
            return dists[:, :k_obj], idxs[:, :k_obj]

        # Nos quedamos solo con puntos que pertenezcan a OTROS pozos
        valido = self.wid_[idxs] != excluir_idx
        suficientes = valido.sum(axis=1) >= k_obj

        n_q = len(xy_q)
        out_d = np.full((n_q, k_obj), np.inf, dtype=np.float64)
        out_i = np.zeros((n_q, k_obj), dtype=np.int64)

        # Para las filas donde sí alcanzaron k_obj puntos ajenos, tomamos los k_obj más cercanos
        if suficientes.any():
            rows_ok = np.where(suficientes)[0]
            v_ok = valido[rows_ok]
            rank = np.cumsum(v_ok, axis=1)
            tomar = v_ok & (rank <= k_obj)
            out_d[rows_ok] = dists[rows_ok][tomar].reshape(-1, k_obj)
            out_i[rows_ok] = idxs[rows_ok][tomar].reshape(-1, k_obj)

        # Respaldo exacto para pozos aislados donde todos los k_ask cercanos son propios:
        # armamos un cKDTree temporal sin el propio pozo y consultamos ahí
        if (~suficientes).any():
            otros = np.where(self.wid_ != excluir_idx)[0]
            if len(otros) > 0:
                k_alt = min(k_obj, len(otros))
                sub_tree = cKDTree(self.xy_[otros])
                rows_bad = np.where(~suficientes)[0]
                d_alt, i_alt = sub_tree.query(xy_q[rows_bad], k=k_alt)
                if k_alt == 1:
                    d_alt, i_alt = d_alt[:, None], i_alt[:, None]
                out_d[rows_bad, :k_alt] = d_alt
                out_i[rows_bad, :k_alt] = otros[i_alt]

        return out_d, out_i

    def _estimar_grad(self, xy_q, excluir_idx=-1):
        """Estima gradiente 2D ``(gx, gy)``, distancia mínima y dispersión en ``xy_q``."""
        # Buscamos los k_grad puntos vecinos más cercanos (sin incluir el propio pozo)
        dists, idxs = self._consultar_k_otros(xy_q, excluir_idx=excluir_idx)
        valido = np.isfinite(dists)

        # Pesos inversos a la distancia (IDW): los vecinos más cercanos pesan mucho más
        w = np.where(valido, 1.0 / (dists + self.d0_grad) ** 2, 0.0)
        w_sum = np.maximum(w.sum(axis=1), 1e-18)
        wn = w / w_sum[:, None]

        # Dirección (ux, uy) y pendiente observada (g) de esos puntos vecinos
        ux = self.ux_[idxs]
        uy = self.uy_[idxs]
        g = self.g_[idxs]

        # Mínimos cuadrados ponderados 2x2 regularizados para (gx, gy):
        # encuentra el plano inclinado (cuánto sube/baja S por pie en X y en Y)
        # que mejor explica las pendientes de los vecinos cercanos
        reg = 0.02
        a11 = (wn * ux * ux).sum(axis=1) + reg
        a12 = (wn * ux * uy).sum(axis=1)
        a22 = (wn * uy * uy).sum(axis=1) + reg
        b1 = (wn * ux * g).sum(axis=1)
        b2 = (wn * uy * g).sum(axis=1)
        det = np.maximum(a11 * a22 - a12 * a12, 1e-12)
        gx = (a22 * b1 - a12 * b2) / det
        gy = (-a12 * b1 + a11 * b2) / det

        # Distancia al vecino más cercano y qué tanto discrepan las pendientes vecinas
        dist_min = np.where(valido.any(axis=1), dists.min(axis=1), 50000.0)
        g_pred = gx[:, None] * ux + gy[:, None] * uy
        g_std = np.sqrt(np.maximum((wn * (g - g_pred) ** 2).sum(axis=1), 0.0))
        return gx, gy, dist_min, g_std

    def _estimar_superficie(self, xy_pre, s_pre, xy_eval, s_ps, z_eval, z_ps,
                            ds_grad_sub, excluir_idx=-1):
        """Alinea la superficie ``S = TVT + Z`` de pozos vecinos al tramo pre-PS."""
        # Elegimos pozos vecinos candidatos mirando 3 puntos clave del pozo actual:
        # el inicio (PS), la mitad y el final de la zona de evaluación
        probes = np.vstack([xy_pre[-1], xy_eval[len(xy_eval) // 2], xy_eval[-1]])
        cand_set = set()
        _, p_idxs = self.tree_.query(probes, k=min(60, len(self.xy_)))
        for wi in np.unique(self.wid_[p_idxs]):
            if int(wi) != excluir_idx:
                cand_set.add(int(wi))
        k_c = min(self.n_pozos_sup * 2 + 2, len(self.pozos_sup_))
        for p in probes:
            _, c_idx = self.tree_centros_.query(p, k=k_c)
            for ci in np.atleast_1d(c_idx):
                if int(ci) != excluir_idx:
                    cand_set.add(int(ci))

        # Predicción de respaldo (la del gradiente) por si ningún vecino llega hasta el final
        s_grad_ev = s_ps + ds_grad_sub
        inv_2sig2 = 1.0 / (2.0 * self.sigma_sup ** 2)

        num_s = np.zeros(len(xy_eval), dtype=np.float64)
        den_w = np.zeros(len(xy_eval), dtype=np.float64)
        preds_list, pesos_list = [], []
        errs_pre, pesos_err = [], []

        for ci in cand_set:
            _, s_w, tree_w = self.pozos_sup_[ci]
            # Vemos qué tan cerca pasa este vecino del tramo conocido ANTES del PS
            d_pre, i_pre = tree_w.query(xy_pre)
            min_d_pre = float(d_pre.min())
            if min_d_pre > 3.0 * self.sigma_sup:
                continue
            # Buscamos el punto más cercano del vecino para cada punto a predecir
            d_ev, i_ev = tree_w.query(xy_eval)

            # Calibración SIN FUGA usando solo el tramo conocido antes del PS:
            # c_w corrige si el typewell de este vecino está desplazado unos pies
            # respecto al nuestro; err_w mide qué tan bien coincidieron antes del PS
            w_cal = np.exp(-(d_pre ** 2) * inv_2sig2) * np.linspace(0.3, 1.0, len(xy_pre))
            w_cal_sum = float(w_cal.sum())
            if w_cal_sum < 1e-12:
                continue
            w_cal /= w_cal_sum
            diff_pre = s_pre - s_w[i_pre]
            c_w = float(np.sum(w_cal * diff_pre))
            err_w = float(np.sqrt(np.sum(w_cal * (diff_pre - c_w) ** 2)))

            # Proyectamos la curva S del vecino ya calibrada (+ c_w) y le damos peso
            # gaussiano: si el vecino se aleja o terminó antes, su peso cae casi a 0
            s_hat_ev = s_w[i_ev] + c_w
            w_ev = np.exp(-((d_ev ** 2) + (min_d_pre ** 2)) * inv_2sig2) / (err_w + 3.0)
            num_s += w_ev * s_hat_ev
            den_w += w_ev
            preds_list.append(s_hat_ev)
            pesos_list.append(w_ev)
            errs_pre.append(err_w)
            pesos_err.append(float(np.exp(-(min_d_pre ** 2) * inv_2sig2)))

        # Respaldo suave hacia el gradiente donde ningún vecino cubre el tramo
        prior_w = 0.02
        s_mean = (num_s + prior_w * s_grad_ev) / (den_w + prior_w)
        # Convertimos de superficie S = TVT + Z de vuelta a ΔTVT = ΔS - ΔZ
        dtvt_sup = (s_mean - s_ps) - (z_eval - z_ps)

        # Medimos qué tanto discrepan los vecinos (s_std) y su error promedio pre-PS (err_pre)
        if preds_list:
            P = np.vstack(preds_list)
            W = np.vstack(pesos_list)
            W_tot = np.maximum(W.sum(axis=0), 1e-18)
            m_only = (W * P).sum(axis=0) / W_tot
            s_std = np.sqrt(np.maximum((W * (P - m_only[None, :]) ** 2).sum(axis=0) / W_tot, 0.0))
            pe = np.asarray(pesos_err)
            err_pre = float(np.sum(pe * np.asarray(errs_pre)) / np.maximum(pe.sum(), 1e-18))
        else:
            s_std = np.full(len(xy_eval), 15.0)
            err_pre = 15.0

        return dtvt_sup, s_std, err_pre, den_w

    def transform(self, df, excluir=None):
        """Calcula los 8 atributos de pozos vecinos para la zona de evaluación de ``df``.

        Usa únicamente columnas disponibles en prueba (``X``, ``Y``, ``Z`` y
        ``TVT_input`` antes del PS); nunca lee ``TVT``.
        """
        excluir_idx = self.id_a_idx_.get(excluir, -1) if excluir is not None else -1
        # Separamos tramo conocido (pre, antes del PS) y tramo a predecir (ev)
        m = zona_eval(df)
        pre = df[~m]
        ev = df[m]
        n_eval = len(ev)
        if n_eval == 0:
            return pd.DataFrame({c: np.empty(0, dtype=np.float64) for c in COLS_VECINOS})

        # Punto de inicio (PS): último punto donde sí conocemos TVT_input
        ps = pre.iloc[-1]
        z_ps = float(ps["Z"])
        tvt_ps = float(ps["TVT_input"])
        s_ps = tvt_ps + z_ps

        # Consultamos el mapa cada 25 ft y al final interpolamos a cada pie
        idx_sub = np.arange(0, n_eval, self.paso_muestra)
        if idx_sub[-1] != n_eval - 1:
            idx_sub = np.append(idx_sub, n_eval - 1)

        x_ev = ev["X"].to_numpy(dtype=np.float64)
        y_ev = ev["Y"].to_numpy(dtype=np.float64)
        z_ev = ev["Z"].to_numpy(dtype=np.float64)

        x_path = np.concatenate([[float(ps["X"])], x_ev[idx_sub]])
        y_path = np.concatenate([[float(ps["Y"])], y_ev[idx_sub]])
        xy_path = np.column_stack([x_path, y_path])

        # 1) Estimador de gradiente: estima inclinación (gx, gy) a lo largo de la ruta
        gx, gy, dist_min_path, g_std_path = self._estimar_grad(xy_path, excluir_idx=excluir_idx)

        # Integramos paso a paso cuánto sube o baja la capa (ΔS) desde el PS
        dx = np.diff(x_path)
        dy = np.diff(y_path)
        dh = np.maximum(np.hypot(dx, dy), 1e-9)
        ds_steps = 0.5 * (gx[:-1] + gx[1:]) * dx + 0.5 * (gy[:-1] + gy[1:]) * dy
        ds_cum_sub = np.cumsum(ds_steps)
        pend_sub = ds_steps / dh

        # 2) Estimador de superficie: tomamos los últimos 600 ft horizontales antes del PS
        # para calibrar el desfase de cada pozo vecino
        x_p = pre["X"].to_numpy(dtype=np.float64)
        y_p = pre["Y"].to_numpy(dtype=np.float64)
        z_p = pre["Z"].to_numpy(dtype=np.float64)
        tvt_p = pre["TVT_input"].to_numpy(dtype=np.float64)
        dxy_p = np.hypot(np.diff(x_p, prepend=x_p[0]), np.diff(y_p, prepend=y_p[0]))
        h_idx = np.where(dxy_p > 0.90)[0]
        h_idx = h_idx[-600:] if len(h_idx) >= 20 else np.arange(max(0, len(pre) - 400), len(pre))
        h_sub = h_idx[::self.paso_muestra]
        if h_sub[-1] != len(pre) - 1:
            h_sub = np.append(h_sub, len(pre) - 1)
        xy_pre = np.column_stack([x_p[h_sub], y_p[h_sub]])
        s_pre = tvt_p[h_sub] + z_p[h_sub]

        dtvt_sup_sub, std_sup_sub, err_pre, cob_sub = self._estimar_superficie(
            xy_pre, s_pre, xy_path[1:], s_ps, z_ev[idx_sub], z_ps,
            ds_cum_sub, excluir_idx=excluir_idx,
        )

        # Interpolamos los resultados de cada 25 ft de vuelta a cada 1 ft del pozo
        xs = np.arange(n_eval)
        return pd.DataFrame({
            "vec_dtvt_grad": np.interp(xs, idx_sub, ds_cum_sub) - (z_ev - z_ps),
            "vec_dtvt_sup": np.interp(xs, idx_sub, dtvt_sup_sub),
            "vec_pend_offset": np.interp(xs, idx_sub, pend_sub),
            "vec_dist_min": np.interp(xs, idx_sub, dist_min_path[1:]),
            "vec_g_std": np.interp(xs, idx_sub, g_std_path[1:]),
            "vec_std_sup": np.interp(xs, idx_sub, std_sup_sub),
            "vec_err_pre": np.full(n_eval, err_pre),
            "vec_cobertura": np.interp(xs, idx_sub, cob_sub),
        })


def fusionar_hmm_con_vecinos(df, guia_dtvt, rango_ajuste=35.0, paso_tvt=0.5,
                             paso_md=20, sigma_gr=15.0, sigma_salto=0.35,
                             sigma_prior=12.0, peso_prior=0.01, max_salto=4,
                             typewell=None):
    """Fusión de sensores: HMM que afina la guía de vecinos usando ``GR`` y ``typewell``.

    En lugar de buscar el ``TVT`` a ciegas alrededor de ``TVT_PS``, este HMM usa
    como guía el camino de los pozos vecinos (``guia_dtvt``) y estima únicamente
    el **ajuste fino** ``r(t)`` en ``[-rango_ajuste, +rango_ajuste]`` para que
    ``ΔTVT = guia_dtvt + r(t)`` coincida con la firma de rayos gamma del
    ``typewell``.

    Cuando falta ``GR`` (huecos largos), el ajuste se mantiene estable y el
    camino sigue la trayectoria de los vecinos; cuando hay ``GR`` medido, el
    ``typewell`` corrige ondulaciones locales que los vecinos no alcanzan a ver.

    Parámetros
    ----------
    df : pd.DataFrame
        Un pozo horizontal preprocesado con su ``typewell`` adjunto.
    guia_dtvt : np.ndarray
        Camino guía de ``ΔTVT`` (un valor por pie en la zona de evaluación),
        por ejemplo el promedio de ``vec_dtvt_grad`` y ``vec_dtvt_sup``.
    rango_ajuste : float, opcional
        Corrección máxima (± pies) que puede aplicar el ``GR`` sobre la guía.
        Por defecto, ``35.0``.
    typewell : pd.DataFrame, opcional
        ``typewell`` explícito si no viene en ``df.attrs["typewell"]``.

    Regresa
    -------
    pd.DataFrame
        Tabla con ``hmm_vec_dtvt``, ``hmm_vec_ajuste``,
        ``hmm_vec_incertidumbre`` y ``hmm_vec_mejora_gr``.
    """
    m = zona_eval(df)
    n_eval = int(m.sum())
    if n_eval == 0:
        return pd.DataFrame({c: np.empty(0, dtype=np.float64) for c in COLS_FUSION_HMM})

    guia = np.asarray(guia_dtvt, dtype=np.float64)
    tvt_ps = float(df.loc[~m, "TVT_input"].iloc[-1])
    # Extraemos el typewell y calibramos el GR del pozo usando SOLO el tramo antes del PS
    tw_tvt, tw_gr = _extraer_typewell(df, typewell=typewell)
    gr_cal, sesgo, _ = _calibrar_gr_typewell(df, m, tw_tvt, tw_gr)
    perfil = _perfil_referencia(df, m, tw_tvt, tw_gr, sesgo)

    # Posibles correcciones r en pies respecto al camino guía de vecinos (-35 a +35 ft cada 0.5 ft)
    ajustes = np.arange(-rango_ajuste, rango_ajuste + 1e-9, paso_tvt)
    n_estados = len(ajustes)
    idx_cero = int(np.argmin(np.abs(ajustes)))

    # Promediar GR calibrado y la guía en bloques de paso_md pies (20 ft) para quitar ruido
    n_bloques = max(1, (n_eval + paso_md - 1) // paso_md)
    relleno = n_bloques * paso_md - n_eval
    gr_bloques_mat = np.pad(gr_cal, (0, relleno), constant_values=np.nan).reshape(n_bloques, paso_md)
    conteo = np.sum(~np.isnan(gr_bloques_mat), axis=1)
    gr_bloque = np.where(conteo > 0, np.nansum(gr_bloques_mat, axis=1) / np.maximum(conteo, 1), np.nan)

    guia_bloque = np.pad(guia, (0, relleno), mode="edge").reshape(n_bloques, paso_md).mean(axis=1)
    md_bloque = np.minimum(np.arange(n_bloques) * paso_md + 0.5 * (paso_md - 1), n_eval - 1)

    # Evaluar el GR esperado del typewell alrededor de la guía de cada bloque
    tvt_malla = tvt_ps + guia_bloque[:, None] + ajustes[None, :]
    gr_esperado = np.interp(tvt_malla, tw_tvt, perfil)

    # Probabilidad de emisión: qué tanto coincide el GR medido con cada ajuste candidato.
    # Si falta GR (hueco largo), queda en 1.0 para todos los estados y sigue la guía de vecinos.
    inv_2var = 1.0 / (2.0 * sigma_gr ** 2)
    emision = np.ones((n_bloques, n_estados), dtype=np.float64)
    hay_gr = ~np.isnan(gr_bloque)
    if hay_gr.any():
        error2 = (gr_bloque[hay_gr, None] - gr_esperado[hay_gr]) ** 2
        emision[hay_gr] = np.exp(-np.minimum(error2 * inv_2var, 3.0))

    # Preferencia suave por mantener el ajuste cerca de 0 cuando el GR es ambiguo
    prior = np.exp(-peso_prior * (ajustes ** 2) / (2.0 * sigma_prior ** 2))
    emision *= prior[None, :]

    # Regla de transición: el ajuste solo cambia suavemente entre bloques seguidos
    pasos = np.arange(-max_salto, max_salto + 1)
    transicion = np.exp(-((pasos * paso_tvt) ** 2) / (2.0 * sigma_salto ** 2))
    transicion /= transicion.sum()

    # Pase hacia adelante (Forward) empezando exactamente en ajuste = 0 en el PS
    adelante = np.empty((n_bloques, n_estados), dtype=np.float64)
    prob = np.zeros(n_estados, dtype=np.float64)
    prob[idx_cero] = 1.0
    for b in range(n_bloques):
        prob = np.convolve(prob, transicion, mode="same") * emision[b]
        suma = prob.sum()
        prob = prob / suma if suma > 0 else np.full(n_estados, 1.0 / n_estados)
        adelante[b] = prob

    # Pase hacia atrás (Backward) para aprovechar toda la serie del pozo
    atras = np.ones((n_bloques, n_estados), dtype=np.float64)
    prob_atras = np.ones(n_estados, dtype=np.float64)
    for b in range(n_bloques - 2, -1, -1):
        prob_atras = np.convolve(prob_atras * emision[b + 1], transicion, mode="same")
        suma = prob_atras.sum()
        prob_atras = prob_atras / suma if suma > 0 else np.ones(n_estados)
        atras[b] = prob_atras

    # Combinamos adelante y atrás para obtener la distribución final de cada bloque
    posterior = adelante * atras
    posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1e-30)

    # Ajuste promedio esperado y su incertidumbre (desviación estándar) por bloque
    ajuste_bloque = posterior @ ajustes
    std_bloque = np.sqrt(np.maximum((posterior @ (ajustes ** 2)) - ajuste_bloque ** 2, 0.0))

    # Interpolar de bloques a cada pie del pozo y sumar el ajuste a la guía de vecinos
    xs = np.arange(n_eval)
    ajuste = np.interp(xs, md_bloque, ajuste_bloque)
    incertidumbre = np.interp(xs, md_bloque, std_bloque)
    dtvt_fusion = guia + ajuste

    # Medir cuánto mejoró el ajuste de GR frente a quedarse solo con la guía
    gr_suave = pd.Series(gr_cal).rolling(21, min_periods=1, center=True).mean().to_numpy()
    falta = np.isnan(gr_suave)
    err_guia = np.where(falta, 0.0, np.abs(gr_suave - np.interp(tvt_ps + guia, tw_tvt, perfil)))
    err_fusion = np.where(falta, 0.0, np.abs(gr_suave - np.interp(tvt_ps + dtvt_fusion, tw_tvt, perfil)))
    mejora_gr = pd.Series(err_guia - err_fusion).rolling(101, min_periods=1, center=True).mean().to_numpy()

    return pd.DataFrame({
        "hmm_vec_dtvt": dtvt_fusion,
        "hmm_vec_ajuste": ajuste,
        "hmm_vec_incertidumbre": incertidumbre,
        "hmm_vec_mejora_gr": mejora_gr,
    })


def _guia_vecinos(X_vec):
    """Combina los dos estimadores de vecinos en una sola trayectoria guía."""
    return 0.5 * (X_vec["vec_dtvt_grad"].to_numpy() + X_vec["vec_dtvt_sup"].to_numpy())


def construir_atributos_vecinos(df, mapa, atributos=atributos_typewell,
                                excluir=None, con_hmm_guiado=True):
    """Arma la tabla completa de atributos de un pozo con vecinos y HMM guiado."""
    # 1) Atributos base del propio pozo + typewell
    partes = [atributos(df)]
    # 2) Los 8 atributos de pozos vecinos (excluyendo el propio pozo si es entrenamiento)
    X_vec = mapa.transform(df, excluir=excluir)
    partes.append(X_vec)
    # 3) Los 4 atributos del HMM guiado (fusión de guía de vecinos + GR/typewell)
    if con_hmm_guiado:
        partes.append(fusionar_hmm_con_vecinos(df, _guia_vecinos(X_vec)))
    return pd.concat(partes, axis=1)


def ajustar_con_vecinos(modelo, atributos=atributos_typewell, paso=1,
                        con_hmm_guiado=True, **kwargs_mapa):
    """Adaptador ``ajustar(entrenamiento) -> predecir(df)`` con vecinos out-of-fold.

    Funciona igual que ``ajustar_sklearn`` en ``cv_por_pozo`` y ``generar_envio``,
    pero ajusta un ``MapaVecinos`` dentro de cada *fold* usando solo los pozos
    de ``entrenamiento`` (con *leave-one-well-out* al construir ``X`` de
    entrenamiento) y, si ``con_hmm_guiado=True`` (por defecto), fusiona esa guía
    de vecinos con el ``GR`` y el ``typewell`` mediante
    ``fusionar_hmm_con_vecinos``.

    Parámetros
    ----------
    modelo : estimador de sklearn
        Regresor o ``Pipeline`` con ``fit`` y ``predict``.
    atributos : callable, opcional
        Función de atributos por pozo. Por defecto, ``atributos_typewell``.
    paso : int, opcional
        Submuestreo de renglones en entrenamiento. Por defecto, ``1``.
    con_hmm_guiado : bool, opcional
        Si ``True``, agrega los 4 atributos de fusión HMM guiado por vecinos;
        si ``False``, usa solo los 8 atributos de ``MapaVecinos``.
    **kwargs_mapa
        Parámetros opcionales para ``MapaVecinos``.

    Regresa
    -------
    callable
        ``ajustar(entrenamiento)``, que regresa ``predecir(df)``.
    """
    def ajustar(entrenamiento):
        # Construimos el mapa SOLO con los pozos de entrenamiento de este fold
        mapa = MapaVecinos(**kwargs_mapa).fit(entrenamiento)
        Xs, ys = [], []
        for nombre, df in entrenamiento.items():
            m = zona_eval(df)
            tvt_ps = df.loc[~m, "TVT_input"].iloc[-1]
            # excluir=nombre garantiza que este pozo NO se use a sí mismo como vecino
            X = construir_atributos_vecinos(
                df, mapa, atributos=atributos,
                excluir=nombre, con_hmm_guiado=con_hmm_guiado,
            ).iloc[::paso]
            Xs.append(X)
            # La variable objetivo a predecir es ΔTVT = TVT - TVT_PS
            ys.append((df.loc[m, "TVT"].to_numpy() - tvt_ps)[::paso])
        ajustado = clone(modelo).fit(pd.concat(Xs, ignore_index=True), np.concatenate(ys))

        def predecir(df):
            tvt_ps = df.loc[~zona_eval(df), "TVT_input"].iloc[-1]
            # En validación/test excluir=None porque el pozo nunca estuvo en el mapa
            X = construir_atributos_vecinos(
                df, mapa, atributos=atributos,
                excluir=None, con_hmm_guiado=con_hmm_guiado,
            )
            return tvt_ps + ajustado.predict(X)
        return predecir
    return ajustar
