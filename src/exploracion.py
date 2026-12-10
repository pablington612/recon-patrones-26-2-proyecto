"""Resúmenes por pozo para la exploración de la libreta 1."""

import numpy as np
import pandas as pd


def resumen_por_pozo(train_hw, train_tw):
    """Métricas por pozo de train y longitudes de huecos de GR en la zona a predecir.

    Devuelve ``(pozos, huecos_gr)``: un DataFrame con una fila por pozo y una
    Serie con el largo de cada hueco consecutivo de GR después de PS.
    """
    tw_dict = {
        wid: (g['TVT'].to_numpy(), g['GR'].to_numpy())
        for wid, g in train_tw.groupby('well_id', sort=False)
    }

    resumen_pozos = []
    longitudes_huecos_eval = []

    for wid, g in train_hw.groupby('well_id', sort=False):
        es_eval = g['TVT_input'].isna().to_numpy()
        n_total = len(g)
        n_eval = int(es_eval.sum())
        n_conocido = n_total - n_eval
        primer_na = int(np.argmax(es_eval)) if n_eval > 0 else n_total
        corte_limpio = (not es_eval[:primer_na].any()) and es_eval[primer_na:].all()

        md_diffs = np.diff(g['MD'].to_numpy())
        paso_unico = bool(np.allclose(md_diffs, 1.0))

        tvt_input_igual = bool(np.allclose(
            g['TVT'].to_numpy()[:primer_na], g['TVT_input'].to_numpy()[:primer_na]))

        # Faltantes de GR antes y después de PS
        gr_pre_na = float(g['GR'].iloc[:primer_na].isna().mean() * 100)
        gr_post_na = float(g['GR'].iloc[primer_na:].isna().mean() * 100)

        # Longitud de cada hueco consecutivo de GR en la zona de evaluación
        gr_ev_na = g['GR'].iloc[primer_na:].isna().to_numpy()
        padded = np.concatenate(([False], gr_ev_na, [False]))
        inicios = np.where(padded[1:] & ~padded[:-1])[0]
        fines = np.where(~padded[1:] & padded[:-1])[0]
        huecos = fines - inicios
        if len(huecos) > 0:
            longitudes_huecos_eval.extend(huecos.tolist())
            max_hueco = int(huecos.max())
        else:
            max_hueco = 0

        # Comportamiento de TVT, Z y geometría desde PS hasta el final
        tvt_ps = float(g['TVT'].iloc[primer_na - 1])
        z_ps = float(g['Z'].iloc[primer_na - 1])
        dtvt = g['TVT'].iloc[primer_na:].to_numpy() - tvt_ps
        dz = g['Z'].iloc[primer_na:].to_numpy() - z_ps

        rmse_const = float(np.sqrt(np.mean(dtvt ** 2)))
        rmse_plano = float(np.sqrt(np.mean((dtvt - (-dz)) ** 2)))

        dx = float(g['X'].iloc[-1] - g['X'].iloc[primer_na - 1])
        dy = float(g['Y'].iloc[-1] - g['Y'].iloc[primer_na - 1])
        dz_tot = float(dz[-1])
        dist_h = float(np.hypot(dx, dy))
        azimut = float(np.degrees(np.arctan2(dx, dy)) % 360)
        # Pendiente aparente de las capas a lo largo del pozo (en pies por cada 100 pies horizontales)
        pendiente_capas = float((dz_tot + dtvt[-1]) / max(dist_h, 1.0) * 100)

        # Correlación y sesgo entre GR horizontal y GR del typewell en la zona conocida
        tvt_tw, gr_tw = tw_dict[wid]
        conocidos_gr = g.iloc[:primer_na].dropna(subset=['GR'])
        if len(conocidos_gr) >= 30:
            gr_tw_interp = np.interp(conocidos_gr['TVT'].to_numpy(), tvt_tw, gr_tw)
            corr_gr = float(np.corrcoef(conocidos_gr['GR'].to_numpy(), gr_tw_interp)[0, 1])
            sesgo_gr = float(conocidos_gr['GR'].mean() - gr_tw_interp.mean())
        else:
            corr_gr, sesgo_gr = np.nan, np.nan

        resumen_pozos.append({
            'well_id': wid,
            'n_total': n_total,
            'n_conocido': n_conocido,
            'n_eval': n_eval,
            'pct_eval': n_eval / n_total * 100,
            'corte_limpio': corte_limpio,
            'paso_1ft': paso_unico,
            'tvt_input_igual': tvt_input_igual,
            'gr_pre_na': gr_pre_na,
            'gr_post_na': gr_post_na,
            'max_hueco_gr': max_hueco,
            'tvt_rango_eval': float(dtvt.max() - dtvt.min()),
            'tvt_cambio_neto': float(dtvt[-1]),
            'rmse_const': rmse_const,
            'rmse_plano': rmse_plano,
            'x_ps': float(g['X'].iloc[primer_na - 1]),
            'y_ps': float(g['Y'].iloc[primer_na - 1]),
            'azimut': azimut,
            'pendiente_capas_100ft': pendiente_capas,
            'corr_gr_pre': corr_gr,
            'sesgo_gr_pre': sesgo_gr,
        })

    return pd.DataFrame(resumen_pozos), pd.Series(longitudes_huecos_eval)
