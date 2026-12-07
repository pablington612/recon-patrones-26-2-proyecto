"""Gráficas reutilizables para exploración y comparación de experimentos."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.bitacora import RAIZ
from src.validacion import zona_eval

sns.set_theme(style="whitegrid", context="notebook")


def _ejes(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


######################
# Gráficas libreta 1 #
######################


def histogramas(
    series,
    titulo="",
    xlabel="",
    ylabel="Cantidad de pozos",
    bins=30,
    density=False,
    alpha=0.75,
    vlines=(),
    ax=None,
):
    """Uno o varios histogramas superpuestos con líneas verticales opcionales.

    ``series`` es una secuencia de tuplas ``(valores, etiqueta, color)`` (``etiqueta``
    puede ser ``None``). ``vlines`` es una secuencia de tuplas ``(x, color, etiqueta)``.
    """
    ax = _ejes(ax, (6.5, 4.2))
    hay_leyenda = False
    for valores, etiqueta, color in series:
        ax.hist(valores, bins=bins, density=density, alpha=alpha,
                label=etiqueta, color=color)
        if etiqueta:
            hay_leyenda = True
    for x, color, etiqueta in vlines:
        ax.axvline(x, color=color, linestyle="--", linewidth=1.3, label=etiqueta)
        if etiqueta:
            hay_leyenda = True
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if hay_leyenda:
        ax.legend(fontsize=8.5)
    return ax


def mapa_correlacion(
    corr,
    titulo="Matriz de correlación",
    objetivo=None,
    figsize=None,
    ax=None,
):
    """Mapa de calor triangular inferior (sin la diagonal de 1.00).

    Si se indica ``objetivo`` (p. ej. ``"dTVT"``), separa los atributos en un
    panel izquierdo y agrega a la derecha barras horizontales con la correlación
    de cada atributo frente a ``objetivo``.
    """
    def _dibujar_triangulo(mat, eje, tit):
        rec = mat.iloc[1:, :-1]
        mascara = np.triu(np.ones_like(rec, dtype=bool), k=1)
        sns.heatmap(rec, mask=mascara, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, ax=eje)
        eje.set_title(tit)

    if objetivo is None or objetivo not in corr.columns:
        ax = _ejes(ax, figsize or (8.5, 6.5))
        _dibujar_triangulo(corr, ax, titulo)
        return ax

    corr_x = corr.drop(index=objetivo, columns=objetivo)
    s_obj = corr[objetivo].drop(objetivo).sort_values(key=abs)

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize or (13.5, 6.2),
        gridspec_kw={"width_ratios": [2.1, 1.0]},
    )
    _dibujar_triangulo(corr_x, axes[0], f"{titulo} — entre atributos")

    colores = np.where(s_obj.values < 0, "#e63946", "#457b9d")
    axes[1].barh(s_obj.index, s_obj.values, color=colores, alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=0.9)
    lim = max(float(s_obj.abs().max()) * 1.35, 0.25)
    axes[1].set_xlim(-lim, lim)
    for i, val in enumerate(s_obj.values):
        offset = 0.015 * lim
        ha = "left" if val >= 0 else "right"
        axes[1].text(val + (offset if val >= 0 else -offset), i, f"{val:+.2f}",
                     va="center", ha=ha, fontsize=8.5)
    axes[1].set_xlabel(f"Correlación de Pearson con {objetivo}")
    axes[1].set_title(f"Relación lineal con {objetivo}")
    fig.tight_layout()
    return axes


def longitudes_y_peso_rmse(pozos):
    """Longitud antes/después de PS y concentración de filas de evaluación."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    histogramas(
        [
            (pozos["n_conocido"], "Antes de PS (conocido)", "#2a9d8f"),
            (pozos["n_eval"], "Después de PS (a predecir)", "#e76f51"),
        ],
        titulo="Longitud por pozo: zona conocida vs zona a predecir",
        xlabel="Número de pies (filas)",
        bins=35,
        vlines=[
            (pozos["n_conocido"].median(), "#1d6f65", None),
            (pozos["n_eval"].median(), "#b5462b", None),
        ],
        ax=axes[0],
    )

    orden_eval = pozos["n_eval"].sort_values(ascending=False).to_numpy()
    peso_acum = np.cumsum(orden_eval) / orden_eval.sum() * 100
    pct_pozos = np.arange(1, len(orden_eval) + 1) / len(orden_eval) * 100
    top10_peso = peso_acum[max(int(len(orden_eval) * 0.10) - 1, 0)]

    axes[1].plot(pct_pozos, peso_acum, color="#264653", linewidth=2, label="Distribución real")
    axes[1].plot([0, 100], [0, 100], color="gray", linestyle=":", label="Si todos midieran igual")
    axes[1].scatter([10], [top10_peso], color="#e76f51", zorder=5)
    axes[1].annotate(
        f"El 10% más largo\nconcentra {top10_peso:.1f}% de los puntos",
        xy=(10, top10_peso), xytext=(22, top10_peso - 8),
        arrowprops=dict(arrowstyle="->", color="#e76f51"),
        fontsize=9, color="#b5462b", fontweight="bold",
    )
    axes[1].set_title("Concentración de puntos a predecir (peso en el RMSE)")
    axes[1].set_xlabel("% de pozos (ordenados del más largo al más corto)")
    axes[1].set_ylabel("% acumulado de filas de evaluación")
    axes[1].legend()

    fig.tight_layout()
    return axes


def faltantes_gr(pozos, huecos_gr):
    """Porcentaje de GR faltante por pozo y duración de huecos consecutivos."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    bins = np.linspace(0, max(pozos["gr_pre_na"].max(), pozos["gr_post_na"].max(), 80), 26)
    for col, etiqueta, color in [
        ("gr_pre_na", "Antes de PS", "#457b9d"),
        ("gr_post_na", "Después de PS", "#e63946"),
    ]:
        axes[0].hist(pozos[col], bins=bins, color=color, alpha=0.18, histtype="stepfilled")
        axes[0].hist(pozos[col], bins=bins, color=color, linewidth=2.0, histtype="step", label=etiqueta)
    axes[0].axvline(50, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label="50% faltante")
    axes[0].set_title("Porcentaje de GR faltante por pozo")
    axes[0].set_xlabel("% de filas sin GR")
    axes[0].set_ylabel("Cantidad de pozos")
    axes[0].legend(fontsize=8.5)

    conteo = huecos_gr.clip(upper=15).value_counts().sort_index()
    etiquetas = [str(k) if k < 15 else "15+" for k in conteo.index]
    axes[1].bar(etiquetas, conteo.values / len(huecos_gr) * 100, color="#264653")
    axes[1].set_title("Duración de cada hueco consecutivo sin GR (zona evaluación)")
    axes[1].set_xlabel("Largo del hueco (pies consecutivos con NaN)")
    axes[1].set_ylabel("% del total de huecos")

    fig.tight_layout()
    return axes


def distribuciones_gr_y_tvt(train_hw, train_tw, pozos, rmse_const, rmse_plano, semilla=42):
    """Distribución de GR, cambio neto de TVT y error de referencias simples."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    gr_hw = train_hw["GR"].dropna().clip(upper=220)
    gr_tw = train_tw["GR"].dropna().clip(upper=220)
    sns.kdeplot(gr_hw.sample(min(150_000, len(gr_hw)), random_state=semilla),
                color="#2a9d8f", fill=True, alpha=0.22, linewidth=2.0,
                label="Pozo horizontal", ax=axes[0])
    sns.kdeplot(gr_tw.sample(min(150_000, len(gr_tw)), random_state=semilla),
                color="#e76f51", fill=True, alpha=0.22, linewidth=2.0,
                label="Typewell", ax=axes[0])
    axes[0].set_title("Distribución de GR (recortada a 220 API)")
    axes[0].set_xlabel("GR (API)")
    axes[0].set_ylabel("Densidad")
    axes[0].legend(fontsize=8.5)

    histogramas(
        [(pozos["tvt_cambio_neto"], None, "#457b9d")],
        titulo="Cambio neto de TVT desde PS hasta el final",
        xlabel="TVT_final - TVT_PS (pies)",
        bins=40,
        alpha=0.8,
        vlines=[(0, "black", None)],
        ax=axes[1],
    )

    sns.kdeplot(pozos["rmse_const"].clip(lower=1), log_scale=True,
                color="#2a9d8f", fill=True, alpha=0.22, linewidth=2.0,
                label=f"TVT constante (global: {rmse_const:.1f} ft)", ax=axes[2])
    sns.kdeplot(pozos["rmse_plano"].clip(lower=1), log_scale=True,
                color="#e63946", fill=True, alpha=0.22, linewidth=2.0,
                label=f"Capas planas con Z (global: {rmse_plano:.1f} ft)", ax=axes[2])
    axes[2].set_xticks([2, 5, 10, 20, 50, 100, 200])
    axes[2].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[2].set_title("Error por pozo (escala logarítmica)")
    axes[2].set_xlabel("RMSE por pozo (pies)")
    axes[2].set_ylabel("Densidad")
    axes[2].legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    return axes


def mapa_y_azimut(pozos, test_ids=()):
    """Mapa espacial (X, Y) coloreado por pendiente aparente y relación con el azimut."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    sc = axes[0].scatter(
        pozos["x_ps"] / 1000, pozos["y_ps"] / 1000,
        c=pozos["pendiente_capas_100ft"].clip(-6, 6),
        cmap="coolwarm", s=18, alpha=0.85, edgecolor="none",
    )
    if len(test_ids):
        ej_test = pozos[pozos["well_id"].isin(test_ids)]
        axes[0].scatter(
            ej_test["x_ps"] / 1000, ej_test["y_ps"] / 1000,
            facecolors="none", edgecolors="black", s=90, linewidths=1.5,
            label=f"{len(ej_test)} pozos en test local",
        )
        axes[0].legend(loc="lower right")
    plt.colorbar(sc, ax=axes[0]).set_label("Pendiente aparente (pies / 100 pies horizontales)")
    axes[0].set_title("Mapa de pozos (X, Y) e inclinación aparente de las capas")
    axes[0].set_xlabel("X - Este (miles de pies)")
    axes[0].set_ylabel("Y - Norte (miles de pies)")

    axes[1].scatter(pozos["azimut"], pozos["pendiente_capas_100ft"], s=16, alpha=0.65, color="#264653")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].axvspan(90, 180, color="#457b9d", alpha=0.10, label="Sureste (90°–180°)")
    axes[1].axvspan(270, 360, color="#e76f51", alpha=0.10, label="Noroeste (270°–360°)")
    axes[1].set_title("La dirección del pozo (azimut) determina el signo de la inclinación")
    axes[1].set_xlabel("Azimut de perforación (grados, 0°=Norte, 90°=Este)")
    axes[1].set_ylabel("Pendiente aparente de las capas (ft / 100 ft)")
    axes[1].set_xlim(0, 360)
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    return axes


def correlacion_y_sesgo_gr(pozos):
    """Correlación de Pearson y diferencia media entre GR horizontal y del typewell."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    med = pozos["corr_gr_pre"].median()

    histogramas(
        [(pozos["corr_gr_pre"].dropna(), None, "#2a9d8f")],
        titulo="Correlación entre GR horizontal y typewell (antes de PS)",
        xlabel="Correlación de Pearson",
        bins=35,
        alpha=0.8,
        vlines=[(med, "#1d6f65", f"Mediana = {med:.2f}")],
        ax=axes[0],
    )
    histogramas(
        [(pozos["sesgo_gr_pre"].dropna(), None, "#e76f51")],
        titulo="Diferencia media entre GR del pozo y del typewell",
        xlabel="Media(GR horizontal) - Media(GR typewell) [API]",
        bins=35,
        alpha=0.8,
        vlines=[(0, "black", None)],
        ax=axes[1],
    )

    fig.tight_layout()
    return axes


def ejemplos_pozos(train_hw, train_tw, ejemplos, margen_pre_ps=800):
    """Trayectoria (Z y TVT) y señal GR suavizada (pozo vs typewell) para pozos ejemplo.

    ``ejemplos`` es una secuencia de tuplas ``(well_id, titulo)``.
    ``margen_pre_ps`` recorta la vista desde ese número de pies antes de PS para
    evitar que la bajada vertical inicial aplaste el tramo horizontal (``None``
    muestra el pozo completo).
    """
    datos = []
    for wid, titulo in ejemplos:
        g = train_hw[train_hw["well_id"] == wid].reset_index(drop=True)
        tw = train_tw[train_tw["well_id"] == wid]
        ps_idx = int(np.argmax(g["TVT_input"].isna().to_numpy()))
        md_ps = float(g.loc[ps_idx, "MD"])
        if margen_pre_ps is not None:
            g = g[g["MD"] >= md_ps - margen_pre_ps].reset_index(drop=True)
        datos.append((wid, titulo, g, tw, md_ps))

    span = max(
        max(float(g["Z"].max() - g["Z"].min()), float(g["TVT"].max() - g["TVT"].min()))
        for _, _, g, _, _ in datos
    )
    span = max(span * 1.35, 100.0)

    fig, axes = plt.subplots(len(datos), 2, figsize=(14, 3.8 * len(datos)), squeeze=False)

    for fila, (wid, titulo, g, tw, md_ps) in enumerate(datos):
        ax1 = axes[fila, 0]
        ax1_r = ax1.twinx()
        ax1_r.grid(False)

        ax1.axvspan(g["MD"].iloc[0], md_ps, color="#e9ecef", alpha=0.6, zorder=0)
        l1, = ax1.plot(g["MD"], g["Z"], color="#457b9d", linewidth=1.8, label="Profundidad Z (izq.)")
        l2, = ax1_r.plot(g["MD"], g["TVT"], color="#e76f51", linewidth=2.0, label="TVT real (der., invertido)")
        ax1.axvline(md_ps, color="black", linestyle="--", linewidth=1.2)
        ax1.text(md_ps, 0.96, " PS", transform=ax1.get_xaxis_transform(),
                 va="top", ha="left", fontsize=8.5, fontweight="bold")

        z_mid = 0.5 * (g["Z"].max() + g["Z"].min())
        tvt_mid = 0.5 * (g["TVT"].max() + g["TVT"].min())
        ax1.set_ylim(z_mid - span / 2, z_mid + span / 2)
        ax1_r.set_ylim(tvt_mid + span / 2, tvt_mid - span / 2)

        ax1.set_title(titulo, fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("MD (pies)")
        ax1.set_ylabel("Z (pies)", color="#457b9d")
        ax1_r.set_ylabel("TVT (pies)", color="#e76f51")
        ax1.legend(handles=[l1, l2], loc="upper right", fontsize=8.5, framealpha=0.92)

        ax2 = axes[fila, 1]
        gr_tw_esp = np.interp(g["TVT"].to_numpy(), tw["TVT"].to_numpy(), tw["GR"].to_numpy())
        gr_hw_suave = g["GR"].interpolate(limit=10).rolling(25, min_periods=5, center=True).mean()
        gr_tw_suave = pd.Series(gr_tw_esp).rolling(25, min_periods=5, center=True).mean()
        ax2.axvspan(g["MD"].iloc[0], md_ps, color="#e9ecef", alpha=0.6, zorder=0)
        ax2.plot(g["MD"], gr_hw_suave, color="#264653", linewidth=1.4, label="GR pozo horizontal (suavizado)")
        ax2.plot(g["MD"], gr_tw_suave, color="#e63946", linewidth=1.2, alpha=0.85, label="GR del typewell en el TVT real")
        ax2.axvline(md_ps, color="black", linestyle="--", linewidth=1.2)
        ax2.text(md_ps, 0.96, " PS", transform=ax2.get_xaxis_transform(),
                 va="top", ha="left", fontsize=8.5, fontweight="bold")
        ax2.set_title(f"Señal GR horizontal vs typewell ({wid})", fontsize=10.5)
        ax2.set_xlabel("MD (pies)")
        ax2.set_ylabel("GR (API)")
        ax2.set_ylim(20, 150)
        ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    return axes


######################
# Gráficas libreta 3 #
######################


def comparar_experimentos(
    ids=None,
    referencia="B01",
    incluir_bases=False,
    ordenar=True,
    ruta=None,
    ax=None,
):
    """Puntos con barras de error de ``rmse_cv`` (± std) por experimento.

    Por defecto oculta las líneas base (``B*``) para no aplastar la escala de los
    modelos, manteniendo ``referencia`` como línea vertical punteada, y ordena de
    mejor a peor RMSE. ``ids`` filtra experimentos específicos; ``incluir_bases=True``
    muestra también ``B*``.
    """
    exp = pd.read_csv(ruta or RAIZ / "experimentos.csv", dtype={"id": str})
    ref = exp.loc[exp["id"] == referencia, "rmse_cv"]
    if ids is not None:
        exp = exp[exp["id"].isin(ids)]
    elif not incluir_bases:
        exp = exp[~exp["id"].str.startswith("B")]
    exp = exp.sort_values("rmse_cv" if ordenar else "id").reset_index(drop=True)

    creado = ax is None
    ax = _ejes(ax, (9.5, 0.42 * len(exp) + 1.8))
    y = np.arange(len(exp))
    mejor_idx = int(exp["rmse_cv"].idxmin())

    for i, fila in exp.iterrows():
        es_mejor = i == mejor_idx
        color = "#2a9d8f" if es_mejor else "#457b9d"
        ax.errorbar(
            fila["rmse_cv"], i, xerr=fila["rmse_folds_std"],
            fmt="o", color=color, ecolor=color, elinewidth=1.8 if es_mejor else 1.2,
            capsize=3, markersize=7.5 if es_mejor else 5.5, zorder=4 if es_mejor else 3,
        )

    x_min = float((exp["rmse_cv"] - exp["rmse_folds_std"]).min())
    x_max = float((exp["rmse_cv"] + exp["rmse_folds_std"]).max())
    if len(ref):
        ref_val = float(ref.iloc[0])
        x_max = max(x_max, ref_val)
        ax.axvline(ref_val, color="#e63946", linestyle="--", linewidth=1.5,
                   label=f"Referencia {referencia} ({ref_val:.2f})", zorder=2)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01),
                  frameon=False, fontsize=9)

    rango = max(x_max - x_min, 1.0)
    x_texto = x_max + 0.04 * rango
    for i, fila in exp.iterrows():
        es_mejor = i == mejor_idx
        ax.text(
            x_texto, i, f"{fila['rmse_cv']:.2f}",
            va="center", ha="left", fontsize=9,
            fontweight="bold" if es_mejor else "normal",
            color="#1d6f65" if es_mejor else "#333333",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(exp["id"] + "  " + exp["nombre"], fontsize=9.5)
    ax.set_xlim(x_min - 0.08 * rango, x_max + 0.16 * rango)
    ax.invert_yaxis()
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_xlabel("RMSE CV ± 1 std entre folds (pies)")
    ax.set_title("Comparación de experimentos (menor es mejor)", loc="left", pad=12)
    if creado:
        ax.figure.tight_layout()
    return ax


def rmse_por_fold(folds, top=None, ax=None):
    """RMSE por fold para varios modelos.

    ``folds`` es ``{nombre: tabla_folds}`` con las tablas de ``cv_por_pozo``.
    Si se indica ``top`` (p. ej. ``top=5``), muestra solo los ``top`` modelos
    con menor RMSE promedio entre folds.
    """
    ordenados = sorted(folds.items(), key=lambda kv: float(kv[1]["rmse"].mean()))
    if top is not None:
        ordenados = ordenados[:top]

    creado = ax is None
    ax = _ejes(ax, (8.8, 4.4))
    paleta = ["#2a9d8f", "#e76f51", "#457b9d", "#f4a261", "#6a4c93",
              "#264653", "#e63946", "#8ab17d", "#b56576", "#3a86ff"]

    for i, (nombre, f) in enumerate(ordenados):
        media = float(f["rmse"].mean())
        color = paleta[i % len(paleta)]
        es_mejor = i == 0
        ax.plot(
            f["fold"], f["rmse"], marker="o", color=color,
            linewidth=2.4 if es_mejor else 1.6,
            markersize=7 if es_mejor else 5.5,
            alpha=1.0 if es_mejor else 0.85,
            zorder=4 if es_mejor else 3,
            label=f"{nombre} ({media:.2f})",
        )

    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE (pies)")
    ax.set_xticks(sorted({i for _, f in ordenados for i in f["fold"]}))
    titulo = f"RMSE por fold (top {len(ordenados)} modelos)" if top is not None else "RMSE por fold"
    ax.set_title(titulo)
    ax.legend(title="Modelo (media)", fontsize=8.5, title_fontsize=9,
              bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    if creado:
        ax.figure.tight_layout()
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
    