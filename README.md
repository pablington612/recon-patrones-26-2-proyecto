# Proyecto final Reconocimiento de Patrones 2026-2

Predicción de `TVT` (profundidad vertical verdadera) en pozos horizontales, usando los datos de la competencia de Kaggle [ROGII: Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction).

---

<details>
<summary><strong>1. El problema</strong></summary>

## 1. El problema

### ¿Qué se predice?

Se predice el **TVT** (*True Vertical Thickness*), medido en pies, para cada pie de la parte horizontal de un pozo. El TVT indica **en qué posición dentro de las capas de roca está la barrena en cada momento**. Para saberlo se usa como mapa un pozo vertical de referencia (*typewell*): cada profundidad de ese pozo vertical corresponde a un valor de TVT.

Aunque el pozo avance casi en línea recta, las capas de roca suelen estar inclinadas o dobladas:
- Si el pozo entra hacia **capas más profundas** (más abajo en el mapa geológico), el **TVT aumenta**.
- Si el pozo sube hacia **capas más someras** (más arriba en el mapa geológico), el **TVT disminuye**.
- Si el pozo logra navegar **paralelo dentro de la misma capa**, el **TVT se mantiene casi constante**.

En los datos de entrenamiento, el TVT lo marcó un geólogo comparando la radiactividad natural de la roca (rayos gamma, `GR`) medida en el pozo horizontal contra la del pozo de referencia, ya que cada capa tiene una firma característica. En cada pozo conocemos el TVT hasta cierto punto llamado **Prediction Start (PS)** (columna `TVT_input`); a partir de ahí está vacío (`NaN`) y debemos predecirlo pie por pie.

En resumen, se trata de **continuar el trabajo del geólogo** usando la trayectoria del pozo (`MD`, `X`, `Y`, `Z`), sus rayos gamma y el pozo de referencia.

<p align="center">
  <img src="imagenes/trayectoria_capas.jpg" width="680" alt="Trayectoria del pozo, Prediction Start y capas geológicas"/>
</p>
<p align="center"><em>Ejemplo de un pozo horizontal atravesando capas de roca inclinadas (líneas de colores). El punto rojo marca el Prediction Start (PS): antes conocemos el TVT; después hay que predecirlo.</em></p>

<p align="center">
  <img src="imagenes/interpretacion_tvt_gr.jpg" width="760" alt="Relación entre trayectoria, capas y cambio en TVT"/>
</p>
<p align="center"><em>Cómo cambia el TVT según hacia dónde se mueva la barrena respecto a las capas: aumenta al bajar hacia capas más profundas (<code>TVT incr</code>), disminuye al subir (<code>TVT decr</code>) y permanece estable si el pozo sigue paralelo a la capa (<code>TVT constant</code>).</em></p>

### ¿Con qué datos?

Los datos son mediciones de pozos petroleros horizontales. Cada pozo tiene un identificador único de 8 caracteres (por ejemplo, `015fe0d2`) y viene con dos archivos CSV:

- **Pozo horizontal** (`{WELLNAME}__horizontal_well.csv`): un renglón por cada pie perforado, con:
  - `MD`: distancia medida desde la superficie hasta ese punto (en pies).
  - `X`, `Y`, `Z`: coordenadas bajo tierra (`Z` es la profundidad bajo el nivel del mar; valores más negativos son más profundos).
  - `GR`: rayos gamma (radiactividad natural de la roca). Contiene valores faltantes (`NaN`).
  - `TVT_input`: el TVT conocido hasta el *Prediction Start*; después viene vacío (`NaN`).
  - `TVT`: la respuesta real que hay que predecir (**solo en entrenamiento**).
- **Pozo de referencia o *typewell*** (`{WELLNAME}__typewell.csv`): pozo vertical cercano que sirve como mapa de las capas, con:
  - `TVT`: profundidad de referencia en el pozo vertical.
  - `GR`: firma de rayos gamma a esa profundidad.
  - `Geology`: nombre de la formación geológica (**solo en entrenamiento**).

Los archivos están separados en dos carpetas:
- **`train/`**: 773 pozos completos para entrenar. Además incluyen la profundidad de seis capas (`ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA`) y una imagen `.png` de referencia que **no** están disponibles al predecir en prueba.
- **`test/`**: en Kaggle contiene ~200 pozos ocultos sin `TVT` después del PS. La carpeta `test/` descargada localmente solo trae **3 pozos de ejemplo** para probar el formato de envío.

Todas las distancias están en **pies** y los rayos gamma (`GR`) en unidades **API**.

<p align="center">
  <img src="imagenes/registro_gr.png" width="700" alt="Registro de rayos gamma a lo largo del pozo horizontal"/>
</p>
<p align="center"><em>Registro de rayos gamma (<code>GR</code>) medido a lo largo de un pozo horizontal.</em></p>

<p align="center">
  <img src="imagenes/tvt_completo.png" width="280" alt="Comparación completa de GR horizontal y typewell por TVT"/>
  &nbsp;&nbsp;&nbsp;
  <img src="imagenes/tvt_zoom_200ft.png" width="280" alt="Zoom en los últimos 200 pies de TVT"/>
</p>
<p align="center"><em>Alineación del <code>GR</code> del pozo horizontal (negro) con el <code>GR</code> del pozo de referencia (rojo) sobre el eje de <code>TVT</code>: vista completa (izquierda) y acercamiento a los últimos 200 pies (derecha).</em></p>

### ¿Con qué métrica y por qué tiene sentido?

La competencia evalúa con el **RMSE** (*root mean squared error*, raíz del error cuadrático medio):

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

Para cada pie en la zona de evaluación se calcula la diferencia entre el TVT real ($y_i$) y el predicho ($\hat{y}_i$), se eleva al cuadrado, se promedia sobre **todos los puntos de todos los pozos de prueba juntos** y se saca la raíz.

Esta métrica tiene sentido para el problema porque:
- **El TVT es continuo y se interpreta en pies:** un RMSE de 5 significa que, a grandes rasgos, nos equivocamos por unos 5 pies al ubicar la barrena dentro de las capas.
- **Castiga fuerte los errores grandes:** equivocarse por 20 pies pesa mucho más que equivocarse varias veces por 2 pies. En perforación real, una desviación pequeña es tolerable, pero confundir una capa con otra puede sacar el pozo de la zona productiva.
- **Penaliza la deriva acumulada:** como se predice pie a pie desde el último TVT conocido, un error temprano que crece a lo largo de miles de pies dispara el RMSE.

</details>

---

<details>
<summary><strong>2. Los datos</strong></summary>

## 2. Los datos

La exploración completa (código, tablas y gráficas) se encuentra en [`libretas/01-exploracion.ipynb`](libretas/01-exploracion.ipynb). Los hallazgos principales que definieron nuestras decisiones de validación, línea base y atributos fueron:

* **Diferencias entre entrenamiento y prueba:**
  * Los **3 pozos en `test/` local** (`000d7d20`, `00bbac68`, `00e12e8b`) son copias tomadas del propio `train/` para verificar el formato de envío; los ~200 pozos reales de prueba están ocultos en Kaggle. Por eso no se usa `test/` local para validar ni sacar estadísticas.
  * Las 6 cimas de formaciones (`ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA`) y la columna `Geology` del `typewell` **no existen en prueba**, así que no pueden usarse como variables de entrada.
  * Las coordenadas (`MD`, `X`, `Y`, `Z`) y el `typewell` (`TVT`, `GR`) están **100 % completos** (0 % faltantes).

* **Estructura por grupos, secuencia y desbalance en el RMSE:**
  * Hay **773 pozos** en entrenamiento (5,092,255 filas en total). En el 100 % de los pozos, `MD` avanza exactamente de **1 en 1 pie**, el corte *Prediction Start* (PS) es limpio (todo conocido primero, todo vacío después) y `TVT_input` coincide exactamente con `TVT` antes de PS.
  * Aunque el tramo conocido es parecido entre pozos (mediana ~1,703 pies), la zona a predecir va de **407 a 10,052 pies** (~25× de diferencia). Como el RMSE promedia sobre puntos y no sobre pozos, **el 10 % de pozos más largos concentra el 14.9 % de todos los puntos a predecir**.
  * *Decisión:* validar siempre **separando por pozo completo** (nunca mezclando filas de un mismo pozo) y calcular el RMSE concatenando todos los puntos de evaluación, igual que Kaggle.

* **Valores faltantes en `GR`:**
  * Falta el **29.6 %** de `GR` en entrenamiento (23.6 % antes de PS y 31.5 % después de PS), y **188 pozos (24.3 %)** tienen más del 50 % vacío en la zona de evaluación (aunque ninguno está 100 % vacío).
  * Sin embargo, al revisar la duración de cada hueco consecutivo, el **61.6 % mide solo 1 pie** y el **95.7 % mide 5 pies o menos** (81.1 % de todos los `NaN`). Es decir, en su gran mayoría son pausas cortas entre lecturas y no fallas prolongadas.
  * *Decisión:* interpolar `GR` únicamente en huecos cortos, añadir una columna indicadora (`GR_isna`) y no depender solo de `GR`, combinándolo con geometría y pozos vecinos.

* **Distribuciones y referencia geométrica:**
  * `GR` no tiene valores negativos y casi no presenta valores extremos (99 % debajo de 155 API en pozos horizontales; solo 11 filas > 300 API en 3.58 millones de lecturas).
  * Comparando dos predicciones triviales en toda la zona de evaluación: asumir capas planas siguiendo la profundidad (`TVT_PS - ΔZ`) da un RMSE global de **107.49 pies**, mientras que mantener **`TVT` constante** igual al último valor conocido en PS logra **15.91 pies** (el rango mediano de `TVT` en ~4,840 pies de recorrido es de apenas 26.4 pies, porque el perforador intenta seguir la misma capa inclinada).
  * *Decisión:* predecir el cambio relativo ($\Delta\text{TVT} = \text{TVT} - \text{TVT}_{\text{PS}}$) y tomar **15.91 pies** como piso mínimo de referencia.

* **Estructura espacial y dirección de perforación (azimut):**
  * El **90 % de los pozos** están perforados en dos direcciones opuestas: **Noroeste** (51.4 %, pendiente aparente media de **+3.54 pies / 100 pies**) y **Sureste** (38.6 %, pendiente media de **-3.26 pies / 100 pies**), con marcada coherencia geográfica en el mapa `(X, Y)`.
  * *Decisión:* incluir atributos de dirección (`dX`, `dY`, `dZ`, azimut) e inclinación de **pozos vecinos** (*offset wells*), calculada siempre solo con los pozos de entrenamiento de cada *fold* (*out-of-fold*) para evitar fugas.

* **Correspondencia con el *typewell*:**
  * Antes de PS, el `GR` horizontal correlaciona bien con el `GR` del `typewell` (mediana de **0.81**), pero con desfases de calibración entre pozos (diferencia media de hasta ±15 API).
  * *Decisión:* normalizar/calibrar `GR` por pozo usando la zona conocida antes de PS y aprovechar tanto la correlación con el `typewell` como con el propio tramo previo a PS.

### Resumen: hallazgos y decisiones

| Hallazgo en la exploración | Decisión para validación, línea base o atributos |
| :--- | :--- |
| `test/` local son 3 pozos repetidos de `train/`; `Geology` y `ANCC..BUDA` no están en prueba. | No validar con `test/` local ni usar `Geology` o las cimas como entradas. |
| Pozos independientes, paso exacto de 1 pie y corte PS 100 % limpio. | Validación cruzada **agrupada por pozo** evaluada solo en `TVT_input.isna()`. |
| El 10 % de pozos más largos aporta 14.9 % del peso en el RMSE. | Medir RMSE concatenando todos los puntos de evaluación y monitorear también el RMSE por pozo. |
| 95.7 % de los huecos de `GR` miden ≤ 5 pies, pero 24.3 % de pozos tienen > 50 % faltante. | Interpolar huecos cortos de `GR`, conservar bandera `GR_isna` y combinar con geometría. |
| `TVT` constante = 15.91 ft de RMSE vs capas planas = 107.49 ft. | Predecir $\Delta\text{TVT}$ respecto a `TVT_PS` y usar 15.91 ft como referencia mínima. |
| 90 % de pozos van al NW (+3.5 ft/100 ft) o SE (-3.3 ft/100 ft) con coherencia espacial. | Usar trayectoria/azimut y pendiente de pozos vecinos calculada *out-of-fold*. |
| Correlación mediana de 0.81 entre `GR` horizontal y `typewell`, con sesgos de hasta ±15 API. | Calibrar/normalizar `GR` por pozo usando la sección conocida antes de PS. |

</details>

---

<details>
<summary><strong>3. La validación</strong></summary>

## 3. La validación

La implementación reutilizable vive en [`src/validacion.py`](src/validacion.py) y las pruebas empíricas están en [`libretas/02-validacion-y-linea-base.ipynb`](libretas/02-validacion-y-linea-base.ipynb).

* **Cómo separamos los datos (`cv_por_pozo`):**
  * Usamos **validación cruzada agrupada por pozo** (*Group K-Fold*, `GroupKFold` de `scikit-learn` con $K = 5$).
  * Los 773 pozos completos de `train/` se reparten de forma determinista en 5 grupos parejos (3 de 155 pozos y 2 de 154 pozos; ~745k–778k renglones a evaluar y ~73 % de zona de evaluación en cada grupo).
  * En cada vuelta, 4 grupos (~618 pozos) sirven para entrenar o elegir hiperparámetros (`ajustar(entrenamiento)`) y el grupo restante (~155 pozos) se evalúa como validación. Al terminar, **cada pozo se califica exactamente una vez y nunca aparece en entrenamiento y validación al mismo tiempo**.

* **Por qué esta partición imita a la competencia y evita fugas:**
  * **Pozos nuevos completos:** En Kaggle la evaluación ocurre sobre ~200 pozos ocultos nunca vistos. Si partiéramos por renglones al azar, pies vecinos del mismo pozo caerían en ambos lados; como `MD` avanza de 1 en 1 pie, el cambio medio entre dos pies seguidos es de apenas **0.017 pies** (un RMSE artificial de **0.040 pies** copiando al vecino, ~400 veces menor que en un pozo nuevo), por lo que el modelo memorizaría pozos en vez de generalizar.
  * **Misma zona y ponderación del RMSE:** Solo calificamos en los renglones vacíos de `TVT_input` (`zona_eval`, en promedio el **73.3 %** de cada pozo) y calculamos el RMSE global **juntando los 3,783,989 errores** de los 5 grupos (ponderando por `n_eval`, no promediando los 5 RMSEs), igual que hace Kaggle, donde los pozos largos pesan más. Los RMSE individuales de cada grupo se conservan aparte para reportar la dispersión.
  * **Elección de hiperparámetros dentro de cada grupo:** Cualquier parámetro compartido entre pozos se escoge usando únicamente los pozos de entrenamiento de esa vuelta. Por ejemplo, en `ajustar_b2`, elegir la ventana `n` mirando los 773 pozos juntos aparentaría **38.89 pies**, mientras que al elegirla limpiamente dentro de cada *fold* el RMSE real fuera de muestra es **41.18 pies**.

### Validación local vs *leaderboard* público

| Envío / Modelo | RMSE validación (`cv_por_pozo`, ft) | Dispersión entre *folds* (Media ± Std, ft) | *Leaderboard* público (ft) | *Leaderboard* privado (ft) |
| :--- | :---: | :---: | :---: | :---: |
| `B0`: Persistencia (`TVT = TVT_PS`) | 15.910 | 15.89 ± 1.00 | 15.883 | 14.488 |
| `M15`: `RandomForestRegressor` + `atributos_typewell` | 14.278 | 14.27 ± 0.85 | 14.144 | 13.791 |

</details>

---

<details>
<summary><strong>4. La línea base y la ruta de mejora</strong></summary>

## 4. La línea base y la ruta de mejora

Los experimentos detallados y gráficas de error de las líneas base se encuentran en [`libretas/02-validacion-y-linea-base.ipynb`](libretas/02-validacion-y-linea-base.ipynb). Antes de entrenar algoritmos de Machine Learning, probamos tres reglas geométricas simples usando solo variables permitidas en prueba (`MD`, `Z` y `TVT_input` antes del PS):

* **La línea base oficial — `B0: Persistencia` (`15.910` pies de RMSE CV):**
  * Repite el último `TVT` conocido en el punto PS para todo el resto del pozo ($\widehat{\text{TVT}} = \text{TVT}_{\text{PS}}$).
  * Funciona bien porque en la operación real quien perfora va corrigiendo el rumbo para mantenerse dentro de la misma capa objetivo. **15.910 pies queda fijado como el umbral mínimo a superar** por cualquier modelo posterior.

* **Lo que probamos y NO funcionó como modelo único:**
  * **`B1: Capas planas` (`107.495` pies — descartado):** Supone que las capas de roca son completamente horizontales ($\widehat{\text{TVT}} = \text{TVT}_{\text{PS}} - (Z - Z_{\text{PS}})$). Primero comprobamos en los datos que el signo `TVT + Z` es correcto (`corr(ΔTVT, ΔZ)` tiene mediana de **-0.984** antes del PS, ya que `Z` es negativa bajo el mar y `TVT` es positiva hacia abajo). Sin embargo, B1 falla porque las capas reales están inclinadas (~3.5 pies cada 100 pies): para seguir dentro de la misma capa durante 5,000 pies, el pozo sube o baja más de 100 pies en `Z`, y B1 cree por error que se salió 100 pies de su capa.
  * **`B2: Buzamiento lineal` (`43.502` pies con `n=200` fijo; `41.178` pies eligiendo `n` por *fold* con `ajustar_b2` — descartado como predictor único):** Ajusta una recta $a\cdot\text{MD} + b$ a la suma `TVT + Z` en los últimos `n` pies conocidos antes del PS para medir la inclinación de las capas y proyectarla hacia adelante.
    * *Sensibilidad de `n`:* En 4 de los 5 grupos `ajustar_b2` elige `n = 800` y en uno elige `n = 400`. El óptimo cae alrededor de `600–800` pies porque coincide con el tramo donde el pozo ya viene acostado en horizontal antes del PS (mediana de **829 pies**); con ventanas chicas (`50–200`) la pendiente tiene mucho ruido y con ventanas mayores a `850` pies invade la curva vertical de bajada del pozo, disparando el error.
    * *Por qué no basta por sí solo:* B2 corrige el defecto de B1 en el **96.1 % de los pozos** e incluso **vence a B0 en el 25.2 % de los pozos** (cuando la inclinación se mantiene constante todo el camino). Pero cuando las capas cambian de inclinación después del PS (por ejemplo, de inclinadas a planas) mientras el operador mantiene el pozo dentro de la capa, la recta rígida de B2 sigue de largo sin freno hasta equivocarse por más de 150 pies, inflando el RMSE global.

### Ruta de mejora (acumulada)

| Paso / Modelo | Qué cambia respecto al anterior | RMSE CV global (ft) | Media ± Std *folds* (ft) | Resultado |
| :--- | :--- | :---: | :---: | :--- |
| `B0` (`b0_persistencia`) | Punto de partida: mantener `TVT = TVT_PS`. | **15.910** | 15.89 ± 1.00 | **Línea base a vencer** |
| `B1` (`b1_capas_planas`) | Restar cambios de profundidad `ΔZ` asumiendo capas planas. | 107.495 | 107.41 ± 3.62 | No funcionó (ignora inclinación de capas) |
| `B2-fijo` (`b2_buzamiento`, `n=200`) | Proyectar recta de inclinación local antes del PS con ventana fija. | 43.502 | 43.22 ± 5.86 | Mejora a B1, pero diverge frente a B0 |
| `B2-opt` (`b2_buzamiento` + `ajustar_b2`) | Elegir `n ∈ {50..800}` dentro de cada *fold* de entrenamiento. | 41.178 | 40.88 ± 5.85 | No supera a B0 solo; útil como atributo |

* **Siguiente paso hacia [`libretas/03-modelos.ipynb`](libretas/03-modelos.ipynb):** Entrenar modelos supervisados evaluados con `cv_por_pozo` que predigan el cambio relativo $\Delta\text{TVT} = \text{TVT} - \text{TVT}_{\text{PS}}$ (tomando **B0** como base) y reciban la tendencia de **B2** (`tend_b2`) como una variable más junto con la trayectoria, los rayos gamma (`GR`) y los pozos vecinos, para aprovechar esa señal geométrica de forma amortiguada sin irse de largo.

</details>

---

<details>
<summary><strong>5. El modelo final</strong></summary>

</details>

---

<details>
<summary><strong>6. El resultado</strong></summary>

</details>

---

<details>
<summary><strong>7. Qué harían con más tiempo</strong></summary>

</details>

---

<details>
<summary><strong>8. Equipo y uso de IA</strong></summary>

</details>

---

<details>
<summary><strong>9. Cómo reproducirlo</strong></summary>

## Estructura

```
proyecto/
├── README.md            # el reporte del proyecto (ver abajo)
├── requirements.txt       # dependencias
├── datos/descargar.py   # descarga los datos con la API de Kaggle
├── libretas/
│   ├── 01-exploracion.ipynb
│   ├── 02-validacion-y-linea-base.ipynb
│   ├── 03-modelos.ipynb
│   └── 04-envio-final.ipynb
├── src/                 # funciones reutilizables (atributos, validación, modelos)
├── experimentos.csv     # bitácora: un renglón por experimento
└── leaderboard/         # capturas de la tabla y de envíos
```

## Requisitos

- Python 3.14 (el entorno del proyecto se creó con esta versión)
- Git
- Una cuenta de Kaggle

## Instalación

1. Clona el repositorio y entra a la carpeta:

   ```bash
   git clone <URL-del-repositorio>
   cd recon-patrones-26-2-proyecto
   ```

2. Crea y activa un entorno virtual:

   ```bash
   python -m venv .venv
   ```

   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - Windows (Git Bash): `source .venv/Scripts/activate`
   - macOS / Linux: `source .venv/bin/activate`

3. Instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

## Credenciales de Kaggle

Los datos se descargan con `kagglehub`, que necesita credenciales.

1. Entra a la [página de la competencia](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction) y acepta las reglas (*Join Competition*). Sin esto la descarga falla con error 403.
2. En Kaggle ve a *Settings → API* y genera un token.
3. Copia la plantilla y llénala:

   ```bash
   cp .env.example .env      # en PowerShell: Copy-Item .env.example .env
   ```

## Descarga de datos (manual)

La libreta descarga los datos automáticamente la primera vez. Para hacerlo antes:

```bash
python datos/descargar.py
```

Los archivos quedan en la caché de `kagglehub` (`~/.cache/kagglehub`), fuera del repositorio. El script imprime la ruta.

## Ejecutar las libretas

### Desde un IDE

**VS Code**
1. Instala las extensiones *Python* y *Jupyter*.
2. Abre la carpeta del proyecto y luego `libretas/01-exploracion.ipynb`.
3. Arriba a la derecha pulsa *Select Kernel → Python Environments* y elige `.venv`.
4. Pulsa *Run All* o ejecuta celda por celda con `Shift+Enter`.

**PyCharm**
1. Abre la carpeta y configura el intérprete: *Settings → Python Interpreter → Add → Existing* y elige `.venv`.
2. Abre la libreta y ejecuta las celdas.

### Desde el navegador

Con el entorno activado, instala JupyterLab (no está en `requirements.txt`) y ábrelo desde la raíz del proyecto:

```bash
pip install jupyterlab
jupyter lab
```

Se abrirá el navegador (o copia la URL con el token que aparece en la terminal). Abre `libretas/01-exploracion.ipynb`. Si te pide kernel, elige *Python 3*.

> Tip: si `.venv` no aparece como kernel, regístralo con
> `python -m ipykernel install --user --name recon-patrones`.

## Problemas comunes

- **403 / Forbidden al descargar**: no aceptaste las reglas de la competencia, o el usuario/token en `.env` son incorrectos.
- **`ModuleNotFoundError`**: el kernel no es el de `.venv`; selecciónalo de nuevo.
- **Credenciales no encontradas**: verifica que `.env` exista en la raíz del proyecto y tenga ambos valores.
</details>