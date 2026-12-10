# Proyecto final Reconocimiento de Patrones 2026-2

Predicción de `TVT` (profundidad vertical verdadera) en pozos horizontales, usando los datos de la competencia de Kaggle [ROGII: Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction).

---

<details>
<summary><strong>1. El problema</strong></summary>

## 1. El problema

### ¿Qué se predice?

Se predice el **TVT** (_True Vertical Thickness_), medido en pies, para cada pie de la parte horizontal de un pozo. El TVT indica **en qué posición dentro de las capas de roca está la barrena en cada momento**. Para saberlo se usa como mapa un pozo vertical de referencia (_typewell_): cada profundidad de ese pozo vertical corresponde a un valor de TVT.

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
  - `TVT_input`: el TVT conocido hasta el _Prediction Start_; después viene vacío (`NaN`).
  - `TVT`: la respuesta real que hay que predecir (**solo en entrenamiento**).
- **Pozo de referencia o _typewell_** (`{WELLNAME}__typewell.csv`): pozo vertical cercano que sirve como mapa de las capas, con:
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

La competencia evalúa con el **RMSE** (_root mean squared error_, raíz del error cuadrático medio):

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

- **Diferencias entre entrenamiento y prueba:**
  - Los **3 pozos en `test/` local** (`000d7d20`, `00bbac68`, `00e12e8b`) son copias tomadas del propio `train/` para verificar el formato de envío; los ~200 pozos reales de prueba están ocultos en Kaggle. Por eso no se usa `test/` local para validar ni sacar estadísticas.
  - Las 6 cimas de formaciones (`ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA`) y la columna `Geology` del `typewell` **no existen en prueba**, así que no pueden usarse como variables de entrada.
  - Las coordenadas (`MD`, `X`, `Y`, `Z`) y el `typewell` (`TVT`, `GR`) están **100 % completos** (0 % faltantes).

- **Estructura por grupos, secuencia y desbalance en el RMSE:**
  - Hay **773 pozos** en entrenamiento (5,092,255 filas en total). En el 100 % de los pozos, `MD` avanza exactamente de **1 en 1 pie**, el corte _Prediction Start_ (PS) es limpio (todo conocido primero, todo vacío después) y `TVT_input` coincide exactamente con `TVT` antes de PS.
  - Aunque el tramo conocido es parecido entre pozos (mediana ~1,703 pies), la zona a predecir va de **407 a 10,052 pies** (~25× de diferencia). Como el RMSE promedia sobre puntos y no sobre pozos, **el 10 % de pozos más largos concentra el 14.9 % de todos los puntos a predecir**.
  - _Decisión:_ validar siempre **separando por pozo completo** (nunca mezclando filas de un mismo pozo) y calcular el RMSE concatenando todos los puntos de evaluación, igual que Kaggle.

- **Valores faltantes en `GR`:**
  - Falta el **29.6 %** de `GR` en entrenamiento (23.6 % antes de PS y 31.5 % después de PS), y **188 pozos (24.3 %)** tienen más del 50 % vacío en la zona de evaluación (aunque ninguno está 100 % vacío).
  - Sin embargo, al revisar la duración de cada hueco consecutivo, el **61.6 % mide solo 1 pie** y el **95.7 % mide 5 pies o menos** (81.1 % de todos los `NaN`). Es decir, en su gran mayoría son pausas cortas entre lecturas y no fallas prolongadas.
  - _Decisión:_ interpolar `GR` únicamente en huecos cortos, añadir una columna indicadora (`GR_isna`) y no depender solo de `GR`, combinándolo con geometría y pozos vecinos.

- **Distribuciones y referencia geométrica:**
  - `GR` no tiene valores negativos y casi no presenta valores extremos (99 % debajo de 155 API en pozos horizontales; solo 11 filas > 300 API en 3.58 millones de lecturas).
  - Comparando dos predicciones triviales en toda la zona de evaluación: asumir capas planas siguiendo la profundidad (`TVT_PS - ΔZ`) da un RMSE global de **107.49 pies**, mientras que mantener **`TVT` constante** igual al último valor conocido en PS logra **15.91 pies** (el rango mediano de `TVT` en ~4,840 pies de recorrido es de apenas 26.4 pies, porque el perforador intenta seguir la misma capa inclinada).
  - _Decisión:_ predecir el cambio relativo ($\Delta\text{TVT} = \text{TVT} - \text{TVT}_{\text{PS}}$) y tomar **15.91 pies** como piso mínimo de referencia.

- **Estructura espacial y dirección de perforación (azimut):**
  - El **90 % de los pozos** están perforados en dos direcciones opuestas: **Noroeste** (51.4 %, pendiente aparente media de **+3.54 pies / 100 pies**) y **Sureste** (38.6 %, pendiente media de **-3.26 pies / 100 pies**), con marcada coherencia geográfica en el mapa `(X, Y)`.
  - _Decisión:_ incluir atributos de dirección (`dX`, `dY`, `dZ`, azimut) e inclinación de **pozos vecinos** (_offset wells_), calculada siempre solo con los pozos de entrenamiento de cada _fold_ (_out-of-fold_) para evitar fugas.

- **Correspondencia con el _typewell_:**
  - Antes de PS, el `GR` horizontal correlaciona bien con el `GR` del `typewell` (mediana de **0.81**), pero con desfases de calibración entre pozos (diferencia media de hasta ±15 API).
  - _Decisión:_ normalizar/calibrar `GR` por pozo usando la zona conocida antes de PS y aprovechar tanto la correlación con el `typewell` como con el propio tramo previo a PS.

### Resumen: hallazgos y decisiones

| Hallazgo en la exploración                                                                    | Decisión para validación, línea base o atributos                                              |
| :-------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------- |
| `test/` local son 3 pozos repetidos de `train/`; `Geology` y `ANCC..BUDA` no están en prueba. | No validar con `test/` local ni usar `Geology` o las cimas como entradas.                     |
| Pozos independientes, paso exacto de 1 pie y corte PS 100 % limpio.                           | Validación cruzada **agrupada por pozo** evaluada solo en `TVT_input.isna()`.                 |
| El 10 % de pozos más largos aporta 14.9 % del peso en el RMSE.                                | Medir RMSE concatenando todos los puntos de evaluación y monitorear también el RMSE por pozo. |
| 95.7 % de los huecos de `GR` miden ≤ 5 pies, pero 24.3 % de pozos tienen > 50 % faltante.     | Interpolar huecos cortos de `GR`, conservar bandera `GR_isna` y combinar con geometría.       |
| `TVT` constante = 15.91 ft de RMSE vs capas planas = 107.49 ft.                               | Predecir $\Delta\text{TVT}$ respecto a `TVT_PS` y usar 15.91 ft como referencia mínima.       |
| 90 % de pozos van al NW (+3.5 ft/100 ft) o SE (-3.3 ft/100 ft) con coherencia espacial.       | Usar trayectoria/azimut y pendiente de pozos vecinos calculada _out-of-fold_.                 |
| Correlación mediana de 0.81 entre `GR` horizontal y `typewell`, con sesgos de hasta ±15 API.  | Calibrar/normalizar `GR` por pozo usando la sección conocida antes de PS.                     |

</details>

---

<details>
<summary><strong>3. La validación</strong></summary>

## 3. La validación

La implementación reutilizable vive en [`src/validacion.py`](src/validacion.py) y las pruebas empíricas están en [`libretas/02-validacion-y-linea-base.ipynb`](libretas/02-validacion-y-linea-base.ipynb).

- **Cómo separamos los datos (`cv_por_pozo`):**
  - Usamos **validación cruzada agrupada por pozo** (_Group K-Fold_, `GroupKFold` de `scikit-learn` con $K = 5$).
  - Los 773 pozos completos de `train/` se reparten de forma determinista en 5 grupos parejos (3 de 155 pozos y 2 de 154 pozos; ~745k–778k renglones a evaluar y ~73 % de zona de evaluación en cada grupo).
  - En cada vuelta, 4 grupos (~618 pozos) sirven para entrenar o elegir hiperparámetros (`ajustar(entrenamiento)`) y el grupo restante (~155 pozos) se evalúa como validación. Al terminar, **cada pozo se califica exactamente una vez y nunca aparece en entrenamiento y validación al mismo tiempo**.

- **Por qué esta partición imita a la competencia y evita fugas:**
  - **Pozos nuevos completos:** En Kaggle la evaluación ocurre sobre ~200 pozos ocultos nunca vistos. Si partiéramos por renglones al azar, pies vecinos del mismo pozo caerían en ambos lados; como `MD` avanza de 1 en 1 pie, el cambio medio entre dos pies seguidos es de apenas **0.017 pies** (un RMSE artificial de **0.040 pies** copiando al vecino, ~400 veces menor que en un pozo nuevo), por lo que el modelo memorizaría pozos en vez de generalizar.
  - **Misma zona y ponderación del RMSE:** Solo calificamos en los renglones vacíos de `TVT_input` (`zona_eval`, en promedio el **73.3 %** de cada pozo) y calculamos el RMSE global **juntando los 3,783,989 errores** de los 5 grupos (ponderando por `n_eval`, no promediando los 5 RMSEs), igual que hace Kaggle, donde los pozos largos pesan más. Los RMSE individuales de cada grupo se conservan aparte para reportar la dispersión.
  - **Elección de hiperparámetros dentro de cada grupo:** Cualquier parámetro compartido entre pozos se escoge usando únicamente los pozos de entrenamiento de esa vuelta. Por ejemplo, en `ajustar_b2`, elegir la ventana `n` mirando los 773 pozos juntos aparentaría **38.89 pies**, mientras que al elegirla limpiamente dentro de cada _fold_ el RMSE real fuera de muestra es **41.18 pies**.

### Validación local vs _leaderboard_ público

| Envío / Modelo                                                                     | RMSE validación (`cv_por_pozo`, ft) | Dispersión entre _folds_ (Media ± Std, ft) | _Leaderboard_ público (ft) | _Leaderboard_ privado (ft) |
| :--------------------------------------------------------------------------------- | :---------------------------------: | :----------------------------------------: | :------------------------: | :------------------------: |
| `B0`: Persistencia (`TVT = TVT_PS`)                                                |               15.910                |                15.89 ± 1.00                |           15.883           |           14.488           |
| `M15`: `RandomForestRegressor` + `atributos_typewell`                              |               14.278                |                14.27 ± 0.85                |           14.144           |           13.791           |
| `M22`: `RandomForestRegressor` + `atributos_typewell` + `MapaVecinos` + HMM guiado |                9.491                |                9.48 ± 0.59                 |           9.949            |           8.207            |

- **¿Se parecen?** El orden de los tres envíos es el mismo en validación, _leaderboard_ público y privado, y la mejora tiene un tamaño parecido: de `B0` a `M22` el RMSE baja 6.4 ft en validación, 5.9 ft en el público y 6.3 ft en el privado. En `B0` y `M15` el público queda a unos 0.2 ft de la validación. En `M22` queda 0.46 ft por encima.
- **Qué creemos que pasa (no lo comprobamos):**
  - El RMSE pesa por renglón, así que unos pocos pozos largos del subconjunto público pueden mover mucho la cifra.
  - El conjunto oculto puede tener otra mezcla de pozos que `train/`.
  - El privado sale más bajo que el público en los tres envíos (entre 1.4 y 1.7 ft). Es otro subconjunto de los ~200 pozos y parece más fácil para todos los modelos.
- **Cómo se eligió el modelo:** `M15` y `M22` se escogieron por su RMSE de validación, no mirando el _leaderboard_. Los tres envíos se hicieron después del cierre de la competencia (aparecen como _Succeeded (after deadline)_).

</details>

---

<details>
<summary><strong>4. La línea base y la ruta de mejora</strong></summary>

## 4. La línea base y la ruta de mejora

Los experimentos detallados y gráficas de error de las líneas base se encuentran en [`libretas/02-validacion-y-linea-base.ipynb`](libretas/02-validacion-y-linea-base.ipynb). Antes de entrenar algoritmos de Machine Learning, probamos tres reglas geométricas simples usando solo variables permitidas en prueba (`MD`, `Z` y `TVT_input` antes del PS):

- **La línea base oficial — `B0: Persistencia` (`15.910` pies de RMSE CV):**
  - Repite el último `TVT` conocido en el punto PS para todo el resto del pozo ($\widehat{\text{TVT}} = \text{TVT}_{\text{PS}}$).
  - Funciona bien porque en la operación real quien perfora va corrigiendo el rumbo para mantenerse dentro de la misma capa objetivo. **15.910 pies queda fijado como el umbral mínimo a superar** por cualquier modelo posterior.

- **Lo que probamos y NO funcionó como modelo único:**
  - **`B1: Capas planas` (`107.495` pies — descartado):** Supone que las capas de roca son completamente horizontales ($\widehat{\text{TVT}} = \text{TVT}_{\text{PS}} - (Z - Z_{\text{PS}})$). Primero comprobamos en los datos que el signo `TVT + Z` es correcto (`corr(ΔTVT, ΔZ)` tiene mediana de **-0.984** antes del PS, ya que `Z` es negativa bajo el mar y `TVT` es positiva hacia abajo). Sin embargo, B1 falla porque las capas reales están inclinadas (~3.5 pies cada 100 pies): para seguir dentro de la misma capa durante 5,000 pies, el pozo sube o baja más de 100 pies en `Z`, y B1 cree por error que se salió 100 pies de su capa.
  - **`B2: Buzamiento lineal` (`43.502` pies con `n=200` fijo; `41.178` pies eligiendo `n` por _fold_ con `ajustar_b2` — descartado como predictor único):** Ajusta una recta $a\cdot\text{MD} + b$ a la suma `TVT + Z` en los últimos `n` pies conocidos antes del PS para medir la inclinación de las capas y proyectarla hacia adelante.
    - _Sensibilidad de `n`:_ En 4 de los 5 grupos `ajustar_b2` elige `n = 800` y en uno elige `n = 400`. El óptimo cae alrededor de `600–800` pies porque coincide con el tramo donde el pozo ya viene acostado en horizontal antes del PS (mediana de **829 pies**); con ventanas chicas (`50–200`) la pendiente tiene mucho ruido y con ventanas mayores a `850` pies invade la curva vertical de bajada del pozo, disparando el error.
    - _Por qué no basta por sí solo:_ B2 corrige el defecto de B1 en el **96.1 % de los pozos** e incluso **vence a B0 en el 25.2 % de los pozos** (cuando la inclinación se mantiene constante todo el camino). Pero cuando las capas cambian de inclinación después del PS (por ejemplo, de inclinadas a planas) mientras el operador mantiene el pozo dentro de la capa, la recta rígida de B2 sigue de largo sin freno hasta equivocarse por más de 150 pies, inflando el RMSE global.

### Ruta de mejora (acumulada)

| Paso / Modelo                                                 | Qué cambia respecto al anterior                                            |   RMSE CV global (ft)    | Media ± Std _folds_ (ft) | Resultado                                     |
| :------------------------------------------------------------ | :------------------------------------------------------------------------- | :----------------------: | :----------------------: | :-------------------------------------------- |
| `B0` (`b0_persistencia`)                                      | Punto de partida: mantener `TVT = TVT_PS`.                                 |        **15.910**        |       15.89 ± 1.00       | **Línea base a vencer**                       |
| `B1` (`b1_capas_planas`)                                      | Restar cambios de profundidad `ΔZ` asumiendo capas planas.                 |         107.495          |      107.41 ± 3.62       | No funcionó (ignora inclinación de capas)     |
| `B2-fijo` (`b2_buzamiento`, `n=200`)                          | Proyectar recta de inclinación local antes del PS con ventana fija.        |          43.502          |       43.22 ± 5.86       | Mejora a B1, pero diverge frente a B0         |
| `B2-opt` (`b2_buzamiento` + `ajustar_b2`)                     | Elegir `n ∈ {50..800}` dentro de cada _fold_ de entrenamiento.             |          41.178          |       40.88 ± 5.85       | No supera a B0 solo; útil como atributo       |
| `M01` (`LinearRegression`)                                    | Predecir $\Delta\text{TVT}$ con `atributos_basicos`.                       |          15.061          |                          | Mejora pequeña sobre B0                       |
| `M03` / `M04` (+ `GR`)                                        | Añadir `atributos_gr`.                                                     |     15.078 / 15.078      |                          | **No ayudó** (un poco peor que `M01`)         |
| `M05` / `M06` (+ _typewell_)                                  | Calibrar `GR` contra el _typewell_ con un HMM (`atributos_typewell`).      |     14.467 / 14.466      |                          | Mejora clara                                  |
| `M07` (Ridge + multiescala)                                   | Pendientes previas al PS en varias ventanas.                               |          14.414          |                          | Mejora pequeña                                |
| `M08` (HGB + multiescala)                                     | Mismos atributos con `HistGradientBoostingRegressor`.                      |          14.884          |                          | **Peor** que HGB + _typewell_ (`M12`, 14.477) |
| `M09` / `M10` (búsqueda en lineales)                          | `GridSearchCV` / `RandomizedSearchCV` por pozo.                            |          15.061          |                          | **Sin efecto**                                |
| `M11` → `M13` (RF + _typewell_, con grid)                     | `GridSearchCV` sobre `n_estimators`, `max_depth` y `min_samples_leaf`.     |     15.531 → 15.450      |                          | La búsqueda ayuda poco                        |
| `M12` / `M14` / `M16` (HGB + _typewell_; base, grid y random) | Búsqueda de hiperparámetros.                                               | 14.477 / 14.440 / 14.500 |                          | La búsqueda casi no ayuda                     |
| `M15` (RF + _typewell_ + `RandomizedSearchCV`)                | Árboles más profundos, `max_features` y `min_samples_leaf` buscados.       |          14.278          |       14.27 ± 0.85       | Mejor modelo sin vecinos                      |
| `M17`–`M21` (+ `MapaVecinos` y HMM guiado)                    | Superficie de pozos vecinos calculada _out-of-fold_ y HMM guiado por ella. |      11.165 → 9.818      |                          | Mayor salto de toda la ruta                   |
| **`M22`** (RF + _typewell_ + `MapaVecinos` + HMM guiado)      | Mismo RF con los atributos de vecinos.                                     |        **9.491**         |       9.48 ± 0.59        | **Modelo final**                              |

La bitácora completa (hiperparámetros, semilla, tiempos y RMSE por _fold_ de cada experimento) está en `experimentos.csv` y `experimentos_meta.csv`.

- **Siguiente paso hacia [`libretas/03-modelos.ipynb`](libretas/03-modelos.ipynb):** Entrenar modelos supervisados evaluados con `cv_por_pozo` que predigan el cambio relativo $\Delta\text{TVT} = \text{TVT} - \text{TVT}_{\text{PS}}$ (tomando **B0** como base) y reciban la tendencia de **B2** (`tend_b2`) como una variable más junto con la trayectoria, los rayos gamma (`GR`) y los pozos vecinos, para aprovechar esa señal geométrica de forma amortiguada sin irse de largo.

### Qué no funcionó

Además de `B1` y `B2` que fueron descartadas, en las secciones de preprocesamiento, atributos y modelos probamos varias ideas que llegamos a considerar como buenas pero no mejoraron la validación cruzada (`cv_por_pozo`):

- **Agregar `GR` crudo puntual sin el _typewell_ (`M03` y `M04`: `15.078` ft vs `15.061` ft en `M01`/`M02`):**
  - _Por qué se consideró:_ los rayos gamma (`GR`) son la señal directa de la roca que atraviesa el taladro, así que nos pareció lógico incluirlos desde el inicio (junto con `GR_isna` y `GR_hueco_largo`) en los modelos lineales.
  - _Por qué no funcionó:_ un valor de `GR` por si solo, en un solo pie casi no tiene relación lineal con $\Delta\text{TVT}$ (`0.02`), porque muchas capas distintas tienen valores de API muy parecidos y cada pozo tiene errores de calibración propios (±15 API). El `GR` solo aportó mejora cuando lo calibramos antes del PS y lo comparamos contra el _typewell_ (`M05`/`M06`: `14.466` ft).

- **Ajustar hiperparámetros en modelos lineales con `atributos_basicos` (`M09` y `M10`: `15.061` ft):**
  - _Por qué se consideró:_ verificar si buscar mejores valores de `alpha`, `fit_intercept` o `positive` con `GridSearchCV` y `RandomizedSearchCV` podía sacar más provecho de los modelos lineales antes de agregar más atributos.
  - _Por qué no funcionó:_ el RMSE quedó prácticamente idéntico al de los modelos base (`15.061` ft). El problema no era el ajuste de hiperparámetros, sino que la trayectoria de un solo pozo no contiene suficiente información para saber cómo cambian las capas después del PS.

- **Pendientes pre-PS en múltiples ventanas con extrapolaciones y en árboles (`M08`: `14.884` ft vs `14.477` ft en `M12`):**
  - _Por qué se consideró:_ en la libreta 2 vimos que antes del PS hay una mediana de 829 pies horizontales y que medir la pendiente con una sola ventana corta (`n=200`) metía ruido. Probar varias ventanas (`100`, `200`, `400`, `700` pies) y su diferencia (curvatura) buscaba avisarle al modelo si las capas ya venían doblándose o aplanándose.
  - _Por qué no funcionó:_ al incluir 4 ventanas con proyecciones multiplicadas por `dMD`, ambos modelos empeoraron (`Ridge` subió a `14.610` ft y `HGB` a `14.732` ft) porque proyectar una pendiente corta y ruidosa a miles de pies genera errores muy grandes. Incluso usando solo el par compacto `(100, 700)` (el cual sí ayudó un poco a `Ridge` (`M07`: `14.414` ft)), `HistGradientBoosting` empeoró (`M08`: `14.884` ft) porque los árboles se sobreajustaron a valores constantes por pozo en vez de generalizar a pozos nuevos.

- **Quitar del entrenamiento los pozos con muchos huecos largos de `GR`:**
  - _Por qué se consideró:_ como tras interpolar huecos cortos aún queda un 18.5 % de los `NaN` originales, probamos filtrar únicamente en entrenamiento los pozos con `> 10 %` o `> 20 %` de huecos largos (manteniendo siempre el 100 % de los pozos en validación) para evitar entrenar con señal incompleta.
  - _Por qué no funcionó:_ eliminar los 171 pozos con `> 10 %` de huecos largos empeoró el RMSE de `Ridge` de `14.466` a `14.534` ft (y quitar los 52 con `> 20 %` casi no movió el error: `14.465` ft). Aunque a un pozo le falte `GR` en algunos tramos, su geometría y el resto de sus lecturas siguen siendo muy útiles, y además el modelo ocupa ver ejemplos de huecos largos para que aprenda a adaptarse y apoyarse en la trayectoria y los vecinos cuando falte esa señal.

- **`RandomForest` sin limitar atributos por división (`M11`: `15.531` ft, `M13`: `15.450` ft) y `RandomizedSearchCV` en `HGB` (`M16`: `14.500` ft):**
  - _Por qué se consideró:_ pasar a ensambles de árboles para capturar relaciones no lineales entre geometría y _typewell_, y afinar sus hiperparámetros con búsqueda anidada por _fold_.
  - _Por qué no funcionó:_ en `M11` y `M13`, al dejar que cada árbol viera todas las columnas (`max_features=1.0`) y usar hojas pequeñas (`min_samples_leaf` de 20–50), los árboles se sobreajustaban a pozos de entrenamiento y quedaban casi 1 pie peor que `Ridge` (`14.466` ft); el `RandomForest` solo funcionó bien cuando `M15` redujo `max_features=0.3` y subió `min_samples_leaf=100` (`14.278` ft). En `HGB`, la búsqueda aleatoria de `M16` (`14.500` ft) quedó ligeramente peor que la configuración simple `M12` (`14.477` ft) y `M14` (`14.440` ft), mostrando que con 10 intentos y `paso=20` el ajuste no aportaba ganancia real.

- **Promediar pozos vecinos sin apagar su peso cuando terminan antes (diseño inicial de MapaVecinos):**
  - _Por qué se consideró:_ parecía suficiente promediar las curvas de los pozos vecinos más cercanos con un peso simple según la distancia.
  - _Por qué no funcionó:_ cuando un pozo vecino era más corto que el pozo a predecir, su último punto seguía pesando demasiado en el resto del recorrido e introducía errores grandes. Por eso en la versión final (M17–M22) hicimos que el peso de cada vecino decaiga rápido al alejarse y se apoye en la inclinación local donde no hay vecinos cerca.

- **Alineamiento rígido con Viterbi y pasos muy grandes en el HMM del _typewell_:**
  - _Por qué se consideró:_ al empezar a comparar el `GR` del pozo contra el _typewell_ a lo largo de todo el recorrido, lo más directo era buscar la ruta más probable con Viterbi y darle margen para subir o bajar varios pies cada 20 pies avanzados (`sigma_salto` de `1.0–1.5` ft).
  - _Por qué no funcionó:_ con tanto margen, el modelo saltaba hacia capas equivocadas que tenían un `GR` parecido (llegando a `19.497` ft de error en pruebas, peor que `B0`), y además elegir una sola ruta rígida castiga muy fuerte el RMSE cuando hay dos capas posibles. Al cambiar a un suavizado que promedia las opciones probables (HMM _Forward-Backward_), limitar el paso al ritmo real de cambio de los pozos (`0.35` ft cada 20 ft) y calcularlo con `np.convolve`, el cálculo bajó de ~80 s a ~3.6 s y la señal sola bajó a `15.531` ft.

- **Calibrar el `GR` solo con los puntos cercanos al PS o ajustando también la escala:**
  - _Por qué se consideró:_ como el pozo antes del PS pasa por zonas más someras y la zona a predecir se mantiene cerca del PS, parecía buena idea calibrar el `GR` usando únicamente los puntos cercanos a `TVT_PS` (y ajustar tanto el promedio como la dispersión).
  - _Por qué no funcionó:_ al usar menos puntos para calcular la calibración, el ajuste quedaba más ruidoso y el error subía un poco (`16.02–16.03` ft) frente a simplemente restar la diferencia promedio de todo el tramo conocido antes del PS (`15.98` ft).

- **Meter todos los atributos derivados del _typewell_ a la vez (14 columnas en lugar de 10):**
  - _Por qué se consideró:_ al principio incluimos varias medidas extra sobre el _typewell_ (pendientes locales del `GR` en dos escalas, asimetría arriba/abajo y `GR` calibrado aparte) pensando que más detalle ayudaría a los árboles a ubicar mejor la capa.
  - _Por qué no funcionó:_ esas columnas repetían información que ya estaba en las demás y agregaban ruido. Al quitar esas 4 columnas y quedarnos con el conjunto compacto de 10 atributos, `HistGradientBoosting` mejoró de `14.470` a `14.408` ft en pruebas.

- **Dejar encendido el `early_stopping` por defecto en `HistGradientBoostingRegressor`:**
  - _Por qué se consideró:_ es el comportamiento que trae `scikit-learn` por defecto cuando hay más de 10,000 filas y normalmente sirve para detener el entrenamiento antes y evitar sobreajuste.
  - _Por qué no funcionó:_ `scikit-learn` aparta un 10 % de las filas al azar sin separar por pozo, así que mezclaba pies del mismo pozo entre entrenamiento y validación interna y hacía que el número de iteraciones (`max_iter`) casi no tuviera efecto en la búsqueda de hiperparámetros. Por eso lo desactivamos (`early_stopping=False`) para que el entrenamiento fuera limpio y comparable.

</details>

---

<details>
<summary><strong>5. El modelo final</strong></summary>

## 5. El modelo final

El modelo final es **`M22`**: `RandomForestRegressor` sobre `atributos_typewell`, los 8 atributos de `MapaVecinos` y 4 atributos del HMM guiado por vecinos (código en [`src/vecinos.py`](src/vecinos.py), envío en [`libretas/04-envio-final.ipynb`](libretas/04-envio-final.ipynb)). Predice $\Delta\text{TVT}$ con `paso=10` (un renglón de cada 10 por pozo al entrenar).

- **Hiperparámetros:** `n_estimators=200`, `max_depth=16`, `min_samples_leaf=100`, `max_features=0.3`, `n_jobs=-1`, `random_state=0`.
- **Cómo se eligieron:** se tomaron de la combinación ganadora en 4 de los 5 folds de la búsqueda aleatoria por pozo de M15 (RandomizedSearchCV). No se volvió a hacer la búsqueda completa ya que en M15 tardó alrededor de 72 minutos y volver a hacerla con MapaVecinos y el HMM guiado habría tardado varias horas. Además, esa configuración ya había demostrado ser muy estable y efectiva en árboles (max_features=0.3 da diversidad entre árboles y min_samples_leaf=100 evita memorizar pozos individuales).
- **Sin fuga:** `MapaVecinos` se ajusta solo con los pozos de entrenamiento de cada _fold_ y, al construir los atributos de entrenamiento, excluye al propio pozo (_leave-one-well-out_).
- **Cuánto tarda:** entrenar sobre los 773 pozos toma unos **138 s** (libreta 4); la validación cruzada completa de `M22`, unos **18 min** (1,080 s en `experimentos_meta.csv`). Como referencia, la libreta 3 completa tarda unas 3 horas, casi todo en las búsquedas de hiperparámetros del RF.

</details>

---

<details>
<summary><strong>6. El resultado</strong></summary>

## 6. El resultado

| Envío     | Modelo                                                        | Público (ft) | Privado (ft) |
| :-------- | :------------------------------------------------------------ | :----------: | :----------: |
| 1         | `B0`: Persistencia                                            |    15.883    |    14.488    |
| 2         | `M15`: RF + `atributos_typewell`                              |    14.144    |    13.791    |
| 3 (final) | `M22`: RF + `atributos_typewell` + `MapaVecinos` + HMM guiado |  **9.949**   |  **8.207**   |

- **Lugar:** los envíos se hicieron después del cierre (_Succeeded (after deadline)_), así que no figuran en la tabla oficial. Con 8.207 en el privado, el lugar equivalente queda entre los puestos 211 (8.204) y 212 (8.208) de la tabla. _[POR CONFIRMAR: lugar exacto y número de equipos.]_
- **Capturas:** [envíos en Kaggle](leaderboard/envios_kaggle.png) y [tabla del _leaderboard_](leaderboard/tabla_leaderboard.png).

<p align="center">
  <img src="leaderboard/envios_kaggle.png" width="760" alt="Envíos a Kaggle con sus puntuaciones pública y privada"/>
</p>

</details>

---

<details>
<summary><strong>7. Qué harían con más tiempo</strong></summary>

## 7. Qué harían con más tiempo

- Buscar los hiperparámetros de `M22` con validación anidada por pozo, como se hizo con `M15`.
- Probar `HistGradientBoostingRegressor` y combinaciones de modelos sobre los atributos de vecinos.
- Ajustar los parámetros de `MapaVecinos` (`k_grad`, `sigma_sup`, `n_pozos_sup`).
- Revisar los pozos con más error y entender por qué el público de `M22` queda por encima de su validación.

</details>

---

<details>
<summary><strong>8. Equipo y uso de IA</strong></summary>

## 8. Equipo y uso de IA

Reparto según el historial de `git`:

| Integrante         | Qué hizo                                                                                                                                                                                            | Uso de IA                                                                                                |
| :----------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------- |
| Alejandro Barreras | Exploración completa de los datos y mejora de gráficas; preprocesamiento de rayos gamma; ingeniería de atributos con el pozo de referencia, pendientes en varias ventanas, pozos vecinos y fusión con HMM guiado (con sus experimentos en la libreta 3); módulo y libreta de envío final, envíos a Kaggle y redacción de la documentación. | Se usó Antigravity (con Gemini 4 Neon) para analizar los datos del problema y para ayuda para comprender los diferentes aspectos del problema, como herramienta de apoyo para el desarrollo del código, verificar que no hubiera fuga de información en validación cruzada u otros errores en general. |
| pablington612      | Validación, bitácora de experimentos, módulo de gráficas, experimentos de árbol y búsqueda de hiperparámetros.                                                                                      | _[POR CONFIRMAR]_                                                                                        |
| Oliver             | Modelado y ajuste de hiperparámetros (libreta 3), reproducibilidad de los experimentos, revisión y ejecución completa de la libreta 3 con medición de tiempos, y apoyo en la redacción del reporte. | Se uso para hacer agilizar debuging, optimizar la estetica, localizar pendientes y verificar resultados. |

</details>

---

<details>
<summary><strong>9. Cómo reproducirlo</strong></summary>

## 9. Cómo reproducirlo

```bash
git clone <URL-del-repositorio>
cd recon-patrones-26-2-proyecto
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyterlab nbconvert
cp .env.example .env               # llenar con el usuario y el token de Kaggle
python datos/descargar.py          # aceptar las reglas de la competencia
cd libretas
jupyter nbconvert --to notebook --execute --inplace 04-envio-final.ipynb
# resultado: submission.csv en la raíz del proyecto
```

- La libreta 4 entrena `M22` desde cero con los 773 pozos de `train/` y **no depende de la libreta 3**. Corre en unos minutos.
- En local usa los 3 pozos de ejemplo de `test/`; el envío real se genera corriendo la misma libreta en Kaggle sobre los ~200 pozos ocultos.
- Para rehacer toda la ruta de experimentos, ejecutar en orden las libretas 01 → 02 → 03 → 04. La 03 tarda unas 3 horas.
- Las semillas están fijas (`random_state=0` en los modelos y en `RandomizedSearchCV`) y `requirements.txt` fija las versiones.

## Estructura

```
proyecto/
├── README.md            # el reporte del proyecto
├── requirements.txt       # dependencias
├── datos/descargar.py   # descarga los datos con la API de Kaggle
├── libretas/
│   ├── 01-exploracion.ipynb
│   ├── 02-validacion-y-linea-base.ipynb
│   ├── 03-modelos.ipynb
│   └── 04-envio-final.ipynb
├── src/                 # funciones reutilizables (atributos, validación, modelos, vecinos)
├── docs/                # notas de flujo de entrenamiento y pendientes
├── experimentos.csv     # bitácora: un renglón por experimento
├── experimentos_meta.csv # bitácora: hiperparámetros, semilla, tiempos y RMSE por fold
└── leaderboard/         # capturas de la tabla y de envíos
```

## Requisitos

- Python 3.13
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

1. Entra a la [página de la competencia](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction) y acepta las reglas (_Join Competition_). Sin esto la descarga falla con error 403.
2. En Kaggle ve a _Settings → API_ y genera un token.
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

1. Instala las extensiones _Python_ y _Jupyter_.
2. Abre la carpeta del proyecto y luego `libretas/01-exploracion.ipynb`.
3. Arriba a la derecha pulsa _Select Kernel → Python Environments_ y elige `.venv`.
4. Pulsa _Run All_ o ejecuta celda por celda con `Shift+Enter`.

**PyCharm**

1. Abre la carpeta y configura el intérprete: _Settings → Python Interpreter → Add → Existing_ y elige `.venv`.
2. Abre la libreta y ejecuta las celdas.

### Desde el navegador

Con el entorno activado, instala JupyterLab (no está en `requirements.txt`) y ábrelo desde la raíz del proyecto:

```bash
pip install jupyterlab
jupyter lab
```

Se abrirá el navegador (o copia la URL con el token que aparece en la terminal). Abre `libretas/01-exploracion.ipynb`. Si te pide kernel, elige _Python 3_.

> Tip: si `.venv` no aparece como kernel, regístralo con
> `python -m ipykernel install --user --name recon-patrones`.

## Problemas comunes

- **403 / Forbidden al descargar**: no aceptaste las reglas de la competencia, o el usuario/token en `.env` son incorrectos.
- **`ModuleNotFoundError`**: el kernel no es el de `.venv`; selecciónalo de nuevo.
- **Credenciales no encontradas**: verifica que `.env` exista en la raíz del proyecto y tenga ambos valores.
</details>
