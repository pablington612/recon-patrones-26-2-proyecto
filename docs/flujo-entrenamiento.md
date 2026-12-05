# El flujo correcto: búsqueda dentro de cada fold (CV anidada)

Bloque en libreta:
```python
def ajustar_con_busqueda(entrenamiento):
    busq = grid_search_por_pozo(modelo, grid, entrenamiento, paso=10)  # solo pozos de este fold
    return ajustar_sklearn(busq.best_estimator_)(entrenamiento)        # reentrena y regresa predecir

rmse, folds = cv_por_pozo(pozos, ajustar_con_busqueda)  # RMSE honesto, comparable con B0–B2
```

Así funciona:

```python
cv_por_pozo  (5 folds externos, por pozo)
 └─ fold i: pozos de entrenamiento ──► grid_search_por_pozo (k folds internos, por pozo)
                                         └─ armar_xy ─► GroupKFold ─► mejores hiperparámetros
                                      ──► ajustar_sklearn(best_estimator_) ─► predecir
            pozos de validación ──────► rmse_global(predecir)   ← nunca vistos por la búsqueda
```

# Flujo de entrenamiento, paso a paso

**Idea clave:** hay dos preguntas distintas y no se responden con los mismos pozos.

- *¿Qué tan bueno es el modelo?* La responde `cv_por_pozo`.
- *¿Qué hiperparámetros uso?* La responde `searchcv` (`grid_search_por_pozo` o `random_search_por_pozo`).

Si los hiperparámetros se eligen viendo los pozos con los que luego se mide el modelo, el RMSE sale optimista (fuga). Por eso la búsqueda va **dentro** de cada fold (arriba).

## 1. Cargar los datos

```python
RAIZ = descargar()
pozos = {k: preprocesar_pozo(v) for k, v in cargar_pozos(RAIZ / "train").items()}
```

Cada pozo es un DataFrame aparte, porque todo el problema se trabaja pozo por pozo.

`preprocesar_pozo` (en `src/preprocesamiento.py`) quita las columnas exclusivas de entrenamiento, recorta picos extremos de `GR`, interpola huecos cortos y marca `GR_isna` y `GR_hueco_largo`. Los pozos de `test/` deben recibir el mismo preprocesamiento.

Además, `cargar_pozos` (`con_typewell=True` por defecto) adjunta automáticamente el `typewell` de cada pozo (`TVT` y `GR`) en `df.attrs["typewell"]`, y `preprocesar_pozo` también recorta su `GR` a `[0, 300]` API. Gracias a esto, tanto en validación como en `test/`, basta pasar el conjunto de atributos deseado en el parámetro `atributos` de `ajustar_sklearn`, `grid_search_por_pozo` o `random_search_por_pozo` (`atributos_basicos`, `atributos_gr`, `atributos_typewell` o `atributos_pre_ps_multiescala`).

## 2. Medir las líneas base

```python
cv_por_pozo(pozos, lambda tr: b0_persistencia)
cv_por_pozo(pozos, lambda tr: b1_capas_planas)
cv_por_pozo(pozos, ajustar_b2)
```

Cada línea base se registra en la bitácora (libreta 2, ids `B01`, `B02`…):

```python
rmse, folds = cv_por_pozo(pozos, lambda tr: b0_persistencia)
registrar('B0 persistencia', 2, rmse, folds, descripcion='Repite el último TVT conocido')
```

Es el número a vencer: la línea base oficial es **B0** (persistencia, 15.910 ft de RMSE CV; B2 tiene 41.178 ft y B1 107.495 ft). Cualquier modelo que no mejore a B0 no vale la pena.

## 3. Evaluar cada modelo candidato con CV anidada

Para cada candidato (Ridge, bosque aleatorio, etc.):

1. Define el modelo y su malla de hiperparámetros (o distribuciones, si la búsqueda es aleatoria).
2. Corre el bloque de CV anidada de arriba.
3. Registra el RMSE que regresa `cv_por_pozo` con `registrar(...)` (libreta 3, id `M01`, `M02`…; ver paso 4).

Ese RMSE es el único que sirve para **comparar** modelos, porque los pozos de validación nunca participaron en elegir los hiperparámetros.

Si el modelo es un `Pipeline` (p. ej. `StandardScaler` + `Ridge`), la malla necesita el prefijo del paso (`ridge__alpha`). Conviértela con `convertir_param_grid` (en `src/searchcv.py`):

```python
grid_ridge_pipe = convertir_param_grid(step='ridge', param_grid=GRID_RIDGE)
```

Para que no tarde demasiado: usa `paso` entre 5 y 20, `k` interno de 3 y, con `random_search_por_pozo`, un `n_iter` chico. El costo es `5 × k × combinaciones` entrenamientos.

## 4. Registrar en `experimentos.csv` y `experimentos_meta.csv`

`registrar` (en `src/bitacora.py`) escribe un renglón por experimento en dos archivos unidos por `id`. El tiempo lo mide quien llama:

```python
t0 = time.perf_counter()
rmse, folds = cv_por_pozo(pozos, ajustar_con_busqueda)
registrar('Ridge + GridSearch', 3, rmse, folds,
          descripcion='Ridge con búsqueda dentro de cada fold',
          hiperparametros={'grid': grid, 'paso_busqueda': 10},
          atributos='atributos_gr', paso=1, semilla=0,
          duracion_s=time.perf_counter() - t0,
          notas='')
```

| Archivo | Columnas |
| :--- | :--- |
| `experimentos.csv` (bitácora legible) | `id`, `fecha`, `libreta`, `nombre`, `descripcion`, `rmse_cv`, `rmse_folds_media`, `rmse_folds_std`, `rmse_publico`, `rmse_privado`, `notas` |
| `experimentos_meta.csv` (detalles técnicos) | `id`, `hiperparametros` (JSON), `atributos`, `paso`, `k`, `semilla`, `rmse_folds` (JSON), `duracion_s`, `commit` |

Reglas:

- La `id` lleva prefijo por libreta: `B01…` (libreta 2, líneas base) y `M01…` (libreta 3, modelos).
- Si ya existe un experimento con el mismo `nombre`, se sobrescribe y conserva su `id`; volver a correr una libreta no duplica renglones.
- Si `rmse_publico`, `rmse_privado` o `notas` vienen vacíos al sobrescribir, se conservan los valores anteriores.
- Los hiperparámetros se guardan como JSON; los arreglos y escalares de numpy se convierten con `_a_json`.
- `commit` es el HEAD al momento de registrar, no incluye cambios sin commit: conviene hacer commit antes de correr.

Anota en `notas` también lo que **no** funcionó; la rúbrica lo pide.

## 5. Elegir el modelo final

Se elige por el RMSE de la CV anidada. Nunca por el leaderboard.

## 6. Buscar los hiperparámetros finales con todos los pozos

```python
busq = grid_search_por_pozo(modelo, grid, pozos, paso=10)
busq.best_params_
```

Aquí no hay fuga porque este resultado no se usa para medir nada, solo para producir el modelo final. `busq.best_score_` **no** se reporta: es optimista, porque los hiperparámetros se eligieron con esos mismos pozos.

## 7. Entrenar el modelo final con todos los pozos

```python
predecir = ajustar_sklearn(busq.best_estimator_)(pozos)
```

`ajustar_sklearn` reentrena una copia limpia (`clone`) y regresa `predecir(df)`.

## 8. Predecir `test/` y armar `submission.csv`

```python
pozos_test = {k: preprocesar_pozo(v) for k, v in cargar_pozos(RAIZ / "test").items()}
sub = generar_envio(pozos_test, predecir,
                    ruta_salida=RUTA_SALIDA,
                    ruta_sample=RAIZ / "sample_submission.csv")
```

`generar_envio` (en `src/envio.py`) llama `predecir(df)` en cada pozo (una predicción por renglón de la zona de evaluación), arma el `id` como `{pozo}_{renglón}` con el índice original del CSV, lo alinea al orden de `sample_submission.csv` y valida el resultado con `validar_envio` (columnas `id` y `tvt`, sin `NaN`, sin duplicados). Este paso está en la libreta [04-envio-final.ipynb](../libretas/04-envio-final.ipynb), que corre local y en Kaggle.

## 9. Enviar y comparar

Sube el envío y anota el RMSE del leaderboard público junto al de la CV anidada. Guarda el RMSE público volviendo a llamar `registrar` con el mismo `nombre` y `rmse_publico=...` (o editando el CSV a mano). Esa comparación es la tabla de validación contra leaderboard del README. El leaderboard solo sirve para eso; no se usa para elegir modelo.

## ¿Qué número uso para qué?

| Número | Uso |
| :--- | :--- |
| RMSE de la CV anidada (`cv_por_pozo`) | Reportar y comparar modelos |
| `best_score_` de la búsqueda | Solo informativo (optimista) |
| RMSE del leaderboard | Solo para comparar con la validación |

## Resumen del flujo

```
cargar_pozos(train) ──► preprocesar_pozo
   │
   ├─► líneas base B0, B1, B2 ──► cv_por_pozo ──► RMSE a vencer ──► registrar ──► experimentos.csv + experimentos_meta.csv
   │
   ├─► por cada candidato: cv_por_pozo(búsqueda dentro de cada fold) ──► RMSE anidado ──► registrar ──► experimentos.csv + experimentos_meta.csv
   │
   ├─► elegir el mejor por RMSE anidado
   │
   ├─► grid/random_search_por_pozo(todos los pozos) ──► best_params_
   │
   ├─► ajustar_sklearn(best_estimator_)(todos los pozos) ──► predecir
   │
   └─► generar_envio(test preprocesado, predecir) ──► submission.csv ──► leaderboard (solo para comparar)
```

## TODO (solo para referencia futura)

Falta describir en este documento:

- [x] **Paso 8:** el código que arma `submission.csv` (`generar_envio` en `src/envio.py`).
- [x] **Paso 4:** las columnas exactas de `experimentos.csv` y `experimentos_meta.csv`.
- [ ] **Reproducibilidad:** fijar semillas (`random_state` en los modelos y en `random_search_por_pozo`). El tiempo ya se mide con `time.perf_counter()` y se guarda en `duracion_s`; la columna `semilla` existe, pero hay que llenarla.
- [x] **Atributos:** documentado en el paso 1 cómo `cargar_pozos` y `preprocesar_pozo` adjuntan el `typewell` para usar `atributos_typewell` y `atributos_pre_ps_multiescala` mediante el parámetro `atributos`.
- [ ] **Elección de `paso`, `k` y `n_iter`:** criterios para decidirlos, y si el modelo final debe entrenarse con `paso=1`.
- [ ] **Qué hacer si el RMSE anidado y el leaderboard no se parecen** (punto 3 del README).
- [x] **Inconsistencia B2/B0:** corregida en el paso 2; la línea base a vencer es B0.
- [x] **Preprocesamiento distinto entre libretas:** unificado; las libretas 01, 03 y 04 ya usan preprocesar_pozo (incluyendo recortar_gr), asegurando el mismo preprocesamiento en entrenamiento y prueba.
