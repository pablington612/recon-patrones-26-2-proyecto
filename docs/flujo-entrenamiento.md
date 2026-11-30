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
pozos = cargar_pozos(RAIZ / "train")
```

Cada pozo es un DataFrame aparte, porque todo el problema se trabaja pozo por pozo.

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

Es el número a vencer. Cualquier modelo que no mejore a B2 no vale la pena.

## 3. Evaluar cada modelo candidato con CV anidada

Para cada candidato (Ridge, bosque aleatorio, etc.):

1. Define el modelo y su malla de hiperparámetros (o distribuciones, si la búsqueda es aleatoria).
2. Corre el bloque de CV anidada de arriba.
3. Registra el RMSE que regresa `cv_por_pozo` con `registrar(...)` (libreta 3, id `M01`, `M02`…; ver paso 4).

Ese RMSE es el único que sirve para **comparar** modelos, porque los pozos de validación nunca participaron en elegir los hiperparámetros.

Para que no tarde demasiado: usa `paso` entre 5 y 20, `k` interno de 3 y, con `random_search_por_pozo`, un `n_iter` chico. El costo es `5 × k × combinaciones` entrenamientos.

## 4. Registrar en `experimentos.csv` y `experimentos_meta.csv`

`registrar` (en `src/bitacora.py`) escribe un renglón por experimento en dos archivos unidos por `id`. El tiempo lo mide quien llama:

```python
t0 = time.perf_counter()
rmse, folds = cv_por_pozo(pozos, ajustar_con_busqueda)
registrar('Ridge + GridSearch', 3, rmse, folds,
          descripcion='Ridge con búsqueda dentro de cada fold',
          hiperparametros={'grid': grid, 'paso_busqueda': 10},
          atributos='atributos_basicos', paso=1, semilla=0,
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
test = cargar_pozos(RAIZ / "test")
# predecir(df) da una predicción por cada renglón de la zona de evaluación
```

Con esas predicciones se arma el archivo con las columnas `id` (`{pozo}_{renglón}`) y `tvt`. Verifica el formato contra `sample_submission.csv`.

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
cargar_pozos(train)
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
   └─► predecir(test) ──► submission.csv ──► leaderboard (solo para comparar)
```

## TODO (solo para referencia futura)

Falta describir en este documento:

- [ ] **Paso 8:** el código que arma `submission.csv` (todavía no existe en el repo). Falta confirmar con `sample_submission.csv` que el `id` (`{pozo}_{renglón}`) usa el índice de renglón original del CSV, y no uno reiniciado.
- [x] **Paso 4:** las columnas exactas de `experimentos.csv` y `experimentos_meta.csv`.
- [ ] **Reproducibilidad:** fijar semillas (`random_state` en los modelos y en `random_search_por_pozo`). El tiempo ya se mide con `time.perf_counter()` y se guarda en `duracion_s`; la columna `semilla` existe, pero hay que llenarla.
- [ ] **Atributos:** el flujo usa `atributos_basicos` (geometría y tendencia). Falta documentar cómo se integrarían atributos de GR y del typewell, que aún no se usan.
- [ ] **Elección de `paso`, `k` y `n_iter`:** criterios para decidirlos, y si el modelo final debe entrenarse con `paso=1`.
- [ ] **Qué hacer si el RMSE anidado y el leaderboard no se parecen** (punto 3 del README).
- [ ] **Arreglar inconsistencia:** el paso 2 dice "Cualquier modelo que no mejore a B2 no vale la pena", pero la línea base a vencer es **B0** (persistencia): 15.910 ft de RMSE CV contra 41.178 ft de B2 y 107.495 ft de B1. Está dicho en la libreta [02-validacion-y-linea-base.ipynb](../libretas/02-validacion-y-linea-base.ipynb), en la celda markdown 14 ("Ganador claro: B0 ... queda como nuestra línea base oficial a vencer en `03-modelos.ipynb`") y en la 16 ("superar los 15.910 pies de B0"). Hay que cambiar B2 por B0 en el paso 2.
