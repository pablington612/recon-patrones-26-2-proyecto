# TODO general

Pendientes encontrados al revisar `libretas/03-modelos.ipynb` antes de correrla completa (2026-12-04).

## Antes de correr la libreta 3

- [ ] **Tener `experimentos.csv` en la raíz.** No está en git; lo crea `registrar`. Sin él:
  - La libreta 3 empieza a numerar desde `M01` y las ids no coinciden con las del resto del equipo.
  - `comparar_experimentos(referencia='B01')` no dibuja la línea de referencia (no falla, solo la omite), porque `B01` sale de la libreta 2.
  - Solución: correr antes la libreta 2 o copiar el CSV de quien ya la corrió.

## Ajuste de hiperparámetros

- [x] **Guardar los `best_params_` de cada fold.** Ahora solo se imprimen en `ajustar_*_gs` / `ajustar_*_rs`, y `registrar` solo guarda el grid. Si se pierde la salida de la celda, no hay forma de revisar qué tan estables son entre folds (lo que pide la nota del final de la sección). Idea: juntarlos en una lista y pasarlos a `registrar` en `hiperparametros` o `notas`.
- [x] **El GridSearch de RF no se compara de forma justa con el RF base.** La búsqueda usa `n_estimators=100`, el RF base usa 200 y `GRID_RF` no incluye `n_estimators`. Si sale peor, parte de la diferencia puede ser el número de árboles.
- [x] **Early stopping de HGB.** Con más de 10 000 filas, `HistGradientBoostingRegressor` lo activa solo y separa un 10 % al azar (no agrupado por pozo). Por eso `max_iter` en `DIST_HGB` influye poco. Tenerlo en cuenta al interpretar resultados (o fijar `early_stopping=False`).
  - Hecho: `early_stopping=False` en los HGB de la libreta 3 (HGB + Multiescala, HGB + Typewell, GridSearch y RandomSearch).

- [x] **Tiempo de ejecución.** Es búsqueda anidada (5 folds de fuera × 5 de dentro × combinaciones). Tiempos medidos al correr la libreta 3 completa (`duracion_s` en `experimentos_meta.csv`):

  | Búsqueda   | Ajustes | Tiempo medido |
  | ---------- | ------- | ------------- |
  | RF grid    | 200     | ~89 min       |
  | HGB grid   | 200     | ~4 min        |
  | RF random  | 250     | ~72 min       |
  | HGB random | 250     | ~6 min        |

  Las dos búsquedas de RF concentran casi todo el tiempo. El RF random es el más pesado por celda (`max_depth=None`, `min_samples_leaf=5`, hasta 300 árboles). Además, `atributos_typewell` (con el HMM) se recalcula en cada fold dos veces: en la búsqueda y en el ajuste final. Los tiempos dependen de la máquina; la libreta 3 completa tarda unas 3 horas.

## Limpieza menor

- [x] Celda de Ridge con RandomSearch: imprime "GridSearch" pero se registra como "RandomSearch".
- [x] Quitar "**!ESTO ES UN ESQUELETO!**" y actualizar el checklist del inicio de la libreta 3.
- [x] Completar el TODO de la explicación en "Con GR y GR_isna".
- [x] `src/searchcv.py`, línea 8: el comentario de los grids lineales dice "Modelos de árbol".
- [x] La nota de `HGB + Multiescala` ("Empeora frente a HGB + Typewell") depende de un resultado que todavía no se corre; revisarla después.
