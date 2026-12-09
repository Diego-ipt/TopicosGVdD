# Entrega final: k-fold con k-NN exacto vs LSH 32×6 variando m

Este documento resume en qué se avanzó y qué se entrega para el análisis estadístico (F1-macro, McNemar global y por clase con Holm, y gráficos).

---

## 1. Contexto y decisión del equipo

- El equipo decidió **no implementar el re-ranking con distancias originales**, porque obliga a guardar los perfiles completos de expresión (~600 MB por base) y eso contradice el objetivo de streaming con memoria acotada.
- En su lugar se mide **cuánto debe crecer la firma comprimida (m)** con la que LSH ordena a sus candidatos para que deje de diferenciarse del k-NN exacto, en total y por tipo de cáncer.

**Qué es m, en simple.** LSH trabaja en dos pasos:
1. Las **cubetas** eligen candidatos.
2. Esos candidatos se **ordenan** con una versión comprimida de cada paciente: m números en vez de ~20.000 genes.

Con m más grande el orden se parece más al del k-NN exacto, pero cada paciente ocupa más memoria.

---

## 2. Qué se hizo

| Paso | Detalle |
|---|---|
| **k-fold estratificado** | Los 9.227 pacientes (33 tipos) se dividieron en 5 folds con las mismas proporciones de tipos (semilla 2026). Tamaños: 1.846, 1.846, 1.845, 1.845 y 1.845; los 33 tipos están en todos los folds. En cada ronda, un fold actúa como consultas y los otros 4 (~7.382 pacientes) como base, así que **cada paciente se consulta exactamente una vez**. |
| **Normalización sin fuga** | La media y la desviación de cada gen se calculan **solo con la base de cada fold**, nunca con las consultas. |
| **Streaming** | El archivo de expresión (1,9 GB) se lee **una sola vez por semilla** y en esa misma lectura se preparan los 5 folds. Cada pasada toma ~7 min, con un pico de RAM de 2,5 GB. |
| **k-NN exacto** | Coseno, k = 10, voto de mayoría (en empate gana el vecino más cercano). Se corre una vez, porque no depende de la semilla. |
| **LSH 32×6** | L = 32 tablas, r = 6 bits y k = 10, con m = 64, 128, 256, 512, 1.024, 2.048 y 4.096. Las cubetas usan siempre las mismas 192 columnas, así que **los candidatos son idénticos para todos los m**: lo único que cambia es el tamaño de la firma. |
| **Semillas** | 2026, 2027 y 2028. Solo cambian las proyecciones aleatorias de LSH; los folds y el exacto son los mismos. |
| **Sin selección de parámetros** | 32×6, k y la lista de m quedaron fijados de antemano, así que no hace falta un conjunto de validación. |

**Controles verificados:**
- no hay valores vacíos;
- todas las predicciones pertenecen a los 33 tipos (no hay "sin predicción": cada consulta tuvo entre 2.328 y 3.718 candidatos);
- las predicciones del exacto son idénticas en las 3 semillas;
- la semilla 2026 sale idéntica en dos corridas independientes;
- los tests del repositorio pasan: 154 pasaron y 14 se saltaron.

---

## 3. Resultados descriptivos

El k-NN exacto acierta el **93,32 %** de los 9.227 pacientes.

En la tabla:
- **b** = pacientes donde el exacto acierta y LSH falla;
- **c** = pacientes donde el exacto falla y LSH acierta.

Los valores b/c aparecen por semilla (2026 · 2027 · 2028).

| m | Accuracy LSH (promedio 3 semillas) | recall@10 medio | b/c por semilla | Memoria de la firma por fold |
|---:|---:|---:|---|---:|
| 64 | 88,59 % | 0,39 | 543/122 · 548/107 · 574/125 | 1,9 MB |
| 128 | 91,30 % | 0,52 | 284/112 · 281/114 · 321/99 | 3,8 MB |
| 256 | 92,20 % | 0,63 | 207/94 · 181/113 · 218/89 | 7,6 MB |
| 512 | 92,71 % | 0,72 | 148/77 · 131/95 · 135/71 | 15 MB |
| 1.024 | 92,91 % | 0,79 | 113/78 · 100/63 · 102/60 | 30 MB |
| 2.048 | 93,09 % | 0,84 | 71/62 · 79/52 · 81/53 | 60 MB |
| 4.096 | 93,28 % | 0,88 | 59/54 · 58/47 · 58/63 | 121 MB |

- **Candidatos:** LSH revisa entre el 40 % y el 41 % de la base, igual para todos los m.
- **Memoria de referencia:** los perfiles completos ocuparían ~600 MB por fold.

**Lectura preliminar (pendiente de confirmar con las pruebas estadísticas):**
- **m ≤ 1.024:** b es claramente mayor que c, así que LSH pierde aciertos frente al exacto.
- **m = 2.048:** la diferencia ya es pequeña (0,1–0,3 puntos), pero McNemar exacto sin corrección todavía la detecta en 2 de las 3 semillas (p = 0,49 · 0,023 · 0,019).
- **m = 4.096:** b y c quedan parecidos en las 3 semillas (p = 0,71 · 0,33 · 0,72), así que LSH no se distingue del exacto.
- **El umbral** parece estar entre 2.048 y 4.096.
- **Semillas:** las 3 difieren en menos de medio punto de accuracy.
- **Recall:** incluso con m = 4.096 no llega a 1, porque las cubetas solo revisan ~41 % de la base y algunos vecinos verdaderos nunca entran como candidatos.

---

## 4. Qué se le entrega a Antonia

### 4.1 `results/kfold/predicciones_kfold.csv` (archivo principal)

Tiene 27.681 filas: una por **(semilla, paciente)**, es decir 9.227 × 3. También quedó una copia en Descargas para enviar.

| Columna | Significado |
|---|---|
| `fold` | Fold (0–4) en que el paciente fue consulta |
| `semilla` | Semilla de las proyecciones LSH (2026, 2027 o 2028) |
| `fila`, `patient_id`, `sample_id` | Identificación del paciente y de la muestra |
| `tipo_real` | Tipo de cáncer verdadero (33 clases) |
| `pred_exacto` | Predicción del k-NN exacto (igual en las 3 semillas) |
| `pred_lsh_m64` … `pred_lsh_m4096` | Predicción de LSH 32×6 con cada m |
| `recall_m64` … `recall_m4096` | Fracción de los 10 vecinos exactos que LSH recuperó (0 a 1) |
| `n_candidatos` | Candidatos revisados por LSH para ese paciente (igual para todos los m) |

### 4.2 `results/kfold/resumen_m.json`

Para cada semilla y cada m incluye:
- `accuracy`, `recall_medio`, `fraccion_candidatos_media` y `concordancia_con_exacto`;
- `seconds_query` (tiempo de consultas);
- `rerank_bytes_by_fold` (memoria de la firma) e `index_bytes_by_fold` (memoria de las tablas).

Sirve para el gráfico de **calidad vs memoria**.

### 4.3 `results/kfold/predicciones_test_n6459.csv` (solo para probar el script)

- Tiene 1.384 filas, con las mismas columnas base (`tipo_real`, `pred_exacto` y `pred_lsh_m512`).
- Corresponde al **TEST ya ejecutado** con la configuración congelada anterior: base de 6.459 pacientes y **LSH 16×6**, m = 512, semilla 2026. Su accuracy es 92,70 % para el exacto y 91,69 % para LSH, verificada contra `test_final.json`.
- **No se debe mezclar con los resultados del k-fold:** es otra configuración (16×6, no 32×6) y otra partición. Sirve solo para probar que el script funciona.

---

## 5. Recomendaciones para el análisis

1. **Analizar cada semilla por separado.** Las 3 semillas repiten a los mismos pacientes, así que juntar las 27.681 filas en un único McNemar inflaría la muestra (no son observaciones independientes).
   - Se puede reportar la semilla 2026 como principal y las otras dos como robustez, o el resultado de las 3 lado a lado.
2. **McNemar global, por m:** se comparan `pred_exacto` y `pred_lsh_m{m}` contra `tipo_real`, contando b y c como en la tabla de la sección 3.
   - Con b + c chico conviene la versión **exacta (binomial)**.
3. **McNemar por clase:** se filtra por `tipo_real` y se calculan b y c dentro de cada tipo.
   - Muchas clases tendrán b + c = 0 o muy bajo (p = 1).
   - Hay clases pequeñas (por ejemplo, CHOL tiene 35 pacientes y DLBC 48), así que "no significativo" no significa "igual": puede ser falta de datos.
4. **Holm:** la corrección se aplica sobre las 33 pruebas por clase de cada m (y semilla). Hay que declarar en las slides sobre qué familia de pruebas se corrigió.
5. **F1-macro:** con las 33 clases como etiquetas, por ejemplo `f1_score(..., average="macro")`. No hay predicciones fuera de las 33 clases.
6. **No hacer afirmaciones biológicas causales** sobre por qué ciertos tipos se confunden. Basta con describir los errores.

---

## 6. Cómo reproducir

Esto se corre en WSL. Los archivos intermedios (`data/kfold/*.npy`, ~5 GB) no se suben al repositorio.

```bash
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2026
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2027 --no-exact
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2028 --no-exact
python scripts/kfold_lsh_m.py --data data/kfold --out results/kfold --seeds 2026 2027 2028
```

**Tiempo total:** ~45 min. Son 3 pasadas de preparación de ~7 min cada una y ~20 min de evaluación.

**Código nuevo:**
- `src/tcgaknn/kfold_streaming.py`: folds y preparación en una pasada;
- `scripts/kfold_preparar.py`;
- `scripts/kfold_lsh_m.py`: evaluación y CSV;
- `scripts/exportar_predicciones_test.py`: genera el CSV de TEST;
- `tests/test_kfold.py`.

Más detalle en `results/kfold/README.md`.
