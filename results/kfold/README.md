# k-fold estratificado: k-NN exacto vs LSH 32×6 variando m

Pregunta: ¿con qué tamaño de firma **m** el LSH deja de diferenciarse del k-NN exacto?

## Diseño

- **Pacientes:** 9.227 pacientes de 33 tipos, repartidos en 5 folds estratificados (semilla de folds 2026; tamaños 1.846, 1.846, 1.845, 1.845, 1.845).
  - En cada ronda, un fold actúa como consultas y los otros 4 como base, así que cada paciente se consulta una vez.
  - Normalización (log2clip + z-score): se calcula **solo con la base** de cada fold.
  - El archivo de expresión se lee una sola vez por semilla y en esa misma lectura se preparan los 5 folds (`scripts/kfold_preparar.py`).
- **k-NN exacto:** coseno, k = 10, voto de mayoría (en empate gana el vecino más cercano).
- **LSH:** SimHash por bandas, L = 32 y r = 6.
  - Las cubetas usan siempre las mismas 192 columnas de la proyección, así que los **candidatos son idénticos para todos los m**.
  - Los candidatos se reordenan con la proyección de m columnas, con m = 64, 128, 256, 512, 1.024, 2.048 y 4.096.
- **Semillas de proyección:** 2026, 2027 y 2028. Los folds y el k-NN exacto son los mismos para las tres.
- **No hubo selección de parámetros:** todo quedó fijado de antemano.

## Archivos

- `predicciones_kfold.csv`: 27.681 filas, una por (semilla, paciente). Columnas:
  - `fold, semilla, fila, patient_id, sample_id, tipo_real`;
  - `pred_exacto`;
  - `pred_lsh_m{64..4096}`;
  - `recall_m{64..4096}`: recall@10 de cada paciente;
  - `n_candidatos`.
- `resumen_m.json`: para cada semilla y cada m:
  - accuracy;
  - recall medio;
  - fracción de candidatos;
  - concordancia con el exacto;
  - tiempos;
  - bytes de la firma por fold.

Reproducir (en WSL; los `.npy` intermedios de `data/kfold/` no se suben porque pesan ~5 GB):

```bash
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2026
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2027 --no-exact
python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2028 --no-exact
python scripts/kfold_lsh_m.py --data data/kfold --out results/kfold --seeds 2026 2027 2028
```

Tiempo aproximado: ~7 min por pasada de preparación (pico de RAM 2,5 GB) y ~20 min de evaluación con las 3 semillas.

## Resultados (accuracy sobre 9.227 consultas)

k-NN exacto: **0,9332**.

| m | semilla 2026 | semilla 2027 | semilla 2028 | recall@10 medio |
|---:|---:|---:|---:|---:|
| 64 | 0,8876 | 0,8854 | 0,8846 | 0,39 |
| 128 | 0,9146 | 0,9151 | 0,9092 | 0,52 |
| 256 | 0,9210 | 0,9259 | 0,9193 | 0,63 |
| 512 | 0,9255 | 0,9293 | 0,9263 | 0,72 |
| 1024 | 0,9294 | 0,9292 | 0,9287 | 0,79 |
| 2048 | 0,9323 | 0,9303 | 0,9302 | 0,84 |
| 4096 | 0,9327 | 0,9320 | 0,9338 | 0,88 |

- **Candidatos revisados:** entre el 40 % y el 41 % de la base, constante para todos los m (cubetas fijas).
- **Controles:**
  - ningún valor vacío;
  - las predicciones del exacto son idénticas entre semillas;
  - la semilla 2026 sale idéntica en dos corridas independientes.

El análisis estadístico (F1-macro y McNemar global y por clase con Holm) se hace aparte, a partir de este CSV.

## Gráficos (`figuras/`)

```bash
python scripts/graficar_kfold.py
# opcional: --metadata data/kfold/metadata.json para leer los genes por fold desde la preparación
```

- **Datos:** solo `resumen_m.json` y `predicciones_kfold.csv`; no se vuelve a ejecutar nada. Antes de graficar, el script verifica:
  - que sea LSH 32×6, k = 10, 5 folds, 9.227 pacientes y las semillas 2026, 2027 y 2028;
  - que la accuracy (exacto y LSH) recalculada desde el CSV coincida con el JSON, y el recall dentro del redondeo del CSV;
  - que la memoria no se cuente dos veces.
- **Salidas** (PNG a 300 dpi y SVG), más `valores_graficados.csv` con cada valor dibujado:

| Archivo | Qué muestra | Cálculo |
|---|---|---|
| `accuracy_vs_m` | Accuracy de LSH y del exacto | Promedio de las 3 semillas; la banda es el mínimo–máximo entre semillas (no es un intervalo de confianza) |
| `recall_vs_m` | Recall@10 y la meta original de 0,90 | `recall_medio` por semilla; promedio y mínimo–máximo |
| `memoria_vs_m` | Memoria de las firmas, del índice completo y de los perfiles originales | Firmas = base × m × 4 bytes; índice = firmas + códigos + tablas hash (`total_sin_omega`); perfiles = base × genes usados en el fold × 4 bytes (teórico). Promedio de los 5 folds, MB = 10⁶ bytes. Es memoria de estructuras, no RAM total. La matriz de proyección no se guarda (sus filas se regeneran por gen desde la semilla) |
| `tiempo_vs_m` | Tiempo medio por consulta | `seconds_query` de cada semilla (suma de los 5 folds) / 9.227 × 1.000. Incluye la lectura y normalización de las firmas de las consultas, los códigos de banda, la búsqueda en las 32 tablas, la unión de candidatos y el reordenamiento. No incluye la construcción del índice, la preparación en streaming ni el voto. No es comparable con el benchmark del exacto del avance |
| `perdida_accuracy_vs_m` | Pérdida de accuracy frente al exacto | (accuracy del exacto − accuracy de LSH) × 100, en puntos porcentuales, por semilla; promedio y mínimo–máximo |

## Gráficos comparativos de los tres métodos (`../kfold_comparacion/figuras_metodos/`)

```bash
python scripts/graficar_comparacion_kfold.py
```

Comparan SimHash 32×6 (esta carpeta) con E2LSH p = 2 (8×2) y p = 1 (16×2) de `results/kfold_pstable/`, cada uno frente a su exacto (coseno para SimHash y p = 2; L1 para p = 1). Solo leen los `resumen_m.json` y `predicciones_kfold.csv` ya guardados y verifican que los tres usen los mismos pacientes y folds.

| Archivo | Qué muestra |
|---|---|
| `perdida_accuracy_metodos_vs_m` | Pérdida de accuracy frente a su exacto (pp), completa y ampliada desde m = 512 |
| `recall_techo_metodos_vs_m` | Recall@10 y techo de las cubetas (fracción de los 10 vecinos exactos que entran como candidatos; no depende de m). Techo medio: SimHash 0,966 · p = 2 0,739 · p = 1 0,804 |
| `memoria_metodos_vs_m` | Memoria del índice por fold y referencia teórica de los perfiles originales. Los tiempos no se comparan entre métodos porque se midieron con procedimientos distintos |

### Techo de candidatos de SimHash (`../kfold_simhash_diagnostico/`)

```bash
# en WSL, con los intermedios de data/kfold (folds.npz, gram_f*.npy, sqnorm_f*.npy, Y_f*_s*.npy)
PYTHONPATH=src python scripts/diagnosticar_candidatos_simhash.py --data data/kfold
```

Reconstruye, con las mismas firmas y semillas, los candidatos de las cubetas 32×6 de cada consulta y mide qué fracción de los 10 vecinos exactos está entre ellos (`recall_candidatos`). No repite el ordenamiento con cada m y escribe una **copia** del CSV; `results/kfold/` no se modifica. El script verifica fila a fila que fold, tipo real, predicción exacta y número de candidatos coincidan con el CSV original, y `graficar_comparacion_kfold.py` vuelve a verificar que todas las columnas originales sean idénticas y que el techo nunca sea menor que el recall@10 de ningún m.

| Semilla | 2026 | 2027 | 2028 | Media |
|---|---|---|---|---|
| Techo de las cubetas | 0,9648 | 0,9655 | 0,9662 | **0,9655** |

Coincide con el 0,965 de la validación del avance (LSH 32×6, n = 6.459). El 77 % de las consultas tiene sus 10 vecinos exactos entre los candidatos. Con m = 4.096 el recall es 0,88: la brecha restante hasta 0,966 se debe al orden con la firma, no a las cubetas.
