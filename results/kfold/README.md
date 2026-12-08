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
