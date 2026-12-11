# Sensibilidad a la dimensión de re-ranking: SimHash y E2LSH p-estable

## Instalación y reproducción

Descomprimir `extension_kfold_pestable.zip` en la raíz de `TopicosGVdD-main`, aceptando reemplazar los archivos incluidos. No borrar los resultados originales de SimHash ni los datos. La extensión incorpora también el código de análisis estadístico anterior; no hace falta instalar otro ZIP primero.

Desde la raíz (Ubuntu/WSL, Python >= 3.11):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,plot,performance]'
python -m pytest tests/test_kfold.py tests/test_analisis_estadistico.py tests/test_kfold_pstable.py -v
```

Si ya tienes entorno, actívalo e instala las dependencias faltantes. `numba` (extra performance) es muy importante para Manhattan exacto. BLAS y numba pueden usar varios hilos; fija el entorno según los recursos de tu equipo, por ejemplo:

```bash
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export NUMBA_NUM_THREADS=4
```

Los datos A1/A2/A3 reales deben estar en `data/raw` (o pasar su carpeta real). No vienen en el ZIP. El `demo/raw` incluido en el repositorio solo contiene datos sintéticos. No usarlo para obtener conclusiones reales.

### Comando principal (ambas variantes + estadísticas + gráficos + comparación)

```bash
python scripts/ejecutar_kfold_pstable.py data/raw --comparar \
    --separabilidad results/kfold/separabilidad_ppt.csv
```

El programa prepara cada variante y las tres semillas (2026, 2027, 2028), calcula su referencia exacta una sola vez, ejecuta las siete dimensiones, escribe las predicciones y resúmenes, genera los CSV/matrices/figuras y luego la comparación. Reutiliza pasadas de preparación completas compatibles si se interrumpe. No reutiliza ni altera los arrays originales de SimHash. No repite la búsqueda SimHash; la comparación recalcula solo sus estadísticas desde el CSV existente.

Para correr por separado (p=2 primero es una buena forma de verificar la coherencia con SimHash):

```bash
python scripts/ejecutar_kfold_pstable.py data/raw --p 2
python scripts/ejecutar_kfold_pstable.py data/raw --p 1
```

Luego, sin volver a ejecutar ninguna búsqueda:

```bash
python scripts/analizar_kfold.py
python scripts/comparar_kfold.py --separabilidad results/kfold/separabilidad_ppt.csv
```

`--solo-evaluar` omite preparación, pero vuelve a ejecutar búsquedas. `--repreparar` fuerza nuevas pasadas (use directorio distinto si cambió la cohorte). `--matrices todas` grafica todas las matrices; por defecto solo la selección de la primera semilla y m=64,512,4096. `--sin-figuras` omite los gráficos individuales. `--batch-size` ajusta los lotes de preparación y `--chunk` el número de consultas agrupadas para reducir memoria temporal. Las matrices CSV se generan siempre.

### Pasos manuales (equivalentes al comando principal)

```bash
for p in 2 1; do
    python scripts/kfold_preparar.py data/raw --out data/kfold_pstable/p${p} --p ${p} --cols 4096 --lsh-seed 2026
    python scripts/kfold_preparar.py data/raw --out data/kfold_pstable/p${p} --p ${p} --cols 4096 --lsh-seed 2027 --no-exact
    python scripts/kfold_preparar.py data/raw --out data/kfold_pstable/p${p} --p ${p} --cols 4096 --lsh-seed 2028 --no-exact
    python scripts/kfold_e2lsh_m.py --p ${p} --data data/kfold_pstable/p${p} --out results/kfold_pstable/p${p} --simhash-csv results/kfold/predicciones_kfold.csv
    python scripts/analizar_kfold.py --predicciones results/kfold_pstable/p${p}/predicciones_kfold.csv --out results/kfold_pstable/p${p}/estadisticas
    python scripts/graficar_estadisticas.py --data results/kfold_pstable/p${p}/estadisticas
done
python scripts/analizar_kfold.py
python scripts/comparar_kfold.py --separabilidad results/kfold/separabilidad_ppt.csv
```

Para la preparación en producción conservar `--cols 4096`, cinco folds, `fold-seed=2026`, `k=10` vecinos en evaluación y los tres seeds. `--k` en preparación se refiere al número de folds; en evaluación, al número de vecinos. No confundirlos. `--max-genes` es solo para pruebas. El comando principal verifica la misma cohorte y folds del CSV original; p=2 verifica también que coincida la predicción exacta por paciente.

## Diseño fijado

| Método | L | r | w factor en validación | Candidatos validación | Recall final validación | Techo candidatos validación | Referencia |
|---|---:|---:|---:|---:|---:|---:|---|
| SimHash | 32 | 6 | – | 0.4097 | 0.7251 | 0.9647 | coseno |
| p=2 | 8 | 2 | 1.0 | 0.4205 | 0.5520 | 0.734 | coseno |
| p=1 | 16 | 2 | 1.0 | 0.3777 | 0.4280 | 0.742 | Manhattan |

Fuente: `results/escalabilidad/validation.csv` y `diagnostico_rerank_val.csv`, n=6459. Son configuraciones seleccionadas por un presupuesto aproximado de 40%, no un nuevo óptimo de la grilla. El porcentaje en k-fold se debe medir, no asumir.

**Ancho de cubeta:** se congela el valor numérico exacto de `w` de la fila de validación (factor 1, base completa), igual para todos los folds, semillas y m: aproximadamente 0.935528 (p=2), 12174.899414 (p=1). El script lee la cifra completa del CSV y registra la fila de origen en el JSON; no recalibra con las consultas de evaluación, no ajusta w para obtener 40% y no busca hiperparámetros. La escala podría cambiar por el tamaño de la base y el z-score por fold. No confundir congelar w con volver a estimar el radio R por fold. `--w` en el script de evaluación permite un valor explícito para pruebas, no se utiliza en el protocolo principal.

- Misma partición estratificada y cohortes, log2clip, z-score por gen calculado solo sobre la base de cada fold, imputación por media, voto de mayoría y desempate por vecino más próximo.
- p=2: proyecciones gaussianas E2LSH reproducibles por ID de gen y semilla, divididas por norma L2 del perfil original (sin dividir por sqrt(m) para el hash). Re-ranking por RMS de diferencias de proyecciones, equivalente a distancia L2 estimada sobre perfiles unitarios. La referencia es coseno, puesto que minimizar L2 en vectores unitarios equivale a maximizar coseno.
- p=1: proyecciones Cauchy sobre los perfiles estandarizados, sin normalización L2; re-ranking por mediana de diferencias absolutas. Referencia L1 exacta acumulada en streaming con el código existente `StreamingExactKNN`.
- En cada fold/semilla, las cubetas dependen solo de las primeras L*r columnas y beta. Las firmas de re-ranking son prefijos de las mismas 4096 proyecciones. Al variar m no cambian las cubetas, beta ni el ancho. El script comprueba el número de candidatos; por construcción su pertenencia tampoco cambia. No hay fallback si faltan vecinos. Se usa la mayoría de los disponibles; si no hay ninguno, se registra `__SIN_PREDICCION__` y cuenta como error, no como clase de cáncer.
- Se conserva el código E2LSH original: `fit_projections` admite firma de re-ranking >= L*r; las configuraciones nuevas cumplen esto incluso para m=64. No es necesario modificar el algoritmo ni repetir escalabilidad.

## Archivos de salida

```
results/kfold/                      # SimHash original (estadísticas regenerables)
results/kfold_pstable/p2/           # CSV y JSON propios
results/kfold_pstable/p1/           # CSV y JSON propios
  predicciones_kfold.csv
  resumen_m.json
  estadisticas/
    metricas_globales.csv
    metricas_por_clase.csv
    resumen_global.csv
    resumen_por_clase.csv
    mcnemar_global.csv
    mcnemar_por_clase.csv
    umbrales_globales.csv
    umbrales_por_clase.csv
    matrices_confusion/
    figuras/
results/kfold_comparacion/
  *_comparados.csv
  dificultad_y_perdida.csv
  confusiones_pares.csv
  correlaciones_descriptivas.csv
  grupos_separabilidad_descriptivos.csv   # si se proporciona grupo
  figuras/
```

Cada variante real produce 27.681 filas de pacientes-semilla, 21 métricas globales y 693 métricas/pruebas por clase. Las tres juntas: 63 McNemar globales y 2.079 por clase. Las matrices conservan 33 filas reales y 33 columnas predichas; si hay abstenciones, se agrega una columna de no predicción, no una clase al promedio macro. Todas las observaciones se conservan. La corrección Holm se hace sobre 33 clases por (algoritmo, semilla, m); se reporta además Holm sobre 7 dimensiones globales por (algoritmo, semilla). No se mezclan las tres semillas, pues son los mismos pacientes.

Columnas nuevas en los CSV p-estables:
- `recall_candidatos`: proporción de los vecinos exactos presentes en la unión de cubetas (techo de recall).
- `pred_candidatos_exactos`: voto ordenando candidatos con las distancias originales precalculadas. Diagnóstico, no parte del tiempo de consulta.
- `pureza_vecinos_exactos`: fracción de los k vecinos exactos con la etiqueta real de la consulta.
- `margen_voto_exacto`: (votos de la clase más votada - votos de la segunda) / k. Es una medida de estabilidad del voto, no garantiza acierto.

El análisis exporta además cobertura, fracción de consultas con menos de k candidatos, F1/accuracy del re-ranking exacto de candidatos y recall potencial. Se puede contrastar el techo con el recall final para separar pérdida de vecinos por hashing y por ordenamiento. En F1 no se debe asumir una pérdida aditiva, monotónica o no negativa.

### Diagnóstico opcional de SimHash

Si se conservan `data/kfold/Y_f*_s*.npy`, `gram_f*.npy`, `sqnorm_f*.npy` y `folds.npz` originales, puede calcularse también el techo de candidatos de SimHash sin repetir las búsquedas para las siete dimensiones:

```bash
python scripts/diagnosticar_candidatos_simhash.py
python scripts/analizar_kfold.py --predicciones results/kfold_simhash_diagnostico/predicciones_kfold.csv --out results/kfold_simhash_diagnostico/estadisticas
python scripts/comparar_kfold.py --simhash results/kfold_simhash_diagnostico --separabilidad results/kfold/separabilidad_ppt.csv
```

Se comprueba que cohortes, predicciones exactas y número de candidatos coincidan con el CSV histórico. Se genera una copia independiente, no se sobrescribe el original. Si no dispone de esos archivos, la comparación sigue funcionando: no inventa el techo de SimHash; usa la pureza y el margen del exacto de p=2, que comparte su referencia coseno y sus folds. La medición de techo de p-estables siempre se genera.

## Separabilidad, dificultad y pérdida

`dificultad_y_perdida.csv` une las métricas del exacto con las pérdidas observadas de F1/sensibilidad para cada clase y m. La pureza local y el margen se calculan para la métrica propia (coseno o Manhattan), y no equivalen al F1 por radio. Se analiza la evolución de las confusiones READ↔COAD, GBM↔LGG y PRAD↔LAML en el problema multiclase (no se restringe la base a dos clases). Las gráficas de dispersión muestran F1 exacto vs pérdida y pureza vs pérdida. Spearman se informa de forma descriptiva, sin p-valores ni afirmación causal.

`separabilidad_ppt.csv` contiene **solo 16 valores redondeados**, transcritos manualmente de la diapositiva 5 de `Entrega final Topicos-1.pdf`: ocho extremos difíciles y ocho fáciles. No es el resultado completo de un análisis de radio ni una estimación nueva. Se usa para comparar descriptivamente esos grupos; una correlación de este subconjunto está sesgada por la selección de extremos y no debe generalizarse a 33 clases. Para incorporar las 33, solicitar el CSV original al compañero y pasar `--separabilidad ruta.csv`, con columnas `clase,f1_radio` (0–1) y opcional `grupo`. El análisis de radio del PPT usa coseno; no es una medida específica de Manhattan. No se implementa una reproducción del experimento de radio porque no se dispone de su código completo, regla de mejor radio ni sus resultados por las 33 clases.

## Interpretación y límites

- McNemar global contrasta las probabilidades marginales de acierto; por clase, contrasta sensibilidad (se filtran pacientes reales de esa clase). Holm por bloques no controla el error simultáneo de todas las variantes y dimensiones. No se hace una prueba de McNemar directa entre algoritmos; se compara cada uno con su referencia natural. El exacto Manhattan puede clasificar diferente del exacto coseno. Comparar F1 absoluto y pérdidas por separado; el recall@10 se refiere a vecinos distintos en ambas métricas.
- K-fold con bases solapadas y selección anterior de hiperparámetros usando parte de la misma cohorte: análisis exploratorio, no confirmación independiente. No detectar diferencias no demuestra equivalencia. Las dimensiones umbral no deben interpretarse como tolerancias clínicas. Reportar magnitud de pérdidas y soportes junto a Holm.
- Los tiempos medidos excluyen streaming, construcción de índice, cálculo de techo y voto. En p-estables incluyen la preparación de la firma de consulta y búsqueda/re-ranking por bloques de consultas. En el SimHash histórico se usa la medición original por fold, por tanto las latencias no son un benchmark pareado end-to-end ni perfectamente idénticas en condiciones. Los bytes son estructuras del índice sin matriz aleatoria completa, no RAM total. Para comparar rendimiento con rigor, hacer un benchmark controlado adicional.
- Archivos intermedios: cada método requiere alrededor de 4.54 GB de proyecciones float64 (3 semillas × 5 folds × 9227 × 4096 × 8 bytes), más unos 0.55 GB para exacto por fold, sin contar otros archivos. Reservar espacio adicional y no versionar `.npy` grandes. Manhattan exacto suma diferencias absolutas de todos los pares consulta/base por gen y puede ser mucho más costoso que coseno BLAS. El re-ranking Cauchy por mediana también puede ser lento. No se estimó duración de la cohorte real.
- Pruebas realizadas: 13 tests específicos (4 k-fold originales, 7 estadísticos anteriores y 2 parametrizados nuevos). Verificación contra proyecciones densas y exacto SciPy, semillas adicionales, matrices con abstenciones. Corrida de integración pequeña de 30 pacientes, 3 folds, 3 semillas, las 7 dimensiones para los tres métodos y comparación. También se regeneró la estadística del CSV real original de SimHash (9.227 pacientes). Los nuevos resultados reales p-estables no están incluidos porque A1/A2/A3 reales no estaban disponibles.
