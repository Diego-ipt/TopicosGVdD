# Análisis estadístico de sensibilidad de LSH (k-fold)

## Instalación y ejecución

Copiar los archivos del ZIP de código en la raíz del repositorio conservando las rutas. No reemplaza ni modifica los algoritmos, los experimentos previos ni sus resultados. Requiere Python >=3.11, como el proyecto original. Desde la raíz, en Ubuntu/WSL:

```bash
# Si ya tienes un entorno virtual funcional, actívalo en vez de crear otro.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,plot]'

# Verificar el código nuevo
python -m pytest tests/test_analisis_estadistico.py -v

# Generar tablas y matrices CSV
python scripts/analizar_kfold.py

# Generar gráficos PNG y SVG (incluye selección de matrices)
python scripts/graficar_estadisticas.py
```

El análisis lee `results/kfold/predicciones_kfold.csv` y, si está disponible en la misma carpeta, `resumen_m.json`. No lee los datos de expresión, no necesita archivos `.npy` ni ejecuta LSH o k-NN. Las dependencias ya están declaradas en `pyproject.toml`; no se necesita statsmodels.

Opciones:

```bash
# Generar todas las matrices también como imágenes (65 figuras de matrices)
python scripts/graficar_estadisticas.py --matrices todas

# Elegir las matrices que se desean visualizar (CSV de todas ya generados)
python scripts/graficar_estadisticas.py --semilla 2027 --ms 512 2048 4096

# Solo gráficos generales
python scripts/graficar_estadisticas.py --matrices ninguna

# Analizar sin tiempos ni memoria, en una carpeta alternativa
python scripts/analizar_kfold.py --sin-resumen --out results/kfold/estadisticas_solo_csv
python scripts/graficar_estadisticas.py --data results/kfold/estadisticas_solo_csv

# Rutas explícitas y nivel de significancia (0.05 por defecto)
python scripts/analizar_kfold.py --predicciones results/kfold/predicciones_kfold.csv --resumen results/kfold/resumen_m.json --out results/kfold/estadisticas --alpha 0.05
```

Los archivos de salida con el mismo nombre se regeneran; otros archivos existentes en esa carpeta no se eliminan. Para una ejecución con otra selección de dimensiones, usar una nueva carpeta `--out` para evitar mezclar salidas. Este análisis espera el formato k-fold completo, no el CSV del TEST anterior.

## Archivos nuevos

- `src/tcgaknn/analisis_estadistico.py`: validaciones, métricas, McNemar, Holm, umbrales y exportación.
- `scripts/analizar_kfold.py`: interfaz CLI del análisis.
- `scripts/graficar_estadisticas.py`: visualización de las salidas.
- `tests/test_analisis_estadistico.py`: pruebas de casos conocidos, métricas, umbral, integración y validación de pacientes.
- `results/kfold/ANALISIS_ESTADISTICO.md`: este documento.

## Salidas (`results/kfold/estadisticas/`)

| Archivo | Contenido | Filas (cohorte original) |
|---|---|---:|
| `metricas_globales.csv` | Exacto y LSH: accuracy, F1/precision/sensibilidad/especificidad macro, recall de vecinos, candidatos, concordancia; memoria y tiempo si existe JSON | 21 |
| `metricas_por_clase.csv` | TP, TN, FP, FN, soporte, precision, sensibilidad, especificidad, F1 por clase y algoritmo | 693 |
| `resumen_global.csv` | Media, desviación estándar muestral, mínimo y máximo entre semillas | 7 |
| `resumen_por_clase.csv` | Sensibilidad y F1, pérdidas medias/máximas seleccionadas y número de semillas significativas | 231 |
| `mcnemar_global.csv` | a,b,c,d, discordantes, p original, p Holm entre los siete m y rechazo | 21 |
| `mcnemar_por_clase.csv` | Lo anterior por clase, con Holm entre las 33 clases de cada combinación de m y semilla | 693 |
| `umbrales_por_clase.csv` | Primera dimensión sin rechazo Holm desde esa dimensión en adelante; por semilla y para todas | 132 |
| `umbrales_globales.csv` | Umbral por semilla y para todas, crudo y con Holm global | 4 |
| `metadata.json` | Dimensiones, semillas, clases, número de pacientes, folds, alpha y advertencias | — |

Las métricas de proporción están en [0,1]; las columnas `_pp` están en puntos porcentuales. La pérdida es exacto menos LSH: positiva si LSH empeora. Los cocientes sin denominador se reportan como 0 (convención `zero_division=0`); los conteos y soportes permiten identificarlos. No interpretar un 0 por ausencia de predicciones como una estimación precisa. En los umbrales, una celda vacía significa que ninguna dimensión evaluada cumple el criterio.

### Matrices de confusión

`matrices_confusion/` contiene 86 CSV de 33×33 (filas = clase real, columnas = predicha): 2 del exacto y 4 por cada configuración LSH. `absoluta`: conteos; `normalizada`: proporción por fila; `diferencia_absoluta`: LSH menos exacto en pacientes; `diferencia_pp`: LSH menos exacto en puntos porcentuales por fila. A diferencia de las columnas de pérdida de métricas, aquí el signo es LSH − exacto. Cada matriz absoluta suma 9.227 pacientes; no se acumulan las semillas. La matriz exacta solo se guarda una vez porque se verifica que es idéntica entre semillas.

### Figuras

Todas en PNG y SVG (editable en herramientas vectoriales). Por defecto se generan 11 gráficos generales y 11 imágenes de matrices: 2 del exacto y 3 tipos (absoluta, normalizada y diferencia pp) para cada uno de m=64,512,4096, semilla 2026. Con `--matrices todas` se generan 65 imágenes de matrices (2+21×3), además de las generales. Los CSV de matrices se generan siempre.

- `f1_macro_vs_m`, `accuracy_vs_m`, `sensibilidad_macro_vs_m`: media y rango entre semillas, referencia exacta.
- `mcnemar_global_vs_m`: p-valores crudos y corregidos globalmente, por semilla; línea de alpha.
- `holm_por_clase`: número de semillas que rechazan por clase y m (0–3).
- `clases_significativas_vs_m`: número de clases con rechazo Holm por semilla.
- `perdida_sensibilidad_media`, `perdida_sensibilidad_max`, `perdida_f1_max`: magnitud de las pérdidas, incluso cuando no son significativas. Máximo significa mayor pérdida algebraica entre semillas (no valor absoluto).
- `f1_vs_memoria`, `f1_vs_tiempo`: solo si existe el JSON. Memoria del índice media por fold en MB decimales (10^6 bytes), tiempo de consulta LSH según medición existente; no incluye todo el procesamiento de un perfil original ni mide el speedup del exacto.

## Metodología y lectura

Se agrupan las predicciones fuera de muestra por semilla: una fila por paciente. Los cinco folds se reúnen dentro de cada semilla; no se mezclan los 27.681 registros para realizar pruebas. Se verifica que los pacientes, clases, folds y predicciones exactas coincidan entre semillas. Se verifica además que accuracy, recall de vecinos (tolerancia por redondeo), concordancia y fracción de candidatos coincidan con el JSON cuando se usa.

McNemar exacto bilateral: a = ambos aciertan; b = exacto acierta/LSH falla; c = exacto falla/LSH acierta; d = ambos fallan. Bajo H0, b condicionado a b+c sigue una binomial con probabilidad 0.5; si b+c=0, p=1. La prueba global compara aciertos marginales (accuracy); la de clase filtra por tipo real y compara sensibilidad, no F1 ni especificidad. F1 y las demás métricas se reportan descriptivamente.

Holm controla la tasa familiar de falsos rechazos si los p-valores individuales son válidos. Se aplica separadamente a las 33 clases de cada combinación semilla/m; adicionalmente a las siete dimensiones globales por semilla. No controla todas las 693 pruebas en conjunto. Se rechaza si p (original o ajustado, según columna) <= alpha. El umbral se define como la primera dimensión evaluada sin rechazos en ella ni en ninguna mayor; para `todas`, se exige esto para todas las semillas. No se infieren tamaños no probados.

Los p-valores de predicciones k-fold son exploratorios porque las bases se solapan; no rechazar no demuestra equivalencia ni garantiza ausencia de pérdidas importantes. Las clases pequeñas pueden tener baja potencia. Las semillas representan variabilidad de la proyección, no nuevas muestras de pacientes. Para confirmar equivalencia/no inferioridad se necesitaría definir márgenes de pérdida y un diseño inferencial apropiado con evaluación independiente.

## Control con los resultados incluidos en el repositorio

Con alpha=0.05, se obtienen F1-macro del exacto 0.903076768, LSH promedio 0.896909 (m=512) y 0.901598 (m=4096). McNemar global sin ajuste rechaza en 3/3 semillas para m<=1024, 2/3 para m=2048 y 0/3 para m=4096. Ninguna clase rechaza después de Holm desde m=512 en las tres semillas. El umbral global común sigue siendo 4096 también con Holm global. Esto describe evidencia detectada, no una demostración de igualdad.
