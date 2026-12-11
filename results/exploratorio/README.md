# Resultados exploratorios (etapa 1)

Análisis iniciales de los datos, generados con el pipeline de la primera entrega (commit `bd9b65d` de `main`).

**No son comparables** con `results/escalabilidad/` ni con `results/kfold/`, porque usan otra cohorte y otro protocolo. Por ejemplo, la escalabilidad inicial usa una cohorte de 10.215 muestras, los primeros 5.000 genes y no tiene particiones train/val/test por paciente.

| Carpeta | Contenido | Script que lo genera |
|---|---|---|
| `perfil/` | Estadísticos por rasgo de cada ómica y comparación de medidas de similitud (pureza@k, hubness); resumen en `perfil/RESUMEN.md` | `scripts/perfil_datos.py` |
| `mapa/` | Proyección RP-256 de cada paciente y mapa 2D (PCA y t-SNE) | `scripts/mapa_2d.py` |
| `completo_expresion/` | Expresión completa con SimHash + re-ranking: F1 por clase, confusión y error de estimación de la similitud | `scripts/experimento_completo.py` |
| `escalabilidad_inicial/` | Primera prueba de escalabilidad con expresión y mutaciones (`expresion.csv`, `mutaciones.csv`, `resumen.json`) | `scripts/experimento_escalabilidad.py` |
| `figuras/` | Figuras de las cuatro carpetas anteriores (`perfil_*`, `mapa_*`, `completo_*`, `escalabilidad_*`) | `scripts/plot_perfil.py` y los scripts anteriores |

**Nota sobre `escalabilidad_inicial/`:** estos resultados se generaron con la versión original de `src/tcgaknn/escalabilidad.py`, que calibraba el parámetro w de E2LSH usando las mismas consultas que después se evaluaban (fuga de información). El código actual incluye la corrección de Antonia: w se calibra solo con pacientes de la base. Por eso, al volver a correr ese experimento, las cifras de E2LSH pueden cambiar levemente. La corrección no afecta a `results/escalabilidad/` ni a `results/kfold/`, que usan otro código (`experimento_streaming.py` y `kfold_streaming.py`).

Los comandos para reproducir estos análisis (con el set de prueba o con datos reales) están en la sección 5.3 de `readme.txt`.
