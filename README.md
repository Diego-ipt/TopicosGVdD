# TCGA k-NN: búsqueda exacta vs LSH en streaming

Proyecto de **Tópicos en Grandes Volúmenes de Datos (2026)**. Compara el k-NN exacto con búsquedas aproximadas (LSH por bandas sobre SimHash y E2LSH p-estable) para clasificar **33 tipos de cáncer** a partir de la expresión génica de **9.227 pacientes** de TCGA PanCanAtlas (~20.000 genes por paciente), procesando los datos **en streaming**.

> **Instalación, ejemplos de uso y set de datos de prueba:** ver [`readme.txt`](readme.txt).

## Pregunta

¿Cuánto se puede comprimir la búsqueda de vecinos (memoria y tiempo) sin perder calidad de clasificación respecto del k-NN exacto?

## Metodología en breve

- **Cohorte:** A1 (expresión) ∩ A2 (tipo de cáncer, CDR) ∩ A3 (calidad).
  - Se toma una muestra tumoral aprobada por paciente.
  - Las muestras marcadas en A3 con `Do_not_use` o `AWG_excluded_because_of_pathology` se excluyen.
- **Streaming:** el archivo de expresión (1,9 GB) se lee **gen por gen**:
  1. transformación `log2(max(x,0)+1)`;
  2. z-score con estadísticas **solo de la base** (sin fuga desde las consultas);
  3. valores ausentes → 0.

  En la misma pasada se acumulan las proyecciones aleatorias y las similitudes exactas consultas × base (en disco, mmap). Nunca se arma la matriz densa pacientes × genes.
- **Métodos:**

  | Método | Medida | Cómo busca |
  |---|---|---|
  | k-NN exacto | coseno (y L1) | compara contra toda la base |
  | LSH por bandas | coseno | `L` tablas de `r` bits SimHash eligen candidatos; se ordenan con una firma proyectada de `m` columnas |
  | E2LSH p=2 / p=1 | L2 / L1 | hashes p-estables (gaussianos / Cauchy) |

- **Clasificación:** voto de mayoría de los k = 10 vecinos; en empate gana el más cercano.

## Etapas y resultados

| Etapa | Qué se hizo | Dónde está |
|---|---|---|
| 1. Exploración | Perfil de las ómicas y aplicabilidad de cada medida, mapa 2D (PCA/t-SNE), experimento completo con SimHash y escalabilidad inicial | [`results/exploratorio/`](results/exploratorio/) |
| 2. Validación → test | Train/val/test por paciente; bases anidadas n = 50 … 6.459; calibración solo en validación; **test ejecutado una vez** con configuraciones congeladas | [`results/escalabilidad/`](results/escalabilidad/README.md) |
| 3. k-fold | 5 folds estratificados (cada paciente consultado una vez), LSH 32×6 con m = 64 … 4.096 y 3 semillas; predicciones por paciente para McNemar | [`results/kfold/`](results/kfold/README.md) |

**Cifras principales**

- **Test final (n = 6.459):**
  - exacto coseno: 92,70 % de accuracy;
  - LSH 16×6 (m = 512): 91,69 % de accuracy, revisando el 24,5 % de la base y ~4,5× más rápido por consulta (benchmark pareado, sin E/S);
  - ninguna configuración aproximada alcanza recall@10 ≥ 0,90.
- **k-fold (9.227 consultas):**
  - exacto: 93,32 %;
  - LSH 32×6 sube de 88,6 % (m = 64) a 93,3 % (m = 4.096);
  - la pérdida frente al exacto baja de 4,7 puntos (m = 64) a 0,2 (m = 2.048) y 0,04 (m = 4.096);
  - McNemar exacto sin corrección: con m = 2.048 la diferencia aún es significativa en 2 de las 3 semillas (p ≈ 0,02); con m = 4.096 no lo es en ninguna;
  - la firma de m = 4.096 ocupa ~121 MB por fold, frente a ~600 MB de los perfiles completos.

El detalle de cada etapa, sus limitaciones y los comandos exactos están en el README de su carpeta de resultados.

## Estructura del repositorio

```
readme.txt            instalación ("compilación"), ejemplos de uso y datos de prueba
src/tcgaknn/          código del paquete
  algoritmos/         exacto, coseno (SimHash/LSH), lp (E2LSH), euclidiana, jaccard, sketches, clustering
scripts/              programas de línea de comandos
tests/                pruebas automáticas (pytest)
demo/raw/             set de datos de prueba sintético (A1/A2/A3 en miniatura)
results/              resultados versionados (exploratorio, escalabilidad, kfold)
docs/historial/       registros históricos del proceso (no vigentes)
```

**Scripts por etapa**

| Etapa | Scripts |
|---|---|
| Datos de prueba | `generar_demo.py` |
| Exploración | `count_stream.py`, `perfil_datos.py`, `plot_perfil.py`, `mapa_2d.py`, `experimento_completo.py`, `experimento_escalabilidad.py` |
| Validación → test | `preparar_cohorte.py`, `escalabilidad.py` (`validar` / `test`), `experimentar.py`, `benchmark_pareado.py`, `graficar_escalabilidad.py`, `graficar_congeladas.py`, `graficar_compromiso.py`, `diagnostico_rerank.py` |
| k-fold | `kfold_preparar.py`, `kfold_lsh_m.py`, `graficar_kfold.py`, `exportar_predicciones_test.py` |
| Utilidades | `crear_submatriz_real.py` |

## Pruebas

```bash
python -m pytest -q        # 252 passed, 14 skipped (los omitidos requieren datos reales)
```

## Datos

TCGA PanCanAtlas (NCI GDC): https://gdc.cancer.gov/about-data/publications/pancanatlas. Los archivos reales no se versionan; ver la sección 6 de [`readme.txt`](readme.txt) para los nombres, tamaños y MD5.

## Referencias

1. Indyk, P., y Motwani, R. (1998). Approximate nearest neighbors: Towards removing the curse of dimensionality. *STOC '98*, 604–613.
2. Charikar, M. S. (2002). Similarity estimation techniques from rounding algorithms. *STOC '02*, 380–388.
3. Datar, M., Immorlica, N., Indyk, P., y Mirrokni, V. S. (2004). Locality-sensitive hashing scheme based on p-stable distributions. *SCG '04*, 253–262.
4. Leskovec, J., Rajaraman, A., y Ullman, J. D. (2014). *Mining of Massive Datasets*.
5. Hoadley, K. A., et al. (2018). Cell-of-origin patterns dominate the molecular classification of 10,000 tumors from 33 types of cancer. *Cell*, 173(2), 291–304.
6. Weinstein, J. N., y The Cancer Genome Atlas Research Network. (2013). The Cancer Genome Atlas Pan-Cancer analysis project. *Nature Genetics*, 45(10), 1113–1120.
