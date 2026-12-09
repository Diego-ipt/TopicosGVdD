===============================================================================
 TCGA k-NN: busqueda exacta vs LSH en streaming para clasificar 33 tipos de cancer
 Topicos en Grandes Volumenes de Datos - 2026
===============================================================================

1. QUE HACE ESTE PROYECTO
-------------------------
Compara la busqueda exacta de vecinos (k-NN) con busquedas aproximadas (LSH por
bandas sobre SimHash y E2LSH p-estable) para clasificar el tipo de cancer de
pacientes de TCGA PanCanAtlas a partir de su expresion genica (~20.000 genes).

El archivo de expresion (1,9 GB) se procesa en STREAMING: se lee gen por gen y
nunca se arma la matriz densa pacientes x genes. En esa misma pasada se acumulan:
  - las proyecciones aleatorias (las "firmas" que usa LSH);
  - las similitudes exactas entre consultas y base.
La normalizacion se calcula solo con los pacientes de la base, sin fuga de
informacion desde las consultas.

El proyecto tiene tres etapas:
  a) Exploracion de los datos: perfil de las omicas, mapa 2D y una primera
     prueba de escalabilidad.
  b) Protocolo validacion -> congelar -> test: train/val/test por paciente y
     bases de tamano creciente (n = 50 ... 6459).
  c) k-fold estratificado (5 folds) con LSH 32x6, variando el tamano de la
     firma m = 64 ... 4096, con 3 semillas.


2. REQUISITOS
-------------
  - Python >= 3.11 (probado con 3.12.16).
  - NumPy >= 2.0, pandas, scipy, scikit-learn y openpyxl.
  - Opcionales: matplotlib (graficos), numba y psutil (rendimiento y medicion
    de memoria).
  - Sistema: Linux, macOS o Windows con WSL2 (recomendado). Los comandos de
    este archivo son de bash.
    En PowerShell, escribir cada comando en una sola linea, sin "\".
  - Datos de prueba: cualquier equipo.
    Datos reales: ~8 GB de RAM y ~10 GB libres en disco.


3. INSTALACION ("COMPILACION")
------------------------------
Es un paquete Python puro: no tiene codigo nativo que compilar. La
"compilacion" consiste en crear un entorno virtual e instalar el paquete
`tcgaknn` (carpeta src/) en modo editable:

    git clone https://github.com/Diego-ipt/TopicosGVdD.git
    cd TopicosGVdD
    python3 -m venv .venv
    source .venv/bin/activate              (en Windows: .venv\Scripts\activate)
    python -m pip install --upgrade pip
    python -m pip install -e ".[test,plot,performance]"

Si en Ubuntu/Debian "python3 -m venv" falla con un error de "ensurepip",
hay dos opciones:
  - instalar el modulo que falta:  sudo apt install python3-venv
  - o usar uv:
        uv venv --python 3.12 .venv
        uv pip install -e ".[test,plot,performance]"

Para comprobar que la instalacion funciona, correr las pruebas automaticas
(tardan ~40 s):

    python -m pytest -q

Resultado esperado: "252 passed, 14 skipped". Las 14 pruebas omitidas
necesitan los datos reales de TCGA, que no se incluyen en el repositorio.

Opcional: numba compila "al vuelo" (JIT) la distancia L1 la primera vez que
se usa. No requiere ningun paso manual.


4. SET DE DATOS DE PRUEBA (incluido): demo/raw/
-----------------------------------------------
Son datos SINTETICOS con la misma estructura y los mismos nombres de archivo
que los reales, para probar todo el flujo en segundos:

  EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv
      (A1) Expresion: 90 genes x 30 pacientes, con un valor ausente (NA).
  TCGA-CDR-SupplementalTableS1.xlsx
      (A2) Tipo de cancer de cada paciente: BRCA, KIRC y LUAD, 10 de cada uno.
  merged_sample_quality_annotations.tsv
      (A3) Anotaciones de calidad de las muestras.

Se pueden regenerar con el comando de abajo. Los .tsv salen identicos; el .xlsx
tiene el mismo contenido y solo cambia su fecha interna.

    python scripts/generar_demo.py --out demo/raw_regenerado

IMPORTANTE: son datos simulados. Sirven para verificar que el codigo funciona,
NO para sacar conclusiones sobre pacientes reales.


5. EJEMPLOS DE USO CON EL SET DE PRUEBA
---------------------------------------
Todos los comandos se ejecutan desde la raiz del repositorio. Las salidas
quedan en demo/ y no se versionan. Cada ejemplo tarda pocos segundos.

5.1 Protocolo validacion -> test
    # Cohorte y particion train/val/test; proyecciones y similitudes exactas
    # en una sola pasada
    python scripts/preparar_cohorte.py demo/raw --out demo/processed --max-genes 90

    # Validacion: prueba la grilla de parametros y congela una configuracion
    # por metodo y tamano n
    python scripts/escalabilidad.py validar --data demo/processed --out demo/results \
        --k 3 --sizes 5 10 18

    # Test final con las configuraciones congeladas
    python scripts/escalabilidad.py test --data demo/processed --out demo/results

    # Graficos
    python scripts/graficar_escalabilidad.py --csv demo/results/test_final.csv
    python scripts/graficar_congeladas.py --csv demo/results/validation.csv \
        --selection demo/results/configuraciones_congeladas.json \
        --out demo/results/figuras_validacion
    python scripts/graficar_compromiso.py --csv demo/results/validation.csv \
        --selection demo/results/configuraciones_congeladas.json \
        --out demo/results/figuras_compromiso

    # Benchmark de tiempo por consulta: exacto vs aproximado
    python scripts/benchmark_pareado.py --data demo/processed --raw demo/raw \
        --selection demo/results/configuraciones_congeladas.json \
        --out demo/results/pareado_test.csv --phase test

  Salidas:
    demo/results/validation.csv
    demo/results/test_final.csv
    demo/results/configuraciones_congeladas.json
    demo/results/figuras/

5.2 k-fold con LSH 32x6 variando m
  Con el set de prueba se usan parametros pequenos: 3 folds, 48 columnas y
  L=4, r=2.

    python scripts/kfold_preparar.py demo/raw --out demo/kfold --k 3 --cols 48 --lsh-seed 2026
    python scripts/kfold_lsh_m.py --data demo/kfold --out demo/kfold_results \
        --ms 8 16 48 --L 4 --r 2 --k 3

  Salidas:
    demo/kfold_results/predicciones_kfold.csv
        Una fila por paciente: tipo real, prediccion exacta y prediccion LSH
        para cada m.
    demo/kfold_results/resumen_m.json

5.3 Exploracion de los datos
    python scripts/count_stream.py demo/raw --types expression
    python scripts/perfil_datos.py demo/raw --types expression --samples 30 \
        --out demo/results/perfil
    python scripts/plot_perfil.py --perfil demo/results/perfil \
        --out demo/results/figuras_perfil
    python scripts/mapa_2d.py demo/raw --out demo/results/mapa \
        --fig demo/results/figuras_mapa
    python scripts/experimento_completo.py demo/raw --queries 10 \
        --out demo/results/completo --fig demo/results/figuras_completo
    python scripts/experimento_escalabilidad.py demo/raw --n-max 30 --queries 5 \
        --sizes 10 20 --sin-mutaciones --out demo/results/esc_inicial \
        --fig demo/results/figuras_esc

5.4 Uso desde Python
    from tcgaknn.algoritmos import ExactKNN, BandedLSH, E2LSH
    from tcgaknn.algoritmos.evaluacion import knn_vote, recall_at_k
    from tcgaknn.kfold_streaming import stratified_kfold

  (Ver los docstrings de cada modulo en src/tcgaknn/.)


6. DATOS REALES (no incluidos por tamano)
-----------------------------------------
Fuente: TCGA PanCanAtlas, NCI Genomic Data Commons
        https://gdc.cancer.gov/about-data/publications/pancanatlas
Descarga: GDC Data Transfer Tool (gdc-client) con el manifiesto Open Access.

Copiar los tres archivos en data/raw/ (la carpeta data/ esta en .gitignore):

  A1  EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv
      1.882.540.959 B, md5 02e72c33071307ff6570621480d3c90b
  A2  TCGA-CDR-SupplementalTableS1.xlsx
      2.945.129 B, md5 a4591b2dcee39591f59e5e25a6ce75fa
  A3  merged_sample_quality_annotations.tsv
      8.463.670 B, md5 05ddd2270fb1fb24fbdc2fe9bf7384e5

Cohorte resultante: 9.227 pacientes (una muestra tumoral por paciente),
33 tipos de cancer y 20.531 genes leidos.

Comandos principales. Tiempos medidos en WSL2, Ryzen 7 7735HS, 7,4 GB de RAM.

  # Protocolo validacion -> test (preparacion ~3 min, pico ~0,8 GB de RAM)
  python scripts/preparar_cohorte.py data/raw --out data/processed --seed 2026 \
      --transform log2clip --cols 512 --lp-cols 256
  python scripts/escalabilidad.py validar --data data/processed \
      --out results/escalabilidad --k 10 --verify-hash
  python scripts/escalabilidad.py test --data data/processed \
      --out results/escalabilidad --verify-hash
  # (El test se ejecuta UNA sola vez, con las configuraciones congeladas.)

  # k-fold, ~45 min en total
  #   - preparacion: ~7 min por semilla, pico 2,5 GB de RAM
  #   - evaluacion de las 3 semillas: ~20 min
  python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2026
  python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2027 --no-exact
  python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2028 --no-exact
  python scripts/kfold_lsh_m.py --data data/kfold --out results/kfold --seeds 2026 2027 2028

  # Graficos del k-fold (accuracy, recall, memoria, tiempo y perdida vs m).
  # Usa solo los resultados ya versionados en results/kfold, asi que funciona
  # desde un clon del repositorio sin los datos reales; segundos.
  python scripts/graficar_kfold.py
  #   -> results/kfold/figuras/*.png, *.svg y valores_graficados.csv

Los comandos completos, con benchmarks y graficos, estan en
results/escalabilidad/README.md y results/kfold/README.md.

Scripts que funcionan SOLO con los datos reales:
  - scripts/diagnostico_rerank.py: diagnostico hecho a medida para las 1.384
    consultas de validacion reales.
  - scripts/exportar_predicciones_test.py: reconstruye las predicciones del
    test real.
  - scripts/crear_submatriz_real.py: extrae una submatriz real de A1 para
    depuracion.


7. ESTRUCTURA DEL REPOSITORIO
-----------------------------
  readme.txt              este archivo: instalacion, uso y datos de prueba
  README.md               panorama del proyecto, metodologia y resultados
  pyproject.toml          dependencias y configuracion del paquete
  src/tcgaknn/            codigo del paquete
    algoritmos/             exacto, coseno (SimHash/LSH), lp (E2LSH),
                            euclidiana, jaccard, sketches, clustering
    stream.py               lectura en streaming de los archivos GDC
    cohorte_validada.py     cohorte A1 n A2 n A3, una muestra por paciente
    preparacion_streaming.py, experimento_streaming.py, splits.py
                            protocolo validacion -> test
    kfold_streaming.py      k-fold estratificado en una pasada
    perfil.py, completo.py, escalabilidad.py
                            exploracion inicial
  scripts/                programas de linea de comandos (ver seccion 5)
  tests/                  pruebas automaticas (pytest)
  demo/raw/               set de datos de prueba sintetico
  results/
    exploratorio/           perfil de datos, mapa 2D, experimento completo,
                            escalabilidad inicial, figuras
    escalabilidad/          validacion + test final (README propio)
    kfold/                  k-fold: predicciones por paciente, resumen,
                            figuras y documento de entrega (README propio)
  docs/historial/         registros historicos del proceso (no vigentes)
