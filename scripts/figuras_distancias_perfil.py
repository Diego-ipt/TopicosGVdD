"""Figura: p@5 por medida de distancia en expresión, datos crudos vs transformados (perfil_datos.py).

    python scripts/figuras_distancias_perfil.py

Valores de la tabla 4.1 de ``docs/analisis_medidas_similitud.md`` (resultados de ``results/perfil/``;
p@5 = fracción de los 5 vecinos más cercanos con el mismo tipo de cáncer). Salida: ``results/figures/pres_distancias_perfil.png``.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO, GRIS = "#d4316d", "#761237", "#9b8f86"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "axes.spines.top": False, "axes.spines.right": False})
M = ["Coseno", "Euclidiana", "Manhattan", "Pearson", "Spearman", "Jaccard", "Hamming"]
CRUDO = [60, 55, 69, 60, 78, 77, 77]
TRANSF = [75, 75, 75, 75, 73, 74, 72]  # log2 + z-score (+ L2 por muestra en las continuas)
fig, ax = plt.subplots(figsize=(13.33, 6.2))
x = np.arange(len(M))
w = .38
b1 = ax.bar(x - w / 2, CRUDO, w, color=GRIS, label="datos crudos")
b2 = ax.bar(x + w / 2, TRANSF, w, color=ROSA, label="log2 + z-score")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=18)
ax.set_xticks(x, M)
ax.set_ylim(0, 100)
ax.set_ylabel("% de los 5 vecinos con\nel mismo tipo de cáncer")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=20)
fig.tight_layout()
fig.savefig(ROOT / "results" / "figures" / "pres_distancias_perfil.png", dpi=120)
