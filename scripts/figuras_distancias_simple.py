"""Dos figuras de distancias sin variantes de preparación de datos.

    python scripts/figuras_distancias_simple.py

1) ``pres_dist_vecinos.png``: p@5 por medida (tabla 4.1 de docs/analisis_medidas_similitud.md, resultados de perfil_datos.py).
2) ``pres_dist_knn.png``: exactitud del k-NN (k = 5) con 300 consultas (results/analisis/extra.json).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO = "#d4316d", "#761237"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 21, "ytick.labelsize": 20,
                     "axes.spines.top": False, "axes.spines.right": False})


def barras(nombres, vals, ylabel, destino, cols=None, err=None):
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    b = ax.bar(nombres, vals, color=cols or ROSA, width=.6, yerr=err, capsize=10, error_kw=dict(lw=3, ecolor="black"))
    for r in b:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 4.5, f"{r.get_height():.0f} %", ha="center", fontsize=22,
                fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / destino, dpi=120)


barras(["Coseno", "Euclidiana", "Manhattan", "Pearson", "Spearman", "Jaccard", "Hamming"], [75, 75, 75, 75, 73, 74, 72],
       "% de los 5 vecinos con\nel mismo tipo de cáncer", "pres_dist_vecinos.png")
E = json.load(open(ROOT / "results" / "analisis" / "extra.json", encoding="utf-8"))["exactitud"]
k = {n.split(" ·")[0].split(" �")[0]: v for n, v in E.items() if "log2" in n}
print(k.keys())
vals = [100 * k[n]["k5"]["exactitud"] for n in ("coseno", "L2", "L1")]
barras(["Coseno", "Euclidiana", "Manhattan"], vals, "% de pacientes con el\ntipo bien predicho (k = 5)", "pres_dist_knn.png",
       err=[100 * (v / 100 * (1 - v / 100) / 300) ** .5 for v in vals])
print(vals)
