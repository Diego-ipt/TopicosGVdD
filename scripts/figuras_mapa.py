"""Mapa t-SNE coloreado por tipo de cáncer (33 tipos), con leyenda en tres columnas.

    python scripts/figuras_mapa.py

Entrada: ``results/mapa/tsne_a3.csv``. Salida: ``results/figures/pres_mapa_tipos.png``.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 18})
with (ROOT / "results" / "mapa" / "tsne_a3.csv").open(encoding="utf-8") as f:
    filas = list(csv.DictReader(f))
t = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in filas])
tipo = np.array([r["tipo"] for r in filas])
tipos = sorted(set(tipo), key=lambda k: -(tipo == k).sum())
cols = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors[::2]) + list(plt.get_cmap("tab20c").colors[::4])
fig, ax = plt.subplots(figsize=(13.33, 6.4))
for i, k in enumerate(tipos):
    m = tipo == k
    ax.scatter(t[m, 0], t[m, 1], s=6, color=cols[i % len(cols)], alpha=.8, label=k)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, markerscale=5, fontsize=21, ncol=3,
          columnspacing=.8, handletextpad=.2, labelspacing=.45, title="tipo de cáncer (siglas TCGA)", title_fontsize=21)
fig.tight_layout()
fig.savefig(ROOT / "results" / "figures" / "pres_mapa_tipos.png", dpi=120)
print(len(tipos))
