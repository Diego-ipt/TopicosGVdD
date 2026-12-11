"""Figura: precisión, cobertura y consultas sin vecinos según el radio."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "precision": "#d4316d",
    "cobertura": "#9b8f86",
    "sin_vecinos": "#477db5",
}
plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

d = json.load(open(ROOT / "results" / "analisis" / "radio_medidas.json", encoding="utf-8"))
rel = np.array(d["radios_rel"])
fig, axs = plt.subplots(1, 3, figsize=(14, 5.8), sharey=True)

for ax, (key, name) in zip(axs, (("coseno", "Coseno"), ("euclidiana", "Euclidiana"), ("manhattan", "Manhattan"))):
    result = d[key]
    precision = 100 * np.array(result["precision"])
    coverage = 100 * np.array(result["cobertura"])
    no_neighbors = 100 * np.array(result["sin_vecinos"])
    best = int(np.argmax(result["f1"]))

    ax.plot(rel, precision, color=COLORS["precision"], lw=2.8, label="Precisión entre vecinos hallados")
    ax.plot(rel, coverage, color=COLORS["cobertura"], lw=2.8, label="Cobertura del mismo tipo")
    ax.plot(rel, no_neighbors, color=COLORS["sin_vecinos"], lw=2.8, label="Consultas sin vecinos")
    ax.axvline(rel[best], color="black", lw=1.4, ls=":")
    ax.scatter(rel[best], precision[best], color=COLORS["precision"], edgecolor="white", zorder=4)
    ax.scatter(rel[best], coverage[best], color=COLORS["cobertura"], edgecolor="white", zorder=4)
    ax.set_title(name, fontsize=14)
    ax.set_xlabel("Radio / distancia mediana")
    ax.set_xlim(rel[0], rel[-1])
    ax.set_ylim(-2, 102)
    ax.set_xticks(np.arange(0.3, 1.11, 0.2))
    ax.grid(axis="y", alpha=0.2)

axs[0].set_ylabel("Porcentaje (%)")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, fontsize=11)
fig.suptitle("Radio de búsqueda: precisión, cobertura y consultas sin vecinos", fontsize=17, y=0.98)
fig.text(
    0.5,
    0.105,
    "Radios marcados (máx. F1): Coseno 0.76 (63% / 59%); Euclidiana 0.72 (47% / 39%); Manhattan 0.70 (51% / 42%).",
    ha="center",
    fontsize=9,
)
fig.text(
    0.5,
    0.045,
    "En cada par: precisión / cobertura. Consultas sin vecinos: 0 cobertura y no entran en precisión. "
    "La línea punteada marca el máximo F1 calculado.",
    ha="center",
    fontsize=9,
)
fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.24, wspace=0.12)
fig.savefig(ROOT / "results" / "figures" / "pres_radio_medidas.png", dpi=150)
